import torch 
from tqdm import tqdm

class DDPM:
    def __init__(self, diffusion, img_size, show_progress=True, colour='#323369', posterior_beta=True, cfg_scale=0.3):
        self.total_step = diffusion.T
        self.beta = diffusion.beta
        self.alpha = diffusion.alpha 
        self.alpha_bar = diffusion.alpha_bar
        self.alpha_bar_prev = torch.cat(( torch.Tensor([1.0]), diffusion.alpha_bar[:-1]), dim=0)

        self.record = []
        self.img_size = img_size
        self.show_progress = show_progress
        self.colour = colour
        self.posterior_beta = posterior_beta
        self.cfg_scale = cfg_scale

    def progress_bar(self):
        progress_bar = reversed(range(self.total_step))
        if self.show_progress:
            return tqdm(progress_bar, total=self.total_step, colour=self.colour)

        return progress_bar

    def reset_record(self):
        self.record = []

    def get_record(self):
        return self.record

    @torch.no_grad()
    def __call__(self, model, noise_state=None, conditioning=None, device='cpu', record=False, pbar=None, format_pbar={}):

        if isinstance(noise_state, torch.Tensor):
            assert noise_state.size() == self.img_size, 'pastikan noise_state size sama dengan parameter img_size' 

        if noise_state is None : 
            noise_state = torch.normal(0, 1, self.img_size).to(device)
        # reset record
        self.reset_record()

        for t in self.progress_bar():

            step = torch.LongTensor([t for _ in range(self.img_size[0])]).to(device)
            eps_theta = model(noise_state, step, conditioning).detach().cpu()

            # Classifier Free Guidance
            if self.cfg_scale > 0: 
                uncond_eps_theta = model(noise_state, step)
                # eps_theta = torch.lerp(uncond_eps_theta, eps_theta, cfg_scale)
                eps_theta = (1 + self.cfg_scale) * eps_theta - self.cfg_scale * uncond_eps_theta


            if t > 0 : 
                if self.posterior_beta : 
                    variance = self.beta[t] * (1 - self.alpha_bar_prev[t]) / (1 - self.alpha_bar[t])
                else : 
                    variance = self.beta[t]
                variance = torch.normal(0, 1, self.img_size) * torch.sqrt(variance)
            else : 
                variance = 0

            scaled_eps_theta = self.beta[t] * eps_theta / torch.sqrt(1 - self.alpha_bar[t]) 
            mean = torch.sqrt(1 / self.alpha[t]) * (noise_state - scaled_eps_theta)

            noise_state = mean + variance

            if pbar is not None : 
                pbar.set_postfix(format_pbar, step=t)

            if record: 
                if t % (self.total_step // 10) == 0:
                    self.record.append(noise_state)

        return noise_state


class DDIM:
    def __init__(self, diffusion, img_size, step=50, eta=0.0, posterior_beta=True, cfg_scale=0.3, show_progress=True, colour='#323369'):

        self.T = diffusion.T
        self.total_step = step
        self.step = diffusion.T // step
        self.beta = diffusion.beta
        self.alpha = diffusion.alpha
        self.alpha_bar = diffusion.alpha_bar

        self.record = []
        self.img_size = img_size
        self.show_progress = show_progress
        self.colour = colour
        self.eta = eta
        self.posterior_beta = posterior_beta
        self.cfg_scale = cfg_scale

        self.skip_step = list(range(0, self.T, self.step))

    def progress_bar(self):
        index = list(range(self.total_step))[::-1]

        steps = self.skip_step.copy()[::-1]

        prev_steps = self.skip_step.copy()[::-1]
        prev_steps.append(prev_steps.pop(0))

        progress_bar = zip(index, steps, prev_steps)
        if self.show_progress:
            return tqdm(progress_bar, total=self.total_step, colour=self.colour)

        return progress_bar

    def reset_record(self):
        self.record = []

    def get_record(self):
        return self.record

    @torch.no_grad()
    def __call__(self, model, noise_state=None, conditioning=None, device='cpu', record=False, pbar=None, format_pbar={}):

        if isinstance(noise_state, torch.Tensor):
            assert noise_state.size() == self.img_size, 'pastikan noise_state size sama dengan parameter img_size' 

        if noise_state is None : 
            noise_state = torch.normal(0, 1, self.img_size).to(device)
        # reset record
        self.reset_record()

        for t, step, prev_step in self.progress_bar():
            alpha_bar_pick = self.alpha_bar[step]
            alpha_bar_prev_pick = self.alpha_bar[prev_step]

            step_ = torch.LongTensor([step for _ in range(self.img_size[0])]).to(device)
            eps_theta = model.forward(noise_state, step_, conditioning)
            eps_theta = eps_theta.cpu()
            # eps_theta = eps_theta.contiguous()

            # Classifier Free Guidance
            if self.cfg_scale > 0: 
                uncond_eps_theta = model.forward(noise_state, step_)
                # eps_theta = torch.lerp(uncond_eps_theta, eps_theta, cfg_scale)
                eps_theta = (1 + self.cfg_scale) * eps_theta - self.cfg_scale * uncond_eps_theta

            if self.posterior_beta:
                sigma_square = (1 - alpha_bar_prev_pick) / (1 - alpha_bar_pick) * (1 - self.alpha[step]) * self.eta
            else : 
                sigma_square = self.beta[step] * self.eta

            predicted_x0 = (noise_state - torch.sqrt(1 - alpha_bar_pick) * eps_theta) / torch.sqrt(alpha_bar_pick)
            predicted_x0_ = torch.sqrt(alpha_bar_prev_pick) * predicted_x0

            pointing_xt = torch.sqrt( 1 - alpha_bar_prev_pick - sigma_square ) * eps_theta

            random_noise = sigma_square.sqrt() * torch.normal(0, 1, self.img_size)

            if t > 1:
                noise_state = predicted_x0_ + pointing_xt + random_noise
            else : 
                noise_state = predicted_x0 + random_noise


            if pbar is not None : 
                pbar.set_postfix(format_pbar, step=t)

            if record :
                if t % (self.total_step / 10) == 0:
                    self.record.append(noise_state)

        return noise_state
