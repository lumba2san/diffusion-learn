
import torch 

class VariationalLowerBound():
    def __init__(self, diffusion, mean_type='eps'):
        # pre calc 
        self.mean_type = mean_type
        self.beta = diffusion.beta
        self.alpha = diffusion.alpha
        self.alpha_bar = diffusion.alpha_bar
        self.alpha_bar_prev = torch.cat([torch.Tensor([1.0]), self.alpha_bar[:-1]], dim=0)

        posterior_beta = self.beta * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)
        self.posterior_beta = posterior_beta
        posterior_beta[0] = posterior_beta[1]
        self.log_posterior_beta = torch.log(posterior_beta)

        self.sqrt_recip_alpha_bar = torch.sqrt(1 / self.alpha_bar)
        self.sqrt_recip_one_minus_alpha_bar = torch.sqrt( 1 / (1 - self.alpha_bar))

        self.coef1 = self.beta * torch.sqrt(self.alpha_bar_prev) / (1 - self.alpha_bar)
        self.coef2 = torch.sqrt(self.alpha) * (1 - self.alpha_bar_prev) / (1 - self.alpha_bar) 

        self.constant = torch.log(torch.tensor(2.))

    def posterior_mean_q(self, x0, xt, t):
        x0 = self.coef1.gather(0, t).reshape(-1, 1, 1, 1) * x0
        xt = self.coef2.gather(0, t).reshape(-1, 1, 1, 1) * xt 
        return x0 + xt 

    def posterior_variance_q(self, t):
        return self.posterior_beta.gather(0, t).reshape(-1, 1, 1, 1)

    def posterior_log_variance_q(self, t):
        return self.log_posterior_beta.gather(0, t).reshape(-1, 1, 1, 1)

    def mean_theta_p(self, xt, t, model_mean):
        beta = self.beta.gather(0, t).reshape(-1, 1, 1, 1)
        alpha = self.alpha.gather(0, t).reshape(-1, 1, 1, 1)
    
        # model_mean = torch.clamp(model_mean, min=-1, max=1)
        a = torch.sqrt(1 / alpha)
        b = beta * model_mean / torch.sqrt(1 - alpha)
        return a * (xt - b)

    def mean_theta_p_eps(self, xt, t, model_mean):
        sqrt_recip_alpha_bar = self.sqrt_recip_alpha_bar.gather(0, t).reshape(-1, 1, 1, 1)
        sqrt_recip_one_minus_alpha_bar = self.sqrt_recip_one_minus_alpha_bar.gather(0, t).reshape(-1, 1, 1, 1)
    
        # model_mean = torch.clamp(model_mean, min=-1, max=1)
        startx = sqrt_recip_alpha_bar * xt - sqrt_recip_one_minus_alpha_bar * model_mean
        startx = torch.clamp(startx, min=-1, max=1)
        out = self.posterior_mean_q(x0=startx, xt=xt, t=t)
        return out

    def mean_theta_p_startx(self, xt, t, model_mean):
        startx = torch.clamp(model_mean, min=-1, max=1) 
        out = self.posterior_mean_q(x0=startx, xt=xt, t=t)
        return out

    def mean_theta_p_prevx(self, xt, t, model_mean):
        coef1 = self.coef1.gather(0, t).reshape(-1, 1, 1, 1)
        coef2 = self.coef2.gather(0, t).reshape(-1, 1, 1, 1)
        
        prevx = (1.0 / coef1) * model_mean - (coef2 / coef1) * xt 
        prevx = torch.clamp(prevx, min=-1, max=1)
        out = self.posterior_mean_q(x0=prevx, xt=xt, t=t)
    
        return out

    def log_variance_theta_p(self, model_variance, t):
        beta = self.beta.gather(0, t).reshape(-1, 1, 1, 1) 
        
        # mengubah nilai sigma dari -1, 1 menjadi di range 0, 1
        model_variance = torch.clamp(model_variance, min=0, max=1)
        return model_variance * torch.log(beta) + (1 - model_variance) * self.posterior_log_variance_q(t)
        
    # Trainable Variance 
    def variance_theta_p(self, model_variance, t):
        return torch.exp(self.log_variance_theta_p(model_variance, t))

    # untuk t > 0 
    def kl_divergent_normal(self, mean_q, log_var_q, mean_p, log_var_p):
        out = 0.5 * ( -1.0 + log_var_p  - log_var_q + torch.exp(log_var_q - log_var_p) + ((mean_q - mean_p) ** 2) * torch.exp(-log_var_p) )
        return out / self.constant

    # untuk t = 0
    # def negative_log_likelihood():
        # return 
    
    def loss(self, x0, xt, t, eps_pred, v_pred, scale=0.001):
        mean_q = self.posterior_mean_q(x0, xt, t)
        log_var_q = self.posterior_log_variance_q(t)

        if self.mean_type == 'startx':
            mean_p = self.mean_theta_p_startx(xt, t, eps_pred)
        elif self.mean_type =='eps':
            mean_p = self.mean_theta_p_eps(xt, t, eps_pred)
        elif self.mean_type == 'prevx':
            mean_p = self.mean_theta_p_prevx(xt, t, eps_pred)
        else : 
            mean_p = self.mean_theta_p(xt, t, eps_pred)
            
        log_var_p = self.log_variance_theta_p(v_pred, t)

        return self.kl_divergent_normal(mean_q, log_var_q, mean_p, log_var_p) * scale
