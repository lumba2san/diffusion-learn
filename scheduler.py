
import torch 
import math 
from torch.autograd import Variable 

class LinearDiffusion():
    def __init__(self, start=0.0001, end=0.02, T=300):
        self.T = T
        # Linear Schedule 
        self.beta = torch.linspace(start=start, end=end, steps=T)
        self.alpha = 1. - self.beta 
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def forward(self, img, step):
        size = img.size()
        noise = torch.normal(0, 1, size)

        alpha_pick = self.alpha_bar.gather(0, step).view(-1, 1, 1, 1)

        left = torch.sqrt(alpha_pick) * img 
        right = torch.sqrt(1 - alpha_pick) * noise
        
        return left + right, noise

class CosineDiffusion():
    def __init__(self, T=300, cosine_s=0.008):
        self.T = T
        
        # Cosine Schedule 
        T += 1
        alpha = torch.cos((torch.arange(0, T) / T + cosine_s) / (1 + cosine_s) * ( math.pi / 2 )) ** 2 
        alpha_bar = alpha / alpha[0] 
        beta = 1 - (alpha_bar[1:] / alpha_bar[:-1])

        self.beta = Variable(torch.clamp(beta, max=0.999), requires_grad=False)
        self.alpha = Variable(1 - self.beta, requires_grad=False)
        self.alpha_bar = Variable( torch.cumprod(self.alpha, dim=0), requires_grad=False)

    def forward(self, img, step):
        size = img.size()
        noise = torch.normal(0, 1, size)

        alpha_pick = self.alpha_bar.gather(0, step).view(-1, 1, 1, 1)

        mean = torch.sqrt(alpha_pick) * img 
        co_variance = torch.sqrt(1 - alpha_pick) * noise
        
        return Variable(mean + co_variance, requires_grad=False), Variable(noise, requires_grad=False)
