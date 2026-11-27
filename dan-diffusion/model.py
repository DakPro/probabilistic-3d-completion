from torch import nn
from denoising_diffusion_pytorch import Unet, GaussianDiffusion
from torch.optim import Adam
from superflex import


Optimizer = Adam
learning_rate = 1e-4
batch_size = 64
epochs = 4000

class Diffuser(nn.Module):
    def __init__(self):
        super().__init__()
        self.fitter =
        self.diffuser = GaussianDiffusion(...)
        self.denoiser = Unet(...)
        self.optimizer = Optimizer(self.denoiser.parameters(), lr=learning_rate)

