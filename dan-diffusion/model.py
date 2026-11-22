from torch import nn
from denoising_diffusion_pytorch import Unet, GaussianDiffusion
from torch.optim import Adam

Optimizer = Adam
learning_rate = 1e-4
batch_size = 64
epochs = 4000

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fitter = nn.
        self.denoiser = Unet(...)
        self.diffuser = GaussianDiffusion(...)

