import torch
from torch import nn

#Simple MLP 
class MLP(nn.Module):
     def __init__(self,input,hidden,output):
          super(MLP, self).__init__()
          self.linear1= nn.Linear(in_features=input,out_features=hidden)
          self.relu = nn.ReLU()
          self.linear2 = nn.Linear(in_features=hidden,out_features=output)
     def forward(self,x):
          y = self.linear1(x)
          y = self.relu(y)
          y = self.linear2(y)
          return y

#Prior defintion
class Prior(nn.Module):
     def __init__(self, z_dim,hidden):
          super(Prior, self).__init__()
          self.linear1= nn.Linear(in_features=256,out_features=hidden)
          self.relu = nn.ReLU()
          self.linear2 = nn.Linear(in_features=hidden,out_features=2*z_dim)
     def forward(self,c_X):
          x = self.linear1(c_X)
          x = self.relu(x)
          x = self.linear2(x)
          return x

#Posterior_definiton
class Posterior(nn.Module):
     def __init__(self, z_dim,hidden):
          super(Posterior, self).__init__()
          self.mlp= MLP(input=512,hidden=hidden,output=2*z_dim)
         
     def forward(self,c_X,c_Y):
          x = torch.cat([c_X,c_Y],dim=-1)
          return self.mlp(x)

#reduces the encoded point cloud
def reductor(encoded_pc):
    f_max = encoded_pc.max(dim=1).values
    f_mean = encoded_pc.mean(dim=1)
    return torch.cat([f_max, f_mean], dim=-1)

#uses the resampling trick
def sample_z(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)   
    return mu + std * eps

#loss for each dimension
def kl_per_dim(mu_q, lv_q, mu_p, lv_p):
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1.0)

def kl_loss(mu_q, lv_q, mu_p, lv_p, free_bits=0.5):
    kl = kl_per_dim(mu_q, lv_q, mu_p, lv_p).mean(0)
    kl = torch.clamp(kl, min=free_bits)
    return kl.sum()



