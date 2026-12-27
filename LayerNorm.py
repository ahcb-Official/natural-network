import torch

def layer_norm(X, Gamma, Beta, eps=1e-5):
    mean = torch.mean(X, dim=-1, keepdim=True)
    var = torch.var(X, dim=-1, keepdim=True, unbiased=False)
    std = (var + eps) ** 0.5
    Y = (X - mean) / std
    O = Gamma * Y + Beta
    return O


