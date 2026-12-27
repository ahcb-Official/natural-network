import torch
import math


def gelu(X):

    gelu = X / 2 * (
        1 + torch.tanh(math.sqrt(2 / math.pi) * (X + 0.044715 * X**3))
    )
    
    return gelu


