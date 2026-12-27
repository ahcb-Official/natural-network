import torch
from GELU import gelu

def MLP(X,W1,B1,W2,B2):



    H = X @ W1 + B1

    A = gelu(H)

    Y = A @ W2 + B2
    return Y
