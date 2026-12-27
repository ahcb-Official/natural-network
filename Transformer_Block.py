from LayerNorm import layer_norm
from MLP import MLP
from MultiHeadAttention import multi_head_attention
import torch
def create_block_params(C,H):
    if C%H != 0:
        raise ValueError("C 必须能被 H 整除")
    C = C
    d_hidden = 4 * C
    H = H


    W1 = torch.randn(C, d_hidden) * 0.1
    B1 = torch.zeros(d_hidden)

    W2 = torch.randn(d_hidden, C) * 0.1
    B2 = torch.zeros(C)



    W_Q = torch.randn(C, C)* 0.1
    W_K = torch.randn(C, C)* 0.1
    W_V = torch.randn(C, C)* 0.1
    W_O = torch.randn(C, C)* 0.1
    Gamma1 = torch.ones(C)
    Beta1 = torch.zeros(C)
    Gamma2 = torch.ones(C)
    Beta2 = torch.zeros(C)
    W1.requires_grad = True
    W2.requires_grad = True
    B1.requires_grad = True
    B2.requires_grad = True
    W_Q.requires_grad = True
    W_K.requires_grad = True
    W_V.requires_grad = True
    W_O.requires_grad = True
    Gamma1.requires_grad = True
    Beta1.requires_grad = True
    Gamma2.requires_grad = True
    Beta2.requires_grad = True

    return {
        "W1": W1,
        "B1": B1,
        "W2": W2,
        "B2": B2,
        "W_Q": W_Q,
        "W_K": W_K,
        "W_V": W_V,
        "W_O": W_O,
        "Gamma1": Gamma1,
        "Beta1": Beta1,
        "Gamma2": Gamma2,
        "Beta2": Beta2,
        "H": H,
        "C": C,
        "d_hidden": d_hidden
        
    }

def Transformer_Block(X,prams):
    A = layer_norm(X, prams["Gamma1"], prams["Beta1"])
    B = multi_head_attention(A, prams["W_Q"], prams["W_K"], prams["W_V"], prams["W_O"], prams["H"])
    Y1 = X + B
    Y2 = layer_norm(Y1, prams["Gamma2"], prams["Beta2"])
    Y3 = MLP(Y2, prams["W1"], prams["B1"], prams["W2"], prams["B2"])
    Output = Y1 + Y3
    return Output

