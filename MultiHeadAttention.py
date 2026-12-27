import torch


def multi_head_attention(X, W_Q, W_K, W_V, W_O, H):
    T, C = X.shape
    if C%H != 0:
        raise ValueError("C 必须能被 H 整除")
    
    d_k = C // H

    Q1 = X @ W_Q
    K1 = X @ W_K
    V1 = X @ W_V

    Q2 = Q1.reshape(T, H, d_k)
    K2 = K1.reshape(T, H, d_k)
    V2 = V1.reshape(T, H, d_k)

    Q = Q2.permute(1, 0, 2)
    K = K2.permute(1, 0, 2)
    V = V2.permute(1, 0, 2)


    scores = Q @ K.transpose(1, 2) / (d_k ** 0.5)


    mask = torch.triu(torch.ones(T, T, dtype=torch.bool,device=X.device), diagonal=1)
    scores = scores.masked_fill(mask, float('-inf'))

    weights = torch.softmax(scores, dim=-1)

    o = weights @ V

    output = o.permute(1, 0, 2)

    O = output.reshape(T, C)

    Y = O @ W_O

    return Y

