
import torch

X = torch.tensor([[0.1, 0.0, 0.9,0.5], 
                  [0.4, 1.0, 0.6, 0.2],
                  [0.0, 0.8, 0.1, 0.3]])

W_Q = torch.tensor([[1.0, 0.0,0.1],
                    [0.0, 1.0,0.5],
                    [0.0, 0.0,0.2],
                    [0.0, 0.0,0.3]])

W_K = torch.tensor([[1.0, 0.0,0.2],
                    [0.0, 1.0,0.8],
                    [0.0, 0.0,0.4],
                    [0.0, 0.0,0.1]])

W_V = torch.tensor([[1.0, 0.0,0.3],
                    [0.0, 1.0,0.7],
                    [0.0, 0.0,0.5],
                    [0.0, 0.0,0.2]])

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

d_k = Q.shape[1]

s = Q @ K.T / (d_k **0.5)

T = X.shape[0]

mask = torch.triu(torch.ones(T, T, dtype=torch.bool),
                  diagonal=1)

s = s.masked_fill(mask, float('-inf'))

O = torch.softmax(s, dim=-1) @ V
print("注意力权重:")
print(torch.softmax(s, dim=-1))
print("Output O:")
print(O)

