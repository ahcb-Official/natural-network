import Transformer_Block as TB
import torch
from Token_Embedding import token_embedding

# 假设已经创建了词表和嵌入矩阵
vocab = {
    "我": 0,
    "喜欢": 1,
    "GPT": 2
}
lr = 0.001
max_seq_len = 256
C = 128
H = 4
num_layers = 4
W_E = torch.randn(len(vocab), C) * 0.1
W_P = torch.randn(max_seq_len, C) *0.1
W_P.requires_grad = True
W_E.requires_grad = True
token_ids = torch.tensor([vocab["我"], vocab["喜欢"], vocab["GPT"]] * 7)
X= token_ids[:-1]
Target = token_ids[1:]
tokens = ["我", "喜欢", "GPT"]
W_vocab = torch.randn(C, len(vocab))
W_vocab.requires_grad = True
blocks = []
for i in range(num_layers):
    block_params = TB.create_block_params(C,H)
    blocks.append(block_params)
block_params = []
for i in blocks:
    block_params.extend ([value for key, value in i.items()
                 if key not in ["H", "C", "d_hidden"]])

for i in range(10):
    model_input = token_embedding(X,W_E,W_P)
    for i in blocks:
        model_input = TB.Transformer_Block(model_input, i)


    logits = model_input @ W_vocab
    loss = torch.nn.functional.cross_entropy(logits, Target)
    for i in block_params:
        if i.grad is not None:
            i.grad.zero_()
    if W_vocab.grad is not None:
        W_vocab.grad.zero_()
    if W_E.grad is not None:
        W_E.grad.zero_()
    if W_P.grad is not None:
        W_P.grad.zero_()
    loss.backward()
    print(loss.item())
    with torch.no_grad():
        for i in block_params:
            i.sub_(lr * i.grad)
        W_vocab.sub_(lr * W_vocab.grad)
        W_E.sub_(lr * W_E.grad)
        W_P.sub_(lr * W_P.grad)

model_Parameter = {
    "W_E": W_E,
    "W_P": W_P,
    "W_vocab": W_vocab,
    "block_params":blocks,
    "vocab": vocab

}
torch.save(model_Parameter, "model_Parameter.pth")