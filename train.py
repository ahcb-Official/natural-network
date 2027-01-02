import Transformer_Block as TB
import torch
from Token_Embedding import token_embedding
from BPE import train_bpe,pretokenize,build_word_freqs,build_vocab,encode_text
num_merges = 1792
with open("corpus/呐喊_clean.txt", "r", encoding="utf-8") as f:
    text = f.read()
pretokenize_text = pretokenize(text)
word_freqs = build_word_freqs(pretokenize_text)
merges = train_bpe(word_freqs,num_merges)
vocab = build_vocab(merges)
token_ids = torch.tensor(encode_text(text,merges))
lr = 0.001
max_seq_len = 100
C = 256
H = 8
num_layers = 6
W_E = torch.randn(len(vocab), C) * 0.1
W_P = torch.randn(max_seq_len, C) *0.1
W_P.requires_grad = True
W_E.requires_grad = True
X_chunks = []
Target_chunks = []
for i in range(len(token_ids) - max_seq_len):
    X_chunks.append(token_ids[i:i+max_seq_len])
    Target_chunks.append(token_ids[i+1:i+1+max_seq_len])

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

for i in range(100):
    index =i % len(X_chunks)
    model_input = token_embedding(X_chunks[index],W_E,W_P)
    for i in blocks:
        model_input = TB.Transformer_Block(model_input, i)


    logits = model_input @ W_vocab
    loss = torch.nn.functional.cross_entropy(logits, Target_chunks[index])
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
    "merges":merges

}
torch.save(model_Parameter, "model_Parameter.pth")