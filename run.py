import Transformer_Block as TB
import torch
from Token_Embedding import token_embedding
from BPE import build_vocab,encode_text,decode_text
top_k = 3
loaded_params = torch.load("model_Parameter.pth")
merges = loaded_params["merges"]
W_E = loaded_params["W_E"]
W_P = loaded_params["W_P"]
W_vocab = loaded_params["W_vocab"]
blocks = loaded_params["block_params"]
vocab = build_vocab(merges)

user_input = input("请输入要生成的词：")
while True:
    
    token_ids =encode_text(user_input,merges)
    if len(token_ids) > 0 and len(token_ids) < W_P.shape[0]:
        break
    else:
        user_input = input("重新输入:")



while True:
    max_new_tokens = int(input("请输入要生成的词数："))
    if max_new_tokens > 0 and max_new_tokens+len(token_ids) <= W_P.shape[0]:
        break
    else:
        print("输入的词数不合法，请重新输入")

while True:
    temperature = float(input("请输入温度参数："))
    if temperature > 0 and temperature is not None:
        break
    else:
        print("temperature必须大于零,且不能为空")

with torch.no_grad():
    for i in range(max_new_tokens):
        user= token_embedding(torch.tensor(token_ids), W_E, W_P)
        for i in blocks:
            user = TB.Transformer_Block(user, i)
        logits = user @ W_vocab
        logits_T = logits[-1] / temperature
        topk = torch.topk(logits_T,k = top_k)
        logits_last = torch.full_like(logits_T,fill_value=float('-inf'))
        logits_last.scatter_(dim=0,index=topk.indices,src=topk.values)
        
        next_token_id = torch.multinomial(torch.softmax(logits_last,dim=0), num_samples=1).item()

        token_ids.append(next_token_id)


print(decode_text(token_ids,vocab))
            