import torch


def token_embedding(token_ids, W_E, W_P):

    # 5. 查表，获取 Token Embedding
    X = W_E[token_ids]

    # 位置 ID
    position_ids = torch.arange(len(token_ids))

    # 6. 创建位置嵌入矩阵


    # 7. 根据位置 ID 查表
    X_position = W_P[position_ids]

    # 8. 将 Token Embedding 和 Positional Embedding 相加
    X = X + X_position
    return X

