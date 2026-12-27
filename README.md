```markdown
# Natural Network

一个用于从零学习和实现神经网络与 Transformer 的 PyTorch/NumPy 实验仓库。

该项目包含反向传播、XOR 训练、字节级 BPE、Embedding、Self-Attention、Multi-Head Attention、LayerNorm、GELU、MLP 和完整 Transformer Block 等实现，并提供了一个小型语言模型的训练与文本生成示例。

## 项目特点

- 逐模块手写神经网络组件
- 使用 PyTorch 自动微分训练 Transformer
- 使用 NumPy 从零实现 MLP 反向传播
- 实现因果多头注意力机制
- 支持字节级 BPE 分词器训练与编解码
- 包含模型保存和交互式文本生成流程
- 代码面向学习，结构简单，便于阅读和调试

## 项目结构

```text
natural-network/
├── 02_backprop/
│   └── mlp_xor.py             # 使用 NumPy 手写 MLP 与反向传播，学习 XOR
├── notes/                     # 学习笔记
├── BPE.py                     # 字节级 BPE 分词器
├── GELU.py                    # GELU 激活函数
├── LayerNorm.py               # 层归一化
├── MLP.py                     # 前馈网络
├── MultiHeadAttention.py      # 因果多头注意力
├── Self-Attention.py          # 单层 Self-Attention 示例
├── Token_Embedding.py         # Token 与位置 Embedding
├── Transformer_Block.py       # Pre-Norm Transformer Block
├── train.py                   # 小型语言模型训练脚本
├── run.py                     # 加载模型并进行交互式生成
└── transformerBlock*.md       # Transformer Block 相关笔记
```

## 环境要求

- Python 3.9+
- NumPy
- PyTorch

安装依赖：

```bash
pip install numpy torch
```

## 快速开始

克隆仓库：

```bash
git clone https://github.com/ahcb-Official/natural-network.git
cd natural-network
```

### 1. 手写反向传播：学习 XOR

`02_backprop/mlp_xor.py` 使用纯 NumPy 实现一个最小 MLP：

- 输入维度：2
- 隐藏维度：5
- 输出维度：1
- 激活函数：Sigmoid
- 任务：拟合 XOR 真值表
- 训练轮数：10,000
- 学习率：0.5

运行：

```bash
python 02_backprop/mlp_xor.py
```

这个例子包含完整的前向传播、均方误差、反向传播和参数更新过程，是理解梯度计算的基础实验。

### 2. 训练字节级 BPE 分词器

`BPE.py` 提供最简单的字节级 BPE 实现：

- UTF-8 字节作为基础词表
- 基础词表包含 0–255
- 统计相邻字节对频率
- 合并最高频字节对
- 为新合并生成新的 Token ID
- 支持文本编码和解码

运行：

```bash
python BPE.py
```

脚本默认执行 10 次合并，并展示：

- 预分词结果
- 合并规则
- 构建出的词表
- 文本编码结果
- 编码后的文本解码结果

### 3. Transformer 模块测试

仓库中的核心模块可以分别运行或组合使用：

```bash
python Self-Attention.py
python GELU.py
python LayerNorm.py
python MLP.py
python MultiHeadAttention.py
python Transformer_Block.py
```

## 训练小型语言模型

`train.py` 创建并训练一个使用词级别词表的小型 Transformer：

- 词表：`我`、`喜欢`、`GPT`
- 上下文长度：256
- Embedding/模型维度：128
- Attention Head 数量：4
- Transformer 层数：4
- 激活函数：GELU
- Loss：Cross Entropy
- 学习率：0.001
- 训练轮数：10

执行训练：

```bash
python train.py
```

训练完成后，脚本会把模型参数保存为：

```text
model_Parameter.pth
```

保存内容包括：

- `W_E`：Token Embedding 矩阵
- `W_P`：位置 Embedding 矩阵
- `W_vocab`：词表投影矩阵
- `block_params`：Transformer Block 参数
- `vocab`：词表映射

## 文本生成

训练完成后运行：

```bash
python run.py
```

程序会依次要求输入：

1. 初始词序列
2. 要生成的词数
3. 温度参数

例如：

```text
请输入要生成的词：我 喜欢 GPT
请输入要生成的词数：5
请输入温度参数：1.0
```

生成时使用：

- 因果位置编码
- Top-K 采样
- 可调温度缩放
- 生成中追加新 Token 再次预测

## Transformer 架构

该项目实现的 Transformer Block采用 Pre-Norm 残差结构：

```text
输入 X
  │
  ├─ LayerNorm
  ├─ Multi-Head Causal Attention
  └─ 残差相加
  │
  ├─ LayerNorm
  ├─ MLP（Linear → GELU → Linear）
  └─ 残差相加
  │
输出
```

对应公式：

```text
Y1 = X + Attention(LayerNorm(X))
Y2 = Y1 + MLP(LayerNorm(Y1))
```

## 核心模块说明

### Token Embedding

将 Token ID 通过词表矩阵转换为向量，并加上对应位置的 Position Embedding：

```python
X = W_E[token_ids] + W_P[position_ids]
```

### Multi-Head Attention

通过多个 Attention Head 并行计算上下文表示：

```text
T：序列长度
C：模型维度
H：Attention Head 数量
d_k：C / H
```

Attention 计算使用缩放点积：

```text
Attention(Q, K, V) = softmax(QKᵀ / sqrt(d_k))V
```

同时使用上三角因果 Mask，保证每个位置只能关注此前及当前位置。

### GELU

使用 tanh 近似版本：

```text
GELU(x) = x / 2 × (1 + tanh(sqrt(2/π) × (x + 0.044715x³)))
```

### LayerNorm

对最后一维进行归一化：

```text
mean = mean(x)
variance = mean((x - mean)²)
output = gamma × (x - mean) / sqrt(variance + eps) + beta
```

## 注意事项

- 仓库主要用于学习和手写实现，不是生产级训练框架。
- `train.py` 使用固定的小词表和重复训练序列，适合验证模型流程。
- 当前训练脚本中只有 10 个训练轮次，生成效果有限。
- `run.py` 依赖先运行 `train.py` 生成 `model_Parameter.pth`。
- `torch.load` 默认参数在较新版本 PyTorch 上可能需要合适的权重加载方式。
- BPE 编码只保留匹配到的合并规则，解码可能包含替换字符。
- 仓库中某些脚本会直接执行示例代码。

## 学习路线

推荐按以下顺序阅读：

1. `02_backprop/mlp_xor.py`
2. `Self-Attention.py`
3. `GELU.py`
4. `LayerNorm.py`
5. `MLP.py`
6. `Token_Embedding.py`
7. `MultiHeadAttention.py`
8. `Transformer_Block.py`
9. `BPE.py`
10. `train.py`
11. `run.py`

##你可能看到我的代码很屎山，但readme.md很好看，因为我的代码是自己写的，readme是AI写的，谢谢！😭😭
