# Transformer Block

我爱猫 -> [我，爱，猫] -> [我id，爱id，猫id] -> Embedding(变成可以承载语义的向量) -> Position Information（位置信息） -> Transformer Block -> 很多个Block -> Output Linear -> logits -> softmax -> 预测下一个token

Token ID：只是编号，没有具体意思

Embedding：把Token ID变成可以承载语义的向量

Position Information：告诉模型token放置的位置、先后顺序


Transformer Block流程
↓

当前表示 x
↓

LayerNorm（整理向量数值，使数值不要太夸张）
↓

Attention（让一个token和其他token交流，拿与自己有关的信息）
↓

Residual：加回 x（不让token原来有用的信息被覆盖）
↓

LayerNorm
↓

MLP（只处理当前token已经融合好上下文的向量，重新加工特征）
↓

Residual：再加回之前的表示（不让原来有用的信息被覆盖）
↓

输出给下一个Block


Attention流程
↓

当前token生成 Q / K / V

Q：我想找什么信息

K：token的信息标签，用来和Q匹配

V：token真正提供的信息

↓

Q 和 K 比较
↓

得到相关分数
↓

Softmax（把相关分数变成注意力权重）
↓

权重越高，就拿越多对应token的 V

↓

把不同token的 V 按权重混合

↓

得到带有上下文信息的新表示


Attention = 找信息 / 和其他token交流

MLP = 加工已经拿到的信息 / 自己消化


MLP流程
↓

当前token已经融合上下文的向量
↓

Linear（很多神经元一起做加权求和）
↓

激活函数（筛选、形成非线性特征）
↓

Linear（重新组合特征）
↓

得到新的token表示


为什么有很多个Block
↓

一个Block只做一轮“交流 + 加工”

↓

后面的Block在前面结果上继续加工

↓

反复交流、反复加工

↓

token表示越来越丰富


最后输出流程
↓

很多个Transformer Block处理完
↓

得到最后的隐藏向量
↓

Output Linear（给词表里的每一个token打分）
↓

logits（原始分数）

例如词表有50000个token -> 输出50000个logits

↓

softmax（把logits变成概率分布）

↓

预测下一个token


生成流程
↓

已有文本
↓

预测下一个token
↓

把预测出来的token接回原来的文本
↓

再次预测
↓

再接回去
↓

不断重复


例子：

今天天气很
↓
预测：好

今天天气很好
↓
预测：。

今天天气很好。
↓
继续预测……


---

# GPT-2训练补充

## Input 和 Target

训练文本：

猫 喜欢 吃 鱼

Input：

猫 喜欢 吃

Target：

喜欢 吃 鱼

核心：

Target = Input 向后错开一个token


## 一句话可以同时训练多个位置

猫 -> 喜欢

猫 喜欢 -> 吃

猫 喜欢 吃 -> 鱼

GPT-2一次Forward可以同时处理多个位置。


## Causal Mask

作用：

挡住未来token

当前token只能看到自己和前面的token。

所以：

GPT-2可以并行训练多个位置

但是

不能偷看未来答案。


## Loss

真实答案概率越高
↓
Loss越小

真实答案概率越低
↓
Loss越大

Loss = 模型的错误分数


## Backpropagation

Loss
↓
从后往前计算梯度
↓
找到每个参数对Loss的影响
↓
决定参数应该往哪个方向改

反向传播 = 追责


## Gradient 和 Optimizer

Gradient：

告诉参数应该往哪里改

Optimizer：

真正修改参数

可以理解成：

Gradient = 指路

Optimizer = 迈步


---

# Batch 和张量形状

## Batch

batch size = 8

意思：

一次同时处理8条训练样本

然后统一：

算Loss
↓
Backward
↓
更新一次参数


## Sequence Length

sequence length = 256

意思：

每条样本最多256个token


所以：

batch size = 8

sequence length = 256

输入形状：

[8, 256]


## Embedding后的形状

假设：

batch size = 4

sequence length = 128

embedding dimension = 512

Embedding之前：

[4, 128]

Embedding之后：

[4, 128, 512]


通用写法：

[B, T, C]

B = Batch Size

T = Sequence Length

C = Embedding Dimension


---

# Multi-Head Attention

## 为什么要多个Head

Multi-Head Attention：

同时开多个“找信息的频道”

不同Head可以学习不同类型的关系。


## 拆Head

假设：

embedding dimension = 512

number of heads = 8

那么：

512 ÷ 8 = 64

每个Head = 64维


原来：

[B, T, 512]

拆成：

[B, 8, T, 64]


通用写法：

[B, H, T, D]

B = Batch Size

H = Number of Heads

T = Sequence Length

D = Head Dimension

并且：

C = H × D


---

# Q / K / V 怎么拆成多个Head

输入：

X = [B, T, 512]

先生成：

Q = [B, T, 512]

K = [B, T, 512]

V = [B, T, 512]


然后拆成8个Head：

Q = [B, 8, T, 64]

K = [B, 8, T, 64]

V = [B, 8, T, 64]


每个Head独立做Attention。


---

# Q 和 K 的比较

Q：

我想找什么

K：

我是什么信息


Q和K的比较：

本质上是点积


例如：

Q = [2, 3]

K = [4, 5]

点积：

2×4 + 3×5 = 23


这个结果：

可以理解成Q和K的匹配分数


---

# 为什么得到 [T, T]

如果一句话有T个token：

每个token的Q

都要和

所有token的K

比较一次


所以：

一共得到 T × T 个分数


Attention Score形状：

[T, T]


数学上：

Q = [T, D]

K = [T, D]

K转置后：

Kᵀ = [D, T]


所以：

Q × Kᵀ

[T, D] × [D, T]

↓

[T, T]


---

# Softmax

Q和K点积后得到：

原始相关分数


经过Softmax后：

变成Attention Weights


例如：

原始分数：

猫 = 2

喜欢 = 1

鱼 = 3


Softmax后可能变成：

猫 = 0.24

喜欢 = 0.09

鱼 = 0.67


总和 = 1


所以：

Softmax

把“谁更相关”

变成

“分别关注多少”


---

# 按权重混合 V

核心：

Q / K：

决定看谁


V：

决定拿什么信息


Attention Weight：

决定拿多少


例如：

猫权重 = 0.1

喜欢权重 = 0.2

鱼权重 = 0.7


最终结果：

0.1 × 猫的V

+

0.2 × 喜欢的V

+

0.7 × 鱼的V


得到：

当前token新的上下文表示


---

# 一个Head的完整流程

Q
↓
和所有K点积
↓
得到Attention Scores
↓
Causal Mask
↓
Softmax
↓
Attention Weights
↓
按权重混合V
↓
得到这个Head的新表示


---

# 多个Head重新拼回来

假设：

8个Head

每个Head 64维


拼回来：

8 × 64 = 512


所以：

[B, 8, T, 64]

↓

[B, T, 512]


---

# W_O 输出投影

多个Head拼回来以后：

[B, T, 512]


此时只是把不同Head的结果拼在一起。


然后经过：

W_O Linear


作用：

把不同Head的信息重新混合、整理


最后输出：

[B, T, 512]


维度仍然保持512，

这样才能继续接：

Residual
↓
LayerNorm
↓
MLP


核心：

多个Head：

从不同视角找信息


W_O：

把不同视角的信息重新混合成完整结果


---

# Multi-Head Attention完整流程

X
[B, T, C]

↓

生成Q / K / V

↓

拆成多个Head

[B, H, T, D]

↓

每个Head：

Q和K点积

↓

Attention Scores

↓

Causal Mask

↓

Softmax

↓

Attention Weights

↓

按权重混合V

↓

得到每个Head结果

↓

所有Head拼回来

[B, T, C]

↓

W_O Linear

↓

最终Attention输出

[B, T, C]


---

# 目前GPT-2训练主流程

原始文本
↓
Tokenize
↓
Input / Target错开一个token
↓
组成Batch
↓
Embedding
↓
Position Information
↓
[B, T, C]
↓
Transformer Blocks
↓
Multi-Head Attention
↓
Causal Mask
↓
Residual
↓
LayerNorm
↓
MLP
↓
Residual
↓
很多Block反复处理
↓
Output Linear
↓
logits
↓
预测下一个token
↓
和Target比较
↓
Loss
↓
Backpropagation
↓
Gradient
↓
Optimizer更新参数
↓
进入下一个Batch


---

# 最终目标

从零实现并训练一个GPT-2风格语言模型

学习路线：

Transformer基础
↓
GPT-2训练任务
↓
Causal Mask
↓
Loss
↓
Backpropagation
↓
Batch
↓
Tensor Shape
↓
Multi-Head Attention
↓
W_O
↓
完整GPT-2结构
↓
PyTorch实现
↓
准备训练数据
↓
Training Loop
↓
AdamW
↓
保存模型
↓
生成文本
↓
真正训练自己的GPT-2
