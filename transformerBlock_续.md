# Transformer Block 学习笔记（续）

## 1. GPT-2训练的整体目标

GPT-2本质上做的是：

已有token
↓
预测下一个token
↓
和真实答案比较
↓
得到Loss
↓
反向传播
↓
更新参数
↓
继续训练


---

## 2. Input 和 Target

训练文本：

猫 喜欢 吃 鱼

训练时会错开一个token：

Input：
猫 喜欢 吃

Target：
喜欢 吃 鱼

对应关系：

看到 猫
↓
预测 喜欢

看到 猫 喜欢
↓
预测 吃

看到 猫 喜欢 吃
↓
预测 鱼


核心：

Target = Input 向后错开一个token


---

## 3. 一句话可以同时产生很多训练信号

训练：

猫 喜欢 吃 鱼

不是只训练：

猫 喜欢 吃 -> 鱼

而是同时训练：

猫 -> 喜欢

猫 喜欢 -> 吃

猫 喜欢 吃 -> 鱼


GPT-2一次Forward可以同时处理这些位置。


---

## 4. Causal Mask

问题：

如果整句话一次进入Transformer，
前面的token会不会偷看到后面的答案？

解决：

Causal Mask

作用：

挡住未来token
↓
当前token只能看到自己和前面的token


例子：

猫 喜欢 吃 鱼

处理“猫”时：
只能看 猫

处理“喜欢”时：
只能看 猫 喜欢

处理“吃”时：
只能看 猫 喜欢 吃

处理“鱼”时：
可以看 猫 喜欢 吃 鱼


所以：

GPT-2可以并行计算很多位置
+
Causal Mask防止偷看未来


---

## 5. Loss

模型预测下一个token时，
会给词表中所有token一个概率。

例如真实答案是：

苹果

模型A：

苹果 0.80

说明预测比较好
↓
Loss较小


模型B：

苹果 0.05

说明真实答案概率很低
↓
Loss较大


核心：

正确答案概率越低
↓
Loss越大

正确答案概率越高
↓
Loss越小


Loss = 模型的错误分数


---

## 6. 反向传播

Forward：

Input
↓
Transformer
↓
logits
↓
预测
↓
Loss


Backward：

Loss
↓
从后往前计算梯度
↓
找出每个参数对Loss的影响
↓
告诉参数应该往哪个方向改


可以理解成：

反向传播 = 追责


---

## 7. Gradient（梯度）

Gradient告诉我们：

某个参数变化一点
↓
Loss会怎么变化


如果：

参数变大
↓
Loss也变大

那为了降低Loss：

参数应该变小


所以：

参数更新方向
=
梯度的反方向


---

## 8. Optimizer

梯度负责：

告诉参数往哪里改


Optimizer负责：

真正修改参数


可以理解成：

Gradient = 指路

Optimizer = 迈步


---

## 9. Attention里的参数也会训练

Q / K / V不是人工写好的。

它们来自当前token表示X和可训练矩阵：

Q = X × WQ

K = X × WK

V = X × WV


其中：

WQ
WK
WV

都是会被训练的参数。


如果Attention导致最后预测错误：

Loss
↓
Backpropagation
↓
Gradient
↓
修改WQ / WK / WV


所以：

Attention学会“该关注谁”
本质上是这些参数不断降低Loss的结果。


---

## 10. Batch

真正训练GPT-2时，
一般不会一次只训练一条文本。

例如一次同时训练：

样本1：猫 喜欢 吃 鱼

样本2：我 今天 去 学校

样本3：天气 非常 好

样本4：他 喜欢 打 篮球


这一组一起进入模型：

Batch


如果：

batch size = 4

意思是：

一次同时处理4条训练样本


流程：

一个Batch
↓
GPT-2
↓
很多位置同时做next-token prediction
↓
得到很多Loss
↓
汇总Loss
↓
Backward
↓
更新一次参数


核心：

模型通常不是每看一个token就更新一次参数

而是：

处理完一个Batch
↓
统一更新一次参数


---

## 11. Sequence Length

Batch Size表示：

一次有多少条样本


Sequence Length表示：

每条样本有多少个token


例如：

batch size = 8

sequence length = 256


意思：

一次进入8条样本

每条最多256个token


输入张量形状：

[8, 256]


也就是：

[batch_size, sequence_length]


---

## 12. Embedding后的张量形状

假设：

batch size = 4

sequence length = 128

embedding dimension = 512


进入Embedding之前：

[4, 128]


进入Embedding之后：

[4, 128, 512]


分别代表：

4
=
4条样本


128
=
每条128个token


512
=
每个token用512维向量表示


通用写法：

[B, T, C]


B = Batch Size

T = Sequence Length

C = Embedding Dimension


---

# Multi-Head Attention

## 13. 为什么要多个Head

普通Attention可以理解为：

一个token去其他token中找信息


Multi-Head Attention可以理解为：

同时开多个“找信息的频道”


不同Head可以学习不同类型的关系。

例如一句话：

小明昨天在学校把书交给了小红，因为她明天要考试。


不同Head可能逐渐学习：

Head 1：
关注“她”指的是谁

Head 2：
关注时间关系

Head 3：
关注动作关系

Head 4：
关注语法关系


这些功能不是程序员规定的。

而是训练过程中自己学出来的。


---

## 14. 把Embedding维度拆给多个Head

假设输入形状：

[4, 128, 512]


也就是：

4个样本

每条128个token

每个token是512维向量


如果：

number of heads = 8


那么：

512 ÷ 8 = 64


每个Head负责64维。


形状可以理解成从：

[4, 128, 512]

变成：

[4, 8, 128, 64]


分别代表：

4
=
Batch


8
=
Attention Heads


128
=
Sequence Length


64
=
每个Head的维度


通用写法：

[B, H, T, D]


B = Batch Size

H = Number of Heads

T = Sequence Length

D = Head Dimension


并且：

C = H × D


例如：

512 = 8 × 64


---

## 15. Multi-Head Attention目前的理解

原来的Attention：

Attention
=
找信息
/
和其他token交流


现在升级成：

Multi-Head Attention
=
同时用多个不同视角找信息


每个Head：

都有自己的Q / K / V

↓
自己计算Attention

↓
拿到自己关注的信息


最后：

多个Head的结果
↓
重新合并
↓
继续传给后面的网络


---

# 目前已经掌握的GPT-2训练流程

原始文本
↓
Tokenize
↓
生成Input和Target
↓
组成Batch
↓
Token Embedding
↓
Position Information
↓
得到[B, T, C]
↓
Transformer Blocks
↓
Multi-Head Attention
↓
Causal Mask阻止看未来
↓
MLP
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
下一批数据


---

# 最终学习目标

目标：

从零实现并训练一个GPT-2风格语言模型


完整路线：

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
