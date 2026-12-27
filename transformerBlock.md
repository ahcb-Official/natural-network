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
