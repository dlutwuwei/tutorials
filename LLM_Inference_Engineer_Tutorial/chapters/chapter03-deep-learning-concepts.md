# 第三章：深度学习核心概念

> 本章目标：深入理解CNN、RNN等经典网络架构，掌握正则化和优化技术

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [卷积神经网络CNN](#卷积神经网络cnn)
   - [卷积操作原理](#卷积操作原理)
   - [CNN核心组件](#cnn核心组件)
   - [经典CNN架构](#经典cnn架构)
3. [循环神经网络RNN](#循环神经网络rnn)
   - [RNN基本原理](#rnn基本原理)
   - [LSTM与GRU](#lstm与gru)
   - [序列到序列模型](#序列到序列模型)
4. [正则化技术](#正则化技术)
   - [L1/L2正则化](#l1l2正则化)
   - [Dropout](#dropout)
   - [BatchNorm与LayerNorm](#batchnorm与layernorm)
5. [优化算法进阶](#优化算法进阶)
   - [动量与Adam](#动量与adam)
   - [学习率调整策略](#学习率调整策略)
6. [本章小结](#本章小结)
7. [练习题](#练习题)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第三章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解卷积操作的数学原理                                           │
│  ├─ 掌握CNN的核心组件及作用                                         │
│  ├─ 理解RNN/LSTM/GRU的工作机制                                      │
│  └─ 掌握各种正则化技术的原理和适用场景                               │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够搭建CNN图像分类网络                                          │
│  ├─ 能够实现序列处理模型                                             │
│  └─ 能够选择合适的正则化策略                                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 卷积神经网络CNN

### 为什么需要卷积？

传统全连接网络的问题：
- 参数太多：100×100×3的图像，全连接需要 millions 参数
- 忽略空间结构：每个像素独立处理，丢失位置关系
- 泛化能力差：容易过拟合

卷积神经网络的优势：
- **局部连接**：只关注局部区域，捕捉空间局部特征
- **参数共享**：同一个卷积核在整个图像上共享权重
- **平移不变**：对图像的平移具有鲁棒性

```
┌─────────────────────────────────────────────────────────────────────┐
│                    全连接 vs 卷积                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   全连接层:                                                          │
│   ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐                      │
│   │ x1 │ │ x2 │ │ x3 │ │ x4 │ │ x5 │ │ x6 │  ← 每个输入           │
│   └─┬──┘ └─┬──┘ └─┬──┘ └─┬──┘ └─┬──┘ └─┬──┘                      │
│     └────────────┬┴───────┬┴───────┬┴───────┘                      │
│                 ▼        ▼        ▼                                  │
│              ┌─────────────────────────┐                             │
│              │      Dense Layer        │                             │
│              │   (所有权重独立学习)    │                             │
│              └───────────┬─────────────┘                             │
│                          │                                           │
│                          ▼                                           │
│                      1个输出                                         │
│                                                                     │
│   参数数量: N_in × N_out                                            │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   卷积层:                                                            │
│   ┌─────────────────────────────────────┐                          │
│   │         输入图像 (W × H × C)        │                          │
│   └─────────────────────────────────────┘                          │
│                         │                                           │
│              ┌────────────────────────┐                             │
│              │    3×3 卷积核          │                             │
│              │   (权重共享)           │                             │
│              └────────────────────────┘                             │
│                         │                                           │
│                         ▼                                           │
│   ┌─────────────────────────────────────┐                          │
│   │       输出特征图 (Feature Map)      │                          │
│   └─────────────────────────────────────┘                          │
│                                                                     │
│   参数数量: kernel_size × kernel_size × C_in × C_out + C_out       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 卷积操作原理

```python
import torch
import torch.nn as nn

# 2D卷积基础
conv = nn.Conv2d(
    in_channels=3,      # 输入通道数（RGB图像=3）
    out_channels=16,    # 输出通道数（特征图数量）
    kernel_size=3,      # 卷积核大小
    stride=1,           # 步长
    padding=1,           # 填充（保持尺寸）
    bias=True           # 是否有偏置
)

# 输入: (batch_size, channels, height, width)
x = torch.randn(1, 3, 224, 224)

# 输出: (batch_size, out_channels, out_height, out_width)
output = conv(x)
print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")
```

### 卷积计算详解

```
┌─────────────────────────────────────────────────────────────────────┐
│                    卷积计算过程                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   输入 (5×5):                    卷积核 (3×3):                      │
│   ┌─────────────┐                ┌─────────┐                       │
│   │ 1  1  1  0  0│              │ 1  0  1 │                       │
│   │ 0  1  1  1  0│    *         │ 0  1  0 │   =  4×4 输出          │
│   │ 0  0  1  1  1│              │ 1  0  1 │                       │
│   │ 0  0  1  0  0│              └─────────┘                       │
│   │ 0  1  1  0  0│                                                │
│   └─────────────┘                                                  │
│                                                                     │
│   计算步骤:                                                          │
│   输出[0,0] = Σ(输入局部 × 卷积核)                                   │
│            = 1×1 + 1×0 + 1×1 + 0×0 + 1×1 + 1×0 + 0×1 + 0×0 + 1×1 │
│            = 1 + 0 + 1 + 0 + 1 + 0 + 1 + 0 + 1 = 5                 │
│                                                                     │
│   输出形状公式:                                                       │
│   H_out = (H_in - kernel_size + 2×padding) / stride + 1            │
│   W_out = (W_in - kernel_size + 2×padding) / stride + 1            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### CNN核心组件

```python
import torch
import torch.nn as nn

# 1. 卷积层
conv = nn.Conv2d(3, 64, kernel_size=3, padding=1)
print(f"Conv2d: {sum(p.numel() for p in conv.parameters()):,} 参数")

# 2. 池化层
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
avgpool = nn.AvgPool2d(kernel_size=2, stride=2)
adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))  # 自适应输出尺寸

# 3. 归一化层
bn = nn.BatchNorm2d(64)  # 对通道维度归一化
print(f"BatchNorm2d: {sum(p.numel() for p in bn.parameters()):,} 参数")

# 4. 激活函数
relu = nn.ReLU(inplace=True)
leaky_relu = nn.LeakyReLU(0.2)

# 5. 全连接层（通常在最后）
fc = nn.Linear(512, 10)
print(f"Linear: {sum(p.numel() for p in fc.parameters()):,} 参数")

# 6. Dropout
dropout = nn.Dropout(p=0.5)
```

### 经典CNN架构

#### LeNet-5（1998）
```python
class LeNet5(nn.Module):
    """LeNet-5: 第一个成功的CNN架构，用于手写数字识别"""
    
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            # C1: 6个5×5卷积核
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),  # 28×28 → 14×14
            
            # C3: 16个5×5卷积核
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),  # 10×10 → 5×5
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
    
    def forward(self, x):
        return self.fc(self.conv(x))
```

#### AlexNet（2012）
```python
class AlexNet(nn.Module):
    """AlexNet: 深度CNN的突破，ImageNet冠军"""
    
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            # 第一次让CNN"变深"：使用多个小卷积核代替大卷积核
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # 224→55→27
            
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # 27→13
            
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # 13→6
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

#### VGGNet（2014）
```python
class VGGBlock(nn.Module):
    """VGG块：堆叠多个3×3卷积"""
    
    def __init__(self, in_channels, out_channels, num_convs):
        super().__init__()
        layers = []
        for i in range(num_convs):
            if i == 0:
                layers.append(nn.Conv2d(in_channels, out_channels, 3, padding=1))
            else:
                layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2, stride=2))
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)

class VGGNet(nn.Module):
    """VGG-16: 使用更小的卷积核(3×3)，更深层次"""
    
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            VGGBlock(3, 64, 2),    # 224→112
            VGGBlock(64, 128, 2),  # 112→56
            VGGBlock(128, 256, 3), # 56→28
            VGGBlock(256, 512, 3), # 28→14
            VGGBlock(512, 512, 3), # 14→7
        )
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

---

## 循环神经网络RNN

### RNN基本原理

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RNN工作原理                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   标准RNN:                                                           │
│                                                                     │
│        h_t-1                                                        │
│           │                                                         │
│           ▼                                                         │
│   ┌──────────────┐     x_t                                        │
│   │      RNN     │◀────────────────                              │
│   │   Cell       │                                                │
│   └──────┬───────┘                                                │
│          │                                                          │
│          ├───────────────────▶ y_t                                  │
│          │                                                          │
│          ▼                                                          │
│        h_t                                                          │
│          │                                                          │
│          ▼ (下一个时间步)                                            │
│   ┌──────────────┐                                                 │
│   │      RNN     │                                                 │
│   └──────┬───────┘                                                 │
│          │                                                          │
│          ▼                                                          │
│        h_t+1                                                       │
│                                                                     │
│   计算公式:                                                          │
│   h_t = tanh(W_ih · x_t + W_hh · h_{t-1} + b)                     │
│   y_t = W_ho · h_t + b                                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

```python
import torch
import torch.nn as nn

# PyTorch的RNN
rnn = nn.RNN(
    input_size=256,     # 输入特征维度
    hidden_size=512,    # 隐藏状态维度
    num_layers=2,       # RNN层数
    batch_first=True,   # batch维度在第一维
    dropout=0.1,        # 层间Dropout
    bidirectional=False # 单向RNN
)

# 输入: (batch, seq_len, input_size)
x = torch.randn(32, 100, 256)  # batch=32, seq=100, input=256

# 初始隐藏状态 (可选)
h0 = torch.randn(2, 32, 512)   # (num_layers, batch, hidden_size)

# 输出
output, hn = rnn(x, h0)
# output: (batch, seq_len, hidden_size) 每一步的隐藏状态
# hn: (num_layers, batch, hidden_size) 最后时刻的隐藏状态

print(f"输出形状: {output.shape}")  # (32, 100, 512)
print(f"隐藏状态形状: {hn.shape}")   # (2, 32, 512)
```

### LSTM与GRU

LSTM和GRU是RNN的改进版本，解决了标准RNN的梯度消失问题：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LSTM vs GRU                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   LSTM (Long Short-Term Memory):                                    │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                                                              │  │
│   │   c_t-1      forget      c_t                                 │  │
│   │     │          │          │                                  │  │
│   │     ▼▼          ▼                                  │  │
│   │   ┌────────────────────────────┐                            │  │
│   │   │       Cell State           │                            │  │
│   │   │   (长期记忆，缓更新)        │                            │  │
│   │   └────────────────────────────┘                            │  │
│   │         ▲              │                                    │  │
│   │         │              ▼                                    │  │
│   │    ┌────┴────┐     ┌────┴────┐                              │  │
│   │    │  Input  │     │  Output │                              │  │
│   │    │  Gate   │     │  Gate   │                              │  │
│   │    │  i_t    │     │  o_t    │                              │  │
│   │    └────┬────┘     └────┬────┘                              │  │
│   │         │              │                                    │  │
│   │         └──────┬───────┘                                    │  │
│   │                ▼                                            │  │
│   │   ┌────────────────────────────┐                            │  │
│   │   │      Hidden State (h_t)   │                            │  │
│   │   │   (短期记忆，输出门控制)    │                            │  │
│   │   └────────────────────────────┘                            │  │
│   │                                                              │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   门机制:                                                            │
│   - Forget Gate: 决定丢弃哪些旧信息                                   │
│   - Input Gate:  决定添加哪些新信息                                   │
│   - Output Gate: 决定输出什么信息                                    │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   GRU (Gated Recurrent Unit):                                       │
│                                                                     │
│   更简洁，只有两个门:                                                │
│   - Update Gate (z_t): 类似LSTM的遗忘/输入门                         │
│   - Reset Gate (r_t): 控制忽略多少过去的信息                          │
│                                                                     │
│   优点:                                                             │
│   - 参数量更少                                                      │
│   - 训练更快                                                        │
│   - 性能与LSTM相当                                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

```python
import torch
import torch.nn as nn

# LSTM实现
lstm = nn.LSTM(
    input_size=256,
    hidden_size=512,
    num_layers=2,
    batch_first=True,
    bidirectional=True  # 双向LSTM
)

x = torch.randn(32, 100, 256)

# LSTM有两个隐藏状态: h_t 和 c_t
h0 = torch.randn(4, 32, 512)  # (num_layers * 2 for bidirectional, batch, hidden)
c0 = torch.randn(4, 32, 512)

output, (hn, cn) = lstm(x, (h0, c0))
# output: (batch, seq_len, hidden_size * 2)  # bidirectional
# hn: (num_layers * 2, batch, hidden_size)
# cn: (num_layers * 2, batch, hidden_size)

print(f"LSTM输出形状: {output.shape}")  # (32, 100, 1024)

# GRU实现
gru = nn.GRU(
    input_size=256,
    hidden_size=512,
    num_layers=2,
    batch_first=True,
    bidirectional=True
)

output, hn = gru(x)
# GRU只有一个隐藏状态
print(f"GRU输出形状: {output.shape}")   # (32, 100, 1024)
```

### 序列到序列模型

```python
import torch
import torch.nn as nn

class Seq2SeqLSTM(nn.Module):
    """
    序列到序列模型：编码器-解码器架构
    
    用途: 机器翻译、文本摘要、对话生成
    """
    
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2):
        super().__init__()
        
        # 编码器
        self.encoder_embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # 解码器
        self.decoder_embedding = nn.Embedding(vocab_size, embed_dim)
        self.decoder = nn.LSTM(
            embed_dim, hidden_dim * 2,  # 双向拼接后维度翻倍
            num_layers=num_layers,
            batch_first=True
        )
        
        # 输出层
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)
    
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        Args:
            src: 源序列 (batch, src_len)
            tgt: 目标序列 (batch, tgt_len)
            teacher_forcing_ratio: 使用真实标签的概率
        Returns:
            predictions: (batch, tgt_len, vocab_size)
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.fc.out_features
        
        # 编码
        encoder_outputs, (hidden, cell) = self.encode(src)
        
        # 初始化解码器输入
        decoder_input = tgt[:, 0:1]  # <start> token
        hidden = self._init_hidden(hidden)
        cell = self._init_hidden(cell)
        
        predictions = []
        
        for t in range(tgt_len):
            # 解码一步
            decoder_output, (hidden, cell) = self.decode_step(
                decoder_input, hidden, cell
            )
            
            # 预测
            pred = self.fc(decoder_output)
            predictions.append(pred)
            
            # Teacher Forcing
            if torch.rand(1).item() < teacher_forcing_ratio:
                decoder_input = tgt[:, t:t+1]
            else:
                decoder_input = pred.argmax(dim=-1)
        
        return torch.cat(predictions, dim=1)
    
    def encode(self, src):
        """编码"""
        embedded = self.encoder_embedding(src)
        outputs, (hidden, cell) = self.encoder(embedded)
        return outputs, (hidden, cell)
    
    def decode_step(self, decoder_input, hidden, cell):
        """解码一步"""
        embedded = self.decoder_embedding(decoder_input)
        output, (hidden, cell) = self.decoder(embedded, (hidden, cell))
        return output, (hidden, cell)
    
    def _init_hidden(self, hidden):
        """合并双向hidden state"""
        # hidden: (num_layers * 2, batch, hidden)
        return torch.cat([
            hidden[-2], hidden[-1]  # 正向最后一个 + 反向最后一个
        ], dim=-1).unsqueeze(0)  # (1, batch, hidden*2)
```

---

## 正则化技术

### L1/L2正则化

```python
import torch.nn as nn

# L2正则化 = 权重衰减 (Weight Decay)
# 目标函数: loss + λ * Σ(w²)

# PyTorch中的weight_decay就是L2正则化
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01  # L2正则化强度
)

# 手动计算L1正则化
l1_lambda = 0.001

def l1_regularization(model):
    l1_loss = 0
    for param in model.parameters():
        l1_loss += torch.sum(torch.abs(param))
    return l1_lambda * l1_loss

# 训练循环中
for data, target in dataloader:
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    
    # 添加L1正则化
    loss = loss + l1_regularization(model)
    
    loss.backward()
    optimizer.step()

"""
L1 vs L2 正则化对比:

┌─────────────────────────────────────────────────────────────────────┐
│                        正则化对比                                    │
├──────────────────────────┬──────────────────────────────────────────┤
│           L1            │                  L2                       │
├──────────────────────────┼──────────────────────────────────────────┤
│  惩罚项: λ|Σw|          │  惩罚项: λΣw²                            │
│                          │                                          │
│  → 产生稀疏权重          │  → 权重均匀减小                          │
│  → 可用于特征选择        │  → 防止权重过大                          │
│                          │                                          │
│  适用: 高维稀疏数据       │  适用: 大多数深度学习任务                 │
└──────────────────────────┴──────────────────────────────────────────┘
"""
```

### Dropout

```python
import torch
import torch.nn as nn

# Dropout: 训练时随机丢弃神经元，推理时不作用
class DropoutNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.5),  # 丢弃50%的神经元
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 10)
        )
    
    def forward(self, x, training=True):
        return self.net(x)

# 注意: Dropout的行为
model = DropoutNet()

# 训练模式
model.train()
x = torch.randn(32, 784)
output = model(x, training=True)  # 有Dropout

# 评估模式
model.eval()
with torch.no_grad():
    output = model(x, training=False)  # 无Dropout
    # 或者更简洁: model.eval() 后直接调用
    output = model(x)

"""
Dropout原理:

训练时:
┌─────────────────────────────────────────────────────────┐
│  ┌────┐    ┌────┐    ┌────┐    ┌────┐    ┌────┐       │
│  │ N1 │───▶│ N2 │───▶│ N3 │───▶│ N4 │───▶│ N5 │       │
│  └─┬──┘    └─┬──┘    └─?──┘    └────┘    └─?──┘       │
│    │         │          (丢弃)       (丢弃)            │
│    │         ▼                                      │
│    │    ┌────────┐                                  │
│    └───▶│  输出  │   缩放: 保留神经元 / (1-p)        │
│         └────────┘                                  │
└─────────────────────────────────────────────────────────┘

推理时:
  所有神经元参与，但输出乘以 (1-p)
  （或使用训练时的期望值）
"""
```

### BatchNorm与LayerNorm

```python
import torch
import torch.nn as nn

# BatchNorm: 对batch维度归一化
# 适合: CNN、全连接层（batch较大时效果好）
bn1d = nn.BatchNorm1d(256)  # 特征维度
bn2d = nn.BatchNorm2d(64)   # 通道维度

x = torch.randn(32, 256)    # (batch, features)
output = bn1d(x)
print(f"BatchNorm1d 输出均值: {output.mean(dim=0).abs().max():.6f}")  # 接近0

x = torch.randn(32, 64, 224, 224)  # (batch, channels, H, W)
output = bn2d(x)
print(f"BatchNorm2d 输出均值: {output.mean(dim=(0,2,3)).abs().max():.6f}")

# LayerNorm: 对单个样本的所有特征归一化
# 适合: RNN、Transformer、不固定batch的场景
ln = nn.LayerNorm(256)        # 归一化维度
ln = nn.LayerNorm([256, 7, 7])  # 多维归一化

x = torch.randn(32, 256)      # (batch, features)
output = ln(x)
print(f"LayerNorm 输出均值: {output.mean(dim=1).abs().max():.6f}")  # 接近0

# GroupNorm: 通道分组归一化
# 适合: 检测/分割任务，batch较小时比BatchNorm好
gn = nn.GroupNorm(num_groups=8, num_channels=64)  # 8个组，每组8通道
x = torch.randn(2, 64, 224, 224)  # batch=2，很小的batch
output = gn(x)

"""
┌─────────────────────────────────────────────────────────────────────┐
│                    归一化方法对比                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   BatchNorm:                                                         │
│   ┌─────────────────────────────────────┐                         │
│   │  Batch                             │                         │
│   │  ┌─────────────────────────────┐   │                         │
│   │  │ N1, N2, N3, ..., N32        │   │  ← 沿batch维度统计       │
│   │  │ (每个channel独立计算)        │   │                         │
│   │  └─────────────────────────────┘   │                         │
│   │                                     │                         │
│   │  适合: CNN, 大batch训练             │                         │
│   └─────────────────────────────────────┘                         │
│                                                                     │
│   LayerNorm:                                                         │
│   ┌─────────────────────────────────────┐                         │
│   │  Layer                              │                         │
│   │  ┌─────────────────────────────┐   │                         │
│   │  │ C1, C2, C3, ..., C256       │   │  ← 沿特征维度统计        │
│   │  │ (每个样本独立计算)           │   │                         │
│   │  └─────────────────────────────┘   │                         │
│   │                                     │                         │
│   │  适合: RNN, Transformer             │                         │
│   └─────────────────────────────────────┘                         │
│                                                                     │
│   GroupNorm:                                                         │
│   ┌─────────────────────────────────────┐                         │
│   │  Group                               │                         │
│   │  ┌─────┬─────┬─────┬─────┐          │                         │
│   │  │C1-8 │C9-16│... │C57-64│          │  ← 分组统计              │
│   │  └─────┴─────┴─────┴─────┘          │                         │
│   │                                     │                         │
│   │  适合: 检测/分割, 小batch            │                         │
│   └─────────────────────────────────────┘                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""
```

---

## 优化算法进阶

### 动量与Adam

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. SGD with Momentum
# 动量: 累积历史梯度，减少振荡，加速收敛
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,      # 动量系数
    nesterov=True      # Nesterov动量，收敛更快
)

# 2. Adam (Adaptive Moment Estimation)
# 结合了动量和RMSprop的优点
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),    # 动量估计的指数衰减率
    eps=1e-8,              # 数值稳定项
    weight_decay=0.01      # L2正则化
)

# 3. AdamW (Adam with Weight Decay Fix)
# 正确实现权重衰减，避免L2和weight_decay重复
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01
)

"""
┌─────────────────────────────────────────────────────────────────────┐
│                        优化器对比                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   SGD:                                                              │
│   θ_{t+1} = θ_t - lr * g_t                                        │
│                                                                     │
│   SGD + Momentum:                                                   │
│   v_t = β * v_{t-1} + g_t  (累积速度)                              │
│   θ_{t+1} = θ_t - lr * v_t                                        │
│                                                                     │
│   Adam:                                                             │
│   m_t = β₁*m_{t-1} + (1-β₁)*g_t   (一阶矩估计/动量)               │
│   v_t = β₂*v_{t-1} + (1-β₂)*g_t²  (二阶矩估计)                   │
│   m̂_t = m_t / (1-β₁^t)                    (偏差校正)              │
│   v̂_t = v_t / (1-β₂^t)                                            │
│   θ_{t+1} = θ_t - lr * m̂_t / (√v̂_t + ε)                         │
│                                                                     │
│   ┌───────────────────────────────────────────────────────────┐    │
│   │ 推荐使用场景:                                               │    │
│   │                                                           │    │
│   │ SGD + Momentum: 大模型预训练、ResNet等经典架构            │    │
│   │ Adam/AdamW:    小模型、快速实验、微调                       │    │
│   │                                                           │    │
│   │ 注意: Adam通常泛化性能不如SGD+Momentum                     │    │
│   └───────────────────────────────────────────────────────────┘    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""
```

### 学习率调整策略

```python
import torch
from torch.optim.lr_scheduler import (
    StepLR,           # 阶梯下降
    MultiStepLR,      # 多阶梯下降
    ExponentialLR,    # 指数下降
    CosineAnnealingLR, # 余弦退火
    ReduceLROnPlateau, # 监控指标下降时调整
    OneCycleLR,        # 单周期策略（通常效果最好）
    WarmupLR,          # 预热
)

# 1. StepLR: 每N个epoch降低学习率
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

# 2. MultiStepLR: 在特定epoch降低学习率
scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)

# 3. CosineAnnealingLR: 余弦曲线下降
scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# 4. ReduceLROnPlateau: 监控指标不再下降时降低学习率
scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=0.1, patience=10, verbose=True
)
# 训练中使用:
# scheduler.step(val_loss)

# 5. OneCycleLR: 单周期学习率（强烈推荐）
scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-3,
    epochs=100,
    steps_per_epoch=len(train_loader),
    pct_start=0.1,      # 前10%用于warmup
    anneal_strategy='cos',
    div_factor=25,      # max_lr/div_factor = 初始学习率
    final_div_factor=10000  # max_lr/final_div_factor = 最终学习率
)

"""
学习率曲线对比:

lr
 ▲
 │    ┌─ StepLR
 │   ╱
 │  ╱ ── CosineAnnealingLR
 │ ╱  ╱
 │╱ ╱
─┼──────────────────────────▶ epoch
 ╱
╱
lr_min

OneCycleLR特点:
- 先warmup快速增长
- 再余弦下降
- 末尾小学习率微调
- 收敛快，泛化好
"""
```

### 梯度裁剪

```python
import torch

# 梯度裁剪: 防止梯度爆炸
# 特别重要于RNN、Transformer的训练

# 方法1: 裁剪所有参数的总范数
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# 如果总范数 > max_norm，等比例缩放

# 方法2: 裁剪每个参数的范数
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
# 裁剪值到 [-clip_value, clip_value]

# 训练循环中使用
for epoch in range(num_epochs):
    for batch in dataloader:
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, batch['target'])
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第三章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 卷积神经网络 (CNN)                                             │
│      ├─ 局部连接、参数共享、平移不变                                  │
│      ├─ 卷积 → 激活 → 池化 → 全连接                                │
│      └─ 经典架构: LeNet, AlexNet, VGG, ResNet                      │
│                                                                     │
│   2. 循环神经网络 (RNN/LSTM/GRU)                                   │
│      ├─ 处理序列数据                                                │
│      ├─ LSTM: 遗忘门、输入门、输出门 + Cell State                   │
│      └─ GRU: 更新门、重置门（更简洁）                               │
│                                                                     │
│   3. 正则化技术                                                     │
│      ├─ L1/L2: 惩罚权重过大                                        │
│      ├─ Dropout: 随机丢弃神经元                                     │
│      └─ BatchNorm/LayerNorm: 稳定训练                              │
│                                                                     │
│   4. 优化算法                                                       │
│      ├─ SGD + Momentum                                            │
│      ├─ Adam/AdamW (常用)                                          │
│      ├─ 学习率调度 (OneCycleLR最佳)                                 │
│      └─ 梯度裁剪                                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 练习题

### 练习1：实现ResNet残差块
```python
class ResidualBlock(nn.Module):
    """ResNet残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut: 如果维度变化，用1x1卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # 残差连接
        out = F.relu(out)
        return out
```

### 练习2：实现注意力机制的LSTM
```python
class AttentionLSTM(nn.Module):
    """带注意力机制的序列分类"""
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
    
    def forward(self, x):
        # LSTM输出
        lstm_out, _ = self.lstm(x)  # (batch, seq, hidden*2)
        
        # 注意力权重
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch, seq, 1)
        
        # 加权求和
        context = (attn_weights * lstm_out).sum(dim=1)  # (batch, hidden*2)
        
        return self.fc(context)
```

### 练习3：对比不同正则化效果
```python
# 实验: 比较Dropout不同概率的效果
configs = {
    'no_dropout': {'dropout': 0.0},
    'dropout_0.2': {'dropout': 0.2},
    'dropout_0.5': {'dropout': 0.5},
}

for name, config in configs.items():
    model = SimpleClassifier(dropout=config['dropout'])
    # 训练和验证...
    # 记录训练/验证loss曲线
```

---

## 下章预告

在下一章中，我们将学习 **神经网络训练实战**，包括：
- 训练流程完整实现
- 早停与模型保存
- TensorBoard可视化
- 常见问题与调试

---

**章节完成！🎉**
