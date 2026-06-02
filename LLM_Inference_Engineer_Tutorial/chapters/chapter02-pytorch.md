# 第二章：PyTorch深度学习框架

> 本章目标：掌握PyTorch核心机制，能够使用PyTorch构建和训练神经网络

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [张量基础](#张量基础)
   - [张量的创建与基本操作](#张量的创建与基本操作)
   - [张量的索引与变换](#张量的索引与变换)
   - [GPU张量](#gpu张量)
3. [自动微分机制](#自动微分机制)
   - [计算图基础](#计算图基础)
   - [梯度计算](#梯度计算)
   - [自定义函数](#自定义函数)
4. [神经网络模块](#神经网络模块)
   - [Module基类](#module基类)
   - [常用层](#常用层)
   - [模型构建](#模型构建)
5. [数据处理](#数据处理)
   - [Dataset与DataLoader](#dataset与dataloader)
   - [数据变换](#数据变换)
6. [优化器](#优化器)
   - [常用优化器](#常用优化器)
   - [学习率调度](#学习率调度)
7. [完整训练流程](#完整训练流程)
8. [本章小结](#本章小结)
9. [练习题](#练习题)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第二章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解PyTorch张量的本质                                           │
│  ├─ 掌握计算图与自动微分的工作原理                                    │
│  ├─ 理解nn.Module的设计模式                                         │
│  └─ 理解优化器与学习率调度的机制                                      │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够创建和操作张量                                               │
│  ├─ 能够实现自定义层和损失函数                                       │
│  ├─ 能够构建完整的训练流程                                           │
│  └─ 能够使用GPU加速计算                                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 张量基础

### 什么是张量？

张量（Tensor）是PyTorch中的核心数据结构，可以理解为多维数组。在深度学习中：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        从数到张量                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   标量 (Scalar):     0维     一个数        torch.tensor(3.14)       │
│   向量 (Vector):      1维     一维数组      torch.tensor([1,2,3])  │
│   矩阵 (Matrix):      2维     二维数组      torch.randn(3,4)       │
│   张量 (Tensor):      N维     N维数组       torch.randn(2,3,4,5)   │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                                                              │  │
│   │  3维张量示例: (batch, seq_len, hidden)                       │  │
│   │                                                              │  │
│   │  batch=2, seq_len=3, hidden=4                               │  │
│   │                                                              │  │
│   │  tensor([[[1,2,3,4],    ← 第一个样本的3个token              │  │
│   │            [5,6,7,8],                                      │  │
│   │            [9,0,1,2]],                                     │  │
│   │           [[3,4,5,6],    ← 第二个样本的3个token            │  │
│   │            [7,8,9,0],                                      │  │
│   │            [1,2,3,4]]])                                    │  │
│   │                                                              │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 张量的创建与基本操作

本节代码演示了PyTorch中张量的各种创建方式和属性查看方法。

**代码讲解：**

```python
import torch
import numpy as np

# 1. 直接创建 - 使用torch.tensor从Python列表创建张量
# torch.tensor会根据输入数据自动推断数据类型
a = torch.tensor([1, 2, 3])                    # 从列表创建，类型为int64
b = torch.tensor([[1, 2], [3, 4]])             # 二维张量，形状为2x2
c = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])  # 三维张量，形状为2x2x2

# 2. 常用创建函数 - 用于快速创建特定值的张量
torch.zeros(3, 4)           # 全零张量，形状3x4，常用于初始化权重或占位符
torch.ones(2, 3)            # 全一张量，形状2x3，常用于偏置初始化
torch.full((2, 3), 7)       # 填充指定值，形状2x3，所有元素值为7
torch.eye(4)                # 单位矩阵，4x4，对角线为1，其余为0，常用于注意力掩码

# 3. 随机张量 - 深度学习中用于权重初始化
torch.rand(3, 4)            # [0,1)均匀分布，形状3x4，用于需要[0,1)范围的场景
torch.randn(3, 4)          # 标准正态分布(均值0，方差1)，形状3x4，权重初始化的常用选择
torch.randint(0, 10, (3, 4))  # 整数随机，[0,10)范围，形状3x4，常用于离散动作选择

# 4. 从NumPy创建 - 实现PyTorch与NumPy的互操作
# 两种方式的区别：内存是否共享
np_array = np.array([[1, 2], [3, 4]])
d = torch.from_numpy(np_array)  # 共享内存，修改d会同步修改np_array，性能更好但需注意副作用
e = torch.tensor(np_array)       # 复制数据，两者独立修改互不影响，更安全但消耗更多内存

# 5. 张量的属性 - 理解张量的基本特征
x = torch.randn(3, 4)
print(f"形状: {x.shape}")      # torch.Size([3, 4])，表示张量的维度结构
print(f"维度: {x.dim()}")      # 2，张量的维度数量（阶数）
print(f"数据类型: {x.dtype}")  # torch.float32，PyTorch默认浮点类型
print(f"设备: {x.device}")    # cpu，张量存储的设备位置
print(f"元素数: {x.numel()}")  # 12，3×4=12个元素的总数量
```

### 张量的基本运算

本节代码演示了张量的各种数学运算，包括算术运算、矩阵乘法和归约操作。

**代码讲解：**

```python
import torch

# 创建两个向量用于演示运算
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

# 算术运算 - 逐元素操作
print(x + y)              # tensor([5., 7., 9.]) - 向量加法，对应元素相加
print(x - y)              # tensor([-3., -3., -3.]) - 向量减法，对应元素相减
print(x * y)              # tensor([4., 10., 18.])  逐元素乘法 - Hadamard积，对应位置相乘
print(x / y)              # tensor([0.25, 0.4, 0.5]) - 逐元素除法
print(x ** 2)             # tensor([1., 4., 9.]) - 幂运算，计算每个元素的平方
print(torch.dot(x, y))    # tensor(32.)  点积 - 1*4 + 2*5 + 3*6 = 32，用于计算向量相似度

# 矩阵乘法 - 神经网络的核心运算
a = torch.randn(2, 3)  # 形状(2,3)的矩阵
b = torch.randn(3, 4)  # 形状(3,4)的矩阵
c = torch.mm(a, b)        # 矩阵乘法: (2,4) - 标准矩阵乘法，不支持广播
d = torch.matmul(a, b)   # 支持广播的矩阵乘法 - 功能更强大，可处理高维张量
e = a @ b                 # @运算符等价于matmul - Python语法糖，代码更简洁

# 归约操作 - 将张量reduce为标量或更小的张量
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(x.sum())             # tensor(10.) - 求和，1+2+3+4=10
print(x.mean())           # tensor(2.5) - 求均值，(1+2+3+4)/4=2.5
print(x.prod())           # tensor(24.)  乘积 - 1×2×3×4=24，用于计算概率连乘
print(x.max())            # tensor(4.) - 最大值，用于分类任务的预测
print(x.min())            # tensor(1.) - 最小值
print(x.argmax())         # tensor(3)  最大值索引 - 返回最大值的位置(0-indexed)
print(x.argmin())         # tensor(0)  最小值索引 - 返回最小值的位置
```

### 张量的索引与变换

本节代码演示了张量的各种索引方式和维度变换操作，是数据处理和模型构建的基础。

**代码讲解：**

```python
import torch

# 创建示例张量 - arange生成0-11，reshape成3x4矩阵
x = torch.arange(12).reshape(3, 4)  # [[0,1,2,3], [4,5,6,7], [8,9,10,11]]
print("原始:\n", x)

# 基本索引 - 类似Python列表的索引方式
print("x[0]:", x[0])                    # 第一行 - 获取第一个样本
print("x[0, 1]:", x[0, 1])              # 第一行第二列 - 获取特定元素
print("x[:, 1]:", x[:, 1])              # 第二列 - 冒号表示取所有行

# 切片 - 按范围提取数据
print("x[:, 1:]:\n", x[:, 1:])          # 从第二列开始的所有列 - 用于丢弃第一列
print("x[::2, ::2]:\n", x[::2, ::2])   # 跳着取 - (0,2) (2,2)，用于下采样

# 高级索引 - 使用张量作为索引
indices = torch.tensor([0, 2])          # 选择第0行和第2行 - 用于batch sampling
print("x[indices]:\n", x[indices])

# 布尔索引 - 根据条件筛选数据
mask = x > 5                            # 条件 - 生成布尔张量
print("x[mask]:\n", x[mask])            # 只保留>5的元素 - 用于过滤负样本

# 维度变换 - 调整张量形状以适应不同操作
y = torch.randn(2, 3, 4)               # (batch, seq, hidden)典型NLP张量形状
print("y.reshape(24):", y.reshape(24).shape)  # 展平 - 变成一维，常用于全连接层输入
print("y.view(2, 12):", y.view(2, 12).shape)  # view类似reshape但不复制 - view共享内存
print("y.transpose(1,2):", y.transpose(1,2).shape)  # 交换维度 - (2,4,3)，注意力机制常用
print("y.permute(0,2,1):", y.permute(0,2,1).shape)  # 任意排列 - NCHW转NHWC等
print("y.squeeze():", y.squeeze().shape)  # 移除尺寸为1的维度 - (3,4)，去除冗余维度
print("y.unsqueeze(0):", y.unsqueeze(0).shape)  # 添加维度 - (1,2,3,4)，用于batch维度

# 连续内存 - 某些操作需要连续内存
z = y.transpose(1, 2)  # transpose不保证连续 - 只是交换视图，不复制数据
print("z.is_contiguous():", z.is_contiguous())  # False - transpose后的张量在内存上不连续
z = z.contiguous()  # 变成连续 - 复制数据到连续内存，某些操作如view()需要
print("z.contiguous().is_contiguous():", z.is_contiguous())  # True
```

### GPU张量

本节代码演示了如何在PyTorch中使用GPU进行加速计算，是深度学习性能优化的基础。

**代码讲解：**

```python
import torch

# 1. 检查CUDA是否可用 - 使用GPU前的必要检查
print(f"CUDA可用: {torch.cuda.is_available()}")  # 返回True表示GPU可用
print(f"CUDA版本: {torch.version.cuda}")  # CUDA驱动版本
print(f"GPU数量: {torch.cuda.device_count()}")  # 可用GPU数量，多卡训练时使用
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")  # 打印每个GPU的名称

# 2. 设备管理 - 统一设备选择逻辑
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 自动选择可用设备
print(f"使用设备: {device}")

# 3. 创建GPU张量 - 三种方式
x = torch.randn(3, 4, device=device)    # 直接在GPU上创建 - 最高效，推荐方式
y = torch.randn(3, 4).to(device)        # 移动到GPU - 适用于已有CPU张量
z = torch.randn(3, 4).cuda()           # 等价于to(device) - cuda()是to('cuda')的简写

# 4. CPU到GPU的移动 - 张量设备转换
x_cpu = torch.randn(3, 4)  # CPU张量
x_gpu = x_cpu.to('cuda')               # 移动到GPU - 复制数据到GPU显存
x_cpu_back = x_gpu.cpu()               # 移回CPU - 从GPU显存复制回内存

# 5. 张量在GPU间的复制 - 多卡训练场景
gpu_0 = torch.device('cuda:0')  # 定义第一块GPU
gpu_1 = torch.device('cuda:1')  # 定义第二块GPU
x_gpu_0 = torch.randn(3, 4, device=gpu_0)  # 在GPU0上创建张量
x_gpu_1 = x_gpu_0.to(gpu_1)            # 复制到GPU1 - 用于模型并行

# 6. 与NumPy的转换 - 生态兼容
x_numpy = x_gpu.cpu().numpy()          # GPU -> CPU -> NumPy - 必须先移到CPU
x_gpu = torch.from_numpy(x_numpy).to(device)  # NumPy -> GPU - 需要先转CPU再移GPU

# 7. 显存管理 - 监控和优化显存使用
print(f"当前显存占用: {torch.cuda.memory_allocated()/1024**2:.2f} MB")  # 实际使用显存
print(f"缓存显存: {torch.cuda.memory_reserved()/1024**2:.2f} MB")  # PyTorch缓存的显存
torch.cuda.empty_cache()                # 清理缓存 - 删除临时对象释放显存
```

---

## 自动微分机制

### 计算图基础

PyTorch的自动微分（autograd）系统是其最强大的特性之一。理解计算图是理解autograd的关键：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        计算图概念                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   计算图是记录运算操作的有向无环图(DAG)：                             │
│                                                                     │
│         y = (a * b) + (c * d)                                       │
│                                                                     │
│            a=2          c=3                                        │
│            ↓            ↓                                          │
│         ┌─────────┐  ┌─────────┐                                   │
│         │  mul_1  │  │  mul_2  │   ← 前向运算                       │
│         └────┬────┘  └────┬────┘                                   │
│              │            │                                         │
│              ↓            ↓                                         │
│           result_1     result_2                                    │
│              │            │                                         │
│              └──────┬─────┘                                         │
│                     ↓                                               │
│               ┌──────────┐                                         │
│               │   add    │                                         │
│               └────┬─────┘                                         │
│                    ↓                                                │
│                    y                                                │
│                                                                     │
│   反向传播时，沿着相反的方向计算梯度：                               │
│                                                                     │
│                    dy/dy = 1                                       │
│                       ↑                                             │
│               ┌──────────┐                                         │
│               │   add    │ ← dy/d_result_1 = 1                     │
│               └────┬─────┘     dy/d_result_2 = 1                   │
│              ↙        ↘                                               │
│         d(mul_1)  d(mul_2)                                         │
│            ↑          ↑                                              │
│         da=1*1    dc=1*1                                            │
│          ↑          ↑                                               │
│         a=2        c=3                                              │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 梯度计算

本节代码演示了PyTorch自动微分(autograd)系统的核心用法，包括梯度追踪、反向传播和梯度控制。

**代码讲解：**

```python
import torch

# 1. requires_grad - 开启梯度追踪
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)  # 创建时开启梯度追踪
print(f"x.requires_grad: {x.requires_grad}")  # True - 只有开启追踪才能计算梯度

# 2. 创建计算图 - PyTorch会自动记录操作构建计算图
y = x ** 2                      # y = x^2 - 创建新节点，自动记录依赖关系
z = y.sum()                    # z = sum(y) - 聚合操作，常用于损失函数
print(f"z: {z}")                # z = 1 + 4 + 9 = 14 - 标量结果

# 3. 反向传播 - 计算所有requires_grad=True张量的梯度
z.backward()                   # 计算 dz/dx = 2x - 触发反向传播
print(f"x.grad: {x.grad}")     # [2, 4, 6] = 2*[1, 2, 3] - x的梯度

# 4. 梯度计算细节 - 理解计算图的节点属性
print(f"x.grad_fn: {x.grad_fn}")    # None - 叶子节点，用户直接创建的节点
print(f"z.grad_fn: {z.grad_fn}")    # <SumBackward0> - 非叶子节点，有grad_fn记录反向函数

# 5. 禁用梯度追踪 - 推理时使用，加快计算速度
with torch.no_grad():  # 上下文管理器，内部的代码不会追踪梯度
    y_no_grad = x * 2
    print(f"y_no_grad.requires_grad: {y_no_grad.requires_grad}")  # False - 脱离计算图

# 或使用detach() - 将张量从计算图中分离
y_detached = y.detach()  # 返回一个新的张量，不参与梯度计算

# 6. 梯度累积（多次backward）- 默认行为是累加而非替换
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)  # 新建避免之前的影响
for i in range(3):
    y = x ** 2
    y.sum().backward()  # 每次backward会累积到x.grad
    print(f"第{i+1}次: x.grad = {x.grad}")  # 梯度不断累加：3→6→9
    # 注意：每次backward会累积梯度，需要手动清零
    x.grad = None  # 清零方法1：赋值为None
    # 或者 optimizer.zero_grad() # 清零方法2：优化器清零
```

### 计算图详解

```python
import torch

# 创建叶子节点（叶子节点会保留梯度）
a = torch.tensor([2.0], requires_grad=True)
b = torch.tensor([3.0], requires_grad=True)

# 非叶子节点
c = a * b                      # c = a * b = 6
d = c + a                      # d = c + a = 8
f = d * 2                      # f = 2d = 16

# 反向传播
f.backward()

print(f"a.grad = {a.grad}")    # df/da = df/dd * dd/dc * dc/da = 2 * 1 * b = 6
print(f"b.grad = {b.grad}")    # df/db = df/dd * dd/dc * dc/db = 2 * 1 * a = 4
print(f"c.grad = {c.grad}")    # None (非叶子节点，默认不保留梯度)
print(f"d.grad = {d.grad}")    # None
print(f"f.grad = {f.grad}")    # None

# 保留中间梯度
c.retain_grad()
d.retain_grad()
f.backward()
print(f"c.grad = {c.grad}")    # df/dc = df/dd * dd/dc = 2 * 1 = 2
print(f"d.grad = {d.grad}")    # df/dd = 2
```

### 自定义函数

使用 `torch.autograd.Function` 可以实现自定义的自动微分操作：

```python
import torch
from torch.autograd import Function

class ReLUFn(Function):
    """
    自定义ReLU函数及其梯度计算
    """

    @staticmethod
    def forward(ctx, input):
        """
        前向传播
        ctx: 上下文，用于存储反向传播需要的信息
        """
        ctx.save_for_backward(input)
        return input.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播
        grad_output: 输出的梯度
        返回: 输入的梯度
        """
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input < 0] = 0  # 梯度掩码
        return grad_input

# 使用自定义函数
x = torch.randn(3, 4, requires_grad=True)
relu = ReLUFn.apply
y = relu(x)
z = y.sum()
z.backward()

print(f"x:\n{x}")
print(f"y = relu(x):\n{y}")
print(f"x.grad:\n{x.grad}")  # 梯度为1(正)或0(负)

# 对比PyTorch原生实现
x2 = torch.randn(3, 4, requires_grad=True)
y2 = torch.relu(x2)
y2.sum().backward()
print(f"PyTorch relu x.grad:\n{x2.grad}")  # 应该相同
```

### 复杂计算图示例

```python
import torch
import torch.nn.functional as F

# 模拟一个简单的神经网络前向传播
def simple_model():
    # 输入
    x = torch.randn(32, 784, requires_grad=True)  # batch_size=32, features=784

    # 第一层
    w1 = torch.randn(784, 256, requires_grad=True)
    b1 = torch.randn(256, requires_grad=True)
    h1 = x @ w1 + b1
    h1 = F.relu(h1)

    # 第二层
    w2 = torch.randn(256, 10, requires_grad=True)
    b2 = torch.randn(10, requires_grad=True)
    logits = h1 @ w2 + b2

    # Softmax + Loss
    loss = F.cross_entropy(logits, torch.randint(0, 10, (32,)))

    # 反向传播
    loss.backward()

    return loss, {
        'x_grad_shape': x.grad.shape,
        'w1_grad_shape': w1.grad.shape,
    }

loss, info = simple_model()
print(f"Loss: {loss.item():.4f}")
print(f"x.grad shape: {info['x_grad_shape']}")
print(f"w1.grad shape: {info['w1_grad_shape']}")
```

---

## 神经网络模块

### Module基类

`torch.nn.Module` 是所有神经网络层的基类，它提供了参数管理、GPU移动等重要功能。

**代码讲解：**

```python
import torch
import torch.nn as nn

# 1. 最小模块示例 - 所有神经网络模块的模板
class MinimalModule(nn.Module):
    def __init__(self):
        super().__init__()  # 调用父类构造函数，必须在最开始调用

    def forward(self, x):
        return x * 2  # forward方法定义前向传播逻辑

model = MinimalModule()
x = torch.tensor([1.0, 2.0, 3.0])
output = model(x)  # 调用 forward 方法 - 通过()自动调用forward
print(f"输出: {output}")  # tensor([2., 4., 6.])

# 2. 查看模型参数 - Module自动追踪所有子模块的参数
print(f"\n模型参数:")
for name, param in model.named_parameters():  # named_parameters返回(name, tensor)迭代器
    print(f"  {name}: {param.shape}")  # 参数名和形状

# 3. 模块层次结构 - 嵌套使用构建复杂网络
class Block(nn.Module):
    """残差块示例 - 包含多个子层"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)  # 线性层
        self.bn = nn.BatchNorm1d(out_features)  # 批归一化
        self.relu = nn.ReLU()  # 激活函数

    def forward(self, x):
        return self.relu(self.bn(self.linear(x)))  # x -> linear -> bn -> relu

class Network(nn.Module):
    """多层网络"""
    def __init__(self):
        super().__init__()
        self.block1 = Block(784, 256)  # 使用子模块 - Module会自动追踪
        self.block2 = Block(256, 64)
        self.classifier = nn.Linear(64, 10)  # 分类层

    def forward(self, x):
        x = self.block1(x)  # 依次调用各层
        x = self.block2(x)
        return self.classifier(x)

model = Network()
print(f"\n网络结构:")
for name, module in model.named_children():  # named_children返回直接子模块
    print(f"  {name}: {module}")

# 4. GPU移动 - 一键将整个模型移到GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 自动选择设备
model = model.to(device)  # 移动整个模型及所有参数到指定设备
print(f"\n模型设备: {next(model.parameters()).device}")  # 查看第一个参数的设备

# 5. 模型状态保存与加载 - 模型持久化
torch.save(model.state_dict(), 'model.pt')  # 保存 - 只保存参数，不保存结构
model.load_state_dict(torch.load('model.pt'))  # 加载 - 需要先创建相同结构的模型
# 完整检查点：保存更多信息用于恢复训练
torch.save({
    'epoch': 10,  # 当前epoch
    'model_state': model.state_dict(),  # 模型参数
    'optimizer_state': optimizer.state_dict(),  # 优化器状态（动量等）
}, 'checkpoint.pt')  # 保存更多信息
```

### 常用层

本节代码演示了PyTorch中常用的神经网络层，是构建深度学习模型的基础组件。

**代码讲解：**

```python
import torch
import torch.nn as nn

# 1. 线性层 - 全连接层，神经网络的基本构建块
linear = nn.Linear(in_features=100, out_features=50, bias=True)  # y = xW^T + b
x = torch.randn(32, 100)  # batch_size=32, features=100 - 批量输入
output = linear(x)
print(f"Linear output shape: {output.shape}")  # (32, 50) - 32个样本，每个50维输出

# 2. 卷积层 - 提取局部特征，是CNN的核心
# 1D卷积 (文本、音频) - 处理序列数据
conv1d = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
x = torch.randn(8, 256, 100)  # (batch, channels, seq_len) - 1D卷积输入格式
output = conv1d(x)
print(f"Conv1d output shape: {output.shape}")  # (8, 128, 100) - 保持序列长度

# 2D卷积 (图像) - 处理图像数据
conv2d = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
x = torch.randn(4, 3, 224, 224)  # (batch, C, H, W) - NCHW格式，3通道RGB图
output = conv2d(x)
print(f"Conv2d output shape: {output.shape}")  # (4, 64, 224, 224) - 64通道特征图

# 3. 池化层 - 降维和聚合特征
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)  # 最大池化，取区域最大值
output = maxpool(output)
print(f"MaxPool2d output shape: {output.shape}")  # (4, 64, 112, 112) - 尺寸减半

avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 自适应池化到固定尺寸 - 保证输出尺寸一致
output = avgpool(output)
print(f"AdaptiveAvgPool2d output shape: {output.shape}")  # (4, 64, 1, 1) - 无论输入如何

# 4. Dropout - 防止过拟合的正则化技术
dropout = nn.Dropout(p=0.5)  # p=0.5表示50%的神经元被随机置零
x = torch.randn(10, 100)
output = dropout(x)  # 训练时随机置零，推理时不作用（自动关闭）
print(f"Dropout output[:5, 0]: {output[:5, 0]}")  # 部分元素为0或放大

# 5. 归一化层 - 稳定训练、加速收敛
bn = nn.BatchNorm1d(100)  # BatchNorm - 对batch维度归一化
x = torch.randn(32, 100)
output = bn(x)
print(f"BatchNorm1d output mean: {output.mean(dim=0).abs().max():.6f}")  # ≈0，均值接近0

ln = nn.LayerNorm(100)    # LayerNorm - 对单个样本归一化，Transformer常用
output = ln(x)
print(f"LayerNorm output mean: {output.mean(dim=1).abs().max():.6f}")  # ≈0

# 6. 激活函数 - 引入非线性
x = torch.randn(10)
relu = nn.ReLU()(x)  # max(0, x)，计算高效，常用
sigmoid = nn.Sigmoid()(x)  # 1/(1+e^-x)，输出[0,1]
tanh = nn.Tanh()(x)  # (e^x-e^-x)/(e^x+e^-x)，输出[-1,1]
softmax = nn.Softmax(dim=0)(x)  # 归一化为概率分布，总和为1
print(f"ReLU output: {relu[:5]}")  # 负值变0
print(f"Sigmoid output: {sigmoid[:5]}")  # [0,1]范围
print(f"Tanh output: {tanh[:5]}")  # [-1,1]范围
print(f"Softmax output sum: {softmax.sum():.4f}")  # 总和为1.0000
```

### 模型构建

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 示例：构建一个图像分类模型
class ImageClassifier(nn.Module):
    """
    图像分类器网络

    结构：
    - Conv Block × 3: 卷积 + BatchNorm + ReLU + MaxPool
    - FC Layers: 全连接层
    - Output: 分类头
    """

    def __init__(self, num_classes=10):
        super().__init__()

        # 第一个卷积块
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 224->112
        )

        # 第二个卷积块
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 112->56
        )

        # 第三个卷积块
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 56->28
        )

        # 自适应池化 + 全连接
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = self.fc(x)
        return x

    def get_feature(self, x):
        """获取特征向量（用于迁移学习）"""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        return x

# 使用示例
model = ImageClassifier(num_classes=10)
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# 测试前向传播
x = torch.randn(4, 3, 224, 224)
output = model(x)
print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")  # (4, 10)
print(f"输出 logits:\n{output}")
```

### 权重初始化

```python
import torch
import torch.nn as nn

def initialize_weights(module):
    """模型权重初始化"""
    if isinstance(module, nn.Linear):
        # Xavier 初始化 (适合 tanh, sigmoid)
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

    elif isinstance(module, nn.Conv2d):
        # Kaiming 初始化 (适合 ReLU)
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)

# 应用初始化
model = ImageClassifier()
model.apply(initialize_weights)

# 常用初始化方法
nn.init.zeros_(tensor)            # 零初始化
nn.init.ones_(tensor)              # 恒定初始化
nn.init.uniform_(tensor, a, b)     # 均匀分布
nn.init.normal_(tensor, mean, std) # 正态分布
nn.init.xavier_uniform_(tensor)   # Xavier均匀
nn.init.xavier_normal_(tensor)    # Xavier正态
nn.init.kaiming_uniform_(tensor)  # Kaiming均匀
nn.init.kaiming_normal_(tensor)   # Kaiming正态
```

---

## 数据处理

### Dataset与DataLoader

本节代码演示了PyTorch中数据加载的核心组件Dataset和DataLoader，是深度学习训练的基础。

**代码讲解：**

```python
import torch
from torch.utils.data import Dataset, DataLoader

# 1. 自定义Dataset - 定义数据加载接口
class MyDataset(Dataset):
    """自定义数据集 - 继承Dataset抽象类"""

    def __init__(self, data_path, transform=None):
        """
        Args:
            data_path: 数据路径
            transform: 数据变换
        """
        # 加载数据（这里用模拟数据）
        self.data = torch.randn(1000, 784)  # 1000个样本 - 实际应从data_path读取
        self.labels = torch.randint(0, 10, (1000,))  # 10个类别
        self.transform = transform  # 数据变换（可选）

    def __len__(self):
        """返回数据集大小 - 必须实现，DataLoader依赖此方法"""
        return len(self.data)

    def __getitem__(self, idx):
        """
        返回单个样本 - 必须实现，支持索引访问
        Args:
            idx: 样本索引
        Returns:
            (image, label) 元组
        """
        image = self.data[idx].reshape(28, 28)  # 假设是图像 - 28x28像素
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)  # 应用数据增强

        return image, label

# 2. 创建DataLoader - 高效批量加载数据
dataset = MyDataset('path/to/data')
dataloader = DataLoader(
    dataset,
    batch_size=32,  # 每批样本数 - 影响GPU显存占用和训练速度
    shuffle=True,           # 训练时打乱，验证时不打乱 - shuffle=True打乱数据顺序
    num_workers=4,          # 多进程数据加载 - 加速数据读取，0表示主进程加载
    pin_memory=True,        # 固定内存，加快GPU传输 - True时pin_memory加速
    drop_last=False         # 最后不满一批的样本是否丢弃 - True丢弃不完整批次
)

# 3. 迭代DataLoader - 训练循环中使用
for epoch in range(2):
    for batch_idx, (images, labels) in enumerate(dataloader):
        # images: (32, 1, 28, 28) - 32张图像，每张1通道28x28
        # labels: (32,) - 32个标签
        print(f"Epoch {epoch}, Batch {batch_idx}: images={images.shape}, labels={labels.shape}")
        if batch_idx >= 2:
            break
```

### 实际应用：从文件加载数据

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
from PIL import Image
import os

class ImageFolderDataset(Dataset):
    """
    图像文件夹数据集
    假设目录结构:
        data/
            class1/
                img1.jpg
                img2.jpg
            class2/
                img1.jpg
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # 收集所有图像路径和标签
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append((
                            os.path.join(class_dir, img_name),
                            self.class_to_idx[class_name]
                        ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # 加载图像
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# 定义数据变换
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),  # 转换为张量，自动归一化到[0,1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# 创建数据集
train_dataset = ImageFolderDataset('data/train', transform=train_transform)
val_dataset = ImageFolderDataset('data/val', transform=val_transform)

# 创建DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

print(f"训练集: {len(train_dataset)} 样本, {len(train_loader)} 批次")
print(f"验证集: {len(val_dataset)} 样本, {len(val_loader)} 批次")
```

---

## 优化器

### 常用优化器

本节代码演示了PyTorch中常用的优化器及其使用流程，是深度学习训练的核心组件。

**代码讲解：**

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 创建模型和损失
model = nn.Linear(10, 2)  # 简单线性模型：10维输入，2维输出
criterion = nn.CrossEntropyLoss()  # 交叉熵损失，多分类任务常用

# 1. SGD (随机梯度下降) - 经典优化器
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)  # momentum加速收敛

# 2. Adam (自适应矩估计) - 最常用的优化器
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 自适应学习率，收敛快

# 3. AdamW (带权重衰减的Adam) - 大模型训练推荐
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)  # weight_decay是正则化

# 4. AdamW with warmup - 结合warmup效果更好
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# 优化器使用流程 - 标准三步循环
for epoch in range(10):
    for batch_data, batch_labels in dataloader:
        # 1. 前向传播
        outputs = model(batch_data)  # 计算模型预测
        loss = criterion(outputs, batch_labels)  # 计算损失

        # 2. 反向传播
        optimizer.zero_grad()  # 清除上一步的梯度 - 必须先清零
        loss.backward()  # 反向传播计算梯度

        # 3. 更新参数
        optimizer.step()  # 根据梯度更新参数
```

### 学习率调度

本节代码演示了PyTorch中的学习率调度策略，用于控制训练过程中的学习率变化。

**代码讲解：**

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, OneCycleLR

# 创建调度器
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)  # 每30个epoch降低学习率为原来的10%

# 或者使用其他调度器
# CosineAnnealingLR: 余弦退火 - 平滑降低学习率
scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)  # 50个epoch内余弦退火到最小值

# OneCycleLR: 单周期学习率 - 训练效果通常最好
scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-3,  # 最大学习率
    epochs=10,  # 总epoch数
    steps_per_epoch=len(train_loader),  # 每个epoch的步数
    pct_start=0.1,  # 前10%用于warmup
    anneal_strategy='cos'  # 余弦退火策略
)

# 训练循环中使用
for epoch in range(num_epochs):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        # OneCycleLR在每个batch后调用 - 需要step()频率较高
        scheduler.step()

# 或在每个epoch后调用 - StepLR和CosineAnnealingLR使用方式
for epoch in range(num_epochs):
    train_one_epoch()
    validate()
    scheduler.step()  # 其他调度器在epoch后调用一次即可
```

### 完整优化器配置示例

```python
def create_optimizer(model, config):
    """创建优化器"""

    # 分离参数：需要权重衰减和不需要权重衰减的
    no_decay = ['bias', 'LayerNorm.weight', 'layernorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters()
                      if not any(nd in n for nd in no_decay)],
            'weight_decay': config['weight_decay'],
        },
        {
            'params': [p for n, p in model.named_parameters()
                      if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
        },
    ]

    if config['optimizer'] == 'adamw':
        return optim.AdamW(
            optimizer_grouped_parameters,
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif config['optimizer'] == 'adam':
        return optim.Adam(
            optimizer_grouped_parameters,
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif config['optimizer'] == 'sgd':
        return optim.SGD(
            optimizer_grouped_parameters,
            lr=config['learning_rate'],
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer: {config['optimizer']}")
```

---

## 完整训练流程

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class Trainer:
    """完整的训练器类"""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 移动模型到设备
        self.model = self.model.to(self.device)

        # 创建优化器
        self.optimizer = self.create_optimizer()

        # 创建学习率调度器
        self.scheduler = self.create_scheduler()

        # 损失函数
        self.criterion = nn.CrossEntropyLoss()

    def create_optimizer(self):
        """创建优化器"""
        return optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 0.01)
        )

    def create_scheduler(self):
        """创建学习率调度器"""
        return optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config['learning_rate'] * 10,
            epochs=self.config['epochs'],
            steps_per_epoch=len(self.train_loader)
        )

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        return total_loss / len(self.train_loader), 100. * correct / total

    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)

                total_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        return total_loss / len(self.val_loader), 100. * correct / total

    def train(self, train_loader, val_loader):
        """完整训练流程"""
        self.train_loader = train_loader
        self.val_loader = val_loader

        best_acc = 0
        for epoch in range(self.config['epochs']):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            current_lr = self.optimizer.param_groups[0]['lr']

            print(f"Epoch {epoch+1}/{self.config['epochs']} | "
                  f"LR: {current_lr:.6f} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                self.save_checkpoint('best_model.pt', is_best=True)

            # 定期保存
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt')

        print(f"训练完成！最佳验证准确率: {best_acc:.2f}%")

    def save_checkpoint(self, path, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.config['epochs'],
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        torch.save(checkpoint, path)
        if is_best:
            torch.save(checkpoint, 'best_model.pt')

    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint.get('epoch', 0)


# 使用示例
if __name__ == '__main__':
    # 准备数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('data', train=True, download=True, transform=transform)
    val_dataset = datasets.MNIST('data', train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1000)

    # 简单模型
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 10)
    )

    # 配置
    config = {
        'learning_rate': 0.001,
        'weight_decay': 0.01,
        'epochs': 10,
    }

    # 训练
    trainer = Trainer(model, config)
    trainer.train(train_loader, val_loader)
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第二章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 张量 (Tensor)                                                  │
│      ├─ PyTorch的核心数据结构                                       │
│      ├─ 支持CPU和GPU计算                                            │
│      └─ 自动追踪计算图                                               │
│                                                                     │
│   2. 自动微分 (autograd)                                            │
│      ├─ 动态计算图                                                  │
│      ├─ requires_grad追踪梯度                                       │
│      └─ backward()反向传播                                          │
│                                                                     │
│   3. 神经网络模块 (nn.Module)                                       │
│      ├─ 封装层和参数                                                │
│      ├─ forward()定义前向传播                                       │
│      └─ GPU移动、参数保存加载                                       │
│                                                                     │
│   4. 数据处理                                                       │
│      ├─ Dataset: 定义数据加载接口                                   │
│      └─ DataLoader: 批量、并行数据加载                              │
│                                                                     │
│   5. 优化器                                                         │
│      ├─ SGD, Adam, AdamW                                           │
│      ├─ 学习率调度                                                  │
│      └─ 梯度裁剪                                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 练习题

### 练习1：实现自定义层

```python
# 题目：实现一个自定义的注意力池化层
# 提示：Attention Pooling = Σ(softmax(scores) * values)

class AttentionPool(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.Linear(input_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, hidden)
        # 输出: (batch, hidden)
        scores = self.attention(x)  # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)  # (batch, seq_len, 1)
        return (weights * x).sum(dim=1)  # (batch, hidden)
```

### 练习2：实现梯度裁剪

```python
# 题目：实现梯度裁剪，确保梯度不超过阈值
def clip_gradients(model, max_norm=1.0):
    """裁剪模型参数的梯度"""
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
```

### 练习3：构建残差网络Block

```python
# 题目：实现ResNet的基本Block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)  # 残差连接
        return out
```

---

## 下章预告

在下一章中，我们将学习 **深度学习核心概念**，包括：

- CNN卷积神经网络
- RNN/LSTM循环神经网络
- 正则化技术
- 优化器进阶

---

**章节完成！🎉**
