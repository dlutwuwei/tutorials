# 大模型推理工程师 - 三个月培训计划

> 目标：零基础入门，学完可面试初级/中级大模型推理工程师岗位

---

## 📋 目录

1. [学习路线图总览](#学习路线图总览)
2. [第一阶段：Python进阶与深度学习基础（第1-4周）](#第一阶段python进阶与深度学习基础)
3. [第二阶段：大模型核心原理（第5-8周）](#第二阶段大模型核心原理)
4. [第三阶段：推理框架与部署实践（第9-12周）](#第三阶段推理框架与部署实践)
5. [实践项目汇总](#实践项目汇总)
6. [面试准备指南](#面试准备指南)
7. [推荐资源清单](#推荐资源清单)

---

## 学习路线图总览

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           大模型推理工程师学习路线                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  第一阶段 (W1-W4)        第二阶段 (W5-W8)          第三阶段 (W9-W12)         │
│  ┌─────────────┐        ┌─────────────┐          ┌─────────────┐            │
│  │ Python进阶  │   →    │ Transformer │    →    │ 推理框架    │            │
│  │ PyTorch     │        │ 原理深度解析│          │ vLLM/TGI    │            │
│  │ 深度学习基础│        │ Attention   │          │ TensorRT    │            │
│  └─────────────┘        └─────────────┘          └─────────────┘            │
│        ↓                      ↓                        ↓                    │
│  ✅ 能手写神经网络      ✅ 理解大模型原理          ✅ 独立部署推理服务          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │                        贯穿全程                                    │        │
│  │  📝 每日代码练习  |  🧪 每周项目  |  📚 论文阅读  |  🎯 面试准备   │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 第一阶段：Python进阶与深度学习基础

**目标**：巩固Python编程能力，掌握PyTorch深度学习框架，为后续学习大模型打下基础

### 第1周：Python进阶与开发环境

#### 学习目标
- 熟练使用Python高级特性
- 搭建完善的深度学习开发环境
- 掌握Git版本控制

#### 每日任务

| 日期 | 上午 (2-3h) | 下午 (2-3h) | 晚间 (1-2h) |
|------|-----------|------------|------------|
| Day1 | Python装饰器深入 | 上下文管理器 | 练习题完成 |
| Day2 | 迭代器与生成器 | 协程与异步编程基础 | 异步编程练习 |
| Day3 | typing类型提示 | 常用设计模式 | 代码重构实践 |
| Day4 | Conda/Docker环境管理 | GPU驱动与CUDA安装 | 环境验证 |
| Day5 | Git进阶操作 | GitHub协作流程 | 完成Git项目 |
| Day6 | Jupyter/VSCode技巧 | 配置优化 | 整理笔记 |
| Day7 | **休息 + 回顾本周内容** | - | - |

#### 核心知识点

```python
# 1. 装饰器深入
from functools import wraps
import time

def timing_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.4f}s")
        return result
    return wrapper

# 2. 异步编程
import asyncio

async def fetch_data(url: str) -> dict:
    async with asyncio.timeout(10):
        response = await asyncio.create_subprocess_exec(
            'curl', '-s', url,
            stdout=asyncio.subprocess.PIPE
        )
        stdout, _ = await response.communicate()
        return {"url": url, "data": stdout.decode()}

# 3. 类型提示
from typing import TypeVar, Generic, Protocol, Union

T = TypeVar('T')

class DataLoader(Protocol[T]):
    def __getitem__(self, idx: int) -> T: ...
    def __len__(self) -> int: ...
```

#### 实践任务
1. 搭建Docker深度学习环境（CUDA + PyTorch）
2. 完成一个Git项目：提交5个以上有意义的commit

---

### 第2周：PyTorch核心机制

#### 学习目标
- 深入理解PyTorch计算图与自动微分
- 掌握神经网络模块化构建
- 熟练使用GPU进行计算

#### 核心知识点

```python
import torch
from torch import nn, Tensor

# 1. 计算图与自动微分
x = torch.randn(3, 4, requires_grad=True)
y = x.pow(2).sum()
y.backward()  # 自动计算梯度
print(x.grad)

# 2. 自定义Module
class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 3. GPU操作
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MLP(784, 256, 10).to(device)
x = torch.randn(32, 784).to(device)
output = model(x)
```

#### 实践任务
1. 从零实现一个ResNet-18（可参考简化版本）
2. 在CIFAR-10数据集上训练并达到85%以上准确率
3. 探究不同优化器（SGD/Adam/AdamW）的效果差异

---

### 第3周：深度学习核心概念

#### 学习目标
- 理解卷积神经网络（CNN）
- 掌握循环神经网络（RNN/LSTM/GRU）
- 理解正则化与优化技术

#### 知识点速览

```
┌────────────────────────────────────────────────────────────┐
│                    深度学习核心概念                          │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  模型正则化:                                                 │
│  ├── Dropout (防止过拟合)                                    │
│  ├── L1/L2正则化                                            │
│  ├── Batch Normalization                                    │
│  └── Label Smoothing                                        │
│                                                            │
│  优化器原理:                                                 │
│  ├── SGD + Momentum                                        │
│  ├── Adam (自适应学习率)                                     │
│  └── AdamW (带权重衰减的Adam)                                │
│                                                            │
│  学习率调度:                                                 │
│  ├── StepLR / CosineAnnealing                              │
│  ├── Warmup策略                                             │
│  └── OneCycleLR                                             │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

#### 实践任务
1. 实现一个图像分类器（使用任意CNN架构）
2. 实现一个文本分类器（使用LSTM）
3. 对比不同正则化策略的效果

---

### 第4周：神经网络训练技巧与调试

#### 学习目标
- 掌握训练过程中的调试技巧
- 理解模型评估与验证
- 学会使用wandb/tensorboard等工具

#### 核心技能

```python
# 1. 学习率查找器
def find_lr(model, train_loader, optimizer_cls, init_value=1e-8, final_value=10.0):
    """Leaning Rate Finder实现"""
    import copy
    model = copy.deepcopy(model)
    optimizer = optimizer_cls(model.parameters(), lr=init_value)
    iterations = len(train_loader)
    factor = (final_value / init_value) ** (1 / iterations)
    lrs = []
    losses = []
    
    for i, (data, target) in enumerate(train_loader):
        loss = nn.functional.cross_entropy(model(data), target)
        losses.append(loss.item())
        lrs.append(optimizer.param_groups[0]['lr'])
        
        loss.backward()
        optimizer.step()
        optimizer.param_groups[0]['lr'] *= factor
        optimizer.zero_grad()
    
    return lrs, losses

# 2. 早停机制
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop
```

#### 阶段实践项目
> **项目1：完成一个完整的图像分类训练流程**
> - 数据增强策略实现
> - 训练/验证/测试流程
> - 模型保存与加载
> - 使用tensorboard可视化训练过程

---

## 第二阶段：大模型核心原理

**目标**：深入理解Transformer架构与大模型核心技术原理

### 第5周：Transformer架构详解

#### 学习目标
- 从零理解Self-Attention机制
- 掌握Transformer编码器与解码器
- 理解位置编码的作用

#### 核心代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    """Multi-Head Self-Attention实现"""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # QKV投影
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        
        # QKV计算
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, D]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 注意力分数
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf')) if mask is not None else attn_scores
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # 输出
        attn_output = torch.matmul(attn_probs, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        
        return self.out_proj(attn_output)


class TransformerBlock(nn.Module):
    """Transformer Block = Self-Attention + FeedForward + LayerNorm"""
    
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = SelfAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        # Pre-LN 结构（更稳定）
        x = x + self.attention(self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x
```

#### 位置编码实现

```python
class PositionalEncoding(nn.Module):
    """正弦位置编码 - Transformer原始论文实现"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # 不参与梯度计算
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class RoPE(nn.Module):
    """旋转位置编码 (Rotary Position Embedding) - Llama使用"""
    
    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :x.size(-1)//2]
        x2 = x[..., x.size(-1)//2:]
        return torch.cat([-x2, x1], dim=-1)
    
    @staticmethod
    def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        q_embed = (q * cos) + (RoPE.rotate_half(q) * sin)
        k_embed = (k * cos) + (RoPE.rotate_half(k) * sin)
        return q_embed, k_embed
```

#### 论文阅读
- **必读**: Attention Is All You Need (Transformer原始论文)
- **推荐**: Layer Normalization (深入理解Pre-LN vs Post-LN)

---

### 第6周：大语言模型核心概念

#### 学习目标
- 理解Causal LM vs Encoder-only vs Encoder-Decoder
- 掌握Language Model预训练目标
- 理解Scaling Law基础概念

#### 模型架构对比

```
┌─────────────────────────────────────────────────────────────────────┐
│                        模型架构对比                                   │
├───────────────┬───────────────┬───────────────┬─────────────────────┤
│    架构类型    │    代表模型    │    任务特点    │    适用场景          │
├───────────────┼───────────────┼───────────────┼─────────────────────┤
│ Encoder-only  │ BERT, RoBERTa │ 双向上下文     │ 文本分类, NER       │
│               │               │ 掩码语言模型   │ 句子嵌入            │
├───────────────┼───────────────┼───────────────┼─────────────────────┤
│ Decoder-only  │ GPT, LLaMA    │ 单向(因果)     │ 文本生成            │
│   (Causal LM) │ Mistral       │ 自回归生成     │ 对话, 代码生成      │
├───────────────┼───────────────┼───────────────┼─────────────────────┤
│ Encoder-      │ T5, BART      │ 编码器+解码器  │ 翻译, 摘要          │
│   Decoder     │               │ Seq2Seq       │ 问答, 文本生成      │
└───────────────┴───────────────┴───────────────┴─────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        预训练目标对比                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  MLM (Masked Language Model):                                       │
│    Input: "The cat [MASK] on the mat"                               │
│    Target: 预测 [MASK] -> "sat"                                      │
│                                                                     │
│  CLM (Causal Language Model):                                       │
│    Input: "The cat sat"                                              │
│    Target: 预测 next token (自回归)                                  │
│    P(续写|"The cat sat") → "on" → "the" → "mat"                      │
│                                                                     │
│  Prefix LM:                                                         │
│    Input: "[User]Hello[Agent]Hi[User]How are you"                   │
│    Target: 预测 [Agent] 部分的token (双向+单向混合)                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### KV Cache原理

```python
class KVCache:
    """KV Cache实现 - 推理加速核心技术"""
    
    def __init__(self, max_batch_size: int, max_seq_len: int, num_heads: int, head_dim: int):
        self.k_cache = torch.zeros(max_batch_size, num_heads, max_seq_len, head_dim)
        self.v_cache = torch.zeros(max_batch_size, num_heads, max_seq_len, head_dim)
        self.seq_len = 0
    
    def update(self, k: torch.Tensor, v: torch.Tensor, batch_idx: int = 0):
        """更新KV缓存"""
        start = self.seq_len
        end = start + k.size(2)
        self.k_cache[batch_idx, :, start:end] = k.squeeze(0)
        self.v_cache[batch_idx, :, start:end] = v.squeeze(0)
        self.seq_len = end
        return self.k_cache[batch_idx, :, :end], self.v_cache[batch_idx, :, :end]
```

---

### 第7周：主流大模型架构深入

#### 学习目标
- 理解LLaMA/Mistral/GPT等模型架构
- 掌握Grouped Query Attention (GQA)
- 理解SwiGLU/RoPE等核心组件

#### LLaMA架构详解

```python
class LLaMAMLP(nn.Module):
    """LLaMA使用的SwiGLU激活函数"""
    
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()  # Sigmoid Linear Unit
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(gate) * up
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention (GQA) - LLaMA2/Mistral使用"""
    
    def __init__(self, embed_dim: int, num_heads: int, num_kv_heads: int, dropout: float = 0.1):
        super().__init__()
        assert num_heads % num_kv_heads == 0
        
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        
        # KV头数远小于Q头数，节省显存
        self.q_proj = nn.Linear(embed_dim, num_heads * head_dim)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * head_dim)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * head_dim)
        self.o_proj = nn.Linear(num_heads * head_dim, embed_dim)
```

#### 模型参数规模对比

| 模型 | 参数量 | 上下文长度 | 特殊技术 |
|------|--------|-----------|---------|
| LLaMA-7B | 7B | 2048 | - |
| LLaMA2-13B | 13B | 4096 | - |
| LLaMA3-8B | 8B | 8192 | GQA, RoPE |
| Mistral-7B | 7B | 8192 | GQA, Sliding Window |
| Qwen2-7B | 7B | 128K | GQA, RoPE |
| DeepSeek-V2 | 236B | 128K | MoE, MLA |

---

### 第8周：量化技术基础

#### 学习目标
- 理解FP16/BF16/INT8/INT4量化原理
- 掌握动态量化与静态量化
- 了解GPTQ/BNB量化方法

#### 量化基础

```
┌─────────────────────────────────────────────────────────────────────┐
│                        量化类型对比                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  精度格式对比:                                                        │
│                                                                     │
│  ┌─────────┬────────┬────────┬─────────────────────────────────┐   │
│  │ 格式    │ 位宽    │ 范围          │ 精度                    │   │
│  ├─────────┼────────┼────────┼─────────────────────────────────┤   │
│  │ FP32    │ 32bit  │ ±3.4e38    │ 7位有效数字              │   │
│  │ FP16    │ 16bit  │ ±65504      │ 3-4位有效数字            │   │
│  │ BF16    │ 16bit  │ ±3.4e38     │ 7位有效数字 (指数同FP32) │   │
│  │ INT8    │ 8bit   │ -128~127    │ 整数近似                 │   │
│  │ INT4    │ 4bit   │ -8~7        │ 极低精度                 │   │
│  └─────────┴────────┴────────┴─────────────────────────────────┘   │
│                                                                     │
│  量化方法:                                                           │
│  ├── 动态量化: 权重INT8，推理时动态转换                                │
│  ├── 静态量化: 离线校准统计量化参数                                    │
│  ├── QAT: Quantization-Aware Training                               │
│  └── PTQ: Post-Training Quantization                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### PyTorch量化实现

```python
import torch.quantization

# 1. 动态量化 (最简单，内存减半，速度提升)
model_dynamic = torch.quantization.quantize_dynamic(
    model, {nn.Linear, nn.LSTM}, dtype=torch.qint8
)

# 2. 静态量化 (需校准数据)
model_static = model.clone()
model_static.eval()
model_static.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model_static, inplace=True)

# 校准
with torch.no_grad():
    for data, _ in calibration_loader:
        model_static(data)

# 转换
model_int8 = torch.quantization.convert(model_static, inplace=True)

# 3. GPTQ量化示例框架
def gptq_quantize(weights: torch.Tensor, bits: int = 4):
    """GPTQ量化核心步骤"""
    from collections import defaultdict
    import numpy as np
    
    # 计算量化参数
    scale = weights.abs().max() / (2**(bits-1) - 1)
    zeros = torch.round(-weights.min() / scale).to(torch.int8)
    
    # 量化
    q_weights = torch.round(weights / scale).clamp(-2**(bits-1), 2**(bits-1)-1).to(torch.int8)
    
    return q_weights, scale, zeros
```

#### 阶段实践项目
> **项目2：从零实现一个Mini Transformer**
> - 实现完整的Transformer编码器
> - 在WikiText-2数据集上训练语言模型
> - 计算困惑度(Perplexity)评估模型

---

## 第三阶段：推理框架与部署实践

**目标**：掌握主流推理框架，完成实际部署项目

### 第9周：vLLM推理框架

#### 学习目标
- 熟练使用vLLM进行推理
- 理解PagedAttention原理
- 掌握vLLM服务化部署

#### vLLM核心使用

```python
# 1. 基本推理
from vllm import LLM, SamplingParams

# 初始化模型
llm = LLM(
    model="meta-llama/Llama-2-7b-chat-hf",
    tensor_parallel_size=2,  # 多GPU并行
    gpu_memory_utilization=0.9,
    trust_remote_code=True
)

# 采样参数
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=512,
    stop=["<|endoftext|>"]
)

# 推理
outputs = llm.generate(["What is the capital of France?", "Explain quantum computing"], sampling_params)
for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}")
    print(f"Tokens: {len(output.outputs[0].token_ids)}")

# 2. OpenAI兼容API服务
# vllm serve meta-llama/Llama-2-7b-chat-hf --dtype half --port 8000

# 3. API调用
import openai

client = openai.OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-chat-hf",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

#### PagedAttention原理

```
┌─────────────────────────────────────────────────────────────────────┐
│                      PagedAttention 原理                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  问题: 传统KV Cache是连续内存，显存碎片化严重                           │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────┐       │
│  │  传统方式 (连续分配):                                     │       │
│  │  ┌──────────────────────────────────────────────┐       │       │
│  │  │ KV Cache Block 1 (prefill)    │ Block 2     │       │       │
│  │  │ (完整分配，可能浪费)            │             │       │       │
│  │  └──────────────────────────────────────────────┘       │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────┐       │
│  │  Paged方式 (虚拟内存页):                                 │       │
│  │  ┌────┬────┬────┬────┬────┬────┬────┬────┐              │       │
│  │  │ P1 │ P2 │ P3 │ P4 │ P5 │ P6 │ P7 │ P8 │              │       │
│  │  └──┬─┴────┴────┴────┴────┴────┴────┴────┘              │       │
│  │     │                                                      │       │
│  │     ↓                                                      │       │
│  │  Block 1: [P1, P2]  Block 2: [P3, P4, P5]                  │       │
│  │  Block 3: [P6, P7]  Block 4: [P8]                          │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                     │
│  优势:                                                              │
│  ✅ 显存利用率 > 90%                                                │
│  ✅ 支持更大的上下文长度 (可达百万token)                              │
│  ✅ 支持prefix caching共享前缀                                      │
│  ✅ 支持 speculative decoding                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 第10周：TensorRT与ONNX部署

#### 学习目标
- 掌握TensorRT优化流程
- 学会ONNX模型转换与优化
- 完成端到端推理服务部署

#### TensorRT工作流程

```python
# 1. PyTorch -> ONNX
import torch.onnx

model = load_your_model()
model.eval()

# 导出ONNX
input_ids = torch.randint(0, 32000, (1, 512))
torch.onnx.export(
    model,
    input_ids,
    "model.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq_len"},
        "logits": {0: "batch", 1: "seq_len"}
    },
    opset_version=17
)

# 2. ONNX -> TensorRT
# 使用trtexec命令行工具
# trtexec --onnx=model.onnx --saveEngine=model.plan --fp16

# 3. TensorRT Python API
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

with open("model.onnx", "rb") as f:
    parser.parse(f.read())

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
config.set_flag(trt.BuilderFlag.FP16)

engine = builder.build_serialized_network(network, config)

# 4. TensorRT推理
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine)
context = engine.create_execution_context()

# 分配GPU内存
d_input = cuda.mem_alloc(input.nbytes)
d_output = cuda.mem_alloc(output.nbytes)

stream = cuda.Stream()
context.execute_async_v3(
    bindings=[int(d_input), int(d_output)],
    stream_handle=stream.handle
)
```

#### ONNX Runtime优化

```python
import onnxruntime as ort

# 创建优化会话
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.intra_op_num_threads = 8
sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

# GPU推理
providers = [
    ('CUDAExecutionProvider', {
        'device_id': 0,
        'cudnn_conv_algo_search': 'DEFAULT',
        'arena_extend_strategy': 'kNextPowerOfTwo'
    }),
    'CPUExecutionProvider'
]

session = ort.InferenceSession(
    "model.onnx",
    sess_options,
    providers=providers
)

# 推理
result = session.run(None, {"input_ids": input_ids.numpy()})
```

---

### 第11周：推理服务化与工程实践

#### 学习目标
- 掌握RESTful API设计
- 学会使用FastAPI构建推理服务
- 理解流式输出实现

#### FastAPI推理服务

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Iterator
import asyncio
import uvicorn

app = FastAPI(title="LLM Inference API")

class ChatRequest(BaseModel):
    messages: List[dict] = Field(
        ...,
        example=[{"role": "user", "content": "Hello!"}]
    )
    model: str = "meta-llama/Llama-2-7b-chat-hf"
    temperature: float = 0.7
    max_tokens: int = 512
    stream: bool = False

class ChatResponse(BaseModel):
    model: str
    choices: List[dict]
    usage: dict

# 全局模型实例
llm = None

@app.on_event("startup")
async def load_model():
    global llm
    from vllm import LLM
    llm = LLM(model="meta-llama/Llama-2-7b-chat-hf")

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """Chat completion endpoint - OpenAI compatible"""
    if request.stream:
        return StreamingResponse(
            generate_stream(request),
            media_type="text/event-stream"
        )
    
    # 非流式响应
    prompt = format_messages(request.messages)
    outputs = llm.generate([prompt], SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens
    ))
    
    return ChatResponse(
        model=request.model,
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": outputs[0].outputs[0].text},
            "finish_reason": "stop"
        }],
        usage={
            "prompt_tokens": len(outputs[0].prompt_token_ids),
            "completion_tokens": len(outputs[0].outputs[0].token_ids),
            "total_tokens": len(outputs[0].prompt_token_ids) + len(outputs[0].outputs[0].token_ids)
        }
    )

async def generate_stream(request: ChatRequest) -> Iterator[str]:
    """流式输出实现"""
    from vllm import SamplingParams
    
    prompt = format_messages(request.messages)
    generator = llm.generate([prompt], SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        stream=True
    ))
    
    for output in generator:
        delta = output.outputs[0].text
        chunk = f'data: {{"choices":[{{"delta":{{"content":"{delta}"}}}}]}}\n\n'
        yield chunk
        await asyncio.sleep(0.01)
    
    yield "data: [DONE]\n\n"

def format_messages(messages: List[dict]) -> str:
    """将消息列表转换为prompt"""
    # 简化实现
    return "\n".join([f"{m['role']}: {m['content']}" for m in messages])

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

#### Docker部署配置

```dockerfile
# Dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

WORKDIR /app

# 安装Python依赖
COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

# 复制模型和代码
COPY app/ ./app/
COPY models/ ./models/

# 环境变量
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/llama-2-7b

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  llm-inference:
    build: .
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - MODEL_PATH=/app/models/llama-2-7b
    volumes:
      - ./models:/app/models
    shm_size: '16gb'  # 重要：共享内存配置
```

---

### 第12周：性能优化与监控

#### 学习目标
- 掌握推理性能指标与优化
- 学会使用Prometheus/Grafana监控
- 完成完整项目总结

#### 性能指标与分析

```python
import time
import torch
from contextlib import contextmanager

@contextmanager
def timer(name: str = "Operation"):
    """简单计时器"""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"{name}: {elapsed*1000:.2f}ms")

class PerformanceMonitor:
    """推理性能监控"""
    
    def __init__(self):
        self.metrics = {
            "prefill_time": [],
            "decode_time": [],
            "total_time": [],
            "memory_used": [],
            "throughput": []
        }
    
    def record(self, prefill_ms: float, decode_ms: float, 
               total_ms: float, memory_mb: float, num_tokens: int):
        self.metrics["prefill_time"].append(prefill_ms)
        self.metrics["decode_time"].append(decode_ms)
        self.metrics["total_time"].append(total_ms)
        self.metrics["memory_used"].append(memory_mb)
        self.metrics["throughput"].append(num_tokens / (total_ms/1000))
    
    def get_summary(self) -> dict:
        return {
            "avg_prefill_time": sum(self.metrics["prefill_time"]) / len(self.metrics["prefill_time"]),
            "avg_decode_time": sum(self.metrics["decode_time"]) / len(self.metrics["decode_time"]),
            "avg_throughput_tokens_per_sec": sum(self.metrics["throughput"]) / len(self.metrics["throughput"]),
            "peak_memory_mb": max(self.metrics["memory_used"])
        }

# 使用示例
monitor = PerformanceMonitor()

for batch in test_batches:
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    output = model.generate(batch)
    
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    monitor.record(
        prefill_ms=5.2,
        decode_ms=(end-start-0.005)*1000,
        total_ms=(end-start)*1000,
        memory_mb=torch.cuda.max_memory_allocated() / 1024**2,
        num_tokens=output.shape[1]
    )
```

#### 常见优化技术总结

```
┌─────────────────────────────────────────────────────────────────────┐
│                      大模型推理优化技术                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    计算优化                                   │   │
│  ├─────────────────────────────────────────────────────────────┤   │
│  │ • Flash Attention (IO感知的注意力计算)                       │   │
│  │ • 算子融合 (Kernel Fusion)                                   │   │
│  │ • 混合精度推理 (FP16/BF16/INT8)                              │   │
│  │ • CUDA Graphs (减少kernel launch开销)                        │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    内存优化                                   │   │
│  ├─────────────────────────────────────────────────────────────┤   │
│  │ • KV Cache管理 (PagedAttention)                              │   │
│  │ • 量化压缩 (INT8/INT4)                                       │   │
│  │ • 模型并行 (Tensor Parallelism)                              │   │
│  │ • 梯度检查点 (Activation Checkpointing)                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    服务优化                                   │   │
│  ├─────────────────────────────────────────────────────────────┤   │
│  │ • Continuous Batching                                       │   │
│  │ • Prefix Caching                                            │   │
│  │ • Speculative Decoding                                      │   │
│  │ • 请求调度优化                                               │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 阶段实践项目
> **项目3：构建完整的LLM推理服务**
> - 使用vLLM部署LLaMA或其他开源模型
> - 构建FastAPI推理服务
> - 实现流式输出
> - Docker容器化部署
> - 性能基准测试

---

## 实践项目汇总

### 项目1：深度学习训练框架（Week 1-4）
```
目标：实现一个类似PyTorch的训练框架
要求：
□ 实现自动微分引擎
□ 实现常见层（Linear, Conv2d, LSTM等）
□ 实现优化器（SGD, Adam）
□ 在MNIST/CIFAR上训练分类模型
```

### 项目2：Mini Transformer（Week 5-8）
```
目标：从零实现一个小型Transformer
要求：
□ 实现Self-Attention
□ 实现位置编码（Sinusoidal + RoPE）
□ 实现Language Model训练
□ 计算并优化Perplexity
```

### 项目3：LLM推理服务部署（Week 9-12）
```
目标：构建完整的推理服务
要求：
□ 使用vLLM部署模型
□ FastAPI实现推理API
□ 支持流式输出
□ Docker容器化
□ 性能基准测试
□ Prometheus + Grafana监控
```

---

## 面试准备指南

### 核心技术问题

#### 1. Transformer相关
```
Q: Self-Attention的计算复杂度是多少？如何优化？
A: O(n²d)，可通过Flash Attention优化

Q: 为什么Transformer使用LayerNorm而不是BatchNorm？
A: BatchNorm对batch维度敏感，不适合变长序列

Q: RoPE相比绝对位置编码的优势？
A: 具有相对位置信息，可外推到更长序列
```

#### 2. 推理优化相关
```
Q: 什么是KV Cache？为什么重要？
A: 缓存已计算的K和V，避免重复计算，自回归生成必备

Q: PagedAttention解决了什么问题？
A: 显存碎片化，提高显存利用率，支持更长上下文

Q: 量化后模型精度损失如何评估？
A: 使用困惑度、任务指标（如问答准确率）对比
```

#### 3. 工程实践相关
```
Q: 如何排查推理服务延迟高的问题？
A: Profiling分析，GPU利用率、内存带宽、kernel融合等

Q: 多GPU推理如何做？
A: Tensor Parallelism或Pipeline Parallelism

Q: 如何处理变长输入？
A: Padding + Attention Mask，或Flash Attention原生支持
```

### 面试常见项目问题

```markdown
1. "请介绍一下你做的推理优化项目"
   - 项目背景与目标
   - 具体做了哪些优化
   - 优化效果（延迟、吞吐、显存）
   - 遇到的挑战与解决方案

2. "vLLM的PagedAttention原理是什么"
   - 传统KV Cache的问题
   - 虚拟内存思想
   - Block级管理
   - 显存利用率提升

3. "如何将一个10B模型部署到单卡A100(80G)"
   - 量化方案选择（INT8/INT4）
   - 显存估算
   - 实际部署步骤
   - 性能调优

4. "LoRA微调后如何部署"
   - 合并权重
   - 量化处理
   - 推理服务配置
```

### 模拟面试问题

| 序号 | 问题 | 考察点 | 参考时长 |
|------|------|--------|---------|
| 1 | 解释Self-Attention的计算过程 | 核心原理 | 3-5min |
| 2 | Transformer中为什么要用LayerNorm？ | 深度学习基础 | 2-3min |
| 3 | 什么是KV Cache？如何实现？ | 推理优化 | 5min |
| 4 | 介绍你做过的推理优化项目 | 项目经验 | 5-10min |
| 5 | 如何将70B模型部署到4卡A100？ | 工程能力 | 5min |
| 6 | 量化后如何保证模型精度？ | 算法理解 | 3-5min |

---

## 推荐资源清单

### 官方文档
- [PyTorch Documentation](https://pytorch.org/docs/)
- [vLLM Documentation](https://docs.venv.dev/)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

### 经典论文
```
必读:
1. Attention Is All You Need (Transformer)
2. GPT-3: Language Models are Few-Shot Learners
3. LLaMA: Open and Efficient Foundation Language Models
4. FlashAttention-2: Faster Attention with Better Parallelism
5. vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention

选读:
6. LoRA: Low-Rank Adaptation of Large Language Models
7. GPTQ: Post-Training Quantization for GPT
8. BNB: QLoRA: Efficient Finetuning of Quantized LLMs
9. RoPE: Rotary Position Embedding
10. Grouped Query Attention
```

### 在线课程
- CS224N: Natural Language Processing with Deep Learning
- Stanford CS329S: Machine Learning Systems Design
- Fast.ai Practical Deep Learning

### 开源项目参考
- [vLLM](https://github.com/vllm-project/vllm)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [Text Generation Inference](https://github.com/huggingface/text-generation-inference)
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- [DeepSpeed-Inference](https://github.com/microsoft/DeepSpeed)

### 社区与博客
- [Hugging Face Blog](https://huggingface.co/blog)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Lil'Log](https://lilianweng.github.io/)
- [Jay Alammar's Blog](https://jalammar.github.io/)

---

## 三个月学习建议

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         每日学习时间分配                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  工作日 (每天2-3小时):                                                   │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ 20:00-21:30  │ 新知识学习 (视频/文档/代码阅读)                    │   │
│  │ 21:30-22:00  │ 实践编码练习                                      │   │
│  │ 22:00-22:30  │ 复习/整理笔记                                     │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  周末 (每天4-6小时):                                                     │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ 上午 (2-3h)   │ 深度学习 + 项目实践                               │   │
│  │ 下午 (2-3h)   │ 论文阅读 / 面试题准备                             │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘

关键里程碑:
- Week 2: 能在PyTorch中实现自定义层和训练循环
- Week 4: 完成第一个完整训练项目
- Week 6: 能从零实现Transformer
- Week 8: 理解主流大模型架构差异
- Week 10: 熟练使用vLLM进行推理
- Week 12: 完成完整推理服务部署项目
```

---

## 结语

恭喜你完成三个月的大模型推理工程师培训！完成所有学习任务后，你应该具备：

- ✅ 扎实的深度学习基础
- ✅ 深入理解Transformer架构
- ✅ 掌握主流大模型原理
- ✅ 熟练使用推理框架（vLLM等）
- ✅ 完成实际部署项目经验
- ✅ 准备好应对初级/中级面试

**下一步建议**：
1. 完善项目作品集（GitHub）
2. 持续关注行业最新进展
3. 准备面试常见问题
4. 投递目标公司岗位

祝求职顺利！🚀
