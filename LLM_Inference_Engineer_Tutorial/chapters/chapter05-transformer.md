# 第五章：Transformer架构详解

> 本章目标：深入理解Transformer的核心机制，掌握Self-Attention的实现原理

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [Transformer概述](#transformer概述)
3. [Self-Attention详解](#self-attention详解)
   - [注意力机制原理](#注意力机制原理)
   - [从零实现Self-Attention](#从零实现self-attention)
   - [Multi-Head Attention](#multi-head-attention)
4. [位置编码](#位置编码)
   - [绝对位置编码](#绝对位置编码)
   - [旋转位置编码RoPE](#旋转位置编码rope)
   - [相对位置编码](#相对位置编码)
5. [Transformer块](#transformer块)
   - [编码器块](#编码器块)
   - [解码器块](#解码器块)
6. [从零实现Transformer](#从零实现transformer)
7. [Flash Attention](#flash-attention)
8. [本章小结](#本章小结)
9. [练习题](#练习题)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第五章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解Self-Attention的计算原理                                    │
│  ├─ 掌握Multi-Head Attention的设计                                  │
│  ├─ 理解各种位置编码的优缺点                                         │
│  └─ 理解Transformer编码器和解码器的结构                             │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够从零实现Self-Attention                                      │
│  ├─ 能够实现完整的Transformer                                       │
│  └─ 能够理解Flash Attention的优化原理                               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Transformer概述

### 为什么需要Transformer？

传统序列模型的问题：
- RNN/LSTM难以处理长序列（梯度消失/爆炸）
- 无法并行计算，训练速度慢
- 难以捕捉长距离依赖

Transformer的创新：
- 完全基于注意力机制
- 可以并行计算
- 能够直接建模任意距离的依赖关系

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Transformer架构总览                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│                        ┌───────────────────────┐                    │
│                        │     输入嵌入          │                    │
│                        │  + 位置编码           │                    │
│                        └───────────┬───────────┘                    │
│                                    │                                  │
│                    ┌───────────────┴───────────────┐                │
│                    │                               │                │
│                    ▼                               ▼                │
│            ┌───────────────┐               ┌───────────────┐        │
│            │   编码器 (N层) │               │   解码器 (N层) │        │
│            │               │               │               │        │
│            │  ┌─────────┐ │               │  ┌─────────┐ │        │
│            │  │ Self    │ │               │  │ Self    │ │        │
│            │  │ Attention│ │               │  │ Attention│ │        │
│            │  └─────────┘ │               │  └─────────┘ │        │
│            │       ↓      │               │       ↓      │        │
│            │  ┌─────────┐ │               │  ┌─────────┐ │        │
│            │  │ Cross   │ │               │  │ Cross   │ │        │
│            │  │ Attention│ │               │  │ Attention│ │        │
│            │  └─────────┘ │               │  └─────────┘ │        │
││       ↓      │               │       ↓      │        │
│            │  ┌─────────┐ │               │  ┌─────────┐ │        │
│            │  │   FFN   │ │               │  │   FFN   │ │        │
│            │  └─────────┘ │               │  └─────────┘ │        │
│            └───────────────┘               └───────────────┘        │
│                    │                               │                │
│                    └───────────────┬───────────────┘                │
│                                    ▼                                  │
│                        ┌───────────────────────┐                    │
│                        │     输出头            │                    │
│                        └───────────────────────┘                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Self-Attention详解

### 注意力机制原理

注意力机制的核心思想：**在处理序列时，应该"关注"哪些位置？**

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Self-Attention 原理                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   对于句子 "The cat sat on the mat because it was tired"            │
│                                                                     │
│   问题: "it" 指的是什么？                                          │
│                                                                     │
│   Self-Attention 让模型自动学习:                                     │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                                                              │  │
│   │   The ────────▶ │ ←─────── (低注意力)                        │  │
│   │   cat ────────▶ │ ←─────── (高注意力，it=cat)               │  │
│   │   sat ─────────▶ │ ←─────── (中等注意力)                     │  │
│   │   on ──────────▶ │ ←─────── (低注意力)                       │  │
│   │   the ─────────▶ │ ←─────── (低注意力)                       │  │
│   │   mat ─────────▶ │ ←─────── (低注意力)                       │  │
│   │   because ──────▶ │ ←─────── (低注意力)                       │  │
│   │   it ──────────▶ │ ←─────── (自身为0)                         │  │
│   │   was ─────────▶ │ ←─────── (低注意力)                       │  │
│   │   tired ────────▶ │ ←─────── (中等注意力)                     │  │
│   │                     │                                          │  │
│   │              Query "it"                                        │  │
│   │                                                              │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   注意力分数 = Query与所有Key的相似度                                │
│   输出 = 注意力权重 × Values 的加权和                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 从零实现Self-Attention

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    """
    缩放点积注意力 (Scaled Dot-Product Attention)
    
    这是Transformer中使用的基础注意力机制
    
    公式:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    
    其中:
        Q (Query): 当前token想要查询的内容
        K (Key): 每个token的"键"，用于被查询
        V (Value): 每个token的"值"，用于加权求和
    """
    
    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(dropout)
        
        # QKV投影（简化版本，QKV共享维度）
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: 输入张量 (batch, seq_len, embed_dim)
            mask: 注意力掩码 (batch, seq_len, seq_len) 或 (seq_len, seq_len)
                  1表示有效位置，0表示需要mask的位置
        
        Returns:
            output: 注意力输出 (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # 1. 计算QKV
        qkv = self.qkv(x)  # (batch, seq_len, 3*embed_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, embed_dim)
        qkv = qkv.permute(2, 0, 1, 3)  # (3, batch, seq_len, embed_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 2. 计算注意力分数
        # QK^T: (batch, seq_len, embed_dim) @ (batch, embed_dim, seq_len)
        #       = (batch, seq_len, seq_len)
        scale = math.sqrt(self.embed_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        
        # 3. 应用掩码（如果有）
        if mask is not None:
            # 将mask转换为合适的形状
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)  # (1, seq_len, seq_len)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch, 1, seq_len)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # 4. Softmax归一化
        attn_probs = F.softmax(attn_scores, dim=-1)  # (batch, seq_len, seq_len)
        attn_probs = self.dropout(attn_probs)
        
        # 5. 加权求和
        # attn_probs @ V: (batch, seq_len, seq_len) @ (batch, seq_len, embed_dim)
        #               = (batch, seq_len, embed_dim)
        output = torch.matmul(attn_probs, v)
        
        return output

# 简化的测试
def test_self_attention():
    """测试Self-Attention"""
    batch_size, seq_len, embed_dim = 2, 10, 64
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, embed_dim)
    
    # 创建注意力模块
    attention = SelfAttention(embed_dim)
    
    # 前向传播
    output = attention(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"参数数量: {sum(p.numel() for p in attention.parameters()):,}")

test_self_attention()
```

### Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    """
    多头注意力 (Multi-Head Attention)
    
    将Q、K、V分别投影到多个子空间，学习不同类型的依赖关系
    
    公式:
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
        
    其中:
        head_i = Attention(Q * W_Q_i, K * W_K_i, V * W_V_i)
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads  # 每个头的维度
        self.scale = math.sqrt(self.head_dim)
        
        # QKV投影
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # 输出投影
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor = None,
        value: torch.Tensor = None,
        mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query: (batch, q_len, embed_dim)
            key: (batch, k_len, embed_dim)，如果为None则等于query
            value: (batch, v_len, embed_dim)，如果为None则等于key
            mask: (q_len, k_len) 或 (batch, q_len, k_len)
            key_padding_mask: (batch, k_len)，True表示需要mask的位置
        
        Returns:
            output: (batch, q_len, embed_dim)
        """
        # 处理默认值
        if key is None:
            key = query
        if value is None:
            value = key
        
        batch_size, q_len, _ = query.shape
        k_len = key.shape[1]
        
        # 1. QKV投影
        q = self.q_proj(query)  # (batch, q_len, embed_dim)
        k = self.k_proj(key)    # (batch, k_len, embed_dim)
        v = self.v_proj(value)  # (batch, v_len, embed_dim)
        
        # 2. 分头: (batch, seq_len, embed_dim) -> (batch, num_heads, seq_len, head_dim)
        q = q.reshape(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 3. 计算注意力
        # q @ k^T: (batch, num_heads, q_len, head_dim) @ (batch, num_heads, head_dim, k_len)
        #         = (batch, num_heads, q_len, k_len)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # 应用padding mask
        if key_padding_mask is not None:
            # key_padding_mask: (batch, k_len) -> (batch, 1, 1, k_len)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))
        
        # 应用attention mask (因果掩码等)
        if mask is not None:
            if mask.dim() == 2:
                # (q_len, k_len) -> (1, 1, q_len, k_len)
                mask = mask.unsqueeze(0).unsqueeze(0)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # 4. 加权求和
        # attn_probs @ v: (batch, num_heads, q_len, k_len) @ (batch, num_heads, k_len, head_dim)
        #                = (batch, num_heads, q_len, head_dim)
        output = torch.matmul(attn_probs, v)
        
        # 5. 合并多头: (batch, num_heads, q_len, head_dim) -> (batch, q_len, embed_dim)
        output = output.transpose(1, 2).reshape(batch_size, q_len, self.embed_dim)
        
        # 6. 输出投影
        output = self.out_proj(output)
        
        return output

# 详细注释版本
class MultiHeadAttentionDetailed(nn.Module):
    """
    多头注意力 - 带详细注释的版本
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # 为什么要用多个头？
        # 不同的头可以学习不同的注意力模式：
        # - 有的头可能关注句法关系
        # - 有的头可能关注语义相似性
        # - 有的头可能关注位置关系
        
        # 每个头有独立的QKV投影
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        
        # 最终输出投影
        self.W_o = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将embed_dim维度分成num_heads个head_dim
        
        例如: (batch, seq, 512) with 8 heads -> (batch, 8, seq, 64)
        """
        batch_size, seq_len, _ = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
    
    def forward(self, query, key, value, mask=None):
        # 1. QKV投影
        q = self.split_heads(self.W_q(query))
        k = self.split_heads(self.W_k(key))
        v = self.split_heads(self.W_v(value))
        
        # 2. 注意力分数
        # 每个头独立计算注意力
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 3. 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 4. Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 5. 加权求和
        context = torch.matmul(attn_weights, v)
        
        # 6. 合并多头: (batch, num_heads, seq, head_dim) -> (batch, seq, embed_dim)
        context = context.transpose(1, 2).reshape(
            context.size(0), context.size(2), self.embed_dim
        )
        
        # 7. 最终投影
        output = self.W_o(context)
        
        return output
```

---

## 位置编码

### 绝对位置编码

```python
class PositionalEncoding(nn.Module):
    """
    绝对位置编码 - Transformer原始论文使用
    
    使用正弦和余弦函数编码位置信息
    
    公式:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    
    其中:
        pos: 位置 (0, 1, 2, ...)
        i: 维度索引 (0, 1, 2, ..., d/2-1)
        d: embedding维度
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        
        # 计算除数: 10000^(2i/d) = exp(log(10000) * 2i/d)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # 偶数维度用sin
        pe[:, 0::2] = torch.sin(position * div_term)
        # 奇数维度用cos
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加batch维度: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 注册为buffer（不参与梯度计算，但会随模型保存/加载）
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + positional encoding
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class LearnedPositionalEncoding(nn.Module):
    """
    可学习的位置编码
    
    每个位置有一个可学习的向量
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        # 可学习的位置嵌入
        self.position_embeddings = nn.Embedding(max_len, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + position embeddings
        """
        batch_size, seq_len, _ = x.size()
        
        # 创建位置索引 [0, 1, 2, ..., seq_len-1]
        position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # 获取位置嵌入并相加
        position_embeddings = self.position_embeddings(position_ids)
        return x + position_embeddings
```

### 旋转位置编码RoPE

```python
class RotaryPositionalEmbedding(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding, RoPE)
    
    用于LLaMA、Mistral等模型
    
    核心思想：通过旋转操作将位置信息编码到Query和Key中
    
    公式:
        RoPE(x_pos, d) = x_pos * cos(theta) + rotate(x_pos) * sin(theta)
    
    其中 rotate(x_pos) 会旋转一半的维度
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
    
    def forward(self, x: torch.Tensor, seq_len: int = None) -> tuple:
        """
        Args:
            x: (batch, num_heads, seq_len, head_dim)
        Returns:
            cos, sin: 用于旋转的三角函数
        """
        if seq_len is None:
            seq_len = x.size(2)
        
        # 计算位置: (seq_len)
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        
        # 外积得到频率矩阵: (seq_len, dim/2)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        
        # 合并实部和虚部: (seq_len, dim)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        # 计算cos和sin: (1, 1, seq_len, dim)
        cos = emb.cos()
        sin = emb.sin()
        
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    旋转一半的维度
    
    例如: [x1, x2, x3, x4, x5, x6] -> [-x4, -x5, -x6, x1, x2, x3]
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple:
    """
    应用旋转位置编码
    
    q, k: (batch, num_heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim)
    """
    # 扩展维度用于广播
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    # 应用旋转
    # RoPE(q) = q * cos + rotate(q) * sin
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed
```

### 相对位置编码

```python
class RelativePositionBias(nn.Module):
    """
    相对位置编码 - 用于T5等模型
    
    编码token之间的相对位置关系
    """
    
    def __init__(self, num_heads: int, max_distance: int = 128):
        super().__init__()
        self.num_heads = num_heads
        self.max_distance = max_distance
        
        # 相对位置偏置矩阵
        # 范围: [-max_distance, max_distance-1] -> [0, 2*max_distance-1]
        num_buckets = 2 * max_distance
        
        # 可学习的相对位置偏置
        self.relative_attention_bias = nn.Embedding(num_buckets, num_heads)
    
    def _relative_position_bucket(self, relative_position: torch.Tensor) -> torch.Tensor:
        """
        将相对位置映射到bucket索引
        
        使用对数桶来减少位置数：较近的位置用更细粒度的编码
        """
        relative_buckets = 0
        
        # 正向位置
        relative_buckets += (relative_position > 0).long() * self.num_buckets // 2
        
        # 负向位置（取绝对值后编码）
        relative_position = torch.abs(relative_position)
        
        # 使用log缩放将大距离映射到较少bucket
        max_exact = self.num_buckets // 2
        is_small = relative_position < max_exact
        
        # 对大距离使用log缩放
        relative_position_if_large = max_exact + (
            torch.log(relative_position.float() / max_exact) /
            math.log(self.max_distance / max_exact) *
            (self.num_buckets // 2 - max_exact)
        ).long()
        
        relative_buckets += torch.where(
            is_small,
            relative_position,
            relative_position_if_large
        )
        
        return relative_buckets
    
    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Returns:
            relative_position_bias: (num_heads, seq_len, seq_len)
        """
        # 计算相对位置索引
        # 从 -seq_len+1 到 seq_len-1
        position_ids = torch.arange(seq_len, device=device)
        relative_position = position_ids.unsqueeze(0) - position_ids.unsqueeze(1)  # (seq_len, seq_len)
        
        # 映射到bucket
        relative_buckets = self._relative_position_bucket(relative_position)
        
        # 获取偏置
        relative_position_bias = self.relative_attention_bias(relative_buckets)  # (seq_len, seq_len, num_heads)
        
        # 转置: (num_heads, seq_len, seq_len)
        return relative_position_bias.transpose(0, 1)
```

---

## Transformer块

### 编码器块

```python
class TransformerEncoderLayer(nn.Module):
    """
    Transformer编码器层
    
    结构:
        LayerNorm -> Self-Attention -> Dropout -> Add(LayerNorm) -> LayerNorm -> FFN -> Dropout -> Add
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = 'relu',
        pre_norm: bool = True  # Pre-LN vs Post-LN
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        # Self-Attention
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU() if activation == 'relu' else nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
    
    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            src: (batch, seq_len, d_model)
            src_mask: (seq_len, seq_len) 注意力掩码
        Returns:
            output: (batch, seq_len, d_model)
        """
        # Pre-LN 结构（更稳定，收敛更快）
        if self.pre_norm:
            # Self-Attention with Pre-LN
            src_norm = self.attn_norm(src)
            attn_output = self.self_attn(src_norm, src_norm, src_norm, src_mask)
            src = src + self.attn_dropout(attn_output)
            
            # FFN with Pre-LN
            src_norm = self.ffn_norm(src)
            ffn_output = self.ffn(src_norm)
            src = src + ffn_output
        else:
            # Post-LN 结构
            attn_output = self.self_attn(src, src, src, src_mask)
            src = src + self.attn_dropout(attn_output)
            src = self.attn_norm(src)
            
            ffn_output = self.ffn(src)
            src = src + ffn_output
            src = self.ffn_norm(src)
        
        return src


class TransformerEncoder(nn.Module):
    """
    Transformer编码器
    
    由多个EncoderLayer组成
    """
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model, num_heads, dim_feedforward, dropout
            )
            for _ in range(num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
    
    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            src: (batch, seq_len, d_model)
            src_mask: (batch, seq_len, seq_len)
        Returns:
            output: (batch, seq_len, d_model)
        """
        output = src
        for layer in self.layers:
            output = layer(output, src_mask)
        
        return self.final_norm(output)
```

### 解码器块

```python
class TransformerDecoderLayer(nn.Module):
    """
    Transformer解码器层
    
    结构:
        LayerNorm -> Self-Attention -> Dropout -> Add -> LayerNorm -> Cross-Attention -> Dropout -> Add
        -> LayerNorm -> FFN -> Dropout -> Add
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Self-Attention (因果)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.self_attn_dropout = nn.Dropout(dropout)
        self.self_attn_norm = nn.LayerNorm(d_model)
        
        # Cross-Attention (编码器-解码器注意力)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn_dropout = nn.Dropout(dropout)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        memory_mask: torch.Tensor = None,
        tgt_key_padding_mask: torch.Tensor = None,
        memory_key_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            tgt: 解码器输入 (batch, tgt_len, d_model)
            memory: 编码器输出 (batch, src_len, d_model)
            tgt_mask: 因果掩码 (tgt_len, tgt_len)
            memory_mask: 编码器掩码
            tgt_key_padding_mask: 目标padding掩码
            memory_key_padding_mask: 源padding掩码
        Returns:
            output: (batch, tgt_len, d_model)
        """
        # Self-Attention (带因果掩码)
        tgt_norm = self.self_attn_norm(tgt)
        self_attn_output = self.self_attn(
            tgt_norm, tgt_norm, tgt_norm, tgt_mask, tgt_key_padding_mask
        )
        tgt = tgt + self.self_attn_dropout(self_attn_output)
        
        # Cross-Attention (使用编码器输出)
        tgt_norm = self.cross_attn_norm(tgt)
        cross_attn_output = self.cross_attn(
            tgt_norm, memory, memory, memory_mask, memory_key_padding_mask
        )
        tgt = tgt + self.cross_attn_dropout(cross_attn_output)
        
        # FFN
        tgt_norm = self.ffn_norm(tgt)
        ffn_output = self.ffn(tgt_norm)
        tgt = tgt + ffn_output
        
        return tgt


def subsequent_mask(size: int) -> torch.Tensor:
    """
    创建因果掩码（上三角为False，防止看到未来信息）
    
    Returns:
        mask: (size, size), True表示有效位置，False表示需要mask
    """
    mask = torch.tril(torch.ones(size, size, dtype=torch.bool))
    return mask
```

---

## 从零实现Transformer

```python
class Transformer(nn.Module):
    """
    完整的Transformer模型（编码器-解码器）
    
    适用于机器翻译等Seq2Seq任务
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 5000
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 嵌入缩放
        self.scale = math.sqrt(d_model)
        
        # 编码器和解码器
        self.encoder = TransformerEncoder(
            num_encoder_layers, d_model, num_heads, dim_feedforward, dropout
        )
        self.decoder = TransformerDecoderLayer(
            num_decoder_layers, d_model, num_heads, dim_feedforward, dropout
        )
        
        # 输出头
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        编码
        """
        # 嵌入 + 位置编码
        src = self.pos_encoding(self.scale * self.src_embedding(src))
        
        # 编码器
        memory = self.encoder(src, src_mask)
        return memory
    
    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        memory_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        解码
        """
        # 嵌入 + 位置编码
        tgt = self.pos_encoding(self.scale * self.tgt_embedding(tgt))
        
        # 解码器
        output = self.decoder(tgt, memory, tgt_mask, memory_mask)
        
        # 输出投影
        logits = self.output_proj(output)
        return logits
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            src: 源序列 (batch, src_len)
            tgt: 目标序列 (batch, tgt_len)
            src_mask: 源序列掩码
            tgt_mask: 目标序列掩码（因果掩码）
        
        Returns:
            logits: (batch, tgt_len, tgt_vocab_size)
        """
        # 创建因果掩码（如果未提供）
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            tgt_mask = subsequent_mask(tgt_len).to(tgt.device)
        
        # 编码
        memory = self.encode(src, src_mask)
        
        # 解码
        logits = self.decode(tgt, memory, tgt_mask, None)
        
        return logits
```

---

## Flash Attention

```python
class FlashAttention(nn.Module):
    """
    Flash Attention 实现
    
    核心思想：分块计算，避免加载完整注意力矩阵到显存
    
    优势：
    - 显存复杂度: O(n²) -> O(n)
    - 计算速度提升2-4倍
    - 数值稳定性更好
    """
    
    def __init__(self, num_heads: int, head_dim: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.dropout = dropout
        
        # 简化的Flash Attention（实际实现需要手动kernel fusion）
        # 这里展示核心思想
        pass
    
    @torch.cuda.amp.autocast(enabled=False)
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor = None,
        dropout_p: float = 0.0
    ) -> torch.Tensor:
        """
        Flash Attention核心
        
        分块计算注意力，每次只加载一个block到SRAM
        """
        batch_size, num_heads, seq_len, head_dim = q.shape
        
        # 分块大小（Triton会根据GPU自动调整）
        BLOCK_SIZE = 128
        
        # 初始化输出
        output = torch.zeros_like(q)
        
        # 分块计算
        for i in range(0, seq_len, BLOCK_SIZE):
            # 当前块的行范围
            q_block = q[:, :, i:i+BLOCK_SIZE, :]  # (B, H, block, D)
            
            # 计算该块的注意力和
            attn_block = torch.matmul(q_block, k.transpose(-2, -1)) * self.scale
            
            # 应用掩码
            if attn_mask is not None:
                attn_block = attn_block.masked_fill(attn_mask[:, :, i:i+BLOCK_SIZE] == 0, float('-inf'))
            
            # Softmax
            attn_block = F.softmax(attn_block, dim=-1)
            
            # Dropout
            if dropout_p > 0 and self.training:
                attn_block = F.dropout(attn_block, p=dropout_p)
            
            # 块输出
            output[:, :, i:i+BLOCK_SIZE, :] = torch.matmul(attn_block, v)
        
        return output


"""
Flash Attention 原理详解:

标准Attention的问题:
    - 需要计算完整的 n×n 注意力矩阵
    - 需要将整个矩阵存储在显存中
    - 显存复杂度 O(n²)

Flash Attention的解决方案:
    - 分块计算：将序列分成多个block
    - 增量更新：每次只计算一个block
    - 利用SRAM：数据分块在高速缓存中处理

        ┌─────────────────────────────────────────┐
        │              HBM (显存)                   │
        │  ┌────────────────────────────────────┐ │
        │  │  分块注意力矩阵 (流式读写)           │ │
        │  └────────────────────────────────────┘ │
        └─────────────────────────────────────────┘
                          ▲
                          │ 分块数据传输
                          ▼
        ┌─────────────────────────────────────────┐
        │             SRAM (缓存)                 │
        │  ┌─────────┐  ┌─────────┐              │
        │  │ Q Block │  │ K,V Blk │              │
        │  └────┬────┘  └────┬────┘              │
        │       │            │                    │
        │       ▼            ▼                    │
        │  ┌─────────────────────────┐            │
        │  │   Block Attention      │            │
        │  │   在线softmax计算       │            │
        │  └─────────────────────────┘            │
        └─────────────────────────────────────────┘

PyTorch使用Flash Attention:
    - torch.nn.functional.scaled_dot_product_attention (>=2.0)
    - 自动使用Flash Attention（如果可用）
"""
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第五章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. Self-Attention                                                │
│      ├─ QKV投影 + 相似度计算 + Softmax + 加权求和                  │
│      ├─ O(n²d) 复杂度                                              │
│      └─ 可并行计算                                                 │
│                                                                     │
│   2. Multi-Head Attention                                          │
│      ├─ 多头并行学习不同类型的依赖                                  │
│      └─ 最终拼接后投影                                             │
│                                                                     │
│   3. 位置编码                                                       │
│      ├─ 绝对位置编码 (Sinusoidal/Learned)                          │
│      ├─ 旋转位置编码 (RoPE) - LLaMA使用                            │
│      └─ 相对位置编码 - T5使用                                       │
│                                                                     │
│   4. Transformer结构                                                │
│      ├─ 编码器: Self-Attention + FFN                               │
│      ├─ 解码器: Self-Attention + Cross-Attention + FFN             │
│      └─ Pre-LN 更稳定                                             │
│                                                                     │
│   5. Flash Attention                                               │
│      ├─ 分块计算，减少显存                                          │
│      └─ O(n) 显存复杂度                                            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 练习题

### 练习1：实现因果注意力
```python
def causal_mask(seq_len: int, device: str = 'cpu') -> torch.Tensor:
    """创建因果掩码，只允许看到当前位置之前的token"""
    # 上三角为True（需要mask），下三角为False（可见）
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask

# 使用:
attn_scores = ...  # (batch, heads, seq, seq)
attn_scores = attn_scores.masked_fill(causal_mask(seq_len), float('-inf'))
```

### 练习2：实现一个简单的翻译模型
```python
class SimpleTranslator(nn.Module):
    """基于Transformer的简单翻译模型"""
    
    def __init__(self, src_vocab, tgt_vocab, d_model=256, num_heads=8, num_layers=4):
        super().__init__()
        self.encoder = TransformerEncoder(num_layers, d_model, num_heads)
        self.decoder = TransformerDecoderLayer(num_layers, d_model, num_heads)
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.output = nn.Linear(d_model, tgt_vocab)
    
    def forward(self, src, tgt):
        # 编码
        src = self.pos_enc(self.src_embed(src))
        memory = self.encoder(src)
        
        # 解码
        tgt = self.pos_enc(self.tgt_embed(tgt))
        output = self.decoder(tgt, memory)
        
        return self.output(output)
```

---

## 下章预告

在下一章中，我们将学习 **大语言模型核心概念**：
- 语言模型预训练目标
- Causal LM vs Encoder-only
- Scaling Law
- KV Cache

---

**章节完成！🎉**
