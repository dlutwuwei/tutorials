# 第七章：主流大模型架构深入

> 本章目标：深入理解LLaMA、Mistral等主流大模型的架构细节

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [LLaMA架构详解](#llama架构详解)
3. [Grouped Query Attention](#grouped-query-attention)
4. [SwiGLU激活函数](#swiglu激活函数)
5. [MoE混合专家架构](#moe混合专家架构)
6. [主流模型对比](#主流模型对比)
7. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第七章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 深入理解LLaMA架构设计                                           │
│  ├─ 掌握GQA的原理和优势                                             │
│  ├─ 理解SwiGLU激活函数                                             │
│  └─ 了解MoE架构的核心概念                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## LLaMA架构详解

```python
"""
LLaMA (Large Language Model Meta AI)

Meta开源的大语言模型系列，2023年发布

核心设计原则:
1. 使用公开数据集训练
2. 更小的参数，更好的效果（相比GPT-3）
3. 使用SwiGLU激活
4. 使用旋转位置编码(RoPE)
5. 使用RMSNorm
"""

class LLaMAModel(nn.Module):
    """
    LLaMA模型架构
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,  # FFN中间层大小
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 32,  # GQA: 少于query头数
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        
        # 模型配置
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        
        # 嵌入层
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        
        # Transformer层
        self.layers = nn.ModuleList([
            LLaMADecoderLayer(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=self.head_dim,
            )
            for _ in range(num_hidden_layers)
        ])
        
        # 最终归一化
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        
        # 预测头
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    
    def forward(self, input_ids, attention_mask=None):
        # 嵌入
        x = self.embed_tokens(input_ids)
        
        # 处理attention mask（因果掩码）
        if attention_mask is not None:
            attention_mask = self._prepare_decoder_attention_mask(
                attention_mask, x.shape[0], x.shape[1]
            )
        
        # Transformer层
        for layer in self.layers:
            x = layer(x, attention_mask)
        
        # 最终归一化
        x = self.norm(x)
        
        # 预测
        return self.lm_head(x)


class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Layer Normalization)
    
    LLaMA使用RMSNorm替代LayerNorm
    
    LayerNorm: y = (x - μ) / √(σ² + ε) * γ + β
    RMSNorm:   y = x / RMS(x) * γ + β
    
    其中 RMS(x) = √(Σxᵢ² / n)
    
    优点: 移除了均值计算，效率更高
    """
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```

---

## Grouped Query Attention

```python
class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA)
    
    LLaMA2/Mistral使用GQA替代标准Multi-Head Attention
    
    标准MHA: num_query_heads == num_key_value_heads
    GQA: num_query_heads > num_key_value_heads (通常4-8倍)
    
    优势:
    1. 减少K和V的头数，节省显存
    2. 保持多头注意力的表达能力
    3. KV Cache减少到 1/N (N=分组数)
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,  # Query头数
        num_key_value_heads: int,  # Key/Value头数
        head_dim: int = 128,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.head_dim = head_dim
        
        # Q投影: 所有query头
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim)
        
        # K投影: 较少的key头
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim)
        
        # V投影: 较少的value头
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim)
        
        # O投影
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size)
        
        self.dropout = dropout
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        past_key_value: tuple = None,
        use_cache: bool = False
    ) -> tuple:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
            attention_mask: (batch, 1, seq_len, seq_len)
            past_key_value: (k, v) 元组
            use_cache: 是否返回KV Cache
        
        Returns:
            output: (batch, seq_len, hidden_size)
            past_key_value: 如果use_cache=True则返回
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # QKV投影
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # reshape: (batch, seq_len, num_heads, head_dim)
        q = q.view(batch_size, seq_len, self.num_attention_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
        
        # 转置: (batch, num_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 处理past_key_value
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        
        past_key_value = (k, v) if use_cache else None
        
        # === 关键：重复K和V以匹配Q的头数 ===
        # 将 (batch, num_kv_heads, seq_len, head_dim)
        # 扩展为 (batch, num_q_heads, seq_len, head_dim)
        
        k = self._repeat_kv(k, self.num_key_value_groups)
        v = self._repeat_kv(v, self.num_key_value_groups)
        
        # 计算注意力
        # Q, K, V: (batch, num_q_heads, seq_len, head_dim)
        scale = self.head_dim ** -0.5
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        # 应用attention mask
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        
        # Softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        
        # Dropout
        if self.dropout > 0:
            attn_probs = F.dropout(attn_probs, p=self.dropout)
        
        # 加权求和
        attn_output = torch.matmul(attn_probs, v)
        
        # 合并多头: (batch, seq_len, num_heads, head_dim) -> (batch, seq_len, hidden)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_attention_heads * self.head_dim)
        
        # 输出投影
        output = self.o_proj(attn_output)
        
        return output, past_key_value
    
    def _repeat_kv(self, x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """
        重复K和V以匹配Q的头数
        
        例如: n_rep=4, num_kv_heads=8, num_q_heads=32
        每个KV头被重复4次: [0,0,0,0,1,1,1,1,...]
        """
        if n_rep == 1:
            return x
        
        batch_size, num_kv_heads, seq_len, head_dim = x.shape
        x = x.unsqueeze(2)  # (batch, num_kv, 1, seq, head)
        x = x.expand(batch_size, num_kv_heads, n_rep, seq_len, head_dim)
        x = x.reshape(batch_size, num_kv_heads * n_rep, seq_len, head_dim)
        return x


"""
GQA 显存节省分析:

假设: batch=1, seq_len=2048, hidden=4096, head_dim=128

标准MHA (32 heads):
- Q:  1 * 32 * 2048 * 128 * 2 bytes = 16 MB
- K:  1 * 32 * 2048 * 128 * 2 bytes = 16 MB
- V:  1 * 32 * 2048 * 128 * 2 bytes = 16 MB

GQA (32 query heads, 8 KV heads):
- Q:  1 * 32 * 2048 * 128 * 2 bytes = 16 MB
- K:  1 * 8 * 2048 * 128 * 2 bytes = 4 MB  ← 减少4倍
- V:  1 * 8 * 2048 * 128 * 2 bytes = 4 MB  ← 减少4倍

40层总KV Cache节省: (32-8)/32 * 100% = 75%
"""
```

---

## SwiGLU激活函数

```python
class SwiGLU(nn.Module):
    """
    SwiGLU激活函数
    
    LLaMA使用SwiGLU替代ReLU/GELU
    
    SwiGLU(x) = Swish(x) * GLU(x) = x * sigmoid(x) * gate(x)
    
    公式:
        SwiGLU(x, W, V, W2) = Swish(Wx) ⊙ (Vx) * W2
    
    其中 ⊙ 表示逐元素乘法
    
    优势:
    1. 门控机制允许信息选择性通过
    2. Swish的平滑性有助于训练
    3. 在大型模型上表现更好
    """
    
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        
        # Swish路径: W_gate 和 Swish (silu)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        
        # 线性路径
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        
        # 输出投影
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(gate) * up
        # SiLU(x) = x * sigmoid(x)
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        
        # SiLU激活
        gate = F.silu(gate)
        
        # 逐元素相乘
        down = gate * up
        
        # 输出投影
        return self.down_proj(down)


class FeedForward(nn.Module):
    """
    LLaMA的FFN (Position-wise Feed-Forward Networks)
    
    结构: SwiGLU(x) = down_proj(silu(gate_proj(x)) * up_proj(x))
    
    相比标准FFN [ReLU门控]:
    FFN(x) = W2(max(0, W1x + b1)) + b2
    
    SwiGLU多了一个投影和一个门控机制
    """
    
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = 'silu'
    ):
        super().__init__()
        
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        
        self.act_fn = nn.SiLU()  # SiLU = Swish
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(gate) * up
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# 对比不同激活函数
import matplotlib.pyplot as plt

def compare_activations():
    x = torch.linspace(-5, 5, 100)
    
    relu = torch.relu(x)
    gelu = torch.nn.functional.gelu(x)
    silu = torch.nn.functional.silu(x)
    swiglu = silu * x  # 简化的SwiGLU可视化
    
    # 绘图对比...
```
