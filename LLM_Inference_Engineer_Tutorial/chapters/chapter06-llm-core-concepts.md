# 第六章：大语言模型核心概念

> 本章目标：理解大语言模型的工作原理、预训练目标和关键技术

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [语言模型基础](#语言模型基础)
   - [什么是语言模型](#什么是语言模型)
   - [自回归生成](#自回归生成)
3. [模型架构对比](#模型架构对比)
   - [Encoder-only](#encoder-only)
   - [Decoder-only (Causal LM)](#decoder-only-causal-lm)
   - [Encoder-Decoder](#encoder-decoder)
4. [预训练目标](#预训练目标)
   - [MLM (掩码语言模型)](#mlm-掩码语言模型)
   - [CLM (因果语言模型)](#clm-因果语言模型)
   - [Prefix LM](#prefix-lm)
5. [KV Cache技术](#kv-cache技术)
6. [Scaling Law](#scaling-law)
7. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第六章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解语言模型的工作原理                                           │
│  ├─ 掌握不同模型架构的优缺点                                         │
│  ├─ 理解KV Cache的作用和原理                                        │
│  └─ 了解Scaling Law的基本概念                                       │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够解释不同预训练目标的区别                                     │
│  └─ 能够理解大模型的生成过程                                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 语言模型基础

### 什么是语言模型

语言模型（Language Model）是用来预测文本序列概率的模型：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        语言模型定义                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   给定文本序列 W = (w₁, w₂, ..., wₙ)                               │
│                                                                     │
│   语言模型学习 P(W) = P(w₁, w₂, ..., wₙ)                           │
│                                                                     │
│   根据链式法则:                                                     │
│   P(W) = P(w₁) × P(w₂|w₁) × P(w₃|w₁,w₂) × ... × P(wₙ|w₁,...,wₙ₋₁)│
│                                                                     │
│   核心任务: 预测下一个token                                          │
│                                                                     │
│   例如:                                                              │
│   输入: "今天天气"                                                  │
│   预测: "很" → "好" → "，" → "适合" → "出门"                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 自回归生成

```python
import torch
import torch.nn.functional as F

class LanguageModel:
    """
    语言模型生成器
    """
    
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95
    ) -> str:
        """
        自回归生成
        
        Args:
            prompt: 输入提示
            max_new_tokens: 最大生成长度
            temperature: 温度（控制随机性）
            top_k: Top-K采样
            top_p: Nucleus采样
        """
        # 编码输入
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        
        # KV Cache 用于加速
        past_key_values = None
        
        # 逐token生成
        for _ in range(max_new_tokens):
            # 前向传播
            outputs = self.model(
                input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True
            )
            
            logits = outputs.logits[:, -1, :]  # 取最后一个token的logits
            past_key_values = outputs.past_key_values
            
            # 应用温度
            logits = logits / temperature
            
            # Top-K 过滤
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # Top-P (Nucleus) 采样
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # 采样
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # 添加到序列
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # 遇到结束符停止
            if next_token.item() == self.tokenizer.eos_token_id:
                break
        
        # 解码
        generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        return generated_text
```

---

## 模型架构对比

```
┌─────────────────────────────────────────────────────────────────────┐
│                    模型架构对比                                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                     Encoder-only (BERT)                     │  │
│   │  Input: "The cat sat on the [MASK]"                        │  │
│   │  ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐                       │  │
│   │  │Token│→ │Token│→ │Token│→ │Token│→ │Token│             │  │
│   │  │ attn│  │ attn│  │ attn│  │ attn│  │ attn│             │  │
│   │  └────┘ └────┘ └────┘ └────┘ └────┘                       │  │
│   │  Bidirectional (双向注意力)                                 │  │
│   │  任务: 文本分类、NER、问答                                    │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                 Decoder-only (GPT, LLaMA)                  │  │
│   │  Input: "The cat"                                          │  │
│   │  ┌────┐ ┌────┐ ┌────┐                                     │  │
│   │  │Token│→ │Token│→ │Token│→ ...                          │  │
│   │  │ attn│  │ attn│  │ attn│                               │  │
│   │  └────┘ └────┘ └────┘                                      │  │
│   │  Causal (单向/因果注意力) ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←  │
│   │  任务: 文本生成、对话、代码                                   │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                  Encoder-Decoder (T5, BART)                  │  │
│   │  Input: "Hello" (Encoder)  Output: "World" (Decoder)       │  │
│   │  ┌─────────────────┐    ┌─────────────────┐                │  │
│   │  │     Encoder     │───▶│     Decoder     │                │  │
│   │  │  (Bidirectional)│    │    (Causal)     │                │  │
│   │  └─────────────────┘    └─────────────────┘                │  │
│   │  任务: 翻译、摘要、问答                                       │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Encoder-only

```python
"""
BERT (Bidirectional Encoder Representations from Transformers)

核心特点:
- 双向注意力（可以看到整个序列）
- 使用MLM（掩码语言模型）预训练
- 适合: 分类、NER、问答

优势:
- 理解能力强（双向上下文）
- 适合各种理解任务

劣势:
- 不能直接用于生成
- 生成效率较低
"""

# BERT输出可用于分类
class BertClassifier(nn.Module):
    def __init__(self, bert_model, num_classes):
        super().__init__()
        self.bert = bert_model
        self.classifier = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        # 使用[CLS]token的表示
        pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(pooled)
```

### Decoder-only (Causal LM)

```python
"""
GPT (Generative Pre-trained Transformer)

核心特点:
- 单向/因果注意力（只能看到之前的token）
- 使用CLM（因果语言模型）预训练
- 自回归生成

优势:
- 适合文本生成
- 扩展性好（GPT-3有175B参数）
- 涌现能力

劣势:
- 不适合理解任务
- 生成效率受限于序列长度
"""

class CasualLM(nn.Module):
    """
    因果语言模型 (Causal/Autoregressive LM)
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = TransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
    
    def forward(self, input_ids):
        """
        Args:
            input_ids: (batch, seq_len) token IDs
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        # 嵌入
        x = self.embedding(input_ids)
        
        # 因果掩码
        seq_len = input_ids.size(1)
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=input_ids.device)
        ).bool()
        
        # Transformer
        x = self.transformer(x, memory=None, tgt_mask=causal_mask)
        
        # 预测头
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, input_ids, max_new_tokens):
        """自回归生成"""
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids)
            next_token_logits = logits[:, -1, :]
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids
```

### Encoder-Decoder

```python
"""
T5 (Text-to-Text Transfer Transformer)

核心特点:
- 编码器-解码器结构
- 统一框架：所有任务都是text-to-text
- Prefix LM预训练

优势:
- 适合Seq2Seq任务
- 统一的模型架构

劣势:
- 参数量较大
- 推理速度较慢
"""

class Seq2SeqModel(nn.Module):
    """
    Seq2Seq模型 (Encoder-Decoder)
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads):
        super().__init__()
        self.encoder = TransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads
        )
        self.decoder = TransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads
        )
        self.embed = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
    
    def forward(self, src, tgt):
        """
        Args:
            src: (batch, src_len) 源序列
            tgt: (batch, tgt_len) 目标序列
        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        # 编码
        memory = self.encoder(self.embed(src))
        
        # 解码
        tgt_embed = self.embed(tgt)
        causal_mask = torch.tril(
            torch.ones(tgt.size(1), tgt.size(1))
        ).bool().to(tgt.device)
        output = self.decoder(tgt_embed, memory, tgt_mask=causal_mask)
        
        return self.lm_head(output)
```

---

## 预训练目标

### MLM (掩码语言模型)

```python
"""
MLM (Masked Language Model) - BERT使用

训练方式:
1. 随机遮盖15%的token
2. 模型预测被遮盖的token
3. 使用交叉熵损失

示例:
Input: "The cat [MASK] on the mat"
Target: [MASK] = "sat"
"""

class MLMTraining:
    """MLM训练示例"""
    
    def __init__(self, model, tokenizer, mask_prob=0.15):
        self.model = model
        self.tokenizer = tokenizer
        self.mask_prob = mask_prob
    
    def mask_tokens(self, input_ids, attention_mask):
        """
        对输入进行随机遮盖
        
        返回:
            masked_input_ids: 遮盖后的token IDs
            labels: 被遮盖位置的原始token IDs（用于计算损失）
        """
        labels = input_ids.clone()
        
        # 创建遮盖掩码
        probability_matrix = torch.full(labels.shape, self.mask_prob)
        special_tokens_mask = self.tokenizer.get_special_tokens_mask(
            labels, already_has_special_tokens=True
        )
        probability_matrix.masked_fill_(
            torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0
        )
        
        # 80%替换为[MASK]，10%替换为随机token，10%保持不变
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # 非遮盖位置不计算损失
        
# 替换策略
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id
        
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]
        
        return input_ids, labels
    
    def compute_loss(self, input_ids, attention_mask, labels):
        """
        计算MLM损失
        """
        outputs = self.model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # 只在被遮盖位置计算损失
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        )
        return loss
```

### CLM (因果语言模型)

```python
"""
CLM (Causal Language Model) / NTP (Next Token Prediction)

GPT使用这种预训练方式

训练方式:
- 输入序列: [w₁, w₂, ..., wₙ₋₁]
- 目标序列: [w₂, w₃, ..., wₙ]
- 模型学习预测下一个token

示例:
Input tokens:  "The cat sat on"
Target tokens: "cat sat on the"
预测: 看到"The cat sat on"，预测下一个token是"the"
"""

class CasualLM(nn.Module):
    """因果语言模型"""
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads):
        super().__init__()
        self.model = TransformerDecoder(num_layers, d_model, num_heads)
        self.lm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, input_ids, labels=None):
        """
        Args:
            input_ids: (batch, seq_len) 输入token IDs
            labels: (batch, seq_len) 目标token IDs（训练时提供）
        
        Returns:
            loss: 如果提供了labels则计算损失
            logits: 预测logits
        """
        logits = self.model(input_ids)
        logits = self.lm_head(logits)
        
        # 移位: 输入是[0:n-1]，目标是[1:n]
        # 但实际上我们让模型预测每个位置的下一个token
        # 所以labels应该是input_ids移位后的结果
        
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        return {'loss': loss, 'logits': logits}
    
    def generate_text(self, prompt, max_new_tokens=50):
        """生成文本"""
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
        
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids)['logits']
            next_token_logits = logits[:, -1, :]
            next_token = next_token_logits.argmax(dim=-1)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
        
        return self.tokenizer.decode(input_ids[0])
```

### Prefix LM

```python
"""
Prefix LM (Prefix Language Model) - T5、MPNet使用

训练方式:
- Prefix部分: 双向注意力（如 [User] Hello）
- 生成部分: 因果注意力（如 [Agent] Hi there...）

示例:
Input: "[User] Hello [Agent]"
Token 1-3: "[User] Hello" - 双向注意力
Token 4-5: "[Agent]" - 因果注意力（可以看到1-3）
Token 6+: "预测..." - 因果注意力
"""

class PrefixLM(nn.Module):
    """
    Prefix Language Model
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads, prefix_len=3):
        super().__init__()
        self.prefix_len = prefix_len
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder_layers = TransformerEncoderLayer(num_layers, d_model, num_heads)
        self.decoder_layers = TransformerDecoderLayer(num_layers, d_model, num_heads)
        self.lm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, input_ids):
        """
        Args:
            input_ids: (batch, seq_len) 输入序列
        
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        x = self.embedding(input_ids)
        
        # Prefix部分：双向注意力
        prefix = x[:, :self.prefix_len]
        prefix_output = self.encoder_layers(prefix)
        
        # 生成部分：因果注意力
        target = x[:, self.prefix_len:]
        
        # 创建注意力掩码
        # Prefix可以看到自己，但看不到target
        # Target可以看到prefix和之前的target
        
        seq_len = x.size(1)
        full_mask = torch.zeros(seq_len, seq_len, device=x.device).bool()
        
        # Prefix内部的注意力（双向）
        full_mask[:self.prefix_len, :self.prefix_len] = True
        
        # Target可以看到prefix和之前的target（因果）
        for i in range(self.prefix_len, seq_len):
            full_mask[i, :i+1] = True
        
        # 拼接prefix和target的输出
        target_output = self.decoder_layers(
            target,
            torch.cat([prefix_output, target], dim=1)[:, :self.prefix_len + (seq_len - self.prefix_len)]
        )
        
        x = torch.cat([prefix_output, target_output], dim=1)
        
        return self.lm_head(x)
```

---

## KV Cache技术

```python
"""
KV Cache (Key-Value Cache)

问题: 自回归生成时，每个新token都需要重新计算之前所有token的注意力

解决方案: 缓存已经计算过的K和V，避免重复计算

        生成token 1:  ┌─────────────────┐
        输入: [T0]      │ 计算 K0, V0     │
                       └────────┬────────┘
                                │
        生成token 2:  ┌─────────▼─────────┐
        输入: [T0,T1]  │ 使用 K0,V0,K1,V1 │  ← 缓存复用！
                       └────────┬─────────┘
                                │
        生成token 3:  ┌─────────▼─────────┐
        输入: [T0,T1,T2]│ 使用 K0,V0,...K2,V2 │  ← 继续缓存复用！
                       └────────────────────┘
"""

class KVCache:
    """
    KV Cache 管理器
    """
    
    def __init__(self, max_batch_size, max_seq_len, num_heads, head_dim, device):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        
        # 预分配缓存
        self.k_cache = torch.zeros(
            max_batch_size, num_heads, max_seq_len, head_dim, device=device
        )
        self.v_cache = torch.zeros(
            max_batch_size, num_heads, max_seq_len, head_dim, device=device
        )
        self.seq_len = 0
    
    def update(self, k: torch.Tensor, v: torch.Tensor, batch_idx=0):
        """
        更新缓存
        
        Args:
            k: (batch, num_heads, 1, head_dim) 新计算的K
            v: (batch, num_heads, 1, head_dim) 新计算的V
            batch_idx: batch索引
        """
        start = self.seq_len
        end = start + k.size(2)
        
        self.k_cache[batch_idx, :, start:end] = k.squeeze(2)
        self.v_cache[batch_idx, :, start:end] = v.squeeze(2)
        
        self.seq_len = end
    
    def get(self, batch_idx=0):
        """
        获取所有缓存的K和V
        
        Returns:
            k: (num_heads, seq_len, head_dim)
            v: (num_heads, seq_len, head_dim)
        """
        return (
            self.k_cache[batch_idx, :, :self.seq_len],
            self.v_cache[batch_idx, :, :self.seq_len]
        )


def generate_with_kv_cache(model, tokenizer, prompt, max_new_tokens=100):
    """
    使用KV Cache的生成
    """
    # 编码
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    # 第一次前向：计算所有K和V
    outputs = model(input_ids, use_cache=True)
    logits = outputs.logits
    past_key_values = outputs.past_key_values
    
    # 获取最后一个token的预测
    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    input_ids = torch.cat([input_ids, next_token], dim=1)
    
    # 后续前向：复用KV Cache
    for _ in range(max_new_tokens - 1):
        outputs = model(next_token, past_key_values=past_key_values, use_cache=True)
        logits = outputs.logits
        past_key_values = outputs.past_key_values
        
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        
        if next_token.item() == tokenizer.eos_token_id:
            break
    
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


"""
KV Cache 显存计算:

对于 batch_size=1, seq_len=2048, num_heads=32, head_dim=128:

K_cache = batch * num_heads * seq_len * head_dim * bytes_per_float
        = 1 * 32 * 2048 * 128 * 2 (fp16) / 1024^2
        = 16 MB

V_cache 同理 = 16 MB

总KV Cache = 32 MB

对于 70B 模型, 40层:
总KV Cache = 32 MB * 40 = 1.28 GB (fp16)

这就是为什么长上下文需要大量显存！
"""
```

---

## Scaling Law

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Scaling Laws                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   核心发现: 模型性能与计算量、数据量、参数量呈幂律关系               │
│                                                                     │
│   Chinchilla Scaling Law (2022):                                    │
│                                                                     │
│   对于固定的计算预算 C:                                              │
│   - 最优模型参数量: C^0.49                                          │
│   - 最优训练token数: C^0.51                                         │
│                                                                     │
│   结论: 模型参数量和训练数据应该同比增长                             │
│                                                                     │
│   ┌───────────────────────────────────────────────────────────────┐ │
│   │                                                               │ │
│   │   经验公式:                                                   │ │
│   │   L(N) ≈ (N_c / N)^α                                        │ │
│   │                                                               │ │
│   │   其中:                                                       │ │
│   │   - L: 损失/困惑度                                           │ │
│   │   - N: 模型参数量                                            │ │
│   │   - N_c: 临界参数量                                          │ │
│   │   - α ≈ 0.07: 缩放指数                                       │ │
│   │                                                               │ │
│   │   每增加10倍参数量，损失降低约一半                            │ │
│   │                                                               │ │
│   └───────────────────────────────────────────────────────────────┘ │
│                                                                     │
│   涌现能力 (Emergent Abilities):                                    │
│                                                                     │
│   当模型规模超过某个临界点后，会突然出现新能力                       │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                                                             │  │
│   │  性能                                                        │  │
│   │    │                                                         │  │
│   │    │        ┌─────────────────────────── 新能力涌现        │  │
│   │    │       ╱                                                │  │
│   │    │      ╱                                                  │  │
│   │    │     ╱                                                   │  │
│   │    │    ╱                                                    │  │
│   │    │   ╱                                                     │  │
│   │    │  ╱                                                      │  │
│   │    │ ╱                                                       │  │
│   │    │╱                                                        │  │
│   │    └──────────────────────────────────────────────▶        │  │
│   │                     模型规模                                  │  │
│   │                                                             │  │
│   │   例如: 算术、多步推理、常识推理等能力在约100B参数后涌现     │  │
│   │                                                             │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第六章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 语言模型                                                       │
│      ├─ 预测下一个token的概率分布                                  │
│      └─ 自回归生成                                                 │
│                                                                     │
│   2. 模型架构                                                       │
│      ├─ Encoder-only: BERT - 适合理解任务                          │
│      ├─ Decoder-only: GPT - 适合生成任务                           │
│      └─ Encoder-Decoder: T5 - 适合Seq2Seq                         │
│                                                                     │
│   3. 预训练目标                                                      │
│      ├─ MLM: 掩码预测（BERT）                                      │
│      ├─ CLM: 因果语言模型（GPT）                                   │
│      └─ Prefix LM: 混合模式（T5）                                 │
│                                                                     │
│   4. KV Cache                                                       │
│      ├─ 缓存K和V避免重复计算                                       │
│      └─ 长序列时显存占用大                                         │
│                                                                     │
│   5. Scaling Law                                                   │
│      ├─ 性能与计算量呈幂律关系                                      │
│      └─ 涌现能力在临界规模后出现                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 下章预告

在下一章中，我们将学习 **主流大模型架构深入**：
- LLaMA架构详解
- Grouped Query Attention
- SwiGLU激活
- MoE架构

---

**章节完成！🎉**
