# 第十二章：性能优化与监控

> 本章目标：掌握大模型推理性能优化的核心技术

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [性能指标体系](#性能指标体系)
3. [Profiling工具](#profiling工具)
4. [常见优化技术](#常见优化技术)
5. [显存优化](#显存优化)
6. [延迟优化](#延迟优化)
7. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十二章学习目标                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解推理性能的关键指标                                           │
│  ├─ 掌握Profiling方法                                               │
│  └─ 了解常见优化技术                                                 │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够使用profiler分析性能瓶颈                                     │
│  ├─ 能够进行显存和延迟优化                                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 性能指标体系

```
┌─────────────────────────────────────────────────────────────────────┐
│                        推理性能指标                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 延迟 (Latency)                                                │
│      ├─ TTFT (Time To First Token): 首token时间                    │
│      ├─ TPOT (Time Per Output Token): 每token时间                   │
│      └─ E2EL (End-to-End Latency): 端到端延迟                      │
│                                                                     │
│   2. 吞吐 (Throughput)                                             │
│      ├─ Tokens/s: 每秒生成token数                                   │
│      ├─ Requests/s: 每秒请求数                                      │
│      └─ Samples/s: 每秒样本数                                       │
│                                                                     │
│   3. 资源利用                                                       │
│      ├─ GPU利用率: GPU计算使用率                                    │
│      ├─ 显存占用: KV Cache + 模型权重                               │
│      └─ CPU利用率: 请求处理                                         │
│                                                                     │
│   4. 成本指标                                                       │
│      ├─ Cost per 1K tokens                                        │
│      └─ Cost per request                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Profiling工具

```python
"""
推理性能分析
"""

import torch
import time
from contextlib import contextmanager

@contextmanager
def timer(name: str):
    """简单计时器"""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"[{name}] {elapsed*1000:.2f}ms")

class PerformanceMonitor:
    """性能监控"""
    
    def __init__(self):
        self.metrics = {
            'prefill_time': [],
            'decode_time': [],
            'total_time': [],
            'memory_used': [],
        }
    
    def record(self, prefill_ms: float, decode_ms: float, total_ms: float):
        self.metrics['prefill_time'].append(prefill_ms)
        self.metrics['decode_time'].append(decode_ms)
        self.metrics['total_time'].append(total_ms)
    
    def get_summary(self):
        return {
            'avg_prefill': sum(self.metrics['prefill_time']) / len(self.metrics['prefill_time']),
            'avg_decode': sum(self.metrics['decode_time']) / len(self.metrics['decode_time']),
            'avg_total': sum(self.metrics['total_time']) / len(self.metrics['total_time']),
        }

# PyTorch Profiler
from torch.profiler import profile, record_function, ProfilerActivity

def profile_inference(model, input_ids):
    """使用PyTorch Profiler分析推理"""
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        with record_function("model_inference"):
            model(input_ids)
    
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

---

## 常见优化技术

```
┌─────────────────────────────────────────────────────────────────────┐
│                        推理优化技术                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                    计算优化                                   │  │
│   ├─────────────────────────────────────────────────────────────┤  │
│   │ • Flash Attention: IO感知的注意力计算                       │  │
│   │ • 算子融合: 减少kernel launch开销                          │  │
│   │ • 混合精度: FP16/BF16推理                                  │  │
│   │ • CUDA Graphs: 减少调度开销                                │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                    内存优化                                   │  │
│   ├─────────────────────────────────────────────────────────────┤  │
│   │ • PagedAttention: KV Cache分页管理                          │  │
│   │ • 量化压缩: INT8/INT4                                      │  │
│   │ • 模型并行: Tensor Parallelism                             │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │                    服务优化                                   │  │
│   ├─────────────────────────────────────────────────────────────┤  │
│   │ • Continuous Batching: 动态batch                          │  │
│   │ • Prefix Caching: 共享前缀                                  │  │
│   │ • Speculative Decoding: 投机解码                           │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 显存优化

```python
"""
显存优化技术
"""

# 1. 量化
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    "model_name",
    quantization_config=quantization_config
)

# 2. 梯度检查点 (Gradient Checkpointing)
model.gradient_checkpointing_enable()

# 3. KV Cache优化
# 使用PagedAttention (vLLM自动处理)

# 显存估算
def estimate_memory(model, dtype=torch.float16):
    """估算模型显存"""
    total_params = sum(p.numel() for p in model.parameters())
    
    dtype_bytes = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int8: 1,
        torch.int4: 0.5,
    }
    
    weight_memory = total_params * dtype_bytes.get(dtype, 2)
    
    # 估算KV Cache (简化)
    # = batch * layers * 2 * seq_len * heads * head_dim * bytes
    batch, seq_len = 1, 2048
    kv_memory = batch * seq_len * total_params * dtype_bytes.get(dtype, 2) * 0.1
    
    return {
        'weights_gb': weight_memory / 1024**3,
        'kv_cache_gb': kv_memory / 1024**3,
        'total_gb': (weight_memory + kv_memory) / 1024**3
    }
```

---

## 延迟优化

```python
"""
延迟优化技术
"""

# 1. 投机解码 (Speculative Decoding)
"""
核心思想:
- 用小模型快速生成候选
- 大模型并行验证
- 接受率高时加速明显
"""

# 2. KV Cache优化
"""
确保KV Cache连续存储，提高访问效率
"""
model = model.to(continuous_batching=True)

# 3. CUDA优化
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

# 4. 批处理优化
"""
小batch请求合并，减少空转
"""
from vllm import LLM, SamplingParams

llm = LLM(
    model="model",
    max_num_batched_tokens=8192,  # 最大批量token数
    max_num_seqs=256,            # 最大序列数
)
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十二章知识总结                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 性能指标                                                       │
│      ├─ 延迟: TTFT, TPOT, E2EL                                    │
│      ├─ 吞吐: Tokens/s, RPS                                       │
│      └─ 资源: GPU利用率, 显存                                      │
│                                                                     │
│   2. Profiling                                                     │
│      ├─ PyTorch Profiler                                          │
│      └─ NVIDIA Nsight                                            │
│                                                                     │
│   3. 优化技术│
│      ├─ Flash Attention                                           │
│      ├─ 量化 (INT8/INT4)                                         │
│      ├─ PagedAttention                                            │
│      └─ 投机解码                                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**章节完成！🎉**

---

## 🎓 教程完成！

恭喜你完成了大模型推理工程师的全部12章教程！

### 学习成果总结

```
┌─────────────────────────────────────────────────────────────────────┐
│                      大模型推理工程师技能图谱                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   基础技能                                                         │
│   ├── Python高级特性                                               │
│   ├── PyTorch深度学习                                             │
│   └── Git/Docker开发环境                                          │
│                                                                     │
│   核心原理                                                         │
│   ├── Transformer架构                                             │
│   ├── Self-Attention机制                                          │
│   ├── 位置编码 (RoPE)                                            │
│   └── 大模型预训练目标                                            │
│                                                                     │
│   模型架构                                                         │
│   ├── LLaMA/Mistral                                              │
│   ├── GQA (Grouped Query Attention)                              │
│   ├── SwiGLU激活                                                 │
│   └── MoE架构                                                     │
│                                                                     │
│   推理优化                                                         │
│   ├── 模型量化 (GPTQ, AWQ)                                        │
│   ├── vLLM框架                                                   │
│   ├── TensorRT部署                                               │
│   └── 性能分析优化                                                │
│                                                                     │
│   工程能力                                                         │
│   ├── FastAPI服务                                                │
│   ├── Docker容器化                                               │
│   └── 生产环境部署                                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 下一步建议

1. **完善项目作品集** - 将三个项目整理到GitHub
2. **阅读经典论文** - Attention is All You Need, LLaMA, vLLM
3. **关注行业动态** - Hugging Face Blog, vLLM Blog
4. **准备面试** - 参考附录的面试指南

祝你求职顺利！🚀
