# 第九章：vLLM推理框架

> 本章目标：掌握vLLM的核心原理和实战使用

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [vLLM概述](#vllm概述)
3. [PagedAttention原理](#pagedattention原理)
4. [vLLM使用](#vllm使用)
5. [流式输出](#流式输出)
6. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第九章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解PagedAttention的工作原理                                    │
│  ├─ 了解vLLM的Continuous Batching                                   │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够使用vLLM进行推理                                           │
│  ├─ 能够部署vLLM服务                                               │
│  └─ 能够处理流式输出                                               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## vLLM概述

```
┌─────────────────────────────────────────────────────────────────────┐
│                        vLLM核心特性                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   vLLM = Virtual Memory + LLM Serving                              │
│                                                                     │
│   核心创新:                                                          │
│   1. PagedAttention: 显存管理革命                                   │
│   2. Continuous Batching: 动态批次                                   │
│   3. CUDA Kernel融合: 高效计算                                      │
│                                                                     │
│   性能对比:                                                          │
│   ┌────────────────┬──────────┬─────────────┐                      │
│   │ 框架           │ 吞吐(T/s)│ 显存占用(GB)│                      │
│   ├────────────────┼──────────┼─────────────┤                      │
│   │ HuggingFace    │ 1        │ 100%        │                      │
│   │ Text Generation│ 2.3      │ 85%         │                      │
│   │ Inference       │          │             │                      │
│   │ vLLM           │ 24       │ 70%         │                      │
│   └────────────────┴──────────┴─────────────┘                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## PagedAttention原理

```python
"""
PagedAttention: 灵感来自操作系统虚拟内存分页

问题:
- 传统KV Cache是连续内存分配
- 不同序列长度不同，显存碎片化严重
- 显存利用率低

解决方案:
- 将KV Cache分成固定大小的"页"
- 虚拟内存管理，按需分配
- 类似操作系统的分页调度
"""

"""
┌─────────────────────────────────────────────────────────────────────┐
│                    PagedAttention vs 传统Attention                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   传统Attention (连续内存):                                         │
│   ┌──────────────────────────────────────────────────────────┐    │
│   │ Seq A: [K0 K1 K2 K3 ... Kn] ████████████                │    │
│   │                                              ↑ 预分配，可能 │    │
│   │                                              浪费大量显存   │    │
│   │                                              序列B用不上   │    │
│   └──────────────────────────────────────────────────────────┘    │
│                                                                     │
│   PagedAttention (分页管理):                                        │
│   ┌──────────────────────────────────────────────────────────┐    │
│   │  Block 0 │  Block 1 │  Block 2 │  Block 3 │  Block N  │    │
│   │  ┌────┐  │  ┌────┐  │  ┌────┐  │  ┌────┐  │  ┌────┐  │    │
│   │  │ K0 │  │  │ K1 │  │  │ K2 │  │  │ K3 │  │  │... │  │    │
│   │  └────┘  │  └────┘  │  └────┘  │  └────┘  │  └────┘  │    │
│   │  ████████│  ████████│  ████████│           │           │    │
│   │  Seq A    │  Seq A    │  Seq B    │  Seq B    │  ...     │    │
│   │  (用完)   │  (用完)   │  (用完)   │  (当前)   │          │    │
│   └──────────────────────────────────────────────────────────┘    │
│                                                                     │
│   优势:                                                              │
│   - 显存按需分配                                                    │
│   - 相同显存支持更长上下文                                          │
│   - 支持共享前缀                                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
"""
```

---

## vLLM使用

```python
from vllm import LLM, SamplingParams

# 1. 初始化模型
llm = LLM(
    model="meta-llama/Llama-2-7b-chat-hf",
    tensor_parallel_size=1,           # GPU数量
    gpu_memory_utilization=0.9,       # GPU显存使用比例
    trust_remote_code=True,           # 允许执行远程代码
    dtype="float16",                 # 数据类型
    max_model_len=4096,              # 最大序列长度
)

# 2. 采样参数
sampling_params = SamplingParams(
    temperature=0.7,                 # 温度（0=贪婪）
    top_p=0.95,                      # Nucleus采样
    max_tokens=512,                  # 最大生成token数
    stop=["<|endoftext|>"],         # 停止词
)

# 3. 单次推理
outputs = llm.generate(["What is the capital of France?", "Hello, world!"], sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}")
    print(f"Tokens: {len(output.outputs[0].token_ids)}")

# 4. 批量推理
prompts = [
    "Explain quantum computing in simple terms:",
    "Write a Python function to sort a list:",
    "What are the benefits of exercise?",
]
outputs = llm.generate(prompts, sampling_params)
```

### OpenAI兼容API

```python
"""
vLLM提供OpenAI兼容的API接口
"""

# 启动服务器
"""
vllm serve meta-llama/Llama-2-7b-chat-hf \
    --dtype half \
    --port 8000 \
    --tensor-parallel-size 2
"""

# Python客户端调用
import openai

client = openai.OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1"
)

# Chat Completion
response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-chat-hf",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7,
    max_tokens=100
)

print(response.choices[0].message.content)
```

---

## 流式输出

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-chat-hf")
sampling_params = SamplingParams(max_tokens=200, temperature=0.7)

# 流式生成
outputs = llm.generate(["Write a story about AI:"], sampling_params, use_chunked_prefix=False)

for output in outputs:
    # output.outputs[0].text 包含已生成的所有文本
    # output.outputs[0].delta 包含最新生成的文本
    print(output.outputs[0].text, end="", flush=True)
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第九章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
││
│   1. vLLM核心特性                                                   │
│      ├─ PagedAttention: 显存分页管理                                │
│      ├─ Continuous Batching: 动态批次                              │
│      └─ 吞吐提升10-20倍                                             │
│                                                                     │
│   2. 使用方法                                                       │
│      ├─ LLM类加载模型                                              │
│      ├─ SamplingParams设置采样参数                                 │
│      └─ generate()进行推理                                         │
│                                                                     │
│   3. API服务                                                        │
│      └─ OpenAI兼容的REST API                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**章节完成！🎉**
