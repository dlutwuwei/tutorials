# 附录B：推荐资源清单

> 本附录整理了学习大模型推理工程推荐的优质资源

---

## 目录

1. [必读论文](#必读论文)
2. [官方文档](#官方文档)
3. [在线课程](#在线课程)
4. [开源项目](#开源项目)
5. [工具库](#工具库)
6. [社区与博客](#社区与博客)

---

## 必读论文

### 基础理论

| 论文 | 年份 | 链接 | 说明 |
|------|------|------|------|
| Attention Is All You Need | 2017 | [arXiv](https://arxiv.org/abs/1706.03762) | Transformer原始论文 |
| Layer Normalization | 2016 | [arXiv](https://arxiv.org/abs/1607.06450) | LayerNorm原理 |
| Batch Normalization | 2015 | [arXiv](https://arxiv.org/abs/1502.03167) | BatchNorm原理 |

### Transformer变体

| 论文 | 年份 | 链接 | 说明 |
|------|------|------|------|
| RoFormer | 2021 | [arXiv](https://arxiv.org/abs/2104.09864) | RoPE位置编码 |
| FlashAttention-2 | 2023 | [arXiv](https://arxiv.org/abs/2307.08691) | Flash Attention优化 |
| GLU Variants Improve Transformer | 2020 | [arXiv](https://arxiv.org/abs/2002.05202) | SwiGLU激活 |

### 大语言模型

| 论文 | 年份 | 链接 | 说明 |
|------|------|------|------|
| GPT-3 | 2020 | [arXiv](https://arxiv.org/abs/2005.14165) | GPT系列基础 |
| LLaMA | 2023 | [arXiv](https://arxiv.org/abs/2302.13971) | LLaMA开源模型 |
| LLaMA 2 | 2023 | [arXiv](https://arxiv.org/abs/2307.09288) | LLaMA改进版 |
| Mistral 7B | 2023 | [arXiv](https://arxiv.org/abs/2310.06825) | 高效模型设计 |
| DeepSeek-V2 | 2024 | [arXiv](https://arxiv.org/abs/2405.04434) | MoE架构 |

### 推理优化

| 论文 | 年份 | 链接 | 说明 |
|------|------|------|------|
| vLLM | 2023 | [arXiv](https://arxiv.org/abs/2309.06180) | PagedAttention |
| GPTQ | 2023 | [arXiv](https://arxiv.org/abs/2210.17323) | GPT量化方法 |
| AWQ | 2024 | [arXiv](https://arxiv.org/abs/2306.00978) | 激活感知量化 |
| TensorRT-LLM | 2023 | [GitHub](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA推理优化 |

---

## 官方文档

### 深度学习框架

| 资源 | 链接 |
|------|------|
| PyTorch | https://pytorch.org/docs/ |
| Transformers | https://huggingface.co/docs/transformers/ |
| Accelerate | https://huggingface.co/docs/accelerate/ |

### 推理框架

| 资源 | 链接 |
|------|------|
| vLLM | https://docs.vllm.ai/ |
| TensorRT | https://docs.nvidia.com/deeplearning/tensorrt/ |
| ONNX Runtime | https://onnxruntime.ai/docs/ |
| llama.cpp | https://github.com/ggerganov/llama.cpp |

### 部署工具

| 资源 | 链接 |
|------|------|
| FastAPI | https://fastapi.tiangolo.com/ |
| Docker | https://docs.docker.com/ |
| Kubernetes | https://kubernetes.io/docs/ |

---

## 在线课程

### 系统课程

| 课程 | 来源 | 链接 |
|------|------|------|
| CS224N | Stanford | https://web.stanford.edu/class/cs224n/ |
| CS329S | Stanford | https://cs329s.stanford.edu/ |
| Full Stack LLM |.fullstackdeeplearning | https://fullstackdeeplearning.com/llm-bootcamp/ |

### 教程资源

| 资源 | 说明 |
|------|------|
| PyTorch Tutorials | 官方入门教程 |
| Hugging Face Course | Transformers最佳实践 |
| Lil'Log | 深度学习深入解析 |

---

## 开源项目

### 必读源码

| 项目 | Stars | 说明 |
|------|-------|------|
| [vLLM](https://github.com/vllm-project/vllm) | 15k+ | 高性能推理框架 |
| [llama.cpp](https://github.com/ggerganov/llama.cpp) | 60k+ | 纯C/C++推理 |
| [transformers](https://github.com/huggingface/transformers) | 120k+ | 模型库 |
| [DeepSpeed](https://github.com/microsoft/DeepSpeed) | 30k+ | 训练推理优化 |

### 学习参考

| 项目 | 说明 |
|------|------|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | 最小的GPT实现 |
| [llm-from-scratch](https://github.com/dvgodoy/llm-from-scratch) | 从零实现LLM |
| [minGPT](https://github.com/karpathy/minGPT) | 简洁GPT实现 |

---

## 工具库

### 推理优化

| 库 | 说明 | 安装 |
|------|------|------|
| vLLM | 高吞吐推理 | `pip install vllm` |
| bitsandbytes | 量化支持 | `pip install bitsandbytes` |
| auto-gptq | GPTQ量化 | `pip install auto-gptq` |
| awq | AWQ量化 | `pip install awq` |

### 开发工具

| 库 | 说明 |
|------|------|
| black | 代码格式化 |
| ruff | 代码检查 |
| mypy | 类型检查 |
| pre-commit | Git hooks |

### 监控工具

| 库 | 说明 |
|------|------|
| tensorboard | 训练可视化 |
| wandb | 实验追踪 |
| prometheus | 指标收集 |
| grafana | 可视化仪表盘 |

---

## 社区与博客

### 技术博客

| 博客 | 说明 |
|------|------|
| [Hugging Face Blog](https://huggingface.co/blog) | 模型和工具更新 |
| [OpenAI Blog](https://openai.com/blog) | AI前沿 |
| [Google AI Blog](https://blog.research.google/) | 研究进展 |
| [Lil'Log](https://lilianweng.github.io/) | 深度技术解析 |

### 可视化教程

| 资源 | 说明 |
|------|------|
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Transformer可视化 |
| [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | GPT-2可视化 |
| [Jay Alammar's Blog](https://jalammar.github.io/) | 大量图解教程 |

### 社区

| 社区 | 说明 |
|------|------|
| Reddit r/MachineLearning | ML讨论 |
| Reddit r/LocalLLaMA | 本地LLM |
| Hugging Face Discord | HF社区 |
| GitHub Discussions | 各项目讨论区 |

---

## 学习路径建议

```
┌─────────────────────────────────────────────────────────────────────┐
│                        推荐学习路径                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   第1步: 基础理论                                                   │
│   ├─ 阅读 Attention Is All You Need                               │
│   ├─ 完成 PyTorch 官方教程                                          │
│   └─ 跑通 transformers 快速开始                                     │
│                                                                     │
│   第2步: 深入理解                                                   │
│   ├─ 阅读 LLaMA 论文                                                │
│   ├─ 阅读 Flash Attention 论文                                     │
│   └─ 阅读 vLLM 论文                                                │
│                                                                     │
│   第3步: 实践动手                                                   │
│   ├─ 实现 nanoGPT                                                  │
│   ├─ 使用 vLLM 部署模型                                            │
│   └─ 完成本教程项目                                                │
│                                                                     │
│   第4步: 进阶优化                                                   │
│   ├─ 阅读量化相关论文                                               │
│   ├─ 阅读 TensorRT 文档                                              │
│   └─ 尝试自己优化推理性能                                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**附录B完成！**
