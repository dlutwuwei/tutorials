# 附录C：术语表

> 本附录汇总了大模型推理工程中常见的专业术语

---

## 目录

1. [模型相关术语](#模型相关术语)
2. [推理优化术语](#推理优化术语)
3. [系统部署术语](#系统部署术语)
4. [性能指标术语](#性能指标术语)

---

## 模型相关术语

### 基础概念

| 术语 | 英文 | 解释 |
|------|------|------|
| 大语言模型 | LLM (Large Language Model) | 参数规模数十亿的自然语言处理模型 |
| Transformer | - | 基于自注意力的模型架构 |
| 注意力机制 | Attention | 根据相关性加权聚合信息 |
| 自注意力 | Self-Attention | Query、Key、Value来自同一输入 |
| 多头注意力 | Multi-Head Attention | 多个注意力头并行学习 |

### 模型架构

| 术语 | 英文 | 解释 |
|------|------|------|
| Encoder | - | Transformer编码器，双向注意力 |
| Decoder | - | Transformer解码器，因果注意力 |
| 因果语言模型 | Causal LM | 单向注意力，只能看到过去 |
| 前馈网络 | FFN | Feed-Forward Network |
| 位置编码 | Positional Encoding | 编码序列位置信息 |

### 位置编码变体

| 术语 | 英文 | 解释 |
|------|------|------|
| 绝对位置编码 | Absolute PE | 每个位置独立编码 |
| 相对位置编码 | Relative PE | 编码token间的相对距离 |
| 旋转位置编码 | RoPE | 旋转操作编码位置 |
| ALiBi | - | Attention with Linear Biases |

---

## 推理优化术语

### 量化相关

| 术语 | 英文 | 解释 |
|------|------|------|
| 量化 | Quantization | 从高精度到低精度转换 |
| 动态量化 | Dynamic Quantization | 推理时动态转换 |
| 静态量化 | Static Quantization | 离线校准后转换 |
| INT8/INT4 | - | 8位/4位整数量化 |
| FP16/BF16 | - | 半精度/脑浮点格式 |
| GPTQ | - | 分层重建的GPT量化方法 |
| AWQ | - | 激活感知权重量化 |
| GGUF | - | llama.cpp的量化格式 |

### 注意力优化

| 术语 | 英文 | 解释 |
|------|------|------|
| KV Cache | - | 缓存Key和Value |
| Flash Attention | - | IO感知的注意力计算 |
| PagedAttention | - | 分页管理的KV Cache |
| Grouped Query Attention | GQA | 分组查询注意力 |

### 并行策略

| 术语 | 英文 | 解释 |
|------|------|------|
| 数据并行 | Data Parallelism | 多GPU复制模型 |
| 张量并行 | Tensor Parallelism | 模型参数分片 |
| 流水线并行 | Pipeline Parallelism | 层间流水 |
| 序列并行 | Sequence Parallelism | 序列维度分片 |

---

## 系统部署术语

### 部署架构

| 术语 | 英文 | 解释 |
|------|------|------|
| API服务 | API Service | 提供HTTP接口 |
| 流式输出 | Streaming | 边生成边返回 |
| 负载均衡 | Load Balancing | 分配请求到多实例 |
| 健康检查 | Health Check | 检测服务状态 |

### 容器化

| 术语 | 英文 | 解释 |
|------|------|------|
| Docker | - | 容器化平台 |
| 镜像 | Image | 应用打包格式 |
| 容器 | Container | 镜像运行实例 |
| docker-compose | - | 多容器编排 |
| Kubernetes | K8s | 容器编排系统 |

### 监控运维

| 术语 | 英文 | 解释 |
|------|------|------|
| Prometheus | - | 指标收集系统 |
| Grafana | - | 可视化仪表盘 |
| 日志 | Logging | 记录运行信息 |
| 链路追踪 | Tracing | 请求全链路追踪 |

---

## 性能指标术语

### 延迟指标

| 术语 | 英文 | 全称 | 解释 |
|------|------|------|------|
| TTFT | - | Time To First Token | 首个token生成时间 |
| TPOT | - | Time Per Output Token | 每个token平均时间 |
| E2EL | - | End-to-End Latency | 端到端延迟 |
| Prefill | - | - | 首次处理输入prompt |
| Decode | - | - | 自回归生成token |

### 吞吐指标

| 术语 | 英文 | 解释 |
|------|------|------|
| Tokens/s | - | 每秒生成token数 |
| RPS | Requests Per Second | 每秒请求数 |
| Throughput | - | 系统吞吐量 |
| Latency | - | 响应延迟 |

### 资源指标

| 术语 | 英文 | 解释 |
|------|------|------|
| GPU利用率 | - | GPU计算使用率 |
| 显存占用 | VRAM Usage | GPU显存使用量 |
| CPU利用率 | - | CPU使用率 |
| 内存占用 | Memory Usage | RAM使用量 |

### 批处理术语

| 术语 | 英文 | 解释 |
|------|------|------|
| Batch Size | - | 批处理大小 |
| Static Batching | - | 静态批处理 |
| Continuous Batching | - | 动态批处理 |
| Iteration | - | 迭代步 |

---

## 常见缩写

| 缩写 | 全称 |
|------|------|
| LLM | Large Language Model |
| LM | Language Model |
| RLHF | Reinforcement Learning from Human Feedback |
| PEFT | Parameter Efficient Fine-Tuning |
| LoRA | Low-Rank Adaptation |
| SFT | Supervised Fine-Tuning |
| DPO | Direct Preference Optimization |
| MoE | Mixture of Experts |
| MLA | Multi-head Latent Attention |

---

**附录C完成！🎉**

---

## 教程全部完成！

感谢你完成本教程的全部内容。祝你学习顺利，求职成功！

如有任何问题，欢迎随时交流。
