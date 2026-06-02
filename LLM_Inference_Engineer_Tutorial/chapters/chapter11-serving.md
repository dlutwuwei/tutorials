# 第十一章：推理服务化与工程实践

> 本章目标：掌握大模型推理服务的工程化部署

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [FastAPI推理服务](#fastapi推理服务)
3. [Docker容器化部署](#docker容器化部署)
4. [服务监控与日志](#服务监控与日志)
5. [高可用架构](#高可用架构)
6. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十一章学习目标                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解推理服务的架构设计                                           │
│  ├─ 了解Docker部署流程                                              │
│  └─ 理解高可用服务的关键组件                                         │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够使用FastAPI构建推理服务                                      │
│  ├─ 能够Docker化部署推理服务                                         │
│  └─ 能够实现基本的监控和日志                                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## FastAPI推理服务

```python
"""
FastAPI推理服务

FastAPI是一个现代、快速的Python Web框架
- 自动API文档
- 类型安全
- 高性能（基于Starlette）
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Iterator
import asyncio
import uvicorn
from contextlib import asynccontextmanager

# 全局变量
llm_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global llm_engine
    # 启动时加载模型
    print("Loading LLM model...")
    from vllm import LLM
    llm_engine = LLM(
        model="meta-llama/Llama-2-7b-chat-hf",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9
    )
    print("Model loaded successfully!")
    yield
    # 关闭时清理资源
    print("Shutting down...")

# 创建FastAPI应用
app = FastAPI(
    title="LLM Inference API",
    description="High-performance LLM inference service",
    version="1.0.0",
    lifespan=lifespan
)

# ==================== 请求/响应模型 ====================

class Message(BaseModel):
    """聊天消息"""
    role: str = Field(..., description="角色: system, user, assistant")
    content: str = Field(..., description="消息内容")

class ChatRequest(BaseModel):
    """聊天请求"""
    messages: List[Message] = Field(..., description="消息列表")
    model: str = Field(default="meta-llama/Llama-2-7b-chat-hf")
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = Field(default=False, description="是否流式输出")
    top_p: float = Field(default=0.95, ge=0, le=1)

class Choice(BaseModel):
    """回复选项"""
    index: int
    message: Message
    finish_reason: str

class Usage(BaseModel):
    """Token使用量"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatResponse(BaseModel):
    """聊天响应"""
    model: str
    choices: List[Choice]
    usage: Usage

# ==================== API端点 ====================

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "model": "loaded"}

@app.get("/models")
async def list_models():
    """列出可用模型"""
    return {
        "models": [
            {
                "id": "meta-llama/Llama-2-7b-chat-hf",
                "object": "model",
                "owned_by": "meta"
            }
        ]
    }

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """
    Chat Completion接口 - OpenAI兼容
    """
    if llm_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # 转换消息为prompt
    prompt = format_messages(request.messages)
    
    # 调用推理
    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.max_tokens
    )
    
    outputs = llm_engine.generate([prompt], sampling_params)
    output = outputs[0]
    
    # 构建响应
    response_text = output.outputs[0].text
    return ChatResponse(
        model=request.model,
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=response_text),
                finish_reason="stop"
            )
        ],
        usage=Usage(
            prompt_tokens=len(output.prompt_token_ids),
            completion_tokens=len(output.outputs[0].token_ids),
            total_tokens=len(output.prompt_token_ids) + len(output.outputs[0].token_ids)
        )
    )

@app.post("/v1/chat/completions/stream")
async def chat_completions_stream(request: ChatRequest):
    """
    流式Chat Completion
    """
    if llm_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    prompt = format_messages(request.messages)
    
    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.max_tokens,
        stream=True
    )
    
    return StreamingResponse(
        generate_stream(llm_engine, prompt, sampling_params, request.model),
        media_type="text/event-stream"
    )

# ==================== 辅助函数 ====================

def format_messages(messages: List[Message]) -> str:
    """将消息列表转换为prompt"""
    formatted = []
    for msg in messages:
        if msg.role == "system":
            formatted.append(f"System: {msg.content}")
        elif msg.role == "user":
            formatted.append(f"User: {msg.content}")
        elif msg.role == "assistant":
            formatted.append(f"Assistant: {msg.content}")
    return "\n".join(formatted)

async def generate_stream(llm_engine, prompt, sampling_params, model_name):
    """生成流式响应"""
    generator = llm_engine.generate([prompt], sampling_params)
    
    for output in generator:
        delta = output.outputs[0].text
        chunk = f'data: {{"choices":[{{"delta":{{"content":"{escape_json(delta)}"}}}}]}}\n\n'
        yield chunk
        await asyncio.sleep(0.01)
    
    yield "data: [DONE]\n\n"

def escape_json(text: str) -> str:
    """转义JSON特殊字符"""
    return text.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')

# ==================== 启动服务 ====================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # vLLM建议单worker
        log_level="info"
    )
```

---

## Docker容器化部署

### Dockerfile

```dockerfile
# Dockerfile - LLM Inference Service

# 基础镜像
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TRANSFORMERS_CACHE=/app/models

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.10 /usr/bin/python

# 升级pip
RUN pip install --no-cache-dir --upgrade pip

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY app/ ./app/

# 创建模型目录
RUN mkdir -p /app/models

# 暴露端口
EXPOSE 8000

# 共享内存设置（大模型推理需要）
ENV PYTHONUNBUFFERED=1

# 启动命令
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### requirements.txt

```txt
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.4.0
vllm>=0.2.0
transformers>=4.35.0
torch>=2.0.0
numpy>=1.24.0
python-multipart>=0.0.6
sse-starlette>=2.0.0
```

### docker-compose.yml

```yaml
version: '3.8'

services:
  llm-inference:
    build:
      context: .
      dockerfile: Dockerfile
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
      - NVIDIA_VISIBLE_DEVICES=all
      - MODEL_NAME=meta-llama/Llama-2-7b-chat-hf
    volumes:
      - model-cache:/app/models
    shm_size: '16gb'  # 重要: 共享内存配置
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

volumes:
  model-cache:
```

### 部署命令

```bash
# 构建镜像
docker build -t llm-inference:v1.0 .

# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f llm-inference

# 停止服务
docker-compose down
```

---

## 服务监控与日志

```python
"""
推理服务监控

关键指标:
- 请求延迟 (latency)
- 吞吐量 (throughput)
- GPU利用率
- 显存使用
- Token生成速度
"""

import time
import logging
from functools import wraps
from prometheus_client import Counter, Histogram, Gauge, generate_latest

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Prometheus指标
REQUEST_COUNT = Counter(
    'llm_requests_total',
    'Total number of requests',
    ['endpoint', 'status']
)

REQUEST_LATENCY = Histogram(
    'llm_request_latency_seconds',
    'Request latency in seconds',
    ['endpoint']
)

TOKEN_COUNT = Counter(
    'llm_tokens_total',
    'Total number of tokens generated',
    ['type']  # prompt / completion
)

GPU_MEMORY_USAGE = Gauge(
    'gpu_memory_usage_bytes',
    'GPU memory usage in bytes',
    ['device']
)

ACTIVE_REQUESTS = Gauge(
    'active_requests',
    'Number of active requests'
)

def track_request_metrics(endpoint: str):
    """请求指标追踪装饰器"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            ACTIVE_REQUESTS.inc()
            
            try:
                result = await func(*args, **kwargs)
                REQUEST_COUNT.labels(endpoint=endpoint, status='success').inc()
                return result
            except Exception as e:
                REQUEST_COUNT.labels(endpoint=endpoint, status='error').inc()
                raise
            finally:
                ACTIVE_REQUESTS.dec()
                elapsed = time.time() - start_time
                REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
                logger.info(f"{endpoint} completed in {elapsed:.3f}s")
        
        return wrapper
    return decorator

def update_gpu_metrics():
    """更新GPU指标"""
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            reserved = torch.cuda.memory_reserved(i)
            GPU_MEMORY_USAGE.labels(device=f"cuda:{i}").set(allocated)

# 健康检查端点
@app.get("/metrics")
async def metrics():
    """Prometheus指标端点"""
    update_gpu_metrics()
    return generate_latest()
```

---

## 高可用架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        高可用推理服务架构                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│                         ┌─────────────┐                            │
│                         │   Client    │                            │
│                         └──────┬──────┘                            │
│                                │                                    │
│                                ▼                                    │
│                         ┌─────────────┐                            │
│                         │ Load Balancer│                           │
│                         │  (Nginx/LB) │                            │
│                         └──────┬──────┘                            │
│                                │                                    │
│              ┌─────────────────┼─────────────────┐                 │
│              │                 │                 │                 │
│              ▼                 ▼                 ▼                 │
│        ┌─────────┐       ┌─────────┐       ┌─────────┐           │
│        │ Instance│       │ Instance│       │ Instance│           │
│        │   #1    │       │   #2    │       │   #N    │           │
│        │ (GPU)   │       │ (GPU)   │       │ (GPU)   │           │
│        └────┬────┘       └────┬────┘       └────┬────┘           │
│             │                 │                 │                 │
│             └─────────────────┼─────────────────┘                 │
│                               ▼                                   │
│                        ┌─────────────┐                            │
│                        │ Model Files │                            │
│                        │  (共享存储) │                            │
│                        │   S3/NFS    │                            │
│                        └─────────────┘                            │
│                                                                     │
│   关键组件:                                                          │
│   - Nginx: 负载均衡                                                │
│   - Docker: 容器化部署                                              │
│   - Kubernetes: 自动扩缩容                                          │
│   - Prometheus: 监控                                                │
│   - Grafana: 可视化                                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十一章知识总结                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. FastAPI推理服务                                                │
│      ├─ OpenAI兼容API                                             │
│      ├─ 流式输出                                                   │
│      └─ 类型安全                                                   │
│                                                                     │
│   2. Docker部署                                                     │
│      ├─ 容器化镜像                                                 │
│      ├─ docker-compose编排                                         │
│      └─ GPU支持                                                    │
│                                                                     │
│   3. 监控日志                                                       │
│      ├─ Prometheus指标                                            │
│      └─ 日志追踪                                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**章节完成！🎉**
