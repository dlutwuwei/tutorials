# 第十章：TensorRT与ONNX部署

> 本章目标：掌握模型部署的全流程

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [ONNX基础](#onnx基础)
3. [TensorRT优化](#tensorrt优化)
4. [部署实践](#部署实践)
5. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解ONNX的作用和优势                                           │
│  ├─ 了解TensorRT优化流程                                           │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够将PyTorch模型转换为ONNX                                    │
│  ├─ 能够使用TensorRT进行推理优化                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## ONNX基础

```python
import torch
import torch.onnx

# 1. PyTorch -> ONNX转换
model = torch.load("model.pt")
model.eval()

# 创建示例输入
dummy_input = torch.randn(1, 3, 224, 224)

# 导出ONNX
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=17
)

# 2. ONNX Runtime推理
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")

# 推理
input_data = numpy.random.randn(1, 3, 224, 224).astype(numpy.float32)
output = session.run(None, {"input": input_data})
```

---

## TensorRT优化

```python
"""
TensorRT优化流程:

1. PyTorch -> ONNX
2. ONNX -> TensorRT Engine
3. TensorRT推理
"""

import tensorrt as trt

# 创建Builder和Network
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# 解析ONNX
parser = trt.OnnxParser(network, logger)
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# Build Engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
config.set_flag(trt.BuilderFlag.FP16)  # 启用FP16

engine = builder.build_serialized_network(network, config)

# 保存Engine
with open("model.engine", "wb") as f:
    f.write(engine)

# TensorRT推理
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine)
context = engine.create_execution_context()
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第十章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. ONNX                                                          │
│      ├─ 模型交换格式                                               │
│      └─ 跨框架部署                                                │
│                                                                     │
│   2. TensorRT                                                      │
│      ├─ NVIDIA推理优化器                                          │
│      └─ FP16/INT8优化                                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**章节完成！🎉**
