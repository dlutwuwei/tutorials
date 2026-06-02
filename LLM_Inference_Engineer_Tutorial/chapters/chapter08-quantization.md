# 第八章：模型量化技术

> 本章目标：理解模型量化的原理，掌握INT8/INT4量化方法

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [量化基础](#量化基础)
3. [量化方法](#量化方法)
4. [GPTQ量化](#gptq量化)
5. [AWQ量化](#awq量化)
6. [GGUF格式](#gguf格式)
7. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第八章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解FP16/BF16/INT8/INT4的区别                                  │
│  ├─ 掌握动态量化和静态量化                                           │
│  └─ 了解GPTQ和AWQ的原理                                             │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够使用bitsandbytes进行量化                                    │
│  └─ 能够使用llama.cpp进行量化推理                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 量化基础

```
┌─────────────────────────────────────────────────────────────────────┐
│                        数值精度对比                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   格式      │ 位宽  │  范围                │ 精度    │ 使用场景      │
│  ─────────────────────────────────────────────────────────────     │
│   FP32      │ 32bit │ ±3.4e38            │ 7位数字 │ 训练、推理    │
│   FP16      │ 16bit │ ±65504             │ 3-4位   │ 加速、节省显存│
│   BF16      │ 16bit │ ±3.4e38            │ 7位数字 │ 训练首选      │
│   INT8      │  8bit │ -128 ~ 127         │ 整数    │ 量化推理      │
│   INT4      │  4bit │ -8 ~ 7             │ ~0.06   │ 极致压缩      │
│                                                                     │
│   量化本质: 用低精度整数近似表示高精度浮点数                         │
│                                                                     │
│   Q = round(R / scale + zero_point)                                │
│   R = scale * (Q - zero_point)                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 量化方法

```python
import torch
import torch.nn as nn

# 1. 动态量化 (Dynamic Quantization)
# 权重在推理时动态转换为INT8

def dynamic_quantize(model):
    """动态量化 - 最简单"""
    quantized_model = torch.quantization.quantize_dynamic(
        model,  # 模型
        {nn.Linear, nn.LSTM, nn.GRU},  # 需要量化的层类型
        dtype=torch.qint8  # 量化精度
    )
    return quantized_model

# 2. 静态量化 (Static Quantization)
# 需要校准数据来确定量化参数

def static_quantize(model, calibration_data):
    """静态量化 - 需要校准"""
    model.eval()
    
    # 准备模型
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)
    
    # 校准
    with torch.no_grad():
        for batch in calibration_data:
            model(batch)
    
    # 转换
    quantized_model = torch.quantization.convert(model, inplace=True)
    return quantized_model

# 3. 量化感知训练 (QAT)
# 在训练过程中模拟量化

def setup_qat(model):
    """量化感知训练"""
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    torch.quantization.prepare_qat(model, inplace=True)
    return model
```

---

## GPTQ量化

```python
"""
GPTQ (Generative Pretrained Transformer Quantization)

核心思想:
- 使用校准数据计算最优量化参数
- 对权重进行逐层量化，最小化重建误差
- 使用Cholesky分解加速

优势:
- 4bit量化效果好
- 推理速度快
"""

# 使用AutoGPTQ进行量化
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

def quantize_with_gptq(model_path, output_path, bits=4, dataset="c4"):
    """GPTQ量化"""
    
    # 加载模型
    model = AutoGPTQForCausalLM.from_pretrained(
        model_path,
        revision="main",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # 量化配置
    quantize_config = BaseQuantizeConfig(
        bits=bits,           # 量化位数
        desc_act=True,      # 激活顺序（更好的效果）
        group_size=-1,       # -1表示按通道量化
    )
    
    # 加载校准数据
    # ...
    
    # 量化
    model.quantize(tokenizer, calibration_dataset)
    
    # 保存
    model.save_quantized(output_path)
```

---

## GGUF格式

```python
"""
GGUF (GPT-Generated Unified Format)

llama.cpp使用的量化格式

支持多种量化精度:
- Q4_K: 4bit，K-quant
- Q5_K: 5bit，K-quant  
- Q8_0: 8bit，整形
- F16:  半精度
- F32:  单精度
"""

# 使用llama.cpp转换模型
"""
# 安装llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# 转换模型为GGUF格式
python convert.py /path/to/llama/model --outfile model.gguf --outtype q4_k

# 推理
./quantize model.gguf model-q4_k.gguf Q4_K
./main -m model-q4_k.gguf -n 128 -t 8
"""
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第八章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 量化基础                                                       │
│      ├─ 用低精度近似高精度                                        │
│      └─ 精度权衡: FP32 > INT8 > INT4                              │
│                                                                     │
│   2. 量化方法│
│      ├─ 动态量化: 最简单，效果一般                                 │
│      ├─ 静态量化: 需要校准，效果更好                               │
│      └─ QAT: 训练时模拟，效果最好                                 │
│                                                                     │
│   3. 主流量化方案                                                   │
│      ├─ GPTQ: GPTQ量化，4bit效果好                                │
│      ├─ AWQ: 激活感知量化，效果更好                                │
│      └─ GGUF: llama.cpp格式                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

**章节完成！🎉**
