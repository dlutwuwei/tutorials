# MNIST 手写数字识别

## 文件

- `model.py`：卷积神经网络
- `train.py`：训练、验证并保存最佳模型
- `app.py`：手写数字识别桌面程序
- `mnist_cnn.pt`：已训练模型
- `requirements.txt`：依赖版本
- `.venv/`：本地虚拟环境（不提交）

## 环境

首次：

```bash
cd tutorials/LLM_Inference_Engineer_Tutorial/test/mnist_digit_recognizer
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

之后每次使用前：

```bash
source .venv/bin/activate
```

若 shell 里配置了 `python`/`pip` 别名且挡住了 venv，用：

```bash
python -m pip install -r requirements.txt
# 或
.venv/bin/python -m pip install -r requirements.txt
```

`app.py` 依赖 Tkinter。macOS Homebrew Python 需额外安装：

```bash
brew install python-tk@3.13
```

Linux 环境安装 `python3-tk`。

## 训练

```bash
source .venv/bin/activate
python train.py --epochs 5
```

MNIST 数据自动下载至项目根目录的 `data/`，最佳模型保存为当前目录的 `mnist_cnn.pt`。

## 启动识别程序

```bash
source .venv/bin/activate
python app.py
```

在黑色画布中用鼠标绘制一个数字，点击“识别”查看结果。
