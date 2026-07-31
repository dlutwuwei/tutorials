import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

from model import MnistClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_cnn.pt"
CANVAS_SIZE = 280
BRUSH_SIZE = 20


class DigitRecognizer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("手写数字识别")
        self.root.resizable(False, False)

        self.model = MnistClassifier()
        if not MODEL_PATH.exists():
            messagebox.showerror("模型不存在", "请先运行 train.py 训练模型")
            self.root.destroy()
            return
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        self.model.eval()

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_point = None

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross",
        )
        self.canvas.pack(padx=16, pady=16)
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw_line)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=(0, 12))
        tk.Button(button_frame, text="识别", width=10, command=self.predict).pack(
            side=tk.LEFT, padx=6
        )
        tk.Button(button_frame, text="清空", width=10, command=self.clear).pack(
            side=tk.LEFT, padx=6
        )

        self.result = tk.Label(root, text="请绘制 0～9", font=("Arial", 22))
        self.result.pack(pady=(0, 16))

    def start_drawing(self, event: tk.Event) -> None:
        self.last_point = (event.x, event.y)

    def draw_line(self, event: tk.Event) -> None:
        if self.last_point is None:
            return
        current = (event.x, event.y)
        self.canvas.create_line(
            *self.last_point,
            *current,
            fill="white",
            width=BRUSH_SIZE,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self.draw.line(
            [self.last_point, current],
            fill=255,
            width=BRUSH_SIZE,
            joint="curve",
        )
        self.last_point = current

    def stop_drawing(self, _event: tk.Event) -> None:
        self.last_point = None

    def clear(self) -> None:
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result.config(text="请绘制 0～9")

    def preprocess(self) -> torch.Tensor | None:
        bbox = self.image.getbbox()
        if bbox is None:
            return None

        digit = self.image.crop(bbox)
        width, height = digit.size
        scale = 20 / max(width, height)
        digit = digit.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
        digit = ImageOps.pad(digit, (28, 28), color=0, centering=(0.5, 0.5))
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        return transform(digit).unsqueeze(0)

    @torch.inference_mode()
    def predict(self) -> None:
        image = self.preprocess()
        if image is None:
            self.result.config(text="请先绘制数字")
            return

        probabilities = self.model(image).softmax(dim=1)[0]
        digit = int(probabilities.argmax())
        confidence = float(probabilities[digit])
        self.result.config(text=f"识别结果：{digit}（{confidence:.1%}）")


def main() -> None:
    root = tk.Tk()
    DigitRecognizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
