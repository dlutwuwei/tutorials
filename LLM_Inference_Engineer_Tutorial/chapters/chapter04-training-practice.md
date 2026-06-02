# 第四章：神经网络训练实战

> 本章目标：掌握完整的神经网络训练流程，学会调试和优化训练过程

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [完整训练流程](#完整训练流程)
   - [数据准备](#数据准备)
   - [模型定义](#模型定义)
   - [训练循环](#训练循环)
3. [早停与模型保存](#早停与模型保存)
4. [可视化工具](#可视化工具)
   - [TensorBoard](#tensorboard)
   - [Weights & Biases](#weights--biases)
5. [调试与优化](#调试与优化)
   - [常见问题](#常见问题)
   - [调试技巧](#调试技巧)
6. [项目：MNIST分类实战](#项目mnist分类实战)
7. [本章小结](#本章小结)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第四章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 理解完整训练流程的各个环节                                       │
│  ├─ 掌握早停和模型保存的最佳实践                                     │
│  └─ 学会使用可视化工具监控训练                                       │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够实现完整的训练流程                                           │
│  ├─ 能够调试和优化训练过程                                           │
│  └─ 能够使用TensorBoard分析训练结果                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 完整训练流程

### 数据准备

```python
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def prepare_data(data_dir='./data', batch_size=64):
    """
    准备MNIST数据集
    """
    # 数据变换
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),      # 随机旋转
        transforms.RandomAffine(0, 0.1),     # 随机仿射变换
        transforms.ToTensor(),               # 转为张量 [0,1]
        transforms.Normalize((0.1307,), (0.3081,))  # 标准化
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 加载数据
    full_train_dataset = datasets.MNIST(
        data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.MNIST(
        data_dir, train=False, transform=val_transform
    )
    
    # 划分训练集和验证集 (90% / 10%)
    train_size = int(0.9 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size]
    )
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

# 使用
train_loader, val_loader, test_loader = prepare_data()
print(f"训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
print(f"验证集: {len(val_loader.dataset)} 样本")
print(f"测试集: {len(test_loader.dataset)} 样本")
```

### 模型定义

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    """
    用于MNIST的CNN模型
    """
    
    def __init__(self, num_classes=10):
        super().__init__()
        
        # 第一个卷积块
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14
            nn.Dropout(0.25)
        )
        
        # 第二个卷积块
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
            nn.Dropout(0.25)
        )
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc(x)
        return x
    
    def get_features(self, x):
        """获取特征向量（用于迁移学习）"""
        x = self.conv1(x)
        x = self.conv2(x)
        return x
```

### 训练循环

```python
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_epoch(model, train_loader, criterion, optimizer, device, scheduler=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        # 统计
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    return total_loss / len(val_loader), 100. * correct / total

def test(model, test_loader, device):
    """测试"""
    model.eval()
    correct = 0
    total = 0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    accuracy = 100. * correct / total
    return accuracy, all_preds, all_targets
```

---

## 早停与模型保存

### 早停机制

```python
class EarlyStopping:
    """
    早停机制：当验证指标不再提升时停止训练
    
    参数:
        patience: 容忍多少个epoch没有改善
        min_delta: 认为有改善的最小变化量
        mode: 'min' 表示指标越小越好（如loss），'max' 表示越大越好（如accuracy）
    """
    
    def __init__(self, patience=10, min_delta=0.0, mode='min', verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, score, epoch):
        """
        检查是否应该早停
        
        Args:
            score: 当前epoch的指标
            epoch: 当前epoch数
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            if self.verbose:
                print(f'Initial best score: {score:.6f}')
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f'New best score: {score:.6f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'No improvement for {self.counter}/{self.patience} epochs')
        
        if self.counter >= self.patience:
            self.early_stop = True
            if self.verbose:
                print(f'Early stopping triggered! Best epoch: {self.best_epoch}')
            return True
        
        return False
    
    def reset(self):
        """重置早停状态"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
```

### 模型保存与加载

```python
import torch
import os

class ModelCheckpoint:
    """
    模型检查点管理
    """
    
    def __init__(self, save_dir='./checkpoints', mode='min', save_best_only=True):
        self.save_dir = save_dir
        self.mode = mode
        self.save_best_only = save_best_only
        self.best_score = None
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
    
    def save(self, model, optimizer, scheduler, epoch, score, filename=None):
        """
        保存检查点
        """
        if self.save_best_only:
            if self.mode == 'min':
                improved = self.best_score is None or score < self.best_score
            else:
                improved = self.best_score is None or score > self.best_score
            
            if improved:
                self.best_score = score
                filepath = os.path.join(self.save_dir, 'best_model.pt')
                self._save_checkpoint(
                    model, optimizer, scheduler, epoch, score, filepath
                )
                print(f'Best model saved! Score: {score:.6f}')
        else:
            if filename is None:
                filename = f'checkpoint_epoch_{epoch}.pt'
            filepath = os.path.join(self.save_dir, filename)
            self._save_checkpoint(
                model, optimizer, scheduler, epoch, score, filepath
            )
    
    def _save_checkpoint(self, model, optimizer, scheduler, epoch, score, filepath):
        """保存单个检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'score': score
        }
        torch.save(checkpoint, filepath)
    
    @staticmethod
    def load(filepath, model, optimizer=None, scheduler=None, device='cpu'):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint.get('epoch', 0), checkpoint.get('score', None)

# 使用示例
checkpoint = ModelCheckpoint(save_dir='./checkpoints', mode='max')

for epoch in range(100):
    # 训练...
    train_loss, train_acc = train_epoch(...)
    val_loss, val_acc = validate(...)
    
    # 保存最佳模型
    checkpoint.save(model, optimizer, scheduler, epoch, val_acc)
    
    # 早停检查
    if early_stopping(val_acc, epoch):
        break
```

---

## 可视化工具

### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter
import torch

class TensorBoardLogger:
    """
    TensorBoard日志记录器
    """
    
    def __init__(self, log_dir='./runs'):
        self.writer = SummaryWriter(log_dir)
    
    def log_scalar(self, tag, value, step):
        """记录标量"""
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag, tag_scalar_dict, step):
        """记录多个标量"""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag, values, step):
        """记录直方图（用于查看参数分布）"""
        self.writer.add_histogram(tag, values, step)
    
    def log_image(self, tag, img_tensor, step):
        """记录图像"""
        self.writer.add_image(tag, img_tensor, step)
    
    def log_text(self, tag, text, step):
        """记录文本"""
        self.writer.add_text(tag, text, step)
    
    def log_model_graph(self, model, input_tensor):
        """记录模型计算图"""
        self.writer.add_graph(model, input_tensor)
    
    def log_learning_rate(self, lr, step):
        """记录学习率"""
        self.writer.add_scalar('learning_rate', lr, step)
    
    def close(self):
        self.writer.close()

# 训练中使用
logger = TensorBoardLogger(log_dir='./runs/mnist_experiment')

for epoch in range(num_epochs):
    # 训练
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    logger.log_scalar('train/loss', train_loss, epoch)
    logger.log_scalar('train/accuracy', train_acc, epoch)
    
    # 验证
    val_loss, val_acc = validate(model, val_loader, criterion, device)
    logger.log_scalar('val/loss', val_loss, epoch)
    logger.log_scalar('val/accuracy', val_acc, epoch)
    
    # 记录学习率
    lr = optimizer.param_groups[0]['lr']
    logger.log_learning_rate(lr, epoch)
    
    # 每10个epoch记录一次权重分布
    if epoch % 10 == 0:
        for name, param in model.named_parameters():
            logger.log_histogram(f'weights/{name}', param.data, epoch)

logger.close()

# 启动TensorBoard
# tensorboard --logdir=./runs --port=6006
```

### Weights & Biases

```python
import wandb

class WandbLogger:
    """
    WandB日志记录器
    """
    
    def __init__(self, project_name, config=None):
        wandb.init(project=project_name, config=config)
        self.config = wandb.config
    
    def log(self, metrics, step=None):
        """记录指标"""
        wandb.log(metrics, step=step)
    
    def log_image(self, tag, image, caption=None):
        """记录图像"""
        wandb.log({tag: wandb.Image(image, caption=caption)})
    
    def log_table(self, tag, table):
        """记录表格"""
        wandb.log({tag: table})
    
    def watch_model(self, model):
        """监控模型参数和梯度"""
        wandb.watch(model)
    
    def finish(self):
        wandb.finish()

# 使用示例
wandb_logger = WandbLogger(
    project_name='mnist-classification',
    config={
        'learning_rate': 0.001,
        'batch_size': 64,
        'epochs': 20,
        'model': 'CNN'
    }
)

wandb_logger.watch_model(model)

for epoch in range(num_epochs):
    # 训练
    train_loss, train_acc = train_epoch(...)
    
    wandb_logger.log({
        'train/loss': train_loss,
        'train/accuracy': train_acc,
        'epoch': epoch
    })

wandb_logger.finish()
```

---

## 调试与优化

### 常见问题

```
┌─────────────────────────────────────────────────────────────────────┐
│                        训练常见问题                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 梯度消失/爆炸                                                   │
│      症状: loss不变或NaN                                            │
│      解决: 梯度裁剪、残差连接、合适的初始化                          │
│                                                                     │
│   2. 过拟合                                                         │
│      症状: 训练loss下降但验证loss上升                               │
│      解决: Dropout、数据增强、早停、正则化                          │
│                                                                     │
│   3. 欠拟合                                                         │
│      症状: loss一直很高│
│      解决: 增大学习率、增加模型容量、更多epoch                      │
│                                                                     │
│   4. 学习率不合适                                                   │
│      症状: loss震荡或收敛太慢                                       │
│      解决: 使用学习率调度器、尝试不同学习率                        │
│                                                                     │
│   5. Batch Size 太大/太小                                           │
│      症状: 泛化能力差或训练太慢                                     │
│      解决: 小batch泛化好但慢，大batch快但泛化差                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 调试技巧

```python
import torch

def debug_gradient_flow(model):
    """
    检查梯度流，诊断梯度消失/爆炸
    """
    print("\n=== 梯度流检查 ===")
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm < 1e-6:
                status = "⚠️ 梯度消失"
            elif grad_norm > 100:
                status = "🔥 梯度爆炸"
            else:
                status = "✓ 正常"
            print(f"{name:40s}: grad_norm={grad_norm:12.6f} {status}")

def count_parameters(model):
    """统计模型参数"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== 模型参数统计 ===")
    print(f"总参数: {total:,}")
    print(f"可训练参数: {trainable:,}")
    print(f"不可训练参数: {total - trainable:,}")
    return total

def profile_model(model, input_tensor, device='cuda'):
    """
    分析模型性能
    """
    model.eval()
    model.to(device)
    input_tensor = input_tensor.to(device)
    
    # 第一次运行（可能包含初始化开销）
    with torch.no_grad():
        _ = model(input_tensor)
    
    # 正式测量
    if device == 'cuda':
        torch.cuda.synchronize()
    
    import time
    start = time.time()
    
    with torch.no_grad():
        for _ in range(100):
            _ = model(input_tensor)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.time() - start
    print(f"\n=== 性能分析 ===")
    print(f"平均推理时间: {elapsed/100*1000:.2f} ms")
    print(f"吞吐量: {100*1000/elapsed:.2f} samples/sec")
```

---

## 项目：MNIST分类实战

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR

def main():
    # 配置
    config = {
        'data_dir': './data',
        'batch_size': 64,
        'num_epochs': 20,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print(f"使用设备: {config['device']}")
    
    # 准备数据
    train_loader, val_loader, test_loader = prepare_data(
        config['data_dir'], config['batch_size']
    )
    
    # 创建模型
    model = CNN(num_classes=10).to(config['device'])
    count_parameters(model)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # 学习率调度器
    total_steps = len(train_loader) * config['num_epochs']
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config['learning_rate'] * 10,
        total_steps=total_steps,
        pct_start=0.1
    )
    
    # 早停和检查点
    early_stopping = EarlyStopping(patience=10, mode='max')
    checkpoint = ModelCheckpoint(save_dir='./checkpoints', mode='max')
    
    # 训练
    best_acc = 0
    for epoch in range(config['num_epochs']):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{config['num_epochs']}")
        print(f"{'='*50}")
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config['device'], scheduler
        )
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, config['device'])
        
        print(f"\n训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        
        # 保存检查点
        checkpoint.save(model, optimizer, scheduler, epoch, val_acc)
        
        # 早停检查
        if early_stopping(val_acc, epoch):
            print(f"\n早停触发！最佳epoch: {early_stopping.best_epoch}")
            break
        
        # 更新最佳准确率
        if val_acc > best_acc:
            best_acc = val_acc
    
    # 测试
    print(f"\n{'='*50}")
    print("测试阶段")
    print(f"{'='*50}")
    
    # 加载最佳模型
    _, _ = ModelCheckpoint.load(
        './checkpoints/best_model.pt', model, optimizer, scheduler, config['device']
    )
    
    test_acc, preds, targets = test(model, test_loader, config['device'])
    print(f"测试集准确率: {test_acc:.2f}%")

if __name__ == '__main__':
    main()
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第四章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 完整训练流程                                                    │
│      ├─ 数据准备 → 模型定义 → 训练循环                             │
│      └─ 验证 → 测试                                                │
│                                                                     │
│   2. 早停与模型保存                                                  │
│      ├─ EarlyStopping: 防止过拟合                                   │
│      └─ ModelCheckpoint: 保存最佳模型                              │
│                                                                     │
│   3. 可视化工具                                                      │
│      ├─ TensorBoard: 本地可视化                                     │
│      └─ Weights & Biases: 云端实验追踪                             │
│                                                                     │
│   4. 调试技巧                                                        │
│      ├─ 梯度流检查                                                  │
│      ├─ 参数统计                                                    │
│      └─ 性能分析                                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 下章预告

在下一章中，我们将学习 **Transformer架构详解**，这是大模型的核心基础：
- Self-Attention机制
- Multi-Head Attention
- 位置编码
- 从零实现Transformer

---

**章节完成！🎉**
