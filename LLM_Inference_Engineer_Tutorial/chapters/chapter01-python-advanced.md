# 第一章：Python进阶与开发环境

> 本章目标：掌握Python高级特性，搭建完善的深度学习开发环境

---

## 目录

1. [本章学习目标](#本章学习目标)
2. [Python高级特性](#python高级特性)
   - [装饰器详解](#装饰器详解)
   - [上下文管理器](#上下文管理器)
   - [迭代器与生成器](#迭代器与生成器)
   - [异步编程入门](#异步编程入门)
3. [类型提示系统](#类型提示系统)
4. [开发环境搭建](#开发环境搭建)
5. [Git版本控制](#git版本控制)
6. [本章小结](#本章小结)
7. [练习题](#练习题)

---

## 本章学习目标

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第一章学习目标                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  知识目标:                                                           │
│  ├─ 深入理解Python装饰器的工作原理                                    │
│  ├─ 掌握上下文管理器的实现方法                                       │
│  ├─ 熟练使用生成器处理大数据                                         │
│  ├─ 理解异步编程的基本概念                                           │
│  └─ 掌握类型提示的正确用法                                           │
│                                                                     │
│  技能目标:                                                           │
│  ├─ 能够编写自定义装饰器                                             │
│  ├─ 能够搭建Docker深度学习环境                                       │
│  ├─ 能够使用Git进行版本控制                                          │
│  └─ 能够配置高效的Python开发环境                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Python高级特性

### 装饰器详解

#### 什么是装饰器？

装饰器是Python中一种强大的语法糖，它允许我们在不修改原函数代码的情况下，给函数添加额外的功能。

**生活中的例子**：就像给手机贴膜或装手机壳，我们不需要改变手机本身，但可以给它添加保护功能。

#### 装饰器的原理

装饰器的本质是一个函数，它接收一个函数作为参数，并返回一个新的函数。

```python
# 最简单的装饰器
def my_decorator(func):
    """这是一个装饰器函数"""
    def wrapper(*args, **kwargs):
        print("函数执行前...")
        result = func(*args, **kwargs)
        print("函数执行后...")
        return result
    return wrapper

# 使用装饰器
@my_decorator
def say_hello(name):
    print(f"Hello, {name}!")

# 调用
say_hello("Python")
```

**输出**：
```
函数执行前...
Hello, Python!
函数执行后...
```

#### 装饰器的执行流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                        装饰器执行流程                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   @my_decorator                                                      │
│   def say_hello(name):           等价于:                            │
│       ...                          say_hello = my_decorator(say_hello)
│                                                                     │
│                                                                     │
│   ┌─────────────────┐                                               │
│   │  say_hello      │                                               │
│   │  (原函数)       │                                               │
│   └────────┬────────┘                                               │
│            │                                                         │
│            ▼                                                         │
│   ┌─────────────────┐     ┌─────────────────┐                       │
│   │ my_decorator    │────▶│ wrapper         │                       │
│   │ (装饰器函数)     │     │ (新函数)        │                       │
│   └─────────────────┘     └────────┬────────┘                       │
│                                    ││
│                                    ▼                                 │
│                           ┌─────────────────┐                        │
│                           │  增强后的函数   │                        │
│                           │  (原函数+新功能) │                        │
│                           └─────────────────┘                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 带参数的装饰器

有时我们需要让装饰器也能接受参数，这就需要再包一层函数：

```python
import time
from functools import wraps

def repeat(times: int):
    """
    带有参数的装饰器：重复执行函数指定次数
    
    Args:
        times: 重复执行的次数
    """
    def decorator(func):
        @wraps(func)  # 保留原函数的信息
        def wrapper(*args, **kwargs):
            results = []
            for _ in range(times):
                result = func(*args, **kwargs)
                results.append(result)
            return results
        return wrapper
    return decorator

@repeat(times=3)
def greet(name: str) -> str:
    """向指定的人打招呼"""
    return f"Hello, {name}!"

# 调用
results = greet("Alice")
print(results)
```

**输出**：
```
['Hello, Alice!', 'Hello, Alice!', 'Hello, Alice!']
```

#### 计时装饰器（实战常用）

在深度学习训练中，我们经常需要测量函数的执行时间：

```python
import time
from functools import wraps
from typing import Callable, TypeVar, ParamSpec

P = ParamSpec('P')  # Python 3.10+ 的类型参数
T = TypeVar('T')

def timer(func: Callable[P, T]) -> Callable[P, T]:
    """
    计时装饰器：测量函数执行时间
    
    使用示例:
        @timer
        def train_epoch(model, dataloader):
            ...
    """
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        
        # 打印格式化的执行时间
        if elapsed < 1:
            print(f"⏱️ {func.__name__}: {elapsed*1000:.2f}ms")
        elif elapsed < 60:
            print(f"⏱️ {func.__name__}: {elapsed:.2f}s")
        else:
            minutes = int(elapsed // 60)
            seconds = elapsed % 60
            print(f"⏱️ {func.__name__}: {minutes}m {seconds:.2f}s")
        
        return result
    return wrapper

# 使用示例
@timer
def train_one_epoch(epochs=10):
    """模拟训练一个epoch"""
    total_loss = 0
    for i in range(epochs):
        time.sleep(0.1)  # 模拟计算
        total_loss += i * 0.1
    return total_loss

# 调用
avg_loss = train_one_epoch(epochs=10)
```

#### 日志装饰器

```python
import logging
from functools import wraps
from typing import Callable, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def log_calls(log_level: int = logging.INFO):
    """
    日志装饰器：记录函数调用信息
    
    Args:
        log_level: 日志级别，默认INFO
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # 记录函数调用
            func_name = func.__qualname__
            logger.log(log_level, f"调用 {func_name}")
            logger.log(log_level, f"  参数 args: {args}")
            logger.log(log_level, f"  参数 kwargs: {kwargs}")
            
            try:
                result = func(*args, **kwargs)
                logger.log(log_level, f"  返回: {result}")
                return result
            except Exception as e:
                logger.error(f"  异常: {type(e).__name__}: {e}")
                raise
        
        return wrapper
    return decorator

# 使用示例
class ModelTrainer:
    @log_calls()
    def train(self, epochs: int, batch_size: int):
        print(f"Training for {epochs} epochs...")
        return {"loss": 0.5, "accuracy": 0.9}
    
    @log_calls(log_level=logging.DEBUG)
    def validate(self, data):
        return {"val_loss": 0.3}

trainer = ModelTrainer()
trainer.train(epochs=10, batch_size=32)
```

#### 类装饰器

装饰器也可以用于类，用于修改类的行为或添加功能：

```python
from functools import wraps
import time

def singleton(cls):
    """
    单例模式装饰器：确保类只有一个实例
    
    使用示例:
        @singleton
        class Config:
            pass
    """
    instances = {}
    
    @wraps(cls)
    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]
    
    return get_instance

@singleton
class Config:
    def __init__(self, config_path: str = None):
        self.config_path = config_path
        self.settings = {}
    
    def load(self):
        print(f"Loading config from {self.config_path}")

# 测试
config1 = Config("/path/to/config.yaml")
config2 = Config("/path/to/config.yaml")
print(config1 is config2)  # True，说明是同一个实例
```

#### 装饰器使用场景总结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        装饰器使用场景                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. 函数执行时间测量                                                  │
│     ├─ @timer - 测量函数执行时间                                     │
│     └─ 用于性能分析和优化                                            │
│                                                                     │
│  2. 日志记录                                                         │
│     ├─ @log_calls - 记录函数调用                                    │
│     └─ 用于调试和监控                                                │
│                                                                     │
│  3. 输入验证                                                         │
│     ├─ @validate_args - 验证函数参数                                 │
│     └─ 用于数据预处理和错误检查                                       │
│                                                                     │
│  4. 缓存结果                                                         │
│     ├─ @lru_cache - 缓存函数结果                                     │
│     └─ 用于避免重复计算                                              │
│                                                                     │
│  5. 权限检查                                                         │
│     ├─ @require_auth - 检查用户权限                                 │
│     └─ 用于API安全控制                                              │
│                                                                     │
│  6. 重试机制                                                         │
│     ├─ @retry - 失败自动重试                                        │
│     └─ 用于网络请求和不稳定操作                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 上下文管理器

#### 什么是上下文管理器？

上下文管理器用于管理资源的获取和释放，确保资源在使用后被正确清理。常见的使用场景是文件操作：

```python
# 传统的资源管理方式
file = open("data.txt", "r")
try:
    content = file.read()
finally:
    file.close()

# 使用上下文管理器（推荐）
with open("data.txt", "r") as file:
    content = file.read()
# 文件自动关闭
```

#### 上下文管理器的原理

上下文管理器基于 `__enter__` 和 `__exit__` 两个魔术方法：

```python
class FileManager:
    """自定义文件管理器"""
    
    def __init__(self, filename: str, mode: str):
        self.filename = filename
        self.mode = mode
        self.file = None
    
    def __enter__(self):
        """进入上下文时调用"""
        self.file = open(self.filename, self.mode)
        print(f"打开文件: {self.filename}")
        return self.file  # 返回的值会赋给 with 语句中的 as 变量
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文时调用"""
        if self.file:
            self.file.close()
print(f"关闭文件: {self.filename}")
        
        # 返回True可以抑制异常，否则异常会继续传播
        return False

# 使用自定义的文件管理器
with FileManager("test.txt", "w") as f:
    f.write("Hello, Context Manager!")
```

#### 使用contextlib简化上下文管理器

Python提供了 `@contextmanager` 装饰器，可以用生成器更简洁地实现上下文管理器：

```python
from contextlib import contextmanager
import time

@contextmanager
def timer_context(name: str = "操作"):
    """
    计时上下文管理器
    
    使用示例:
        with timer_context("数据处理"):
            # 复杂的处理逻辑
            pass
    """
    start = time.perf_counter()
    try:
        yield  # yield之前的代码相当于__enter__，之后相当于__exit__
    finally:
        elapsed = time.perf_counter() - start
        print(f"{name} 耗时: {elapsed:.2f}秒")

# 使用示例
with timer_context("模型训练"):
    # 模拟训练过程
    time.sleep(1)
    print("训练进行中...")

# 输出:
# 训练进行中...
# 模型训练 耗时: 1.00秒
```

#### 嵌套上下文管理器

上下文管理器可以嵌套使用：

```python
from contextlib import contextmanager

@contextmanager
def tag(name: str):
    """生成HTML标签的上下文管理器"""
    print(f"<{name}>")
    yield
    print(f"</{name}>")

# 嵌套使用
with tag("html"):
    with tag("body"):
        with tag("h1"):
            print("Hello, World!")
```

**输出**：
```
<html>
<body>
<h1>
Hello, World!
</h1>
</body>
</html>
```

#### 实际应用：数据库连接管理

```python
from contextlib import contextmanager
import sqlite3
from typing import Optional, Generator

class Database:
    """数据库管理器"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.connection: Optional[sqlite3.Connection] = None
    
    def __enter__(self):
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.connection:
            if exc_type is None:
                self.connection.commit()
            else:
                self.connection.rollback()
            self.connection.close()
    
    def execute(self, sql: str, params=None):
        cursor = self.connection.cursor()
        if params:
            return cursor.execute(sql, params)
        return cursor.execute(sql)

@contextmanager
def get_db_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    """
    数据库连接的上下文管理器
    
    使用示例:
        with get_db_connection("mydb.db") as conn:
            cursor = conn.execute("SELECT * FROM users")
            users = cursor.fetchall()
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

# 使用示例
with get_db_connection("mydb.db") as conn:
    cursor = conn.execute("SELECT * FROM users WHERE age > ?", (18,))
    for row in cursor:
        print(f"User: {row['name']}, Age: {row['age']}")
```

---

### 迭代器与生成器

#### 迭代器协议

迭代器是Python中用于遍历数据结构的核心机制。迭代器必须实现两个方法：

```python
class Counter:
    """简单的计数器迭代器"""
    
    def __init__(self, start: int, end: int):
        self.current = start
        self.end = end
    
    def __iter__(self):
        """返回迭代器对象本身"""
        return self
    
    def __next__(self):
        """返回下一个元素"""
        if self.current >= self.end:
            raise StopIteration  # 遍历完成，抛出停止信号
        value = self.current
        self.current += 1
        return value

# 使用迭代器
counter = Counter(1, 5)
for num in counter:
    print(num)
# 输出: 1, 2, 3, 4, 5
```

#### 生成器函数

生成器是一种特殊的迭代器，用函数的形式创建，使用 `yield` 语句返回值：

```python
def count_up_to(n: int):
    """生成从1到n的数"""
    i = 1
    while i <= n:
        yield i  # yield会暂停函数执行，下次调用时从这里继续
        i += 1

# 使用生成器
for num in count_up_to(5):
    print(num)
# 输出: 1, 2, 3, 4, 5
```

**生成器与列表的区别**：

```
┌─────────────────────────────────────────────────────────────────────┐
│                    生成器 vs 列表                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   列表:                                                             │
│   def get_numbers_list(n):                                         │
│       return [i for i in range(n)]                                  │
│                                                                     │
│   result = get_numbers_list(1000000000)  # ❌ 立即创建巨大列表!     │
│                                                                     │
│   生成器:                                                            │
│   def get_numbers_gen(n):                                          │
│       for i in range(n):                                           │
│           yield i                                                   │
│                                                                     │
│   result = get_numbers_gen(1000000000)  # ✅ 惰性计算，内存友好     │
│   for num in result:  # 一个个取值                                  │
│       print(num)                                                   │
│                                                                     │
│   ┌──────────────────┬──────────────────┐                           │
│   │      列表        │     生成器        │                           │
│   ├──────────────────┼──────────────────┤                           │
│   │  立即计算        │  惰性计算        │                           │
│   │  占用连续内存    │ 按需计算         │                           │
│   │  可以随机访问    │ 只能顺序遍历     │                           │
│   │  可重复遍历      │ 只能遍历一次     │                           │
│   │  内存占用大      │ 内存占用极小     │                           │
│   └──────────────────┴──────────────────┘                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 生成器表达式

生成器表达式类似于列表推导式，但使用圆括号：

```python
# 列表推导式 - 立即创建列表
squares_list = [x**2 for x in range(1000000)]

# 生成器表达式 - 惰性计算
squares_gen = (x**2 for x in range(1000000))

# 使用next()手动迭代
print(next(squares_gen))  # 0
print(next(squares_gen))  # 1
print(next(squares_gen))  # 4
```

#### 实战：处理大规模数据

在深度学习中，我们经常需要处理大规模数据集，使用生成器可以避免内存溢出：

```python
import numpy as np

class DataGenerator:
    """
    数据生成器示例
    
    适用于:
    - 读取大型文件
    - 处理海量数据集
    - 深度学习的数据加载
    """
    
    def __init__(self, file_paths: list, batch_size: int = 32):
        self.file_paths = file_paths
        self.batch_size = batch_size
    
    def __iter__(self):
        """
        迭代器实现
        """
        for file_path in self.file_paths:
            # 模拟从文件读取数据
            data = self._load_data_chunk(file_path)
            
            # 分批yield
            for i in range(0, len(data), self.batch_size):
                batch = data[i:i + self.batch_size]
                yield batch
    
    def _load_data_chunk(self, file_path: str):
        """模拟加载数据"""
        # 实际应用中，这里会从文件读取
        return np.random.randn(1000, 10)
    
    def __len__(self):
        """返回总批次数"""
        total_samples = len(self.file_paths) * 1000  # 假设每个文件1000条
        return total_samples // self.batch_size

# 使用示例
def train_with_generator():
    file_paths = ["data1.csv", "data2.csv", "data3.csv"]
    generator = DataGenerator(file_paths, batch_size=32)
    
    for epoch in range(3):
        print(f"\nEpoch {epoch + 1}")
        for batch_idx, batch in enumerate(generator):
            # 模拟训练步骤
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}: shape={batch.shape}")
            # 实际训练...

train_with_generator()
```

#### itertools工具库

Python的itertools模块提供了丰富的迭代器工具：

```python
import itertools

# 1. count - 无限计数器
for i in itertools.count(start=1, step=2):
    if i > 20:
        break
    print(i, end=" ")  # 1, 3, 5, 7, 9, 11, 13, 15, 17, 19

# 2. cycle - 无限循环
colors = itertools.cycle(["红", "绿", "蓝"])
for i in range(7):
    print(next(colors), end=" ")  # 红, 绿, 蓝, 红, 绿, 蓝, 红

# 3. chain - 连接多个迭代器
list1 = [1, 2, 3]
list2 = [4, 5, 6]
combined = list(itertools.chain(list1, list2))
print(combined)  # [1, 2, 3, 4, 5, 6]

# 4. groupby - 分组
data = [("A", 1), ("A", 2), ("B", 3), ("B", 4), ("A", 5)]
for key, group in itertools.groupby(data, key=lambda x: x[0]):
    print(f"{key}: {list(group)}")
# A: [('A', 1), ('A', 2)]
# B: [('B', 3), ('B', 4)]
# A: [('A', 5)]

# 5. combinations - 组合
for combo in itertools.combinations([1, 2, 3], 2):
    print(combo, end=" ")  # (1, 2), (1, 3), (2, 3)

# 6. product - 笛卡尔积
for prod in itertools.product([1, 2], repeat=2):
    print(prod, end=" ")  # (1, 1), (1, 2), (2, 1), (2, 2)
```

---

### 异步编程入门

#### 同步 vs 异步

在了解异步之前，先看看同步代码的执行方式：

```python
# 同步代码 - 串行执行
import time

def fetch_user(user_id: int) -> dict:
    """模拟网络请求获取用户"""
    time.sleep(1)  # 模拟1秒的网络延迟
    return {"id": user_id, "name": f"User_{user_id}"}

def main():
    start = time.time()
    
    # 串行执行：3个请求需要3秒
    users = []
    for i in range(1, 4):
        user = fetch_user(i)
        users.append(user)
    
    print(f"总耗时: {time.time() - start:.2f}秒")
    # 输出: 总耗时: 3.00秒

main()
```

异步代码可以并发执行，显著提高效率：

```python
import asyncio
import time

async def fetch_user(user_id: int) -> dict:
    """模拟异步网络请求"""
    await asyncio.sleep(1)  # 模拟1秒的网络延迟（异步）
    return {"id": user_id, "name": f"User_{user_id}"}

async def main():
    start = time.time()
    
    # 并发执行：3个请求只需要1秒
    tasks = [fetch_user(i) for i in range(1, 4)]
    users = await asyncio.gather(*tasks)
    
    print(f"总耗时: {time.time() - start:.2f}秒")
    # 输出: 总耗时: 1.01秒

asyncio.run(main())
```

#### async/await 基础

```
┌─────────────────────────────────────────────────────────────────────┐
│                        async/await 基础                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   async def func():                                                 │
│       │                                                            │
│       ├── def 关键字变成 async def                                  │
│       │                                                            │
│       └── 函数变成"协程函数"，调用时返回协程对象                      │
│                                                                     │
│   await expression:                                                 │
│       │                                                            │
│       ├── 只能在 async 函数内部使用                                 │
│       │                                                            │
│       ├── 暂停当前协程，等待 expression 完成                          │
│       │                                                            │
│       └── 表达式可以是另一个协程或 Task                             │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────┐      │
│   │                   协程 vs 普通函数                        │      │
│   ├─────────────────────────────────────────────────────────┤      │
│   │  普通函数: 调用 -> 执行 -> 返回结果                        │      │
│   │  协程:    调用 -> 返回协程对象 -> await执行               │      │
│   └─────────────────────────────────────────────────────────┘      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

#### 协程的多种执行方式

```python
import asyncio

async def say_hello():
    print("Hello!")
    await asyncio.sleep(0)  # 让出控制权
    print("World!")

# 方式1: asyncio.run() (推荐)
# asyncio.run(say_hello())

# 方式2: 获取协程对象后手动处理
# coro = say_hello()
# try:
#     while True:
#         coro.send(None)
# except StopIteration:
#     pass

# 方式3: 在Jupyter中
# await say_hello()
```

#### 并发执行多个任务

```python
import asyncio
import time

async def fetch_data(delay: float, name: str) -> dict:
    """模拟异步数据获取"""
    print(f"[{name}] 开始获取数据...")
    await asyncio.sleep(delay)
    print(f"[{name}] 获取完成!")
    return {"name": name, "data": f"data_from_{name}"}

async def main():
    start = time.time()
    
    # 方式1: gather - 并发执行多个协程
    results = await asyncio.gather(
        fetch_data(1.0, "API_1"),
        fetch_data(0.5, "API_2"),
        fetch_data(1.5, "API_3")
    )
    print(f"收集结果: {results}")
    print(f"总耗时: {time.time() - start:.2f}秒")  # 约1.5秒
    
    # 方式2: create_task - 创建任务
    task1 = asyncio.create_task(fetch_data(1.0, "Task_1"))
    task2 = asyncio.create_task(fetch_data(0.5, "Task_2"))
    
    # 可以同时等待
    results = await asyncio.gather(task1, task2)

asyncio.run(main())
```

#### 实际应用：异步HTTP请求

```python
import asyncio
import aiohttp
from typing import List, Dict

async def fetch_url(session: aiohttp.ClientSession, url: str) -> Dict:
    """异步获取URL内容"""
    async with session.get(url) as response:
        return {
            "url": url,
            "status": response.status,
            "content_length": len(await response.text())
        }

async def fetch_all(urls: List[str]) -> List[Dict]:
    """并发获取多个URL"""
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_url(session, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常
        processed = []
        for url, result in zip(urls, results):
            if isinstance(result, Exception):
                processed.append({"url": url, "error": str(result)})
            else:
                processed.append(result)
        
        return processed

# 使用示例
async def demo():
    urls = [
        "https://api.github.com",
        "https://httpbin.org/get",
        "https://jsonplaceholder.typicode.com/todos/1"
    ]
    
    results = await fetch_all(urls)
    for r in results:
        print(r)

asyncio.run(demo())
```

#### 异步上下文管理器

```python
import asyncio
import aiofiles  # 异步文件操作库

class AsyncDatabase:
    """异步数据库管理器"""
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self.connection = None
    
    async def __aenter__(self):
        """进入异步上下文"""
        # 模拟连接数据库
        await asyncio.sleep(0.1)
        self.connection = f"Connection({self.connection_string})"
        print(f"连接已建立: {self.connection}")
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """退出异步上下文"""
        # 模拟关闭连接
        await asyncio.sleep(0.1)
        print(f"连接已关闭")
        return False  # 不抑制异常
    
    async def query(self, sql: str):
        """执行查询"""
        await asyncio.sleep(0.2)  # 模拟查询延迟
        return [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]

# 使用异步上下文管理器
async def main():
    async with AsyncDatabase("postgresql://localhost:5432/mydb") as db:
        results = await db.query("SELECT * FROM users")
        for row in results:
            print(row)

asyncio.run(main())
```

---

## 类型提示系统

### 为什么要用类型提示？

类型提示（Type Hints）是Python 3.5引入的功能，用于标注变量、函数参数和返回值的类型：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        类型提示的好处                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. 代码即文档                                                       │
│      def process_data(data: List[Dict]) -> int:                    │
│          """处理数据，返回处理数量"""                                 │
│                                                                     │
│   2. IDE智能提示                                                      │
│      data: List[Dict]  →  IDE能知道data是字典列表                    │
│                                                                     │
│   3. 静态检查                                                        │
│      mypy / pyright 可以提前发现类型错误                             │
│                                                                     │
│   4. 重构更安全                                                      │
│      修改函数签名时，类型检查器能发现相关错误                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 基本类型提示

```python
# 基础类型
name: str = "Alice"
age: int = 25
height: float = 1.75
is_student: bool = True

# 复杂类型
from typing import List, Dict, Set, Tuple, Optional

numbers: List[int] = [1, 2, 3, 4, 5]
person: Dict[str, str] = {"name": "Alice", "city": "Beijing"}
unique_ids: Set[int] = {1, 2, 3}
point: Tuple[float, float] = (1.0, 2.0)

# Optional类型（值可以是None）
middle_name: Optional[str] = None
# 等价于:
from typing import Union
middle_name: Union[str, None] = None
```

### 函数类型提示

```python
from typing import List, Callable, TypeVar, Generic

# 基本函数类型提示
def greet(name: str) -> str:
    return f"Hello, {name}!"

# 多参数函数
def add_numbers(a: int, b: int) -> int:
    return a + b

# 带默认参数的函数
def create_user(name: str, age: int = 18, is_active: bool = True) -> dict:
    return {"name": name, "age": age, "is_active": is_active}

# 可变参数
def sum_all(*numbers: int) -> int:
    return sum(numbers)

# 关键字参数
def print_info(**info: str) -> None:
    for key, value in info.items():
        print(f"{key}: {value}")

# 组合使用
def process_items(
    items: List[int],
    transform: Callable[[int], int] = lambda x: x * 2,
    filter_func: Optional[Callable[[int], bool]] = None
) -> List[int]:
    """处理项目列表"""
    result = [transform(item) for item in items]
    if filter_func:
        result = [item for item in result if filter_func(item)]
    return result
```

### 泛型类型

```python
from typing import TypeVar, Generic, List, Dict

# 定义泛型变量
T = TypeVar('T')
K = TypeVar('K')
V = TypeVar('V')

# 泛型类
class Container(Generic[T]):
    def __init__(self, value: T):
        self.value = value
    
    def get(self) -> T:
        return self.value

# 泛型函数
def first_element(lst: List[T]) -> Optional[T]:
    """返回列表的第一个元素"""
    return lst[0] if lst else None

# 泛型数据结构
class Pair(Generic[K, V]):
    def __init__(self, key: K, value: V):
        self.key = key
        self.value = value
    
    def __repr__(self):
        return f"Pair({self.key}, {self.value})"

# 使用泛型
int_pair = Pair(1, "one")
str_pair = Pair("id", 123)
print(int_pair)  # Pair(1, 'one')
```

### Protocol（结构子类型）

Protocol是Python 3.8引入的功能，用于定义接口：

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class Drawable(Protocol):
    """可绘制的接口"""
    def draw(self) -> None: ...
    def get_color(self) -> str: ...

class Circle:
    def __init__(self, radius: float):
        self.radius = radius
    
    def draw(self) -> None:
        print(f"Drawing circle with radius {self.radius}")
    
    def get_color(self) -> str:
        return "blue"

# 类型检查
circle = Circle(5)
is_drawable = isinstance(circle, Drawable)  # True
print(f"Circle is drawable: {is_drawable}")
```

### typing.Union vs typing.Optional

```python
from typing import Union, Optional

# Union: 多种可能的类型
def parse_number(value: Union[str, int, float]) -> float:
    """将字符串、整数或浮点数转换为浮点数"""
    if isinstance(value, str):
        return float(value)
    return float(value)

# Optional: 可能是某种类型或None
def get_user_name(user: Optional[dict]) -> str:
    """获取用户名，可能没有用户"""
    if user is None:
        return "Anonymous"
    return user.get("name", "Unknown")

# Optional[str] 等价于 Union[str, None]
# 推荐: 简单情况用Optional，复杂情况用Union
```

---

## 开发环境搭建

### conda环境管理

Conda是一个强大的环境管理工具，非常适合深度学习开发：

```bash
# 1. 安装Miniconda (推荐)
# 下载: https://docs.conda.io/en/latest/miniconda.html

# 2. 基本命令
conda --version              # 检查conda版本
conda info                   # 查看conda信息

# 3. 环境管理
conda create -n dl python=3.10    # 创建新环境
conda activate dl                  # 激活环境
conda deactivate                  # 退出环境
conda env list                    # 列出所有环境
conda env remove -n dl           # 删除环境

# 4. 包管理
conda install numpy pandas torch    # 安装包
conda update numpy                   # 更新包
conda remove numpy                   # 移除包
conda list                           # 列出已安装的包

# 5. 环境导出与导入
conda env export > environment.yml   # 导出环境
conda env create -f environment.yml  # 从文件创建环境
```

### requirements.txt与pip

```bash
# requirements.txt 示例
torch>=2.0.0
numpy>=1.24.0
transformers>=4.30.0
accelerate>=0.20.0
datasets>=2.12.0
tensorboard>=2.12.0
scikit-learn>=1.3.0
pandas>=2.0.0
matplotlib>=3.7.0
jupyter>=1.0.0
ipykernel>=6.25.0

# 安装
pip install -r requirements.txt

# 生成requirements
pip freeze > requirements.txt
```

### Docker深度学习环境

Docker可以确保环境的一致性，避免"在我机器上能跑"的问题：

```dockerfile
# Dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 设置Python别名
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# 升级pip
RUN python -m pip install --upgrade pip

# 设置工作目录
WORKDIR /workspace

# 复制requirements文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 暴露端口
EXPOSE 8888

# 启动命令
CMD ["python", "-m", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  jupyter:
    build: .
    ports:
      - "8888:8888"
    volumes:
      - ./notebooks:/workspace/notebooks
      - ./src:/workspace/src
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    runtime: nvidia
```

### 环境验证

```python
#!/usr/bin/env python3
"""环境验证脚本"""

import sys
import platform

def check_environment():
    """检查Python环境配置"""
    print("=" * 50)
    print("Python 环境检查")
    print("=" * 50)
    
    print(f"\n[系统信息]")
    print(f"  Python版本: {sys.version}")
    print(f"  操作系统: {platform.system()} {platform.release()}")
    print(f"  架构: {platform.machine()}")
    
    print(f"\n[Python路径]")
    for i, path in enumerate(sys.path):
        print(f"  {i}: {path}")
    
    # 检查核心依赖
    print(f"\n[核心依赖检查]")
    deps = [
        ("numpy", "数值计算"),
        ("torch", "深度学习"),
        ("transformers", "Transformer库"),
    ]
    
    for name, desc in deps:
        try:
            mod = __import__(name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  ✓ {name}: {version} ({desc})")
        except ImportError:
            print(f"  ✗ {name}: 未安装 ({desc})")
    
    # 检查CUDA
    print(f"\n[CUDA检查]")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA可用")
            print(f"    版本: {torch.version.cuda}")
            print(f"    设备数: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"    设备 {i}: {torch.cuda.get_device_name(i)}")
        else:
            print(f"  ✗ CUDA不可用")
    except ImportError:
        print(f"  ⊘ PyTorch未安装，跳过CUDA检查")

if __name__ == "__main__":
    check_environment()
```

---

## Git版本控制

### Git基础命令

```bash
# 1. 初始化仓库
git init                    # 初始化新仓库
git clone <url>            # 克隆远程仓库

# 2. 基本操作
git add .                  # 添加所有更改到暂存区
git commit -m "提交信息"    # 提交更改
git status                 # 查看状态
git log                    # 查看提交历史

# 3. 分支操作
git branch                  # 列出分支
git branch feature-new     # 创建新分支
git checkout feature-new   # 切换分支
git checkout -b feature-new # 创建并切换
git merge feature-new      # 合并分支
git branch -d feature-new  # 删除分支

# 4. 远程操作
git remote -v             # 查看远程仓库
git push origin main       # 推送到远程
git pull origin main       # 拉取并合并
git fetch origin          # 仅拉取不合并
```

### Git工作流

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Git工作流程                                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   working directory  →  staging area  →  local repository          │
│         (工作目录)          (暂存区)          (本地仓库)             │
│                                                                     │
│            git add            git commit                            │
│        ┌───────────┐      ┌───────────┐                           │
│        │  modified  │      │  staged   │                           │
│        │   files   │ ──── │   files   │ ────                       │
│        └───────────┘      └───────────┘                            │
│                               │                                      │
│                               │ git commit                           │
│                               ▼                                      │
│                     ┌─────────────────┐                            │
│                     │   committed     │                            │
│                     │    history      │                            │
│                     └────────┬────────┘                            │
│                              │                                       │
│                         git push                                    │
│                              │                                      │
│                              ▼                                      │
│                     ┌─────────────────┐                            │
│                     │   remote repo   │                            │
│                     └─────────────────┘                            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### .gitignore文件

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
ENV/
env/
.venv/

# Jupyter Notebook
.ipynb_checkpoints

# IDE
.idea/
.vscode/
*.swp
*.swo

# Deep Learning specific
*.pt
*.pth
*.ckpt
*.h5
*.pkl
checkpoints/
logs/
wandb/

# Data
*.csv
*.json
*.txt
data/
datasets/

# OS
.DS_Store
Thumbs.db
```

### Git提交规范

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Git提交信息规范                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   格式: <type>: <subject>                                           │
│                                                                     │
│   type:                                                             │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │ feat     │ 新功能                                          │  │
│   │ fix      │ 修复bug                                         │  │
│   │ docs     │ 文档更新                                        │  │
│   │ style    │ 代码格式（不影响功能）                            │  │
│   │ refactor │ 重构（既不是新功能也不是bug修复）                  │  │
│   │ test     │ 添加测试                                        │  │
│   │ chore    │ 构建过程或辅助工具的变动                         │  │
│   └─────────────────────────────────────────────────────────────┘  │
│                                                                     │
│   示例:                                                             │
│   feat: 添加模型量化功能                                             │
│   fix: 修复vLLM推理时的内存泄漏问题                                  │
│   docs: 更新README安装说明                                          │
│   refactor: 重构数据加载器为流式处理                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 本章小结

```
┌─────────────────────────────────────────────────────────────────────┐
│                        第一章知识总结                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   1. Python高级特性                                                 │
│      ├─ 装饰器：增强函数功能，不修改原函数                            │
│      ├─ 上下文管理器：安全管理资源                                   │
│      ├─ 生成器：惰性计算，节省内存                                   │
│      └─ 异步编程：并发执行，提高效率                                 │
│                                                                     │
│   2. 类型提示                                                        │
│      ├─ 代码即文档，提高可读性                                       │
│      ├─ IDE智能提示，提高开发效率                                   │
│      └─ 静态检查，提前发现错误                                      │
│                                                                     │
│   3. 开发环境                                                        │
│      ├─ conda环境管理                                               │
│      ├─ Docker容器化                                               │
│      └─ 环境验证脚本                                                │
│                                                                     │
│   4. Git版本控制                                                     │
│      ├─ 基本操作流程                                                │
│      ├─ 分支管理                                                   │
│      └─ 提交规范                                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 练习题

### 练习1：计时装饰器
```python
# 题目：创建一个计时装饰器，测量函数执行时间并打印
# 要求：
# 1. 支持带参数的函数
# 2. 保留原函数的元信息（名称、文档）
# 3. 格式化输出执行时间

# 参考实现位置：见本章"计时装饰器"部分
```

### 练习2：数据管道生成器
```python
# 题目：实现一个大数据处理管道，使用生成器避免内存溢出
# 要求：
# 1. 使用生成器函数处理数据
# 2. 支持链式处理（map, filter, reduce）
# 3. 处理内存中的数据量不超过batch_size

# 参考实现：
def pipeline(*operations):
    """创建数据处理管道"""
    def process(data):
        result = data
        for op in operations:
            result = op(result)
        yield from result
    return process

# 使用示例
pipe = pipeline(
    lambda x: (i*2 for i in x),      # map: 乘2
    lambda x: (i for i in x if i > 5),  # filter: 过滤>5
)

for item in pipe(range(10)):
    print(item)
```

### 练习3：类型化数据结构
```python
# 题目：实现一个类型安全的配置类
# 要求：
# 1. 使用dataclass
# 2. 添加类型提示
# 3. 实现验证逻辑

from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ModelConfig:
    """模型配置"""
    model_name: str
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    vocab_size: int = 50000
    dropout: float = 0.1
    learning_rate: float = 1e-4
    
    # 验证逻辑
    def __post_init__(self):
        if self.hidden_size <= 0:
            raise ValueError("hidden_size必须为正数")
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout必须在0到1之间")
```

### 练习4：异步HTTP客户端
```python
# 题目：实现一个异步HTTP客户端，并发获取多个API数据
# 要求：
# 1. 使用asyncio
# 2. 支持并发请求
# 3. 处理异常情况

import asyncio
import aiohttp

async def fetch_all(urls: List[str], timeout: int = 10) -> List[dict]:
    """并发获取多个URL"""
    async with aiohttp.ClientSession() as session:
        async def fetch_one(url: str) -> dict:
            try:
                async with session.get(url, timeout=timeout) as resp:
                    return {"url": url, "status": resp.status, "data": await resp.json()}
            except Exception as e:
                return {"url": url, "error": str(e)}
        
        return await asyncio.gather(*[fetch_one(url) for url in urls])
```

---

## 下章预告

在下一章中，我们将学习 **PyTorch深度学习框架**，包括：
- 张量操作与自动微分
- 神经网络模块构建
- GPU加速计算
- 优化器与学习率调度

---

**章节完成！🎉**

如果有任何问题，欢迎在评论区讨论。
