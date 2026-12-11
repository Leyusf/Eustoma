# 第 10 章 GPU 后端设计：CuPy 透明切换

> 阅读本章后，你应该能回答：**框架如何做到同一份代码 CPU/GPU 通吃？get_array_module 是什么设计模式？写 GPU 算子要改哪些地方？**

## 10.1 设计目标：用户代码零改动

```python
# 这份代码在 CPU 和 GPU 上都能跑，一行不改：
model = MLP((1000, 10))
train_loader = DataLoader(train_set, batch_size=100)      # CPU
train_loader.to('cuda')          # 或：eustoma.gpu_enable() 全局切换
...训练循环原样...
```

怎么做到的？答案是**数组模块抽象**：所有算子写「逻辑」，数组库（NumPy/CuPy）由运行时决定。
NumPy 与 CuPy API 高度同源（CuPy 就是 GPU 版 NumPy），所以同一个表达式两边都能执行。

## 10.2 cuda.py：三十行的后端层

```python
gpu_enable = False                    # 全局开关
try:
    import cupy as _cupy
    gpu_enable = True                  # 装了就默认开（dezero 风格）
except ImportError:
    _cupy = None                       # 没装就保持 CPU（修复：原来这里会 NameError）

def get_array_module(x):
    if isinstance(x, eustoma.Variable): x = x.data   # 剥壳
    if isinstance(x, list): return np                # 列表→CPU
    if not gpu_enable: return np
    xp = cuda.cupy.get_array_module(x)   # 数据在哪个设备，算子就在哪个设备
    return xp.get_array_module(x) if xp else np

def as_numpy(x): return cuda.cupy.asnumpy(x) if isinstance(x, cuda.cupy.ndarray) else x
def as_cupy(x):  return cuda.cupy.asarray(x) if gpu_enable else x
```

核心函数 `get_array_module(x)`：**输入在哪个设备，就用哪个设备的数组库**。
每个算子的 forward 开头都写 `xp = cuda.get_array_module(x)`，后续全部用 xp——
这是策略模式的最小实现：一个函数选择执行策略，其余代码无感。

```text
CPU 输入 → xp=numpy  → xp.dot 是 NumPy 的 BLAS
GPU 输入 → xp=cupy   → xp.dot 是 cuBLAS
```

## 10.3 算子如何做到双端通吃

看 functions.py 的 MatMul（所有算子同款模式）：

```python
class MatMul(Function):
    def forward(self, x, W):
        xp = cuda.get_array_module(x)   # ← 唯一需要关心设备的地方
        y = xp.dot(x, W)                # 剩下全是 xp 调用
        return y
```

规则三条：

1. 算子内部**只用 xp**，永不直接 import numpy 做计算
2. 需要「np 常量」（如 np.pi）时，用 xp 的同名属性或 as_numpy 转换后取
3. 标量/列表输入（如 label）先进 CPU（get_array_module 对 list 返回 np），必要时再 as_cupy

数据搬运只在边界发生：DataLoader 产出（cpu/cuda 选择）与 Layer 参数初始化（跟输入走）。
Layer 里 `_init_W(cuda.get_array_module(x))`（nn.py:107）保证参数建在输入同设备——
否则会出现「参数在 CPU、输入在 GPU」的跨设备运算报错。

## 10.4 GPU 专用算子：ElementwiseKernel

通用算子靠 CuPy 白吃 GPU。但 im2col 这类「复杂索引」运算，CuPy 没有直接对应物，
需要手写 CUDA 核（functions_conv.py:377）：

```python
col = cuda.cupy.ElementwiseKernel(
    'raw T img, int32 H, int32 W, int32 N, int32 C, int32 KH, int32 KW, '
    'int32 SH, int32 SW, int32 PH, int32 PW',
    'T col',
    '''
    // 每个线程算一个 col 元素：先把线程号 i 反解成六维坐标
    const int n_im = (i / (C * KH * KW * OH * OW)) % N;
    const int c_im = (i / (KH * KW * OH * OW)) % C;
    const int kh = (i / (KW * OH * OW)) % KH;
    const int kw = (i / (OH * OW)) % KW;
    const int oh = (i / OW) % OH;
    const int ow = i % OW;
    // 反推出原图坐标（处理 padding 越界）
    const int h_im = oh * SH - PH + kh;
    const int w_im = ow * SW - PW + kw;
    col = (h_im >= 0 && w_im >= 0 && h_im < H && w_im < W)
          ? img[n_im * C * H * W + c_im * H * W + h_im * W + w_im] : 0;
    ''',
    'im2col')(...)
```

GPU 编程的核心思想在此一览无余：**一个线程一个输出元素，线程号反解坐标**。
与 CPU 版的「循环+切片」是完全对偶的写法。col2im 同理（_col2im_gpu，functions_conv.py:416），
因为反向传播里同一个原图像素可能被多个窗口累加，GPU 版要处理写冲突。

## 10.5 gpu_enable 与设备迁移流程

```python
import eustoma
eustoma.gpu_enable()          # ① 开 GPU（无 CuPy 时报错并提示安装）

train_loader.to('cuda')      # ② 数据批次转 CuPy
model.to('cuda')             # ③ 参数转 GPU
# 之后训练循环原样
```

`Variable.to(device)` / `Layer.to(device)` 递归把 data（和 grad）用 as_cupy/as_numpy 搬运。
注意顺序：先 to('cuda') 再训练，中途切换会留下「参数在 A 设备、数据在 B 设备」的烂摊子。

DataLoader 的 device='cuda' 在无 CuPy 时会抛友好错误（dataloaders.py 已修复：
原实现直接访问不存在的 cuda.cupy 属性，报莫名其妙的 AttributeError）。

## 10.6 为什么用 CuPy 而不是直接 CUDA C？

| 方案 | 优点 | 缺点 |
|------|------|------|
| 直接 CUDA C | 最快 | 编译链复杂，教学项目负担过重 |
| CuPy | 与 NumPy API 同源，接入成本极低 | 性能略低，依赖 cuDNN 才快 |
| PyTorch 后端 | 快且生态全 | 等于放弃「自己实现框架」 |

教学项目的取舍原则：**用最薄的抽象换取最大的可读性**。CuPy 恰好是这个平衡点。
工业界（PyTorch）的思路一致，只是把「数组库」换成 ATen dispatcher（按 dtype/设备/布局分派）。

## 10.7 动手实验：观察设备切换

```python
import numpy as np
import eustoma
from eustoma import Variable
from eustoma.cuda import get_array_module, as_numpy, as_cupy

x = Variable(np.array([1.0, 2.0]))
print('CPU 时:', get_array_module(x.data))       # numpy

if eustoma.cuda.gpu_enable:      # 有 CuPy 的环境才会走进来
    x.to('cuda')
    print('GPU 时:', get_array_module(x.data))   # cupy
    print('回 CPU:', as_numpy(x.data))           # numpy
```

## 10.8 易错点

- 无 CuPy 时不要直接访问 eustoma.cuda.cupy（是 None）；判断用 cuda.gpu_enable
- 混合设备运算：NumPy 数组与 CuPy 数组相加会报错——DataLoader 和参数初始化的设备要一致
- get_array_module 对 Variable 会剥 .data；对 list 返回 np（标签类输入的处理）
- 写新算子时忘记 xp 抽象、直接 import numpy：CPU 能跑，GPU 一跑就错
- 反向传播中创建的中间量也要用 xp（如 one-hot 的 np.eye 要换成 xp.eye）

## 本章小结

- 后端抽象 = get_array_module 运行时选择 NumPy/CuPy（策略模式）
- 算子三原则：只用 xp、常量走 xp、边界处搬运数据
- GPU 专用算子是「线程号反解坐标」的 ElementwiseKernel
- 设备一致性：DataLoader、参数初始化、to() 迁移三处对齐

下一章：[11 持久化与可视化](11_persistence_viz.md)
