# 第 10 章 GPU 后端设计：CuPy 透明切换

> 阅读本章后，你应该能回答：**框架如何做到同一份代码 CPU/GPU 通吃？get_array_module 是什么设计模式？写 GPU 算子要改哪些地方？**

## 10.1 设计目标：用户代码零改动

```python
# 这份代码在 CPU 和 GPU 上都能跑，一行不改：
model = MLP((1000, 10))
train_loader = DataLoader(train_set, batch_size=100)   # 不传 device=自动：装好 CuPy 即 GPU
model.to('cuda')                                       # 参数转 GPU
...训练循环原样...
```

怎么做到的？答案是**数组模块抽象**：所有算子写「逻辑」，数组库（NumPy/CuPy）由运行时决定。
NumPy 与 CuPy API 高度同源（CuPy 就是 GPU 版 NumPy），所以同一个表达式两边都能执行。

## 10.2 cuda.py：三十行的后端层

```python
gpu_enable = True                     # 全局开关：装好 CuPy 自动保持 True
try:
    import cupy as cp
    cupy = cp
except ImportError:
    gpu_enable = False
    cupy = None                        # 没装就退回 CPU（修复：原来这里会 NameError）

def get_array_module(x):
    if isinstance(x, eustoma.Variable):
        x = x.data                     # 剥壳
    if not gpu_enable:
        return np
    if isinstance(x, list):
        return np                      # 列表→CPU
    xp = cp.get_array_module(x)        # 数据在哪个设备，算子就在哪个设备
    return xp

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

## 10.5 开关与设备迁移：三条规则

**规则一：`cuda.gpu_enable` 是布尔开关，不是函数。** 装好 CuPy 后 import 成功自动为 `True`，
无 CuPy 时置 `False`（cuda.py:5）。手动切换直接赋值：

```python
import eustoma
eustoma.cuda.gpu_enable = True     # 开关是模块级 bool，赋值即可（无 CuPy 时这行没用）
```

**规则二：数据与参数各有各的上 GPU 姿势。** 数据走 DataLoader 的 `device` 参数
（默认 `None` = 自动：装好 CuPy 即 GPU；也可随时 `loader.to('cuda')` / `loader.to('cpu')` 切换），
参数走 `model.to('cuda')`：

```python
model = nn.MLP([784, 1000, 10])
loader = DataLoader(train_set, batch_size=100)      # ① 默认自动：有 CuPy 就用 GPU
model.to('cuda')                                    # ② 参数转 GPU
# ③ 训练循环一行不改
for x, t in loader:
    y = model(x)
    loss = F.softmax_cross_entropy(y, t)
    ...
```

`Variable.to(device)` 会把 data **和 grad** 一起搬（core.py:166，修复前只搬 data，
训练中途切设备梯度会留在旧设备）；`Layer.to(device)` 遍历 `_params` 逐个调用（layers.py:49）。
惰性初始化的层（Linear/Conv2d 没给 in_size）会在首次 forward 时按输入设备生成权重和 bias。
`DataLoader.to(device)`（dataloaders.py:58）接受 `'cpu'`/`'cuda'`/`None`；`None` 表示自动——
这正对应 `cuda.gpu_enable` 默认 `True` 的「默认用 GPU」设计：后端开关默认开，数据管道默认跟随。

**规则三：先 to('cuda') 再训练。** 中途切换会留下「参数在 A 设备、数据在 B 设备」的烂摊子。
DataLoader 的 device='cuda' 在无 CuPy 时会抛友好错误（dataloaders.py 已修复：
原实现直接访问不存在的 cuda.cupy 属性，报莫名其妙的 AttributeError）。

**实测记录（2026-12，RTX 4080 + cupy-cuda12x 14.2.0）**：

1. 安装必须带 `[ctk]`：`pip install "cupy-cuda12x[ctk]"`。不带会报
   `RuntimeError: Failed to find CUDA headers`——cupy 首次计算要 JIT 编译 kernel，
   纯 pip 包不带 CUDA 头文件。import 时的 `CUDA path could not be detected` UserWarning 无害。
2. 本次实测揪出 3 个 GPU 专属 bug（CPU 路径全部碰巧能跑）：
   - `as_variable` 原来 `np.array(x)`：cupy 数组禁止隐式转 numpy，GPU 反向传播直接 TypeError；
     现改为直接 `Variable(x)`（core.py:25）。
   - Linear/Conv2d 的 bias 在 `__init__` 用 numpy 建：GPU 下 `cupy += numpy` 报 Unsupported type；
     现在惰性初始化时用 `xp.asarray` 同步设备（nn.py:85）。
   - `Variable.to` 原来只搬 data 不搬 grad（见规则二）。
3. 实测性能：2048×2048 GEMM 约 17 TFLOPS（cuBLAS）；50 步小 MLP 训练 0.12 s；
   CPU/GPU 前向结果 max diff = 1.1e-16，数值一致。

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
- `eustoma.gpu_enable` 不存在：开关是 `eustoma.cuda.gpu_enable`（bool），赋值切换
- 给标量套 Variable 时不要 `np.array(x)` 再包一层——cupy 数组会拒绝隐式转 numpy
  （as_variable 已修复这个坑，自己写新算子时同样注意）
- `pip install cupy-cuda12x` 记得带 `[ctk]`，否则第一次计算才报缺 CUDA headers

## 本章小结

- 后端抽象 = get_array_module 运行时选择 NumPy/CuPy（策略模式）
- 算子三原则：只用 xp、常量走 xp、边界处搬运数据
- GPU 专用算子是「线程号反解坐标」的 ElementwiseKernel
- 设备一致性：DataLoader、参数初始化、to() 迁移三处对齐

下一章：[11 持久化与可视化](11_persistence_viz.md)
