# 第 08 章 CNN 与 im2col：把卷积变成矩阵乘法

> 阅读本章后，你应该能回答：**im2col 如何把卷积变成 GEMM？池化层的反向怎么把梯度「放回原处」？反卷积的尺寸公式是什么？**

## 8.1 为什么卷积教学实现用 im2col

卷积的朴素实现是四重循环（N 张图 × OC 个核 × OH 行 × OW 列），慢且代码难看。
im2col（image to column）的思路是**把每个卷积窗口的数据复制成一列**，
卷积就变成了一个大矩阵乘法：

```text
原始： y[n, oc, oh, ow] = Σ_{ic,kh,kw} x[n, ic, oh+kh, ow+kw] · W[oc, ic, kh, kw]

im2col 后：col[n, oh*ow, ic*kh*kw]   ← 每个窗口展成一列
         W 展成 (ic*kh*kw, oc)
         结果 = col 与 W 的矩阵乘法（再 reshape 成输出形状）
```

好处：矩阵乘法（GEMM）是 BLAS 优化到极致的运算，CPU/GPU 都能跑满。
cuDNN 的工程实现远比这复杂，但**教学上 im2col 让卷积的每一步都可见**。

## 8.2 im2col 实现精读（functions_conv.py:321）

```python
def im2col_array(img, kernel_size, stride, pad, to_matrix=True):
    N, C, H, W = img.shape
    KH, KW = pair(kernel_size)
    SH, SW = pair(stride)
    PH, PW = pair(pad)
    OH = get_conv_outsize(H, KH, SH, PH)   # (H+2PH-KH)//SH + 1
    OW = get_conv_outsize(W, KW, SW, PW)

    img = np.pad(img, ((0,0),(0,0),(PH,PH+SH-1),(PW,PW+SW-1)))  # ① 巧妙填充
    col = np.ndarray((N, C, KH, KW, OH, OW), dtype=img.dtype)
    for j in range(KH):
        j_lim = j + SH * OH
        for i in range(KW):
            i_lim = i + SW * OW
            col[:, :, j, i, :, :] = img[:, :, j:j_lim:SH, i:i_lim:SW]  # ② 切块广播
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N * OH * OW, -1) if to_matrix \
           else col.transpose(0, 4, 5, 1, 2, 3)
```

两个妙处：

1. **填充 pad 时多填到 PH+SH-1**：`j:j_lim:SH` 的切片步进 stride 后，
   最后一个窗口的右边界刚好能取到（比朴素 pad 多填 stride-1，是索引技巧）
2. **循环只跑 KH×KW 次**（不是 N×OH×OW 次）：每个 (j,i) 位置用高级切片一步铺满所有窗口——
   这是 NumPy 向量化的精髓

`to_matrix=False` 返回 (N, OH, OW, C, KH, KW) 供后续算子用；True 展成 (N·OH·OW, C·KH·KW) 直接 GEMM。

## 8.3 Conv2d：前向三行、反向两行（functions_conv.py:12）

```python
class Conv2d(Function):
    def forward(self, x, W, b):
        KH, KW = W.shape[2:]
        col = im2col_array(x, (KH, KW), self.stride, self.pad, to_matrix=True)
        y = np.tensordot(col, W, ((1,2,3), (1,2,3)))   # GEMM
        if b is not None: y += b
        y = np.rollaxis(y, 3, 1)     # (N,OH,OW,OC) → (N,OC,OH,OW)
        return y

    def backward(self, gy):
        x, W = self.inputs
        gx = deconv2d(gy, W, b=None, stride=self.stride, pad=self.pad,
                      outsize=utils.pair(x.shape[2:]))   # ① dx = 反卷积
        gW = Conv2DGradW(self)(x, gy)                     # ② dW = 专门的函数
        gb = gy.sum(axis=(0,2,3)) if self.inputs[2].data is not None else None
        return gx, gW, gb
```

前向是「im2col + tensordot + 维度整理」三步曲；反向有三个分量：

- **dx**：卷积对输入的梯度 = 用同一个 W 做**反卷积**（transposed convolution）——数学上恰是转置运算
- **dW**：对权重的梯度 = 把 x 与 gy 再做一次类似卷积的运算（Conv2DGradW，functions_conv.py:99）
- **db**：对偏置的梯度 = gy 在 (N,H,W) 三个轴上求和（每个输出通道一份）

## 8.4 col2im：反向传播里的「对偶」操作

```python
def col2im_array(col, img_shape, kernel_size, stride, pad, to_matrix=True):
    # im2col 的伴随运算：把「窗口列」累加回原图
    img = np.zeros((N, C, H + 2P + SH - 1, W + 2P + SW - 1), dtype=col.dtype)
    for j in range(KH):
        for i in range(KW):
            img[:, :, j:j_lim:SH, i:i_lim:SW] += col[:, :, j, i, :, :]
    return img[:, :, PH:H + PH, PW:W + PW]   # 裁掉填充
```

**关键理解：im2col 与 col2im 是伴随对（adjoint），不是互逆！**
数学上 <im2col(x), m> = <x, col2im(m)>（内积守恒）；
只有当 stride ≥ kernel（窗口不重叠）时 col2im(im2col(x)) 才恒等于 x。
有重叠时，反向传播中一个原图像素被多个窗口覆盖，它的梯度是各窗口贡献的**累加**——
这也正是卷积反向传播的正确数学（测试 test_conv.py 的 test_im2col_adjoint 守护这一点）。

## 8.5 池化：max pooling 的索引艺术

max pooling 前向要**记住每个最大值的位置**（indexes），反向时梯度只回给那个位置（functions_conv.py:129）：

```python
class Pooling(Function):
    def forward(self, x):
        col = im2col_array(x, self.kh, self.stride, self.pad, to_matrix=False)
        N, C, KH, KW, OH, OW = col.shape
        col = col.reshape(N, C, KH * KW, OH, OW)
        self.indexes = col.argmax(axis=2)   # 每个窗口的最大值偏移
        y = col.max(axis=2)
        return y

    def backward(self, gy):
        return Pooling2DGrad(self)(gy)   # 按 indexes 用 np.add.at 精确回填
```

`np.add.at` 支持重复索引累加——一个像素若同时是两个窗口的最大值，两份梯度都要记在它头上。
average pooling 的反向则是「平均分给窗口内每个位置」（functions_conv.py:210）——
注意本项目曾把核高 KH 与核宽 KW 两个变量名写反，非方形核时维度错乱，修复后由测试锁定。

## 8.6 反卷积与尺寸公式

utils.py:196 的尺寸公式是面试/笔试常客：

```python
def get_conv_outsize(input_size, kernel_size, stride, pad):
    return (input_size + pad * 2 - kernel_size) // stride + 1   # 卷积

def get_deconv_outsize(size, k, s, p):
    return s * (size - 1) + k - 2 * p                          # 反卷积
```

反卷积（deconv2d，functions_conv.py:49）前向把输入「撒」回大图再卷积，反向复用 conv2d 算子——
代码里 deconv 与 conv 互为反向，印证了 8.3 的「dx=反卷积」设计。

## 8.7 GPU 分支：ElementwiseKernel（functions_conv.py:377）

CPU 的 im2col 是 Python 循环；GPU 版本用 CuPy 的 ElementwiseKernel 写成并行核函数：

```python
col = cuda.cupy.ElementwiseKernel(
    'raw T img, int32 H, int32 W, int32 N, int32 C, int32 KH, int32 KW, ...',
    'T col',
    '''
    // 每个线程负责一个输出元素，反推它的 (n, c, kh, kw, oh, ow) 坐标再取值
    const int c_im = (i / (KW * KH * OW * OH)) % C;
    ...
    ''',
    'im2col')(img, H, W, ...)
```

同一个逻辑，两种写法：CPU 用 NumPy 高级切片，GPU 用「线程 id → 坐标反推」。
`get_array_module`（第 10 章）在运行时二选一，用户代码零改动。

## 8.8 动手实验：验证 im2col 与手工卷积一致

```python
import numpy as np
from eustoma.functions_conv import im2col_array, col2im_array

x = np.arange(1, 17).reshape(1, 1, 4, 4).astype(np.float32)
col = im2col_array(x, (2, 2), stride=2, pad=0, to_matrix=True)
print('col 形状:', col.shape)     # (4, 4)：4 个窗口 × 4 个元素
print(col)                        # 每行是一个 2×2 窗口展平

# 窗口无重叠：col2im 可以精确还原
back = col2im_array(col, x.shape, (2, 2), stride=2, pad=0, to_matrix=True)
print('roundtrip 相等:', np.allclose(x, back))   # True
```

## 8.9 易错点

- 形状账目：Conv2d 的 W 是 (OC, IC, KH, KW)——不少框架是 (IC, OC, KH, KW)，加载他人权重前先确认
- im2col 的 pad 填充多填 stride-1，自己实现时容易漏
- 池化反向必须 np.add.at 累加（不能直接赋值），否则窗口重叠时梯度丢失
- col2im ≠ im2col 的逆：有重叠时 roundtrip 结果是 coverage 加权，不是恒等
- VGG16 预训练权重是 MNIST 单通道的：换 ImageNet 预训练权重时通道数要对上

## 本章小结

- im2col 把卷积变成 GEMM：循环只跑 KH×KW，其余交给切片广播
- Conv2d 反向 = deconv(dx) + Conv2DGradW(dW) + 求和(db)
- max pooling 靠 argmax 索引回填梯度（np.add.at 处理重叠）；avg pooling 均分
- 卷积/反卷积尺寸公式：正向 (in+2p-k)//s+1，反向 s(size-1)+k-2p

下一章：[09 RNN/GRU/LSTM](09_rnn.md)
