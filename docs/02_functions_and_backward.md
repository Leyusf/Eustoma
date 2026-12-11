# 第 02 章 算子与自动微分：链式法则的工程化

> 阅读本章后，你应该能回答：**Function 抽象长什么样？每个算子的反向传播公式怎么推导、怎么实现？softmax 交叉熵为什么能化简成 y-t 这么优雅的形式？**

## 2.1 微积分视角：把一切计算拆成可求导的小块

自动微分（Automatic Differentiation）的思想：**任何复杂的计算，都可以拆成一连串初等函数；
每个初等函数的导数我们知道，链式法则把它们连起来就是全导数。**

```text
y = x² + 5 拆成两步：      t = x²（dt/dx = 2x）   y = t + 5（dy/dt = 1）
链式法则：                dy/dx = dy/dt · dt/dx = 1 · 2x
```

Eustoma 里每个「小块」是一个 `Function` 子类，必须实现两个方法：

```python
class Function:
    def forward(self, *xs):   # 前向：输入数值 → 输出数值（可能多个）
        raise NotImplementedError()

    def backward(self, *gys):  # 反向：上游梯度 → 各输入的梯度
        raise NotImplementedError()
```

约定（也是所有框架的约定）：

- `forward` 只和「数值」打交道（np.ndarray），不碰 Variable——保证前向最快
- `backward` 接收「输出对本函数输出的梯度」`gy = ∂L/∂y`，返回「对每个输入的梯度」`gx = ∂L/∂y · ∂y/∂x`
- 一个 backward 的返回值数量 = 该函数的输入数量

## 2.2 算子模板：以 Square 为例

functions.py 里 Square（y = x²）是算子界的「Hello World」（functions.py:137）：

```python
class Square(Function):
    def forward(self, x):
        y = x ** 2
        return y

    def backward(self, gy):
        x = self.inputs[0].data   # 从保存的输入里取回 x
        gx = 2 * x * gy           # dy/dx=2x，乘以上游梯度 gy
        return gx

def square(x):
    return Square()(x)            # 函数式入口：构造并调用
```

三行公式对应三个关键点：
1. `self.inputs[0]`——Function 在 __call__ 时保存了输入，backward 时直接取用（这叫**闭包保存中间值**）
2. `2 * x * gy`——**局部导数 × 上游梯度**，这就是链式法则的一环
3. 每个 Function 类配一个同名小写函数式入口，用户代码从不直接 new Function

## 2.3 四则运算与幂（core.py:221-345）

| 算子 | 前向 | dy/dx₀ | dy/dx₁ | 实现要点 |
|------|------|--------|--------|----------|
| Add | x₀+x₁ | 1 | 1 | gy 直接分给两边 |
| Mul | x₀·x₁ | x₁ | x₀ | **交叉**：各自乘以对方的值 |
| Neg | -x | -1 | - | -gy |
| Sub | x₀-x₁ | 1 | -1 | Add 的组合 |
| Div | x₀/x₁ | 1/x₁ | -x₀/x₁² | 商法则 |
| Pow | x^c | c·x^(c-1) | - | c 在构造时固定 |

```python
# Mul 的 backward：交叉相乘是「乘法交换律」在求导下的投影
class Mul(Function):
    def forward(self, x0, x1):
        return x0 * x1

    def backward(self, gy):
        x0, x1 = self.inputs[0].data, self.inputs[1].data
        return gy * x1, gy * x0    # 注意顺序一一对应输入
```

`rpow`（标量底数，如 2**x）的实现（core.py:341）值得一读：

```python
def rpow(x, c):
    # c ** x = exp(x * log(c))   —— 用恒等式复用已有算子
    return exp(mul(x, math.log(c)))
```

它演示了框架设计的重要技巧：**新算子优先用已有算子组合**，组合的梯度自动由各段提供，零新代码。

## 2.4 形状变换类算子：梯度也要「倒着变」

形状类算子（reshape/transpose/sum/broadcast/getitem）不改变数值的流向，只改变布局，
所以它们的反向是把梯度**恢复成输入形状**：

| 算子 | 反向规则 | 直觉 |
|------|----------|------|
| Reshape | gy.reshape(输入形状) | 数据顺序没变，只是视图变了 |
| Transpose | gy 再转置一次（用**逆轴序**） | 两次转置还原 |
| Sum | 把 gy 广播回原形状 | 每个元素都参与了求和 |
| SumTo | reshape_sum_backward：先按轴求和再用 reshape 还原 | 广播的镜像操作 |
| BroadcastTo | 沿广播轴求和，去掉多余维度 | 反向聚合（见 2.7） |
| GetItem | 把 gy 放回索引位置，其余填 0（GetItemGrad） | 只有被取出的位置有梯度 |

Transpose 的 backward（functions.py:53）最容易写错：

```python
def backward(self, gy):
    inv_axes = np.argsort(self.axes)   # 求逆置换：axes=[1,0] → inv=[1,0]
    return transpose(gy, inv_axes)     # 再转置一次（用逆轴序，不是原轴序！）
```

**本项目的原 bug**：这里曾写成 `gy.transpose(gy, inv_axes)`（把 gy 自己当参数传了进去），
且 `transpose((1,0))` 的元组参数会被吞成 None。修复后由 tests/test_operators.py 的 transpose 测试守护。

## 2.5 MatMul：转置是反向传播的母题

y = x·W（functions.py:107）：

```python
class MatMul(Function):
    def forward(self, x, W):
        return x.dot(W)

    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)      # ∂L/∂x = gy · Wᵀ
        gW = matmul(x.T, gy)      # ∂L/∂W = xᵀ · gy
        return gx, gW
```

记忆口诀：**反向传播里，每过一层矩阵乘法，梯度就要乘一个转置**。
全连接网络的反向传播就是一串「gy·Wᵀ」的接力，这也是「backprop 是前向的转置镜像」这一直觉的来源。
边界情形：1D×2D 输入时外积（x.reshape(1,-1).T · gy.reshape(1,-1)）——本项目修复过的真 bug。

## 2.6 Softmax 交叉熵：最优雅的梯度 (y - t)

分类网络的事实标准损失。Eustoma 把它做成**一个**算子（而非 softmax 与 cross_entropy 两个），
因为合并后在数值稳定性和梯度简洁性上都更好（functions.py:283）：

```python
class SoftmaxCrossEntropy(Function):
    def forward(self, pred, labels):
        N = labels.shape[0]
        log_z = utils.logsumexp(pred, axis=1)          # log Σ exp(x)
        log_p = pred - log_z                           # 数值稳定的 log softmax
        log_p = log_p[np.arange(N), labels.ravel()]    # 取真实类别的对数概率
        return -log_p.sum() / np.float32(N)

    def backward(self, gy):
        x, t = self.inputs[0].data, self.inputs[1].data
        N, CLS_NUM = x.shape
        y = softmax(x)                                 # 复用 SoftMax 算子
        t_one_hot = np.eye(CLS_NUM, dtype=x.dtype)[t]  # one-hot，注意 dtype！
        return (y - t_one_hot) * gy / N
```

三个知识点：

1. **数值稳定**：先减 log-sum-exp 再取对数，避免 exp 溢出（logsumexp 实现见 utils.py:122）
2. **优雅梯度**：softmax 交叉熵合体的梯度恰好是「预测概率 - one-hot 标签」——
   推导：∂L/∂x_j = y_j - t_j（softmax 的雅可比有特殊结构，与 log 求导相消）
3. **dtype 陷阱**：`np.eye` 默认 float64。若标签 one-hot 是 int64，`y - t_one_hot` 会升成 float64，
   悄悄拖慢并改变精度——本项目原 bug，已改为 `dtype=x.dtype` 并用测试锁定

## 2.7 广播的梯度：聚合回原形状

NumPy 广播让 (3,1) 和 (1,4) 相加得到 (3,4)。反向时，(3,4) 的梯度要**收拢**回 (3,1) 与 (1,4)：

```python
class BroadcastTo(Function):
    def backward(self, gy):
        x_shape = self.inputs[0].shape
        return sum_to(gy, x_shape)   # 沿被扩展的轴求和
```

`sum_to`（utils.py:69）的实现：补前导维度 → 沿多余轴求和 → reshape。
对 x.shape=(3,1) 广播到 (3,4)：gy.sum(axis=1, keepdims=True)。

直觉：广播时**同一个 x 值被复制了 4 份**参与求和，反向时这 4 份梯度要加起来——
「复制出去，求和回来」，广播与求和互为镜像。tests/test_autograd.py 的 test_broadcast_grad 验证了每份贡献为 1。

## 2.8 Concat 与 Stack：沿轴的拼接与拆分

```python
class Concat(Function):
    def __init__(self, axis=0):
        self.axis = axis

    def backward(self, gy):
        gxs = []; offset = 0
        for x in self.inputs:
            slices = [slice(None)] * gy.ndim
            slices[axis] = slice(offset, offset + x.shape[axis])
            gxs.append(gy[tuple(slices)])   # 沿拼接轴切回各自的一截
            offset += x.shape[axis]
        return tuple(gxs)
```

反向就是「拼接的逆操作」：在拼接轴上按各自原来的长度切一刀。
Stack 同理，只是沿新轴切出 `slice(i, i+1)` 再 reshape 掉这个轴。
本项目曾完全缺失 axis 支持且反向切片错误，现已修复并配测试。

## 2.9 激活函数家族

| 算子 | 前向 | 反向 | 备注 |
|------|------|------|------|
| Exp | eˣ | gy · eˣ = gy · y | 导数=自身，直接用输出 |
| Log | ln x | gy / x | base 分支用 math.log(base) 实现 |
| Sin/Cos | sin/cos | gy·cos x / -gy·sin x | |
| Tanh | tanh x | gy·(1 - y²) | 用输出 y 算 |
| Sigmoid | 1/(1+e⁻ˣ) | gy·y·(1-y) | 同上，省一次 exp |
| ReLU | max(0,x) | gy·(x>0) | 掩码 |

技巧：Exp/Tanh/Sigmoid 的反向都用**输出 y** 表达（如 sigmoid' = y(1-y)），前向时顺手保存，反向零额外计算。
dropout（functions.py:497）按 `Config.train` 决定是训练（随机置零、梯度按掩码传播）还是测试（直通）——
这也是它放在 functions.py 而非 nn.py 的原因：它是一个「带模式状态的算子」。

## 2.10 动手实验：用数值梯度验证一切

```python
# 中心差分：f'(x) ≈ (f(x+ε) - f(x-ε)) / 2ε
# 这是校验任何算子 backward 正确性的黄金标准
import numpy as np
import eustoma
from eustoma import Variable
import eustoma.functions as F

def numeric_grad(f, x, eps=1e-4):
    return (f(x + eps) - f(x - eps)) / (2 * eps)

# 以 sin(x) 为例：解析梯度 vs 数值梯度
x = Variable(np.array(0.7))
y = F.sin(x)
y.backward()
print('解析梯度:', x.grad)                              # cos(0.7)
print('数值梯度:', numeric_grad(lambda v: np.sin(v), x.data))
```

tests/common.py 的 gradcheck 就是这个实验的完整版（随机方向 + 内积投影），87 个测试里处处用它。

## 2.11 易错点

- backward 返回值的**数量与顺序**必须和输入一致——写错只会表现为「某个输入梯度是 None」
- 反向里取输入值时用 `self.inputs[i].data`（不是 `.data.data`）——inputs 是 Variable 列表
- 形状类算子的反向必须还原输入形状，否则广播会掩盖错误直到后面某个 matmul 才崩
- dtype 传染：float64 标量与 float32 数组混合运算会把结果升成 float64
- 组合新算子时（如 rpow），梯度自动正确，但要注意 `Config.enable_backprop=False` 时组合里的中间 Variable 不建图

## 本章小结

- Function = forward（数值）+ backward（链式法则一环）
- 每个算子都有自己的梯度口诀：Mul 交叉、MatMul 转置、Broadcast 求和、Concat 切片
- softmax 交叉熵合并实现的梯度是 (y-t)，实现时警惕 dtype 陷阱
- 数值梯度（gradcheck）是算子正确性的最终裁判

下一章：[03 反向传播引擎](03_backward_engine.md)
