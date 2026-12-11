# 第 01 章 Variable 与计算图：框架的砖与图纸

> 阅读本章后，你应该能回答：**张量为什么是「节点」？计算图是什么时候、如何被建立的？`y = x**2 + 5` 这一行代码背后发生了什么？**

## 1.1 从 NumPy 数组到「会记路」的数组

NumPy 的 ndarray 只会算数，不会记账：

```python
import numpy as np
x = np.array(3.0)
y = x ** 2 + 5     # y=14.0，但没有人记得 y 是怎么来的
```

想要自动求导，就必须让每个数组**记住自己的来历**：「我是谁算出来的？用了哪些输入？」。
Eustoma 的答案是把数组包进一个类 `Variable`（core.py:34）：

```python
class Variable:
    def __init__(self, data, name=None):
        self.data = data      # 真实的数值（ndarray）
        self.name = name      # 可选的名字（画图用）
        self.grad = None      # 梯度槽位：反向传播后存放 ∂L/∂self
        self.creator = None   # 生成者：产生 self 的那个 Function（None=叶子）
        self.generation = 0   # 代数：0=叶子，每经过一次计算 +1
```

对照表——一个 Variable 的五个字段各司其职：

| 字段 | 作用 | 例子 |
|------|------|------|
| data | 数值本身，前向计算读它 | np.array([1, 2, 3]) |
| grad | 梯度缓存，反向传播写它 | ∂L/∂x |
| creator | 指向「把我算出来的函数」 | 对 y=x²，y.creator=Pow 实例 |
| generation | 计算图深度，决定反向顺序 | 叶子=0，越深越大 |
| name | 计算图可视化时的标签 | 'x' |

`creator` + `generation` 就是「记账」的全部工具：顺着 creator 往回走，就是一张**计算图**。

## 1.2 Define-by-Run：边计算边画图

计算图有两种建立方式：

- **静态图（Define-and-Run）**：先完整描述图，再喂数据（TensorFlow 1.x 风格）
- **动态图（Define-by-Run）**：每执行一次运算，就当场在内存里连一条边（PyTorch、Eustoma 风格）

Eustoma 的动态图机制藏在 `Function.__call__`（core.py:186）：

```python
def __call__(self, *inputs):
    inputs = [as_variable(x) for x in inputs]   # 普通数→Variable
    xs = [x.data for x in inputs]               # 取数值
    ys = self.forward(*xs)                      # ① 算前向结果
    if not Config.enable_backprop:              # ② 若关了梯度，到此为止
        return ys if len(ys) > 1 else ys[0]
    outputs = [Variable(as_array(y)) for y in ys]  # ③ 结果包成新节点
    self.generation = max(x.generation for x in inputs)  # ④ 记代数
    for output in outputs:
        output.set_creator(self)                # ⑤ 关键：子节点记住父亲
    self.inputs = inputs                        # ⑥ 父亲也记住孩子
    self.outputs = [weakref.ref(output) for output in outputs]  # 弱引用防泄漏
    return outputs if len(outputs) > 1 else outputs[0]
```

执行 `y = x ** 2 + 5` 时发生的完整故事：

```text
1. x ** 2  →  Python 调 x.__pow__(2) → Variable 没有 __pow__，
             但 x.data 是 ndarray 且 __array_priority__=200 更高
             → numpy 把右边也转成 Variable 运算 → Variable.__array_ufunc__
             → 最后落到 core.py 里注册好的运算符实现（setup_variable）
2. Pow(c=2) 是 Function 的子类，__call__ 里执行 forward → x² = 9.0
3. 生成新 Variable（记作 t），t.creator = Pow 实例，t.generation = 1
4. t + 5  → Add 的 __call__ → 9.0 + 5 = 14.0 → 生成 y，y.generation = 2
5. 内存里的图：x ──Pow──▶ t ──Add──▶ y
```

这就是「边计算边画图」：图不是预先声明，而是每次运算的副产品。

## 1.3 运算符重载：让 `**`、`+` 变成建图操作

Python 的 `**`、`+`、`@` 本质是方法调用（`__pow__`、`__add__`、`__matmul__`）。
Eustoma 通过 `setup_variable()`（core.py:357）把这些方法动态装到 Variable 类上，
把「数学运算」翻译成「构造 Function 并调用」：

```python
def setup_variable():
    Variable.__add__ = add        # x + y → Add()(x, y)
    Variable.__mul__ = mul        # x * y → Mul()(x, y)
    Variable.__sub__ = sub
    Variable.__truediv__ = div
    Variable.__pow__ = pow        # x ** c → Pow(c)(x)
    Variable.__neg__ = neg
    Variable.__getitem__ = get_item   # x[i] → GetItem(slices)(x)
    Variable.__matmul__ = matmul     # x @ W → MatMul()(x, W)
    ...
```

注意 `Variable.__pow__ = pow` 是「第一参数是 Variable」的情形（x**2）。
反过来 `2 ** x` 时 Python 调 `(2).__pow__(x)` 返回 NotImplemented，
然后尝试 `x.__rpow__(2)`——Eustoma 因此额外注册了 `__rpow__ = rpow`。
这个细节常被初学者忽略，却是「标量在左」表达式能工作的原因。

`__array_priority__ = 200`（高于 ndarray 的默认 0）保证 `np.array([1,2]) * Variable(...)` 这类
「NumPy 在左」的表达式由 Eustoma 接管运算，而不是被 NumPy 强行广播成普通数组。

## 1.4 梯度槽位：grad 的读写规则

grad 在反向传播前是 `None`，传播过程中被**累加**（core.py backward 里 `x.grad += gx`）。
累加语义来自数学：一个变量可能被多条路径使用（如 z = x + x），每条路径贡献一份梯度。

```python
x = Variable(np.array(3.0))
z = x + x          # 两条路径都来自 x
z.backward()
print(x.grad)      # 2.0 = 1.0 + 1.0（每条的 dz/dx=1 累加）
```

`cleargrad()`（core.py:125）把 grad 置回 None——训练循环里每次 backward 前都要清，否则梯度会跨 batch 累积。

## 1.5 辅助能力一览

| 方法 | 作用 | 说明 |
|------|------|------|
| reshape(*shape) | 变形状 | 转发给 F.reshape |
| transpose(*axes) | 转置 | 元组参数也行 |
| T | 转置 | 属性形式 |
| sum(axis, keepdims) | 求和 | 转发给 F.sum |
| to(device) | 设备转换 | CPU/GPU 之间搬运 |
| unchain() | 断开 creator | 让 self 变成叶子 |
| unchain_backward() | 递归断开 | 把整条历史链变成叶子集合 |
| ones_like()/repeat_like() | 广播辅助 | 为某些算子生成「全 1 梯度」 |

`unchain_backward` 是高阶导数的关键：求二阶导时先断开一阶图，避免内存里同时挂两张图（详见第 03 章）。

## 1.6 动手实验

```python
# 观察一张计算图的内部结构
import numpy as np
import eustoma
from eustoma import Variable

x = Variable(np.array(2.0), name='x')
a = Variable(np.array(3.0), name='a')
y = (x ** 2 + a * x) / 5      # y = (x² + 3x) / 5

print('y.data      =', y.data)        # 2.0
print('y.creator   =', y.creator)     # <eustoma.core.Div object>
print('y.generation=', y.generation)  # 3（三次运算）

y.backward()
print('dy/dx       =', x.grad)        # (2*2 + 3)/5 = 1.4
print('dy/da       =', a.grad)        # 2/5 = 0.4
```

## 1.7 易错点

- **Variable 是不可变思维、可变实现**：运算总是产生新 Variable，原 Variable 不变；只有 grad 字段被原地修改
- **grad 是累加的**：不 cleargrad 就二次 backward 会把两次梯度加在一起
- **标量与列表现在可以直接构造 Variable**（`Variable(2.5)` 合法），但 `None` 保留给惰性初始化（见第 05 章 Linear）
- **不要混用 numpy 运算和 Eustoma 运算**：`x.data * y.data` 不会建图，反向传播到不了那里

## 本章小结

- Variable = ndarray + grad 槽位 + creator 指针 + generation
- 计算图在每次运算时由 Function.__call__ 自动建立（Define-by-Run）
- 运算符重载（setup_variable + __array_priority__）把 Python 语法变成建图操作
- grad 累加语义：多条路径的梯度求和

下一章：[02 算子与自动微分](02_functions_and_backward.md)
