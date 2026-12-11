# 第 03 章 反向传播引擎：拓扑排序、优先级队列与高阶导数

> 阅读本章后，你应该能回答：**backward() 里发生了什么？为什么需要拓扑排序和 heapq？弱引用解决什么问题？二阶导数怎么算？**

## 3.1 反向传播的算法骨架

前向建立了一张有向无环图（DAG），反向要**从输出出发，逆着边的方向，把梯度送到每个节点**。
正确顺序必须满足：**一个节点的梯度算完之前，它的所有「下游」（依赖它的节点）都已算完**。

```text
图：x ──Square──▶ t ──Exp──▶ y

正确的反向顺序：y 的梯度（=1）→ Exp.backward 得 ∂y/∂t → Square.backward 得 ∂y/∂x
错误顺序（如先算 Square）：x 的梯度需要 ∂y/∂t，但此时还没有——结果错误
```

这个「先算深的、再算浅的」顺序就是**逆拓扑序**。Eustoma 用 generation（代数）近似拓扑序：
generation 大的节点更深，反向时先处理。

## 3.2 完整实现逐行精读（core.py:56）

```python
def backward(self, retain_grad=False, create_graph=False):
    if self.grad is None:
        self.grad = Variable(np.ones_like(self.data))   # ① 起点：∂L/∂L = 1

    funcs = []                    # 待处理队列（最小堆）
    seen_set = set()              # 已入队函数去重

    def add_func(f):
        if f not in seen_set:
            heapq.heappush(funcs, (-f.generation, f))   # ② 负数变最大堆
            seen_set.add(f)

    add_func(self.creator)

    while funcs:
        _, f = heapq.heappop(funcs)                     # ③ 每次都取 generation 最大者
        gys = [output().grad for output in f.outputs]   # ④ 收集 f 的输出梯度
        with using_config('enable_backprop', create_graph):  # ⑤ 高阶导数开关
            gxs = f.backward(*gys)                     # ⑥ 执行算子的反向规则
            if not isinstance(gxs, tuple): gxs = (gxs,)
            for x, gx in zip(f.inputs, gxs):
                if x.grad is None:
                    x.grad = gx                        # ⑦ 首次：直接赋值
                else:
                    x.grad = x.grad + gx               # ⑧ 后续：累加
                if x.creator is not None:
                    add_func(x.creator)                # ⑨ 继续向更浅层推进

        if not retain_grad: f.outputs = None            # ⑩ 用完即弃，省内存
```

逐点解读：

| 行 | 作用 | 深度解释 |
|----|------|----------|
| ① | 设置起点梯度 | 对损失求自身的导数是 1（ones_like 保持形状） |
| ② | 入堆 | 堆元素是 (-generation, f)：Python 堆是小顶堆，取负号让 generation 大的排前面 |
| ③ | 出堆 | **每次都取代数最大的函数** → 逆拓扑序 |
| ④ | 取上游梯度 | `f.outputs` 存的是弱引用（见 3.3），要 `()` 解引用；一个函数可能有多个输出 |
| ⑤ | 高阶导数开关 | create_graph=True 时 backward 内部也建图（见 3.4） |
| ⑥ | 算子的链式法则 | 见第 02 章 |
| ⑦⑧ | 梯度累积 | 多条路径到达同一节点时求和；None → 直接赋值 |
| ⑨ | 推进 | 输入节点的 creator 入堆——但只有**所有输出梯度都算完**它才会被处理，堆序保证这一点 |
| ⑩ | 释放图 | 反向完成后清掉 outputs，防止整张图被强引用吊在内存里 |

## 3.3 为什么用 heapq 而不是栈？

generation 递增的链式图里栈也行，但**多分支汇合**的图不行：

```text
x ──A──▶ u ──C──▶ z
└──B──▶ v ──┘
z.backward()：若用栈，可能先算 C 再算 A/B——没问题；
但若 A 的输出同时被 C 和 D 使用（菱形依赖），栈序可能先弹出浅函数
heapq 保证：任何时刻处理的都是当前 generation 最大的函数 → 严格逆拓扑
```

`seen_set` 存 Function（按函数实例去重）而非 Variable——因为多个输出共享同一 creator，
按 Variable 去重会让同一个函数入堆两次（本项目原 bug：还会把叶子的 `creator=None` 推进堆直接崩溃）。

配套的 `Function.__lt__`（core.py:211）定义了比较规则（按 generation），让元组 (-gen, f) 的堆序稳定；
原实现用 `__eq__=True` 的 hack 会让「相等」与「哈希相等」矛盾，是典型的 Python 陷阱。

## 3.4 高阶导数：create_graph 与 unchain

一阶导数的梯度 gx 是用**关闭建图**（enable_backprop=False）算出来的——得到的 gx 是「死」的（没有 creator），
不能再对 gx 求导。要算二阶导，必须让一阶的 backward 本身也建图：

```python
x = Variable(np.array(2.0))
y = x ** 3
y.backward(create_graph=True)   # 一阶：gx = 3x²，且 gx 也挂在图上
gx = x.grad
x.cleargrad()                   # 清掉旧梯度，否则会累加
gx.backward()                   # 二阶：d(3x²)/dx = 6x = 12
print(x.grad)                   # 12.0
```

原理：backward 第 ⑤ 行用 `using_config('enable_backprop', create_graph)` 把「是否建图」临时切换成 create_graph——
True 时 backward 内部调用的一切算子（如 `x.grad + gx`）都会建图，梯度于是成为可继续求导的节点。

`unchain`/`unchain_backward`（core.py:171-182）是配合工具：求高阶导前把低阶图断链，
防止「新图 + 旧图」同时占据内存，也让旧的梯度节点失去 creator 变成安全叶子。

```text
常见模式（Deep Learning 里求梯度惩罚项）：
  一次前向 → y.backward(create_graph=True) → 拿 x.grad → x.cleargrad()
  → 对 x.grad 做运算（如 ||grad||²）→ 再 backward() → 得到二阶信息
```

## 3.5 弱引用：让计算图随垃圾回收消散

Function.__call__ 里 `self.outputs = [weakref.ref(output) for output in outputs]`（core.py 末行附近）——
outputs 只持弱引用。若用强引用，循环引用（输出→creator，creator→outputs）会让整张图永远无法被 GC，
训练大模型时内存必然爆炸。弱引用打破了这个环：**图的生命周期由外部对 Variable 的强引用决定**，
没人用了图就自动消失。

副作用（也是初学者踩坑点）：**给临时变量 backward 后，若不再持有它，图已被 GC，第二次 backward 会失败**——
所以循环里要保留 loss 变量直到 backward 完成。`retain_grad=True` 可以保住中间梯度（默认 None）。

## 3.6 Config：框架的「总开关」

config.py 只有 24 行，但它是反向传播与训练模式的中枢：

```python
class Config:
    enable_backprop = True   # 是否建图（推理时关闭可提速、省内存）
    train = True             # 训练/测试模式（控制 Dropout 等）

def using_config(name, value):   # 上下文管理器
    old_value = getattr(Config, name)
    setattr(Config, name, value)
    try: yield
    finally: setattr(Config, name, old_value)

def no_grad():                    # 推理专用
    return using_config('enable_backprop', False)

def test_mode():                  # 评估专用
    return using_config('train', False)
```

```python
# 推理时这样用：不建图 → 快且省内存
with eustoma.no_grad():
    y = model(x)

# 评估时这样用：Dropout 直通
with eustoma.test_mode():
    acc = accuracy(model(x), t)
```

上下文管理器保证异常时也能恢复原值（finally 分支）——框架级全局状态的标准做法。

## 3.7 动手实验：观察反向传播的推进顺序

```python
import numpy as np
import eustoma
from eustoma import Variable

# 构造多分支图：x → u → w → y 且 x → v → w
x = Variable(np.array(2.0), name='x')
u = x ** 2          # generation 1
v = x * 3          # generation 1
w = u + v          # generation 2
y = w ** 2         # generation 3

# 手动沿 creator 链倒序遍历，打印每个节点
node, order = y, []
while node.creator is not None:
    f = node.creator
    order.append((type(f).__name__, f.generation))
    node = f.inputs[0]      # 沿第一个输入上溯
print('倒序链:', order)     # [('Pow',2), ('Add',1), ('Mul',0)...]

y.backward()
print('dy/dx =', x.grad)    # 解析值：2w*(2x+3) = 2*10*7 = 140
```

## 3.8 易错点

- backward 前 grad 可能残留：训练循环里必须 `model.cleargrads()`（见第 04 章）
- 二次 backward 同一张图：中间 Variable 被 GC 后 outputs 弱引用已失效，报错 `output() is None`
- create_graph=True 很耗内存：只有真需要高阶导数时才开
- 用 `no_grad()` 包住推理，不只是性能优化，更是语义正确（否则图越积越大）

## 本章小结

- backward = 从损失出发，沿 creator 链按 generation 逆序，逐算子执行链式法则
- heapq + 负数技巧实现「最大代数的函数先算」；seen_set 按 Function 去重
- 弱引用打破循环引用，图的生命周期交给 GC
- create_graph + unchain 支撑高阶导数；Config 上下文管理器控制建图与训练模式

下一章：[04 Layer 与参数管理](04_layers_and_params.md)
