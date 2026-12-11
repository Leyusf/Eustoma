# 第 04 章 Layer 与参数管理：让框架长出「模型」

> 阅读本章后，你应该能回答：**Layer 如何自动收集参数？保存/加载权重时嵌套的键名怎么来的？为什么 __setattr__ 是这一切的魔法？**

## 4.1 从「裸 Variable」到「带参数的层」

前 3 章里，所有计算都围绕 Variable。但真实的模型有**参数**——线性层的 W、b，卷积层的卷积核。
参数也是 Variable（需要梯度、参与计算图），但它有额外的生命周期需求：

- 需要被**批量找到**（cleargrads、update、保存/加载）
- 需要**归属**一个层/模型（层级结构）

于是引入两个类：`Parameter`（core.py:353）和 `Layer`（layers.py:11）。

```python
class Parameter(Variable):
    pass        # 和 Variable 完全一样，只是「我是参数」的标记
```

为什么不用 isinstance(variable) 判断参数？因为**语义区分**：模型里也有非参数的 Variable（如输入 x、中间激活），
参数必须是模型自己持有、要更新、要持久化的那部分状态。类型标记让这一切可以自动化。

## 4.2 __setattr__：拦截赋值，自动登记参数

Layer 的核心魔法（layers.py:16）：

```python
class Layer:
    def __setattr__(self, name, value):
        if isinstance(value, (Parameter, Layer)):    # 参数或子层
            self._params.add(name)                   # 登记名字
        super().__setattr__(name, value)             # 正常赋值
```

于是 `self.W = Parameter(...)` 这一行赋值，就会自动把 'W' 记进 `_params`。
用户永远不用手动注册参数——**写模型的过程就是注册过程**。这是 PyTorch nn.Module 同款设计。

```text
self.W = Parameter(np.random.randn(784, 1000))
        │
        ▼  __setattr__ 拦截
_params = {'W'}   ← 后续 params() / cleargrads() / save_weights() 都靠它
```

## 4.3 params()：递归收集参数

```python
def params(self):
    for name in self._params:
        obj = self.__dict__[name]
        if isinstance(obj, Layer):        # 子层：递归展开
            yield from obj.params()
        else:                              # 参数：直接产出
            yield obj
```

嵌套模型（Sequential 里套 Linear）的参数收集就是一次树遍历。
配套的 `cleargrads()`（layers.py:33）遍历所有参数把 grad 置 None——训练循环每轮必调。

## 4.4 权重持久化：npz 与层级键名

save_weights（layers.py:67）把参数树拍平成一个字典再存成 npz：

```python
def _flatten_params(self, params_dict, parent_keys=''):
    for name in self._params:
        obj = self.__dict__[name]
        key = parent_keys + '/' + name
        if isinstance(obj, Layer):
            obj._flatten_params(params_dict, key)   # 子层：键名加前缀
        else:
            params_dict[key] = obj.data             # 参数：存数值
```

键名是「路径式」的。VGG16 存出来的键形如：

```text
blocks/l0/l0/W    → 第 0 个 block 的第 0 个卷积层的权重
blocks/l0/l1/b    → 第 0 个 block 的第 1 个卷积层的偏置
mlp/l1/W          → 分类头的第 1 个全连接层
```

load_weights（layers.py:83）反向操作：遍历 npz 的键，沿 '/' 逐级 `getattr` 找到叶子参数再赋值。
`pretrain/MLP.npz` 与 `pretrain/VGG16.npz` 就是这种格式——第 08 章会实际加载它们做推理。

## 4.5 __call__ 的另一个职责：记录输入输出

```python
def __call__(self, *inputs):
    outputs = self.forward(*inputs)
    self.inputs = [weakref.ref(x) if isinstance(x, Variable) else x for x in inputs]
    self.outputs = [weakref.ref(y) if isinstance(y, Variable) else y for y in outputs]
    return outputs
```

Layer 的 __call__ 不建图（建图是 Function 的事），只负责：

1. 转发给用户写的 forward
2. 记录输入输出（弱引用防泄漏）——用于计算图可视化（第 11 章）

注意对 Variable 用弱引用、对 None/list 存原值——RNN 的输入是列表、输出也是列表，
`weakref.ref(list)` 会直接 TypeError（本项目修复过的真 bug）。

## 4.6 一个完整 Layer 例子：nn.Linear

nn.py:52 的 Linear 是参数管理的最佳教材：

```python
class Linear(Layer):
    def __init__(self, out_size, nobias=False, dtype=np.float32, in_size=None):
        super().__init__()
        self.out_size, self.nobias, self.dtype = out_size, nobias, dtype
        self.in_size = in_size
        self.W = None          # 惰性初始化占位
        self.b = None

    def _init_W(self, xp=np):
        I, O = self.in_size, self.out_size
        W_data = xp.random.randn(I, O).astype(self.dtype) * np.sqrt(1 / I)
        self.W = Parameter(W_data, name='W')   # 此刻才真正创建参数
        if not self.nobias:
            self.b = Parameter(xp.zeros(O).astype(self.dtype), name='b')

    def forward(self, x):
        if self.W is None:
            self.in_size = x.shape[1]     # 从输入形状推断 in_size
            self._init_W(cuda.get_array_module(x))  # 在正确的设备上初始化
        return F.linear(x, self.W, self.b)
```

三个教学点：

1. **惰性初始化**：构造时不知道 in_size（依赖上一层输出），第一次 forward 才建参数——
   因此写模型时不需要算前向尺寸，这和 PyTorch 1.x 的 nn.Linear 不同但更接近 Keras
2. **初始化尺度**：`sqrt(1/I)`（Xavier/He 风格的简化版）——初始化太小梯度消失，太大梯度爆炸；
   这个魔法数背后是一整门「初始化」学问
3. **设备一致性**：`_init_W(cuda.get_array_module(x))`——GPU 模式下参数必须建在 GPU 上（第 10 章）

## 4.7 层级结构与 Sequential

Layer 可嵌套 Layer，于是模型就是一棵树。nn.Sequential（nn.py:16）是线性的树：

```python
class Sequential(Model):
    def __init__(self, *layers):
        super().__init__()
        for i, layer in enumerate(layers):
            setattr(self, 'l' + str(i), layer)   # l0, l1, l2...

    def forward(self, x):
        for layer in self._layers:
            x = layer(x)
        return x
```

`setattr` 触发 __setattr__ → 每个子层自动登记。这解释了 VGG16 npz 里为什么是 `l0/l0/W`：
Sequential 命名 l0 → 子 Sequential 里的层也叫 l0 → 参数 W，路径拼接出三段式键名。

## 4.8 动手实验：观察参数树

```python
import numpy as np
import eustoma
from eustoma import nn
import eustoma.functions as F

model = nn.MLP((1000, 10), activation=F.sigmoid)
model(eustoma.Variable(np.zeros((1, 784), dtype=np.float32)))  # 触发惰性初始化

for i, p in enumerate(model.params()):
    print(i, p.name, p.shape)
# 0 W (784, 1000)   1 b (1000,)   2 W (1000, 10)   3 b (10,)

model.cleargrads()   # 一次性清空所有参数梯度
```

## 4.9 易错点

- 忘记 `super().__init__()`：_params 集合不会初始化，参数永远收集不到
- 在 __init__ 里给 Parameter 赋值前先判断类型——`self.W = None` 不会进 _params（好事，惰性初始化靠它）
- 参数集合存的是**名字**而非引用：同一名字二次赋值会覆盖，注意别把参数名写重
- 加载权重前必须先触发惰性初始化（跑一次 dummy forward），否则参数还是 None

## 本章小结

- Layer 通过 __setattr__ 自动登记 Parameter/子层，params() 递归收集
- 权重持久化 = 参数树拍平成路径键名字典 + npz；加载是反向 getattr 寻址
- nn.Linear 示范了惰性初始化、初始化尺度、设备一致性三件事
- 模型 = Layer 的树；Sequential 是最简单的树形组织

下一章：[05 模型容器与优化器](05_models_and_optimizers.md)
