# 第 05 章 模型容器与优化器：从「能求导」到「能学习」

> 阅读本章后，你应该能回答：**MLP/VGG16 是如何用十几个 Layer 拼出来的？SGD 动量法在代码里长什么样？Hook 机制如何扩展优化器？**

## 5.1 模型容器全家福（nn.py）

| 类 | 作用 | 行号 |
|----|------|------|
| Model | Layer 的别名 + plot() 画图 | nn.py:10 |
| Sequential | 顺序容器（l0, l1, ... 命名子层） | nn.py:16 |
| Linear | 全连接层（惰性初始化） | nn.py:52 |
| Conv2d | 卷积层（out_channels, kernel_size...） | nn.py:89 |
| Pooling / AveragePooling | 池化层 | nn.py:123 |
| Dropout | 随机失活（受 Config.train 控制） | nn.py:145 |
| Flatten | 展平（NCHW → N·C·H·W） | nn.py:154 |
| MLP | 多层感知机 | nn.py:162 |
| RNN/GRU/LSTM | 循环网络（见第 09 章） | nn.py:179 |
| VGGBlock / VGG16 | 经典 CNN | nn.py:210 |

## 5.2 MLP：三层代码定义一个模型

```python
class MLP(Model):
    def __init__(self, input_sizes, activation=F.sigmoid):
        super().__init__()
        self.activation = activation
        self.layers = []          # 内部组织方式：列表
        for i, out_size in enumerate(input_sizes):
            layer = Linear(out_size)
            setattr(self, 'l' + str(i), layer)   # l0, l1, ... 自动登记
            self.layers.append(layer)

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = self.activation(l(x)) if i < len(self.layers) - 1 else l(x)
        return x
```

注意两个细节：`input_sizes` 只含隐层与输出层尺寸（输入层尺寸由首个 Linear 惰性推断）；
**最后一层不加激活**——分类配合 softmax 交叉熵、回归直接输出，这是标准做法。

`MLP((1000, 10))` 在 MNIST 上就是 784→1000→10 的两层网络，配合 sigmoid 与 SGD，
`examples/ex04_mnist_mlp.py` 5 个 epoch 到 96.6% 准确率。

## 5.3 VGG16：积木拼装实战

VGGBlock（nn.py:210）是「重复单元」抽象：

```python
class VGGBlock:
    def __init__(self, num_conv, out_channels):
        layers = []
        for _ in range(num_conv):
            layers.append(Conv2d(out_channels, kernel_size=3, stride=1, pad=1))
            layers.append(ReLU())
        layers.append(Pooling(2, 2))     # 2×2 最大池化，尺寸减半
        self.block = Sequential(*layers)
```

VGG16（nn.py:224）按经典配方拼装：

```python
self.blocks = Sequential(
    VGGBlock(2, 16),   # 28×28 → 14×14
    VGGBlock(2, 32),   # 14×14 → 7×7
    VGGBlock(2, 64),   # 7×7 → 3×3
    VGGBlock(2, 128),  # 3×3 → 1×1
)
self.mlp = Sequential(Flatten(), Linear(FC_HIDDEN), ReLU(), Dropout(),
                      Linear(FC_HIDDEN), ReLU(), Dropout(), Linear(10))
```

观察点：

1. **卷积通道逐层翻倍**（16→32→64→128），空间尺寸逐层减半——CNN 设计的黄金模式
2. `pad=1 + kernel=3` 保持尺寸不变；`pooling 2/2` 减半——尺寸账目全在积木参数里
3. 本项目预训练权重是在 **MNIST**（28×28 单通道）上训的，所以输入通道是 1、
   展平长度是 128（通道）×1×1（空间）=128，全连接隐层 640（命名常量 FC_HIDDEN，原代码是晦涩的 128*5）
4. 加载 `pretrain/VGG16.npz` 即可推理——`examples/ex05_vgg16_inference.py` 演示了完整流程

## 5.4 优化器：参数更新的抽象

训练 = 前向 + 反向 + **更新**。更新这一步由 Optimizer 家族负责（optimizers.py:6）：

```python
class Optimizer:
    def setup(self, target):
        self.target = target
        self.hooks = []

    def update(self):
        params = [p for p in self.target.params() if p.grad is not None]
        for f in self.hooks:  f(params)          # ① 先跑 Hook
        for param in params: self.update_one(param)  # ② 再逐参数更新

    def update_one(self, param):
        raise NotImplementedError()
```

抽象只要求子类回答一个问题：**单个参数的 data 该往哪个方向挪多少？**

## 5.5 SGD 与动量：三行核心代码

```python
class SGD(Optimizer):
    def __init__(self, target, lr=0.01, momentum=0.9):
        super().__init__(target)
        self.lr, self.momentum = lr, momentum
        self.vs = {}          # 每个参数一份「速度」

    def update_one(self, param):
        v_key = id(param)     # 以对象 id 为键（参数本身不能作 dict 键）
        if v_key not in self.vs:
            self.vs[v_key] = np.zeros_like(param.data)
        v = self.vs[v_key]
        v *= self.momentum           # ① 旧速度衰减
        v -= self.lr * param.grad    # ② 叠加上当前梯度
        param.data += v              # ③ 参数沿速度移动
```

数学：v ← momentum·v - lr·∇L；θ ← θ + v。动量让参数像小球下山——
梯度一致的方向越滚越快（加速收敛），震荡的方向互相抵消（抑制抖动）。
注意与 PyTorch 符号习惯的差异：这里 v 的符号是「负梯度累积」，直接 += 到 data。

## 5.6 Hook：优化器的扩展点

Hook 是 update 前插入的自定义函数，签名 `hook(params)`（收到含梯度的参数列表）。用途：

- **梯度裁剪**：`lambda params: [np.clip(p.grad, -1, 1) for p in params]` 防梯度爆炸
- **权重衰减**：L2 正则，`p.data *= (1 - lr*wd)`
- **梯度监控**：打印每层梯度的范数，诊断梯度消失/爆炸

```python
def clip_grads(params):
    for p in params:
        np.clip(p.grad, -0.1, 0.1, out=p.grad)

optimizer.add_hook(clip_grads)   # 训练循环里从此自动裁剪
```

## 5.7 完整训练循环（把前 5 章串起来）

```python
model = nn.MLP((1000, 10), activation=F.sigmoid)
optimizer = SGD(model, lr=0.5)          # 优化器绑定模型

for epoch in range(5):
    for x, t in train_loader:
        y = model(x)                       # ① 前向（建图）
        loss = F.softmax_cross_entropy(y, t)  # ② 损失
        model.cleargrads()                 # ③ 清旧梯度（关键！）
        loss.backward()                    # ④ 反向（填梯度）
        optimizer.update()                 # ⑤ 更新参数
```

五个步骤一个都不能少。初学者最容易忘 ③——忘了的后果是梯度跨 batch 累积，训练完全跑偏。

## 5.8 动手实验：动量 vs 纯 SGD 对比

```python
# 用 Rosenbrock 函数（经典优化测试地形）对比收敛速度
import numpy as np
from eustoma import Variable
from eustoma.optimizers import SGD
from eustoma.functions import rosenbrock

def train(momentum):
    x = Variable(np.array([-1.5, 1.5]))
    opt = SGD([x], lr=0.001, momentum=momentum)   # 目标也可以是参数列表
    for _ in range(2000):
        y = rosenbrock(x[0], x[1])
        x.cleargrad()
        y.backward()
        opt.update()
    return float(y.data)

print('无动量:', train(0.0))     # 收敛慢
print('有动量:', train(0.9))     # 明显更快
```

## 5.9 易错点

- `Optimizer.update` 的目标可以是模型、参数列表或单参数（三种都已支持）；模型未前向时参数 grad 为 None，会被过滤
- SGD 的 vs 字典按 id(param) 键控——参数对象必须存活（绑定在 Layer 上，天然满足）
- 学习率是第一超参：ex02 用 0.5 收敛、ex03 用 0.1 会梯度爆炸（RNN 对 lr 极敏感）
- 分类网络最后一层不加激活；Dropout 只在训练时生效（Config.train）

## 本章小结

- nn.py 用「重复单元（VGGBlock）+ 顺序容器」拼出真实模型
- Optimizer 抽象 = 逐参数 update_one；SGD+动量三行代码
- Hook 提供梯度裁剪/权重衰减/监控的扩展点
- 训练循环五步曲：前向 → 损失 → 清梯度 → 反向 → 更新

下一章：[06 数据管道](06_data_pipeline.md)
