# 第 09 章 RNN/GRU/LSTM：循环网络逐时间步展开

> 阅读本章后，你应该能回答：**RNN 的三个门控公式在代码里怎么一一对应？隐状态如何逐时间步传递？双向/多层的模板怎么复用？本项目修复了什么致命 bug？**

## 9.1 为什么循环网络需要特殊对待

前面的网络都是「吃一个输入吐一个输出」的前馈结构。序列任务（文本、语音、正弦预测）需要
**记忆**：当前输出不仅依赖当前输入，还依赖历史。RNN 的解法是一个循环：

```text
hₜ = tanh(Wx·xₜ + Wh·hₜ₋₁ + b)
              ▲
              └────── 上一步的隐状态又作为下一步的输入
```

在动态图框架里，实现 RNN 不需要新机制——**沿时间轴把循环展开成一串前馈层**即可，
每一步的输出就是下一步的输入，反向传播自动沿时间轴流动（BPTT，时间反向传播）。

## 9.2 RNNBlock：最小循环单元（layers.py:173）

```python
class RNNBlock(Layer):
    def __init__(self, hidden_size, in_size=None):
        super().__init__()
        self.x2h = Linear(hidden_size, in_size=in_size)   # 输入 → 隐层
        self.h2h = Linear(hidden_size, in_size=hidden_size)  # 隐层 → 隐层
        self.reset_state()

    def forward(self, x, h=None):
        if h is None:
            h = self.H[-1] if self.H else None          # 用内部记忆或零初始化
        if h is None:
            h = Variable(np.zeros((x.shape[0], self.x2h.out_size), dtype=x.dtype))
        h = F.tanh(self.x2h(x) + self.h2h(h))            # 核心公式
        self.H.append(h)                                  # 记下这一步的状态
        return h
```

对照公式 hₜ = tanh(x2h(xₜ) + h2h(hₜ₋₁))，代码一字不差。要点：

1. **h2h 的 in_size 必须是 hidden_size**——它是「隐层→隐层」的变换。
   本项目的原 bug 把 h2h 建成了 in_size=输入维度的 Linear，导致 (batch,hidden) 的隐状态
   撞上 (in,hidden) 的权重矩阵，matmul 维度永远对不齐——**RNN 从未跑通过**。修复后 ex03 立刻收敛。
2. 两种调用风格：显式传 h（PyTorch 风格）或靠内部 self.H 记忆（教学模板风格）
3. 首步 h=0：循环的初始条件，就像 fib(0)=0

## 9.3 逐时间步循环：usage 模式

```python
# 教学式：手动展开，每一步都看得见（examples/ex03_sin_rnn.py 的做法）
rnn = RNNBlock(hidden_size=64, in_size=1)
for x_t, t_t in seq_loader:          # 每个时间步 (batch, 1)
    y_t = rnn(x_t)                   # 隐状态在 rnn.H 里自动累积
    loss += F.mean_squared_error(y_t, t_t)
```

为什么教学模板推荐手动循环而不是 nn.RNN 的张量入口？因为**时间维度的流动是最难懂的部分**，
手动循环让「上一步的输出如何变成下一步的输入」完全暴露。nn.RNN（nn.py:179）是它的批量封装。

## 9.4 GeneralRNNTemplate：双向/多层的统一模板（layers.py:93）

```python
class GeneralRNNTemplate(Layer):
    def forward(self, x):
        # 分支 A：输入是张量 (batch, seq, in) → 转置成时间步列表，逐层串行
        xs = F.transpose(x, [1, 0, 2])        # (seq, batch, in)
        xs = [Variable(xs[i]) for i in range(len(xs))]
        # 逐时间步喂给多层 rnn_layer，收集每步隐状态
        ...
        states = F.stack(self.H)              # 全部隐状态 (seq, batch, hidden)
        last_state = self.H[-1]               # 最后一步

        # 双向：反向也跑一遍，同一时间步的正反向隐状态沿特征轴拼接
        if self.bidirectional:
            ... 逐时间步逆序喂入反向层 ...
            states = F.concat([states, _states], axis=0)
        return states, last_state

        # 分支 B：输入是列表（逐时间步）→ 直接逐步喂
```

多层 = 把第一层的输出序列喂给第二层（层间是垂直流动，时间步内是水平流动）。
双向 = 正向、反向两条独立链，同时间步结果在特征轴上 concat。
两个维度（层数×方向）都靠「同一个 Block 换参数复用」解决——这是模板方法模式。

## 9.5 GRU：两个门控制记忆的更新与遗忘（layers.py:208）

```python
# 更新门 z：新信息保留多少  重置门 r：旧记忆忘多少
z = F.sigmoid(self.x2z(x) + self.h2z(h))
r = F.sigmoid(self.x2r(x) + self.h2r(h))
h_hat = F.tanh(self.x2h(x) + self.h2h(r * h))   # 候选隐状态（用 r 过滤旧记忆）
h_new = (1 - z) * h + z * h_hat                 # 线性插值：忘与记的平衡
```

直觉：z 决定「写多少新东西」，r 决定「读多少旧东西」。z=1 时完全覆盖（像普通 RNN），
z=0 时完全保持（不怕长距离）。GRU 只有 6 个线性层（3 个门 × 输入/隐状态两个来源）。

## 9.6 LSTM：细胞状态 C 与三个门的协作（layers.py:251）

```python
# 遗忘门 f：旧细胞状态保留多少
IG = F.sigmoid(self.x2i(x) + self.h2i(h) + self.bi)
FG = F.sigmoid(self.x2f(x) + self.h2f(h) + self.bf)
OG = F.sigmoid(self.x2o(x) + self.h2o(h) + self.bo)

# 候选细胞状态：x 与 h 双来源（本项目修复：曾缺失 h2c(H) 项）
hat_C = F.tanh(self.x2c(x) + self.h2c(h) + self.bc)

# 细胞状态更新：忘掉旧的 + 写入新的（门控线性组合，梯度可长距离流动）
C = FG * C_prev + IG * hat_C

# 输出：细胞状态经 tanh 压缩，再被输出门筛选
h_new = OG * F.tanh(C)
```

LSTM 与 GRU 的核心差异：LSTM 有**两条状态线**（隐状态 h 与细胞状态 C），h 是 C 的「对外发言人」。
C 的更新是线性累加（FG*C + IG*hat_C）——梯度流经乘法门时不被 tanh 压缩，
这是 LSTM 缓解长距离梯度消失的结构性原因。

本项目修复的两个 LSTM bug：
1. **缺 h2c 层**：hat_C 只算了 x2c(x)+bc，公式少了一项——建模错误，不是报错，是最阴险的一类 bug
2. **h2i/h2f/h2o/h2c 的 in_size 错误**：与 9.2 的 h2h 同源，隐状态线性层的输入维度全错

tests/test_rnn.py 的 test_lstm_learns_simple_pattern（400 步训练 acc>0.85）证明修复后 LSTM 真的能学。

## 9.7 RNN 家族的参数规模与训练难度

| 单元 | 线性层数 | 参数规模（hidden=H, in=I） | 特点 |
|------|----------|----------------------------|------|
| RNN | 2 | 2(I·H+H·H) | 最简单，长序列梯度消失最严重 |
| GRU | 6 | 6(I·H+H·H) | 两门，性能接近 LSTM 而参数更少 |
| LSTM | 8+4 偏置 | 8(I·H+H·H) | 三门+细胞状态，最稳 |

训练经验（本项目实测）：RNN 对学习率极其敏感（ex03：lr 0.1 直接 NaN，0.01 收敛）；
序列越长，单次 backward 的图越深（图深度 = 时间步数），内存与梯度问题都按时间步放大。

## 9.8 动手实验：让 LSTM 记一个简单模式

```python
# 任务：输入序列里前一半是 1 后一半是 0，让 LSTM 学会在切换点输出 1
import numpy as np
import eustoma
from eustoma.layers import LSTMBlock
from eustoma.optimizers import SGD
import eustoma.functions as F

lstm = LSTMBlock(hidden_size=8, in_size=1)
opt = SGD(lstm, lr=0.05)

for step in range(400):
    seq = np.array([[1.],[1.],[1.],[0.],[0.],[0.]], dtype=np.float32)
    target = np.array([[0.],[0.],[1.],[0.],[0.],[0.]], dtype=np.float32)
    lstm.reset_state()
    loss = 0
    for i in range(6):
        y = lstm(eustoma.Variable(seq[i]))
        loss += F.mean_squared_error(y, eustoma.Variable(target[i]))
    lstm.cleargrads(); loss.backward(); opt.update()
print('loss:', float(loss.data))   # 应远小于 1
```

注意 `lstm.reset_state()` 必须在每条序列开始前调用——否则上一条序列的隐状态会「污染」下一条。

## 9.9 易错点

- 每个新序列开始前 reset_state（或显式传 h=初始值）——忘了会导致跨序列记忆串线
- h2* 层（隐→隐）的 in_size 一定是 hidden_size，x2* 层才是 in_size——本项目血泪教训
- LSTM 的 forward 返回 h_new，细胞状态 C 存在 self.C：要传状态时记得 (h, C) 成对
- 训练 RNN 用大 lr 必炸：先小后大，配合梯度裁剪（第 05 章 Hook）
- 双向输出的特征维度是 hidden×2，接下游层时要记得翻倍

## 本章小结

- RNN = 循环展开成前馈链，BPTT 自动沿时间轴反向
- RNNBlock 一行核心公式；h2h 维度错误是本项目最隐蔽的 bug
- GRU 两门（更新/重置），LSTM 三门+双状态线（h 与 C）
- GeneralRNNTemplate 用「同一 Block 换参数」解决多层与双向

下一章：[10 GPU 后端设计](10_gpu_backend.md)
