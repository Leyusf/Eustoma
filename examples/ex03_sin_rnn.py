"""教学示例：序列建模——RNN 拟合 sin 曲线

演示 SeqDataLoader（序列数据加载器）与 RNNBlock（RNN 单元）：
每一批数据推进一个时间步，隐状态 H 由 RNNBlock 内部保存，
这是「截断 BPTT 步长为 1」的训练方式。

运行：python ex03_sin_rnn.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import eustoma
import eustoma.functions as F
from eustoma import cuda, nn, optimizers
from eustoma.datasets import SinCurve
from eustoma.dataloaders import SeqDataLoader

# 1. 数据：sin 曲线，输入 1 维，任务是用 x[t] 预测 x[t+1]
# 不传 device 时自动选择：装好 CuPy 就用 GPU（与框架默认一致）
device = 'cuda' if cuda.gpu_enable else 'cpu'
train_set = SinCurve(train=True)
batch_size = 30
max_epoch = 50

# 2. 模型：1 个 RNN 隐层（64 单元，隐状态在块内部传递）+ 输出层
# 注意 nn.Linear 的签名是 (out_size, nobias=False, dtype, in_size=None)：
# 第一个位置参数是输出维度，输入维度用 in_size= 关键字传入。
rnn = nn.RNNBlock(hidden_size=64, in_size=1)
linear = nn.Linear(1, in_size=64)   # 输出 1 维；输入 64 维（隐状态）-> W 形状 (64, 1)
rnn.to(device)                      # 参数搬到训练设备
linear.to(device)
optimizer = optimizers.SGD(list(rnn.params()) + list(linear.params()), lr=0.01)

# 3. 训练：每一步 SeqDataLoader 给 (x[t], x[t+1])，RNNBlock 自己记住 H
for epoch in range(max_epoch):
    rnn.reset_state()          # 每个 epoch 重置隐状态
    sum_loss, count = 0.0, 0
    for x, t in SeqDataLoader(train_set, batch_size=batch_size, device=device):
        y = rnn(x)             # 前向：输入当前时刻，输出新隐状态
        y = linear(y)          # 隐状态 -> 标量预测值
        loss = F.mean_squared_error(y, t)
        rnn.cleargrads()
        linear.cleargrads()
        loss.backward()
        optimizer.update()
        sum_loss += float(loss.data)
        count += 1
    if (epoch + 1) % 10 == 0:
        print('epoch {:2d}: loss = {:.5f}'.format(epoch + 1, sum_loss / count))

# 4. 推理：从训练集第一个点出发，自回归预测未来 100 步
rnn.reset_state()
with eustoma.no_grad():
    x0 = train_set.data[0].reshape(1, 1)         # 起点 (1,1)，numpy
    x = cuda.as_cupy(x0) if device == 'cuda' else x0   # 搬到训练设备
    preds = []
    for _ in range(100):
        h = rnn(eustoma.Variable(x))             # 单时间步前向
        y = linear(h)
        preds.append(float(y.data[0, 0]))
        x = y.data                                # 预测值作为下一步输入
print('自回归预测前 3 步:', np.round(preds[:3], 4))
print('（对比真实 sin 值应逐渐接近 0~1 之间的波动）')
