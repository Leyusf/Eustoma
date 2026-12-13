"""教学示例：训练第一个模型：螺旋二分类 MLP

DataLoader + MLP + SGD 完整训练闭环，输出训练损失曲线。

运行：python ex02_spiral_mlp.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F
from eustoma import cuda, nn, optimizers
from eustoma import DataLoader
from eustoma.datasets import Spiral

# 1. 数据：Spiral 是经典玩具数据集（3 类螺旋，每类 100 点，2 维）
# 不传 device 时 DataLoader 自动选择：装好 CuPy 就用 GPU（与框架默认一致）
device = 'cuda' if cuda.gpu_enable else 'cpu'
train_set = Spiral(train=True)
train_loader = DataLoader(train_set, batch_size=30, shuffle=True, device=device)

# 2. 模型：10 隐层 MLP，sigmoid 激活，输出 3 类 logits
model = nn.MLP((10, 3), activation=F.sigmoid)
model.to(device)
optimizer = optimizers.SGD(model, lr=1.0)

# 3. 训练循环：前向 -> 损失 -> 反向 -> 更新
max_epoch = 300
loss_history = []
for epoch in range(max_epoch):
    sum_loss = 0.0
    for x, t in train_loader:
        y = model(x)                            # 前向
        loss = F.softmax_cross_entropy(y, t)    # 损失
        model.cleargrads()                      # 清零旧梯度
        loss.backward()                         # 反向传播
        optimizer.update()                      # 参数更新
        sum_loss += float(loss.data)
    loss_history.append(sum_loss / len(train_loader))
    if (epoch + 1) % 50 == 0:
        print('epoch {:3d}: loss = {:.4f}'.format(epoch + 1, loss_history[-1]))

# 4. 推理与准确率（GPU 时把 numpy 数据搬到对应设备再算）
with eustoma.no_grad():
    x = cuda.as_cupy(train_set.data) if device == 'cuda' else train_set.data
    y = model(x)
y_data = cuda.as_numpy(y.data) if device == 'cuda' else y.data
acc = (y_data.argmax(axis=1) == train_set.label).mean()
print('训练集准确率: {:.1f}%'.format(acc * 100))

# 5. 画损失曲线（未安装 matplotlib 时保存数值到 npz）
try:
    import matplotlib.pyplot as plt
    plt.plot(loss_history)
    plt.xlabel('epoch'); plt.ylabel('loss')
    plt.title('Spiral MLP training loss')
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex02_loss.png'))
    print('损失曲线已保存到 examples/ex02_loss.png')
except ImportError:
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex02_loss.npz'),
             loss=loss_history)
    print('（未安装 matplotlib，损失保存到 examples/ex02_loss.npz）')
