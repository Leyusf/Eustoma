"""教学示例：MNIST 手写数字识别（MLP）

真实数据集训练：MNIST 下载、DataLoader 批处理、MLP 训练与准确率评估。

设备：装好 CuPy 自动用 GPU 训练，否则退回 CPU（代码完全相同）。

运行：python ex04_mnist_mlp.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F
from eustoma import nn, optimizers
from eustoma import DataLoader, cuda
from eustoma.datasets import MNIST

# 设备选择：装好 CuPy 就自动用 GPU，否则 CPU。
device = "cuda" if cuda.gpu_enable else "cpu"
print("训练设备:", device)

# 下载 MNIST（缓存到 ~/.eustoma）。
# 默认 transform=Flatten+ToFloat+Normalize，把 (1,28,28) 展平成 784 维。
train_set = MNIST(train=True)
test_set = MNIST(train=False)
train_loader = DataLoader(train_set, batch_size=100, shuffle=True, device=device)

# 模型：784 -> 1000 -> 10
model = nn.MLP((1000, 10), activation=F.sigmoid)
optimizer = optimizers.SGD(model, lr=0.1)
model.to(device)   # 参数搬上目标设备（惰性层会在首次 forward 时按输入设备生成）

max_epoch = 5
for epoch in range(max_epoch):
    sum_loss = 0.0
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy(y, t)
        model.cleargrads()
        loss.backward()
        optimizer.update()
        sum_loss += float(loss.data)
    print('epoch {:2d}: loss = {:.4f}'.format(epoch + 1, sum_loss / len(train_loader)))

# 评估：测试集批量前向（DataLoader 会应用 Flatten 等 transform）
test_loader = DataLoader(test_set, batch_size=100, shuffle=False, device=device)
with eustoma.no_grad():
    ys, ts = [], []
    for x, t in test_loader:
        ys.append(model(x))
        ts.append(cuda.as_numpy(t))
y = F.concat(*ys)
t = np.concatenate(ts)
y_np = cuda.as_numpy(y.data)   # 把预测结果搬回 CPU，再算准确率
acc = (y_np.argmax(axis=1) == t).mean()
print('测试集准确率: {:.2f}%'.format(acc * 100))

# 保存权重
model.save_weights(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex04_mnist_mlp.npz'))
print('权重已保存到 examples/ex04_mnist_mlp.npz')
