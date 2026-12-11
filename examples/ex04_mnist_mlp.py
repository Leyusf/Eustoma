"""教学示例：MNIST 手写数字识别（MLP）

真实数据集训练：MNIST 下载、DataLoader 批处理、MLP 训练与准确率评估。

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
from eustoma import DataLoader
from eustoma.datasets import MNIST

# 下载 MNIST（缓存到 ~/.eustoma）。
# 默认 transform=Flatten+ToFloat+Normalize，把 (1,28,28) 展平成 784 维。
train_set = MNIST(train=True)
test_set = MNIST(train=False)
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)

# 模型：784 -> 1000 -> 10
model = nn.MLP((1000, 10), activation=F.sigmoid)
optimizer = optimizers.SGD(model, lr=0.1)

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
from eustoma.evaluate import accuracy
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
with eustoma.no_grad():
    ys, ts = [], []
    for x, t in test_loader:
        ys.append(model(eustoma.Variable(x)))
        ts.append(t)
y = eustoma.functions.concat(*ys)
t = np.concatenate(ts)
acc = accuracy(y, t)
print('测试集准确率: {:.2f}%'.format(float(acc.data) * 100))

# 保存权重
model.save_weights(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex04_mnist_mlp.npz'))
print('权重已保存到 examples/ex04_mnist_mlp.npz')
