"""教学示例：加载预训练 VGG16 推理

加载 pretrain/VGG16.npz 权重，对随机 MNIST 样本做一次完整前向推理。

运行：python ex05_vgg16_inference.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F
from eustoma import nn

# 构建 VGG16（与 pretrain/VGG16.npz 结构一致：为 MNIST 28x28 训练的轻量 VGG）
model = nn.VGG16()
model.load_weights(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'pretrain', 'VGG16.npz'))
print('预训练权重加载完成')

# 前向推理：batch=4 张随机 28x28 灰度图
rng = np.random.RandomState(0)
x = eustoma.Variable(rng.randn(4, 1, 28, 28).astype(np.float32))
with eustoma.no_grad():
    y = model(x)
p = F.softmax(y)
print('输出 logits 形状:', y.shape)
print('softmax 概率（每行和为 1）:')
print(p.data)
print('预测类别:', p.data.argmax(axis=1))
