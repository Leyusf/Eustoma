"""教学示例：模型持久化：save_weights / load_weights

演示参数如何以 npz 形式保存与恢复，以及 flatten 键名的含义。

运行：python ex07_save_load.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
from eustoma import nn

# 训练前模型 A：随机初始化
model_a = nn.MLP((10, 3), activation=eustoma.functions.sigmoid)

# 注意：Linear 是「惰性初始化」——第一次 forward 才根据输入维度创建 W。
# 所以先喂一个 dummy 输入，再打印参数形状。
with eustoma.no_grad():
    model_a(eustoma.Variable(np.random.randn(2, 8).astype(np.float32)))
print('模型 A 参数（flatten 键名）:')
params_a = {}
model_a._flatten_params(params_a)
for key, p in params_a.items():
    print('  {}: {}'.format(key, p.shape))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex07_checkpoint.npz')
model_a.save_weights(path)
print('已保存到', path)

# 模型 B：加载同一份权重后，两者输出完全一致
model_b = nn.MLP((10, 3), activation=eustoma.functions.sigmoid)
model_b.load_weights(path)
rng = np.random.RandomState(0)
x = rng.randn(5, 8).astype(np.float32)
with eustoma.no_grad():
    ya = model_a(eustoma.Variable(x))
    yb = model_b(eustoma.Variable(x))
assert np.allclose(ya.data, yb.data)
print('模型 B 加载权重后输出与 A 完全一致 ✓')
os.remove(path)
