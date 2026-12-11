"""教学示例：自动微分：Variable 与计算图

演示 eustoma 的核心：Variable 记录计算图，backward() 沿图反向传播梯度。

运行：python ex01_autograd.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F

# 1. Variable 包装 ndarray，参与运算时自动记录计算图
x = eustoma.Variable(np.array(3.0))
y = eustoma.Variable(np.array(4.0))
z = (x * y + x) ** 2        # z = (xy + x)^2
print('z =', z)

# 2. backward() 自动求 dz/dx 与 dz/dy
z.backward()
print('dz/dx =', x.grad)    # 2*(xy+x)*(y+1) = 2*15*5 = 150
print('dz/dy =', y.grad)    # 2*(xy+x)*x     = 2*15*3 = 90

# 3. 计算图可视化（需要安装 graphviz：pip install graphviz）
try:
    from eustoma.utils import plot_dot_graph
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex01_graph.png')
    plot_dot_graph(z, verbose=True, to_file=out_path)
    print('计算图已保存到', out_path)
except RuntimeError as e:
    print('（跳过绘图）', e)

# 4. 高阶导数：二阶导 = 2（d/dx x^3 -> 3x^2 -> 6x，x=1 时 6? 见下）
a = eustoma.Variable(np.array(2.0))
b = a ** 3
b.backward(create_graph=True)   # 保留一阶导的计算图
gx = a.grad                     # gx = 3a^2 = 12，本身是 Variable
a.cleargrad()
gx.backward()                   # 对 gx 再求导
print('二阶导 d2(x^3)/dx2 @x=2 =', a.grad)   # 6x = 12
