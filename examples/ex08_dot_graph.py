"""教学示例：计算图可视化

用 graphviz 画出计算图：圆形=数据节点，方形=函数节点，边=数据流。

运行：python ex08_dot_graph.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F
from eustoma.utils import get_dot_graph

# 构建一个稍复杂的计算图：z = sin(x*y) + exp(x)
x = eustoma.Variable(np.array([1.0, 2.0]), name='x')
y = eustoma.Variable(np.array([3.0, 4.0]), name='y')
z = F.sin(x * y) + F.exp(x)

# 1. 输出 DOT 文本（不依赖 graphviz 也可查看）
dot = get_dot_graph(z, verbose=True)
print(dot)

# 2. 渲染成 PNG（需要 graphviz）
try:
    from eustoma.utils import plot_dot_graph
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ex08_graph.png')
    plot_dot_graph(z, verbose=True, to_file=out_path)
    print('已渲染到', out_path)
except RuntimeError as e:
    print('（跳过渲染）', e)
