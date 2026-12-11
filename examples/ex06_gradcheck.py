"""教学示例：数值梯度校验（gradcheck）

用中心差分验证自动微分的正确性——所有框架开发者的第一道测试。

运行：python ex06_gradcheck.py
"""

import os
import sys

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import eustoma
import eustoma.functions as F


def numerical_grad(f, x, eps=1e-4):
    """中心差分数值梯度：f 输入/输出均为标量 Variable。"""
    x0 = x.data
    y1 = f(eustoma.Variable(x0 + eps))
    y2 = f(eustoma.Variable(x0 - eps))
    return (y1.data - y2.data) / (2 * eps)


def check(name, f, x_val):
    x = eustoma.Variable(np.array(x_val, dtype=np.float64))
    y = f(x)
    x.cleargrad()
    y.backward()
    analytic = x.grad.data
    numeric = numerical_grad(f, x)
    rel = abs(analytic - numeric) / max(abs(numeric), 1e-12)
    print('{:<12} 解析={:<10.6f} 数值={:<10.6f} 相对误差={:.2e} {}'
          .format(name, analytic, numeric, rel, 'OK' if rel < 1e-6 else 'FAIL'))
    return rel < 1e-6


ok = True
ok &= check('x^3', lambda v: v ** 3, 2.5)
ok &= check('exp(x)', lambda v: F.exp(v), 1.0)
ok &= check('sin(x)', lambda v: F.sin(v), 0.7)
ok &= check('tanh(x)', lambda v: F.tanh(v), 0.3)
ok &= check('x*log(x)', lambda v: v * F.log(v), 1.5)
ok &= check('sigmoid(x)', lambda v: F.sigmoid(v), -0.4)
print('\n全部通过' if ok else '\n存在失败')
