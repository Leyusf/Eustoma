"""优化器测试：SGD 动量方向、梯度清零、hook 机制。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from eustoma import optimizers
from eustoma import nn
from common import run_all, assert_close

Var = eustoma.Variable


def test_sgd_plain():
    # 修复点：momentum 拼写。先测无动量情况
    p = eustoma.Parameter(np.array([1.0, 2.0], dtype=np.float32))
    opt = optimizers.SGD(p, lr=0.1, momentum=0.0)
    p.grad = Var(np.array([1.0, 1.0], dtype=np.float32))
    opt.update()
    assert_close(p.data, np.array([0.9, 1.9], dtype=np.float32))


def test_sgd_momentum():
    p = eustoma.Parameter(np.array([0.0], dtype=np.float32))
    opt = optimizers.SGD(p, lr=0.1, momentum=0.9)
    # 第一次更新：v = -0.1*g；data += v
    p.grad = Var(np.array([1.0], dtype=np.float32))
    opt.update()
    assert_close(p.data, np.array([-0.1], dtype=np.float32), atol=1e-6)
    # 第二次更新：v = 0.9*(-0.1) - 0.1*1 = -0.19
    p.grad = Var(np.array([1.0], dtype=np.float32))
    opt.update()
    assert_close(p.data, np.array([-0.29], dtype=np.float32), atol=1e-6)


def test_sgd_reduces_loss():
    rng = np.random.RandomState(0)
    x = Var(rng.randn(50, 1).astype(np.float32))
    t = 3 * x.data + 2
    w = eustoma.Parameter(np.array([0.0], dtype=np.float32))
    b = eustoma.Parameter(np.array([0.0], dtype=np.float32))
    opt = optimizers.SGD([w, b], lr=0.05)
    for _ in range(100):
        y = x * w + b
        loss = F.mean_squared_error(y, Var(t))
        w.cleargrad()
        b.cleargrad()
        loss.backward()
        opt.update()
    assert abs(w.data[0] - 3.0) < 0.2, 'w 未收敛：{}'.format(w.data)
    assert abs(b.data[0] - 2.0) < 0.3, 'b 未收敛：{}'.format(b.data)


def test_cleargrads_and_hook():
    rng = np.random.RandomState(1)
    model = nn.Linear(4)
    calls = []

    def hook(params):
        # hook 收到本轮参与更新的参数列表（dezero 语义）
        calls.extend(p.name for p in params)

    model.W.cleargrad()
    opt = optimizers.SGD(model, lr=0.01)
    opt.add_hook(hook)
    x = Var(rng.randn(3, 5).astype(np.float32))
    y = F.sum(model(x))
    model.cleargrads()
    y.backward()
    opt.update()
    assert len(calls) == 2, 'hook 应对 W 和 b 各调用一次'
    # hook 应包含 W 和 b（Linear 的参数名为 Weight / Bias）
    names = set(calls)
    assert 'Weight' in names and 'Bias' in names


def test_optimizer_target_accepts_list():
    p1 = eustoma.Parameter(np.array([1.0], dtype=np.float32))
    p2 = eustoma.Parameter(np.array([2.0], dtype=np.float32))
    opt = optimizers.SGD([p1, p2], lr=0.1, momentum=0.0)
    p1.grad = Var(np.array([1.0], dtype=np.float32))
    p2.grad = Var(np.array([1.0], dtype=np.float32))
    opt.update()
    assert_close(p1.data, np.array([0.9], dtype=np.float32))
    assert_close(p2.data, np.array([1.9], dtype=np.float32))


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
