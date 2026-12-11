"""自动微分核心测试：数值梯度、高阶导数、广播与索引。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from common import run_all, gradcheck, assert_close

Var = eustoma.Variable


def test_simple_grad():
    # y = x^2 在 x=3 处梯度 6
    x = Var(np.array(3.0))
    y = x * x
    y.backward()
    assert_close(x.grad.data, 6.0)


def test_multi_use_grad_accumulation():
    # y = x * x + x：两个分支的梯度要累加
    x = Var(np.array(2.0))
    y = x * x + x
    y.backward()
    assert_close(x.grad.data, 5.0)  # 2x + 1


def test_broadcast_grad():
    # x 的每个元素被广播到 3 行，每行贡献 1 -> 梯度为 3
    x = Var(np.random.randn(1, 3).astype(np.float64))
    w = Var(np.random.randn(3, 1).astype(np.float64))
    y = F.sum(x + w)  # 广播求和
    y.backward()
    assert_close(x.grad.data, np.full((1, 3), 3.0), msg='broadcast x grad')
    assert_close(w.grad.data, np.full((3, 1), 3.0), msg='broadcast w grad')


def test_sum_to_grad():
    x = Var(np.random.randn(3, 4).astype(np.float64))
    y = F.sum_to(x, (1, 4))
    y.backward()
    assert_close(x.grad.data, np.ones((3, 4)))


def test_getitem_grad():
    x = Var(np.array([[1., 2., 3.], [4., 5., 6.]]))
    y = x[:, 1]
    y.backward()
    expect = np.zeros((2, 3))
    expect[:, 1] = 1
    assert_close(x.grad.data, expect)


def test_leaf_backward_ok():
    leaf = Var(np.array(1.0))
    leaf.backward()
    assert_close(leaf.grad.data, 1.0)


def test_gradcheck_operators():
    rng = np.random.RandomState(0)
    x = Var(rng.randn(4).astype(np.float64))
    w = Var(rng.randn(4, 3).astype(np.float64))
    gradcheck(lambda a, b: F.sum(F.matmul(a, b)), [x, w], eps=1e-5)


def test_higher_order_grad():
    # y = x^3，一阶导 3x^2，二阶导 6x（在 x=2 处为 12）
    x = Var(np.array(2.0))
    y = x ** 3
    y.backward(create_graph=True)
    gx = x.grad  # gx = 3x^2（已经建图，可继续反向）
    assert_close(gx.data, 12.0, atol=1e-5)
    x.cleargrad()  # 清掉一阶梯度，让二阶反向传播写回 x.grad
    gx.backward()
    assert_close(x.grad.data, 12.0, atol=1e-5)  # 二阶导 6x = 12


def test_unchain():
    x = Var(np.array(3.0))
    y = x * x
    z = y * y
    y.unchain()
    z.backward()
    # y 断开后，z 对 x 不再有梯度
    assert x.grad is None


def test_retain_grad_keeps_intermediate():
    x = Var(np.array(2.0))
    y = x * x
    z = y * y
    z.backward(retain_grad=True)
    assert y.grad is not None
    assert_close(y.grad.data, 8.0)  # dz/dy = 2y = 8


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
