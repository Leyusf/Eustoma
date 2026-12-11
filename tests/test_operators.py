"""基础算子测试：激活函数、矩阵乘法、归一化、拼接等。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from common import run_all, gradcheck, assert_close

Var = eustoma.Variable


def test_exp_log_grad():
    x = Var(np.array([0.5, 1.0, 2.0]))
    y = F.exp(x)
    y.backward()
    assert_close(x.grad.data, np.exp([0.5, 1.0, 2.0]))

    x = Var(np.array([0.5, 1.0, 2.0]))
    y = F.log(x)
    y.backward()
    assert_close(x.grad.data, 1.0 / np.array([0.5, 1.0, 2.0]))


def test_log_base_grad():
    # 带底数的 log 走 base 分支（修复后使用 math.log）
    x = Var(np.array([2.0, 4.0, 8.0]))
    y = F.log2(x)
    y.backward()
    assert_close(x.grad.data, 1.0 / (x.data * np.log(2.0)))
    z = F.log10(x)
    assert_close(z.data, np.log10([2.0, 4.0, 8.0]))


def test_rpow_grad():
    # c ** x = exp(x * log(c))，梯度 = log(c) * c**x
    # 注意：rpow 是 core 中的运算符重载实现（__rpow__ 走这里）
    from eustoma.core import rpow
    x = Var(np.array([0.5, 1.0, 2.0]))
    c = 2.0
    y = rpow(x, c)
    y.backward()
    assert_close(y.data, c ** np.array([0.5, 1.0, 2.0]))
    assert_close(x.grad.data, np.log(c) * c ** np.array([0.5, 1.0, 2.0]))


def test_pow_variable_exp():
    x = Var(np.array([1.5, 2.0]))
    y = x ** 3
    y.backward()
    assert_close(y.data, np.array([1.5, 2.0]) ** 3)
    assert_close(x.grad.data, 3 * np.array([1.5, 2.0]) ** 2)


def test_sin_cos_tanh():
    for f, df in [(F.sin, np.cos), (F.cos, lambda a: -np.sin(a))]:
        x = Var(np.array([0.3, -0.7]))  # 每个函数用新变量，避免梯度累加
        y = f(x)
        y.backward()
        assert_close(x.grad.data, df(x.data), msg=str(f))
    x = Var(np.array([0.3, -0.7]))
    y = F.tanh(x)
    y.backward()
    assert_close(x.grad.data, 1 - np.tanh(x.data) ** 2)


def test_sigmoid_relu():
    x = Var(np.array([-2.0, 0.0, 3.0]))
    y = F.sigmoid(x)
    y.backward()
    s = 1 / (1 + np.exp(-x.data))
    assert_close(x.grad.data, s * (1 - s))

    x = Var(np.array([-2.0, 0.0, 3.0]))
    y = F.relu(x)
    y.backward()
    assert_close(x.grad.data, np.array([0.0, 0.0, 1.0]))


def test_matmul():
    rng = np.random.RandomState(1)
    a = Var(rng.randn(3, 4).astype(np.float64))
    b = Var(rng.randn(4, 5).astype(np.float64))
    y = F.matmul(a, b)
    y.backward()
    assert_close(y.data, a.data @ b.data)
    assert_close(a.grad.data, np.ones((3, 5)) @ b.data.T)
    assert_close(b.grad.data, a.data.T @ np.ones((3, 5)))


def test_softmax():
    rng = np.random.RandomState(2)
    x = Var(rng.randn(3, 5).astype(np.float64))
    y = F.softmax(x)
    y.backward()
    e = np.exp(x.data - x.data.max(axis=1, keepdims=True))
    s = e / e.sum(axis=1, keepdims=True)
    assert_close(y.data, s)
    # 每行梯度之和应为 0
    assert_close(x.grad.data.sum(axis=1), np.zeros(3), atol=1e-8)


def test_softmax_cross_entropy_float32():
    # 修复点：one-hot 必须与输出同 dtype，不能升成 float64
    rng = np.random.RandomState(3)
    x = Var(rng.randn(4, 7).astype(np.float32))
    t = np.array([1, 3, 6, 2])
    y = F.softmax_cross_entropy(x, t)
    assert y.data.dtype == np.float32, 'CE loss 应为 float32，实际 {}'.format(y.data.dtype)
    y.backward()
    assert x.grad.data.dtype == np.float32, '梯度应为 float32，实际 {}'.format(x.grad.data.dtype)
    # 数值梯度校验
    x2 = Var(x.data.astype(np.float64))
    gradcheck(lambda v: F.softmax_cross_entropy(v, t), [x2], eps=1e-5, atol=1e-3)


def test_mean_squared_error():
    rng = np.random.RandomState(4)
    a = Var(rng.randn(6).astype(np.float64))
    b = Var(rng.randn(6).astype(np.float64))
    y = F.mean_squared_error(a, b)
    y.backward()
    d = a.data - b.data
    assert_close(y.data, np.mean(d ** 2))
    assert_close(a.grad.data, 2 * d / 6)
    assert_close(b.grad.data, -2 * d / 6)


def test_transpose_tuple_axes():
    # 修复点：transpose 接受 tuple 形式的 axes
    x = Var(np.arange(6, dtype=np.float32).reshape(2, 3))
    y = F.transpose(x, (1, 0))
    y.backward()
    assert_close(y.data, x.data.T)
    assert_close(x.grad.data, np.ones((2, 3)))


def test_reshape_transpose_method():
    x = Var(np.arange(12, dtype=np.float32).reshape(3, 4))
    y = x.transpose((1, 0))
    assert y.shape == (4, 3)
    z = x.reshape(2, 6)
    assert z.shape == (2, 6)


def test_concat_stack():
    rng = np.random.RandomState(5)
    a = Var(rng.randn(2, 3).astype(np.float64))
    b = Var(rng.randn(2, 3).astype(np.float64))
    y = F.concat([a, b], axis=0)
    y.backward()
    assert y.shape == (4, 3)
    assert_close(a.grad.data, np.ones((2, 3)))
    assert_close(b.grad.data, np.ones((2, 3)))

    a = Var(rng.randn(2, 3).astype(np.float64))
    b = Var(rng.randn(2, 3).astype(np.float64))
    y = F.stack([a, b], axis=0)
    y.backward()
    assert y.shape == (2, 2, 3)
    assert_close(a.grad.data, np.ones((2, 3)))
    assert_close(b.grad.data, np.ones((2, 3)))


def test_dropout_train_eval():
    rng = np.random.RandomState(6)
    x = Var(rng.randn(100, 20).astype(np.float64))
    # 训练模式：期望值保持
    eustoma.Config.train = True
    y = F.dropout(x, dropout_ratio=0.5)
    assert_close(np.mean(y.data), np.mean(x.data), rtol=0.15, atol=0.1,
                 msg='dropout 期望值应保持')
    # 测试模式：原样通过
    eustoma.Config.train = False
    y = F.dropout(x, dropout_ratio=0.5)
    assert_close(y.data, x.data)
    eustoma.Config.train = True


def test_flatten():
    x = Var(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    y = F.flatten(x)
    assert y.shape == (2, 12)
    assert_close(y.data, x.data.reshape(2, 12))


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
