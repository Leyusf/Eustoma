"""工具函数测试：sum_to、logsumexp、pair、get_file 缓存、dot 图。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from eustoma import utils
from common import run_all, assert_close

Var = eustoma.Variable


def test_sum_to_shapes():
    x = Var(np.random.RandomState(0).randn(3, 4).astype(np.float64))
    y = F.sum_to(x, (4,))
    assert y.shape == (4,)
    y2 = F.sum_to(x, (1, 4))
    assert y2.shape == (1, 4)
    y3 = F.sum_to(x, (3, 4))
    assert y3.shape == (3, 4)


def test_logsumexp():
    x = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, -2.0]])
    y = utils.logsumexp(x, axis=1)
    # logsumexp 保留 reduce 轴（keepdims），形状 (N, 1)
    assert y.shape == (2, 1)
    expect = np.log(np.exp(x).sum(axis=1)).reshape(2, 1)
    assert_close(y, expect)


def test_pair():
    assert utils.pair(3) == (3, 3)
    assert utils.pair((2, 4)) == (2, 4)
    try:
        utils.pair((1, 2, 3))
        raise AssertionError('三元组应报错')
    except ValueError as e:
        assert 'pair' in str(e)


def test_get_conv_outsize():
    assert utils.get_conv_outsize(28, 3, 1, 1) == 28
    assert utils.get_conv_outsize(28, 3, 2, 1) == 14


def test_get_deconv_outsize():
    assert utils.get_deconv_outsize(4, 3, 2, 1) == 2 * (4 - 1) + 3 - 2 * 1


def test_get_file_cache():
    # 缓存命中：文件已存在于 ~/.eustoma 时直接返回，不再下载
    cache_dir = os.path.join(os.path.expanduser('~'), '.eustoma')
    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(cache_dir, 'unittest_test.bin')
    with open(target, 'wb') as f:
        f.write(b'hello eustoma')
    cache_path = utils.get_file('https://example.invalid/test.bin', 'unittest_test.bin')
    assert cache_path == target
    with open(cache_path, 'rb') as f:
        assert f.read() == b'hello eustoma'
    os.remove(target)


def test_dot_graph_leaf_protected():
    # 修复点：叶子变量（无 creator）不应让 get_dot_graph 崩溃
    x = Var(np.array(1.0), name='x')
    txt = utils.get_dot_graph(x, verbose=False)
    assert 'x' in txt


def test_dot_graph_composite():
    x = Var(np.array([1.0, 2.0]))
    y = F.sin(x) * F.exp(x)
    txt = utils.get_dot_graph(y, verbose=False)
    assert 'sin' in txt or 'Sin' in txt
    assert 'mul' in txt or 'Mul' in txt


def test_reshape_sum_backward():
    # 反向传播的 sum 梯度形状处理
    x = Var(np.random.RandomState(1).randn(2, 3, 4).astype(np.float64))
    y = F.sum(x, axis=1)
    y.backward()
    assert x.grad.shape == (2, 3, 4)
    assert_close(x.grad.data, np.ones((2, 3, 4)))


def test_show_progress_importable():
    # 只验证可调用（不真正打印进度）
    assert callable(utils.show_progress)


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
