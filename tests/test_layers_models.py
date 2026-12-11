"""Layer / 模型容器测试：参数管理、Sequential、VGG16、权重持久化。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from eustoma import nn
from common import run_all, assert_close

Var = eustoma.Variable


def test_linear_lazy_init():
    rng = np.random.RandomState(0)
    layer = nn.Linear(10)
    x = Var(rng.randn(4, 8).astype(np.float32))
    y = layer(x)
    assert y.shape == (4, 10)
    assert layer.W.shape == (8, 10)
    assert layer.b.shape == (10,)


def test_linear_grad_flows_to_params():
    rng = np.random.RandomState(1)
    layer = nn.Linear(3)
    x = Var(rng.randn(5, 4).astype(np.float32))
    y = F.sum(layer(x))
    y.backward()
    assert layer.W.grad is not None
    assert layer.W.grad.shape == (4, 3)
    assert layer.b.grad is not None


def test_sequential():
    model = nn.Sequential(nn.Linear(8), nn.ReLU(), nn.Linear(4))
    rng = np.random.RandomState(2)
    x = Var(rng.randn(3, 6).astype(np.float32))
    y = model(x)
    assert y.shape == (3, 4)
    assert len(model) == 3
    params = list(model.params())
    # 2 个 Linear × (W + b) = 4 个参数
    assert len(params) == 4


def test_mlp_train_quick():
    # 用 MLP 拟合一个线性可分的小问题，验证端到端训练可用
    rng = np.random.RandomState(3)
    n = 64
    x_data = rng.randn(n, 2).astype(np.float32)
    t = (x_data[:, 0] + x_data[:, 1] > 0).astype(np.int32)

    model = nn.MLP([16, 2])
    from eustoma import optimizers
    opt = optimizers.SGD(model, lr=0.5)

    for _ in range(300):
        x = Var(x_data)
        y = model(x)
        loss = F.softmax_cross_entropy(y, t)
        model.cleargrads()
        loss.backward()
        opt.update()

    # 重新评估：大部分样本应分类正确
    with eustoma.using_config('train', False):
        pred = model(Var(x_data)).data.argmax(axis=1)
    acc = (pred == t).mean()
    assert acc > 0.9, 'MLP 训练后准确率过低：{}'.format(acc)


def test_vgg16_shapes():
    rng = np.random.RandomState(4)
    model = nn.VGG16()
    x = Var(rng.randn(2, 1, 28, 28).astype(np.float32))
    y = model(x)
    assert y.shape == (2, 10)


def test_vgg16_pretrained_npz():
    # 加载 pretrain/VGG16.npz 并做一次前向（验证结构与 npz 键兼容）
    model = nn.VGG16()
    npz_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'pretrain', 'VGG16.npz')
    if not os.path.exists(npz_path):
        print('[SKIP] VGG16.npz 不存在')
        return
    model.load_weights(npz_path)
    rng = np.random.RandomState(5)
    x = Var(rng.randn(2, 1, 28, 28).astype(np.float32))
    y = model(x)
    assert y.shape == (2, 10)
    # softmax 输出概率和为 1
    probs = F.softmax(y).data
    assert_close(probs.sum(axis=1), np.ones(2), atol=1e-5)


def test_mlp_pretrained_npz():
    from eustoma.datasets import MNIST  # 仅确认 datasets 可导入
    model = nn.MLP([1000, 10])
    # MLP.npz 结构: l0/W (784,1000), l0/b (1000,), l1/W (1000,10), l1/b (10,)
    npz_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'pretrain', 'MLP.npz')
    if not os.path.exists(npz_path):
        print('[SKIP] MLP.npz 不存在')
        return
    model.load_weights(npz_path)
    rng = np.random.RandomState(6)
    x = Var(rng.randn(3, 784).astype(np.float32))
    y = model(x)
    assert y.shape == (3, 10)


def test_save_load_weights_roundtrip():
    rng = np.random.RandomState(7)
    model = nn.MLP([8, 4])
    x = Var(rng.randn(5, 6).astype(np.float32))
    model(x)  # 触发惰性初始化

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'w.npz')
        model.save_weights(path)
        model2 = nn.MLP([8, 4])
        model2.load_weights(path)
        y1 = model(x)
        y2 = model2(x)
        assert_close(y1.data, y2.data)


def test_params_unique():
    # 参数不应重复收集
    model = nn.Sequential(nn.Linear(4), nn.Linear(4))
    ids = [id(p) for p in model.params()]
    assert len(ids) == len(set(ids))


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
