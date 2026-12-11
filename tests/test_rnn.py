"""RNN / GRU / LSTM 测试：时序数据形状、隐状态传递、反向传播。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
from eustoma import nn
from common import run_all, assert_close

Var = eustoma.Variable


def _make_seq(n=6, batch=2, in_size=3):
    rng = np.random.RandomState(0)
    return [Var(rng.randn(batch, in_size).astype(np.float32)) for _ in range(n)]


def test_rnn_shapes():
    xs = _make_seq()
    rnn = nn.RNN(hidden_size=4, in_size=3)
    hs = rnn(xs)
    assert len(hs) == len(xs)
    for h in hs:
        assert h.shape == (2, 4)


def test_rnn_backward_and_state():
    xs = _make_seq()
    rnn = nn.RNN(hidden_size=4, in_size=3)
    hs = rnn(xs)
    loss = F.sum(hs[-1] * hs[-1])
    rnn.reset_state()
    loss.backward()
    # 反向传播后所有参数应有梯度
    for p in rnn.params():
        assert p.grad is not None, '{} 无梯度'.format(p.name)
        assert np.all(np.isfinite(p.grad.data)), '{} 梯度出现 NaN'.format(p.name)


def test_gru_shapes():
    xs = _make_seq(n=5)
    gru = nn.GRU(hidden_size=4, in_size=3)
    hs = gru(xs)
    for h in hs:
        assert h.shape == (2, 4)


def test_gru_backward():
    xs = _make_seq(n=5)
    gru = nn.GRU(hidden_size=4, in_size=3)
    hs = gru(xs)
    loss = F.sum(F.stack(hs, axis=0))
    gru.reset_state()
    loss.backward()
    for p in gru.params():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.data))


def test_lstm_shapes():
    xs = _make_seq(n=5)
    lstm = nn.LSTM(hidden_size=4, in_size=3)
    hs = lstm(xs)
    for h in hs:
        assert h.shape == (2, 4)


def test_lstm_backward_and_state():
    # 修复点：LSTM 补上 h2c 层后，隐状态应参与候选记忆计算
    xs = _make_seq(n=5)
    lstm = nn.LSTM(hidden_size=4, in_size=3)
    hs = lstm(xs)
    loss = F.sum(hs[-1])
    lstm.reset_state()
    loss.backward()
    for p in lstm.params():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.data))
    # 参数数量：4 个门（i/f/o/c）各 3 个参数（x2*/h2*/b*）= 12 个
    assert len(list(lstm.params())) == 12


def test_lstm_first_step_uses_only_input():
    # 首步无历史隐状态：输入全 0 时首步输出也应恒定（不依赖随机隐状态）
    xs = [Var(np.zeros((1, 3), dtype=np.float32)) for _ in range(3)]
    lstm = nn.LSTM(hidden_size=4, in_size=3)
    hs = lstm(xs)
    h0 = hs[0].data.copy()
    lstm.reset_state()
    hs2 = lstm(xs)
    assert_close(hs2[0].data, h0)


def test_lstm_learns_simple_pattern():
    # 简单序列模式：输入 [a, 0, 0] -> 输出和 a 正相关，验证 LSTM 能学到依赖
    rng = np.random.RandomState(7)
    n_steps, batch = 4, 8
    xs_data = [rng.randn(batch, 1).astype(np.float32) for _ in range(n_steps)]
    xs_data[1:] = [np.zeros_like(xs_data[0]) for _ in xs_data[1:]]
    t = (xs_data[0][:, 0] > 0).astype(np.int32)

    lstm = nn.LSTM(hidden_size=8, in_size=1)
    linear = nn.Linear(2, in_size=8, nobias=False)
    from eustoma import optimizers
    params = list(lstm.params()) + list(linear.params())
    opt = optimizers.SGD(params, lr=0.3)

    for _ in range(400):
        xs = [Var(xd.copy()) for xd in xs_data]
        hs = lstm(xs)
        logits = linear(hs[-1])
        loss = F.softmax_cross_entropy(logits, t)
        for p in params:
            p.cleargrad()
        loss.backward()
        opt.update()
        lstm.reset_state()

    with eustoma.using_config('train', False):
        xs = [Var(xd.copy()) for xd in xs_data]
        hs = lstm(xs)
        logits = linear(hs[-1])
    lstm.reset_state()
    acc = (logits.data.argmax(axis=1) == t).mean()
    assert acc > 0.85, 'LSTM 学习序列模式失败，准确率 {}'.format(acc)


def test_general_rnn_blocks():
    # GeneralRNNTemplate 的序列输出应与 block 一致
    from eustoma.layers import RNNBlock
    xs = _make_seq(n=4)
    block = RNNBlock(hidden_size=4, in_size=3)
    h = None
    hs = []
    for x in xs:
        h = block(x, h)
        hs.append(h)
    # 与 nn.RNN 结构应产生相同形状
    rnn = nn.RNN(hidden_size=4, in_size=3)
    hs2 = rnn(xs)
    assert hs[-1].shape == hs2[-1].shape


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
