"""测试共用工具：数值梯度检查与断言。"""
import numpy as np


def assert_close(a, b, rtol=1e-4, atol=1e-6, msg=''):
    """断言两个数组（或标量）形状一致且数值接近。"""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError('{}: shape mismatch {} vs {}'.format(msg, a.shape, b.shape))
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError(
            '{}: max abs diff = {:.3e}'.format(msg, float(np.max(np.abs(a - b)))))


def gradcheck(func, inputs, eps=1e-4, atol=1e-3, trials=3, seed=0, dtype=None):
    """随机方向数值梯度检查。

    func(*inputs) 返回标量 Variable；对每个输入沿随机方向比较
    数值导数（中心差分，标量）与反向传播梯度在该方向上的投影（标量）。

    Args:
        func (callable): 接受 Variable 列表，返回标量 Variable。
        inputs (list[Variable]): 输入变量（会被临时修改并还原）。
        eps (float): 数值差分步长。
        atol (float): 相对误差容限。
        trials (int): 每个输入的随机方向数量。
        seed (int): 随机种子，保证可复现。
        dtype: 若给定，先把输入数据转成该 dtype。
    """
    rng = np.random.RandomState(seed)
    inputs = list(inputs)
    if dtype is not None:
        for v in inputs:
            v.data = v.data.astype(dtype)

    for k, v in enumerate(inputs):
        for _ in range(trials):
            direction = rng.randn(*v.shape).astype(v.data.dtype)
            x0 = v.data.copy()

            # 数值导数：中心差分，沿方向投影成标量
            v.data = x0 + eps * direction
            y_plus = np.asarray(func(*inputs).data)
            v.data = x0 - eps * direction
            y_minus = np.asarray(func(*inputs).data)
            v.data = x0
            numeric = float((y_plus - y_minus) / (2 * eps))

            # 解析梯度：反向传播后与方向做内积
            v.cleargrad()
            y = func(*inputs)
            y.backward()
            analytic = float(np.sum(np.asarray(v.grad.data) * direction))

            # 相对误差：除以两个标量的规模之和
            denom = abs(numeric) + abs(analytic) + 1e-8
            rel = abs(numeric - analytic) / denom
            if rel > atol:
                raise AssertionError(
                    'gradcheck failed at input {}: numeric={:.6f} analytic={:.6f} '
                    'rel err={:.3e}'.format(k, numeric, analytic, rel))


def run_all(namespace):
    """跑一遍模块里所有 test_ 开头函数，输出结果并返回失败数。"""
    import inspect
    tests = [(n, f) for n, f in inspect.getmembers(namespace, inspect.isfunction)
             if n.startswith('test_')]
    failed = 0
    for name, fn in sorted(tests):
        try:
            fn()
            print('[PASS]', name)
        except Exception as e:
            failed += 1
            print('[FAIL]', name, '->', type(e).__name__, str(e)[:200])
    print('{} passed, {} failed'.format(len(tests) - failed, failed))
    return failed
