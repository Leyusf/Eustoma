import numpy as np

import eustoma

gpu_enable = True
calculate_device = np

try:
    import cupy as cp

    cupy = cp
except ImportError:
    gpu_enable = False
    cupy = None


# 返回参数x的对应模块，x为Variable或ndarray类型(numpy或cupy)
def get_array_module(x):
    if isinstance(x, eustoma.Variable):
        x = x.data

    if not gpu_enable:
        return np
    if isinstance(x, list):
        return np
    xp = cp.get_array_module(x)
    return xp


# 将x转化为numpy
def as_numpy(x):
    if isinstance(x, eustoma.Variable):
        x = x.data

    if np.isscalar(x):
        return np.array(x)
    elif isinstance(x, np.ndarray):
        return x
    return cp.asnumpy(x)


# 将x转换为cupy
def as_cupy(x):
    if isinstance(x, eustoma.Variable):
        x = x.data

    if not gpu_enable:
        raise RuntimeError('cupy 未安装，无法转换到 GPU。请执行 pip install cupy-cuda12x（按 CUDA 版本选择）。')
    return cp.asarray(x)
