import heapq
import math
import weakref

import numpy as np

import eustoma
from eustoma import cuda
from eustoma.config import Config, using_config

try:
    import cupy

    array_types = (np.ndarray, cupy.ndarray)
except ImportError:
    array_types = (np.ndarray,)


def as_array(x, array_module=np):
    if np.isscalar(x):  # 如果是x是numpy.float或者numpy.int则转变成numpy.ndarray
        return array_module.array(x)
    return x


def as_variable(x):
    """把标量 / ndarray 转成 Variable；None 保持原样（用于可选参数）。"""
    if isinstance(x, Variable):
        return x
    if x is None:
        return Variable(None)
    # 直接交给 Variable.__init__：它已支持标量 / list / tuple / ndarray（numpy 与 cupy）。
    # 不能在这里 np.array(x)——cupy 数组禁止隐式转 numpy（GPU 模式下会 TypeError）。
    return Variable(x)


class Variable:
    __array_priority__ = 200  # 设定计算优先级

    def __init__(self, data, name=None):
        if data is not None and not isinstance(data, array_types):
            # 教学友好：允许直接传入 Python 标量 / list / tuple，
            # 统一转成 ndarray（None 保留，用于 Layer 的惰性初始化）。
            if isinstance(data, (list, tuple)) or np.isscalar(data):
                data = np.array(data)
            else:
                raise TypeError('{} is not supported'.format(type(data)))

        self.name = name
        self.data = data
        self.grad = None
        self.creator = None
        self.generation = 0

    def set_creator(self, func):
        self.creator = func
        self.generation = func.generation + 1

    def backward(self, retain_grad=False, create_graph=False):
        """从自身出发沿计算图反向传播。

        Args:
            retain_grad (bool): 是否保留中间变量的梯度（默认 False，
                计算完一个函数的输出梯度后立即释放，以节省内存）。
            create_graph (bool): 是否在反向传播时构建计算图
                （默认 False；置 True 可求高阶导数）。
        """
        if self.grad is None:
            xp = eustoma.cuda.get_array_module(self.data)
            self.grad = Variable(xp.ones_like(self.data))

        funcs = []        # 按 generation 排序的小顶堆
        seen_set = set()  # 记录已入堆的函数，避免重复计算

        def add_func(f):
            if f not in seen_set:
                heapq.heappush(funcs, (-f.generation, f))
                seen_set.add(f)

        # 叶子变量（creator 为 None）没有可反向的路径，直接跳过
        if self.creator is not None:
            add_func(self.creator)

        while funcs:
            f = heapq.heappop(funcs)[1]
            gys = [output().grad for output in f.outputs]

            with using_config('enable_backprop', create_graph):
                gxs = f.backward(*gys)
                if not isinstance(gxs, tuple):
                    gxs = (gxs,)
                for x, gx in zip(f.inputs, gxs):
                    if x.grad is not None:
                        x.grad += gx  # 同一变量被多条路径使用，梯度累加
                    else:
                        x.grad = gx
                    if x.creator is not None:
                        add_func(x.creator)

            if not retain_grad:
                for y in f.outputs:
                    y().grad = None

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        if self.data is None:
            return 'variable(None)'
        p = str(self.data).replace('\n', '\n' + ' ' * 9)
        return 'variable(' + p + ')'

    def __copy__(self):
        data = self.data.copy()
        return Variable(data)

    @staticmethod
    def ones_like(other):
        xp = eustoma.cuda.get_array_module(other.data)
        data = xp.ones_like(other.data)
        return Variable(data)

    @staticmethod
    def repeat_like(x, others):
        new_var = Variable.ones_like(others) * x
        return new_var

    def cleargrad(self):
        self.grad = None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return eustoma.functions.reshape(self, shape)

    def transpose(self, *axes):
        if len(axes) == 0:
            axes = None
        elif len(axes) == 1:
            if isinstance(axes[0], (tuple, list)) or axes[0] is None:
                axes = axes[0]
        return eustoma.functions.transpose(self, axes)

    @property
    def T(self):
        return eustoma.functions.transpose(self)

    def sum(self, axis=None, keepdims=False):
        return eustoma.functions.sum(self, axis, keepdims)

    def to(self, device):
        """把 data 与 grad 一起搬运到指定设备（'cpu' / 'cuda'，也接受 'gpu'）。

        data 为 None（惰性初始化未触发）时跳过；grad 一并搬，保证反向传播设备一致。
        """
        if device not in ('cpu', 'cuda', 'gpu'):
            raise TypeError('{} is not supported'.format(device))
        if self.data is not None:
            if device in ('cuda', 'gpu'):
                self.data = eustoma.cuda.as_cupy(self.data)
            else:
                self.data = eustoma.cuda.as_numpy(self.data)
        if self.grad is not None:
            if device in ('cuda', 'gpu'):
                self.grad = eustoma.cuda.as_cupy(self.grad)
            else:
                self.grad = eustoma.cuda.as_numpy(self.grad)
        return self

    def unchain(self):
        self.creator = None

    def unchain_backward(self):
        if self.creator is not None:
            funcs = [self.creator]
            while funcs:
                f = funcs.pop()
                for x in f.inputs:
                    if x.creator is not None:
                        funcs.append(x.creator)
                        x.unchain()


class Function:
    def __call__(self, *inputs):
        inputs = [as_variable(x) for x in inputs]
        xs = [x.data for x in inputs]
        ys = self.forward(*xs)  # 在forward中定义具体的计算步骤
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs = [Variable(as_array(y)) for y in ys]

        if Config.enable_backprop:
            self.generation = max([x.generation for x in inputs])
            for output in outputs:
                output.set_creator(self)

            self.inputs = inputs  # 保存输入的变量
            self.outputs = [weakref.ref(output) for output in outputs]
            # self.outputs = [output for output in outputs]

        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, xs):
        raise NotImplementedError

    def backward(self, gys):
        raise NotImplementedError

    def __lt__(self, other):
        """供 heapq 使用：按 generation 比较两个函数的先后顺序。

        反向传播要求先处理 generation 更大的函数，因此入堆时
        以 -generation 为第一关键字；当 generation 相同时用本方法
        比较（此时顺序任意，不影响梯度累加的正确性）。
        """
        return self.generation < other.generation


class Add(Function):
    def forward(self, x0, x1):
        self.x0_shape, self.x1_shape = x0.shape, x1.shape
        y = x0 + x1
        return y

    def backward(self, gy):
        gx0, gx1 = gy, gy
        if self.x0_shape != self.x1_shape:
            gx0 = eustoma.functions.sum_to(gx0, self.x0_shape)
            gx1 = eustoma.functions.sum_to(gx1, self.x1_shape)
        return gx0, gx1


class Mul(Function):
    def forward(self, x0, x1):
        y = x0 * x1
        return y

    def backward(self, gy):
        x0, x1 = self.inputs
        gx0 = gy * x1
        gx1 = gy * x0
        if x0.shape != x1.shape:
            gx0 = eustoma.functions.sum_to(gx0, x0.shape)
            gx1 = eustoma.functions.sum_to(gx1, x1.shape)
        return gx0, gx1


class Neg(Function):
    def forward(self, x):
        return -x

    def backward(self, gy):
        return -gy


class Sub(Function):
    def forward(self, x0, x1):
        self.x0_shape, self.x1_shape = x0.shape, x1.shape
        y = x0 - x1
        return y

    def backward(self, gy):
        gx0, gx1 = gy, -gy
        if self.x0_shape != self.x1_shape:
            gx0 = eustoma.functions.sum_to(gx0, self.x0_shape)
            gx1 = eustoma.functions.sum_to(gx1, self.x1_shape)
        return gx0, gx1


class Div(Function):
    def forward(self, x0, x1):
        y = x0 / x1
        return y

    def backward(self, gy):
        x0, x1 = self.inputs
        gx0 = gy / x1
        gx1 = gy * (-x0 / x1 ** 2)
        if x0.shape != x1.shape:
            gx0 = eustoma.functions.sum_to(gx0, x0.shape)
            gx1 = eustoma.functions.sum_to(gx1, x1.shape)
        return gx0, gx1


class Pow(Function):
    def __init__(self, c):
        self.c = c

    def forward(self, x):
        return x ** self.c

    def backward(self, gy):
        x, = self.inputs
        c = self.c
        gx = c * x ** (c - 1) * gy
        return gx


def add(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Add()(x0, x1)


def mul(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Mul()(x0, x1)


def neg(x):
    return Neg()(x)


def sub(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Sub()(x0, x1)


def rsub(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Sub()(x1, x0)


def div(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Div()(x0, x1)


def rdiv(x0, x1):
    x1 = as_array(x1, eustoma.cuda.get_array_module(x0.data))
    return Div()(x1, x0)


def pow(x, c):
    if isinstance(c, Variable):
        c = c.data
    return Pow(c)(x)


def rpow(x, c):
    """常数为底的幂运算：计算 c ** x（c 是标量常数）。

    利用恒等式 c ** x = exp(x * log(c)) 实现，
    这样 c 不需要参与自动微分，只有 x 是可微变量。
    """
    if isinstance(c, Variable):
        c = c.data
    log_c = math.log(c)  # c 是标量常数，直接取对数
    return eustoma.functions.exp(x * log_c)


class Parameter(Variable):
    pass


def setup_variable():
    Variable.__getitem__ = eustoma.functions.get_item
    Variable.__add__ = add
    Variable.__radd__ = add
    Variable.__mul__ = mul
    Variable.__rmul__ = mul
    Variable.__neg__ = neg
    Variable.__sub__ = sub
    Variable.__rsub__ = rsub
    Variable.__truediv__ = div
    Variable.__rtruediv__ = rdiv
    Variable.__pow__ = pow
    Variable.__rpow__ = rpow
    Variable.__matmul__ = eustoma.functions.matmul
    Variable.__rmatmul__ = eustoma.functions.matmul
