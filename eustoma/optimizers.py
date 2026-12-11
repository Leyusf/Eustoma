import numpy as np

from eustoma import cuda


class Optimizer:
    def __init__(self, target=None):
        self.target = target
        self.hooks = []

    def setup(self, target):
        self.target = target
        return self

    def update(self):
        target = self.target
        if isinstance(target, (list, tuple)):
            params = [p for p in target if p.grad is not None]
        elif hasattr(target, 'params'):
            # 传入 Layer / Model：自动收集所有可训练参数
            params = [p for p in target.params() if p.grad is not None]
        else:
            # 传入单个 Parameter
            params = [target] if target.grad is not None else []
        # 预处理（hook 收到本轮参与更新的参数列表）
        for f in self.hooks:
            f(params)

        # 更新参数
        for p in params:
            self.update_one(p)

    def update_one(self, param):
        raise NotImplementedError

    def add_hook(self, f):
        self.hooks.append(f)


class SGD(Optimizer):
    def __init__(self, target, lr=0.01, momentum=0.9):
        super(SGD, self).__init__(target)
        self.lr = lr
        self.momentum = momentum
        self.vs = {}

    def update_one(self, param):
        v_key = id(param)
        if v_key not in self.vs:
            xp = cuda.get_array_module(param.data)
            self.vs[v_key] = xp.zeros_like(param.data)

        v = self.vs[v_key]
        v *= self.momentum
        v -= self.lr * param.grad.data
        param.data += v
