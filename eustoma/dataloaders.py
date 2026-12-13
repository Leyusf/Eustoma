import math
from eustoma import cuda
import numpy as np


class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=True, device=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.data_size = len(dataset)
        self.max_iter = math.ceil(self.data_size / self.batch_size)
        self.to(device)
        self.reset()

    def reset(self):
        self.iteration = 0
        if self.shuffle:
            self.index = np.random.permutation(self.data_size)
        else:
            self.index = np.arange(self.data_size)

    def __iter__(self):
        # 每轮迭代（epoch）开始时重置并重新洗牌
        self.reset()
        return self

    def __next__(self):
        if self.iteration >= self.max_iter:
            self.reset()
            raise StopIteration
        i, batch_size = self.iteration, self.batch_size
        batch_index = self.index[i * batch_size: (i + 1) * batch_size]
        batch = [self.dataset[i] for i in batch_index]
        if self.device == 'cuda' and not cuda.gpu_enable:
            raise RuntimeError('device="cuda" 需要安装 cupy（如 pip install cupy-cuda12x），当前环境未安装。')
        xp = cuda.cupy if self.device == 'cuda' else np
        if isinstance(batch[0], tuple):
            data = xp.array([sample[0] for sample in batch])
            # 无监督数据集（label 为 None）时标签返回 None，避免构造 object 数组
            labels = xp.array([sample[1] for sample in batch]) \
                if batch[0][1] is not None else None
        else:
            # __getitem__ 返回裸数组（无标签）
            data = xp.array(batch)
            labels = None

        self.iteration += 1
        return data, labels

    def __len__(self):
        # 一个 epoch 的批次数（与 PyTorch DataLoader 语义一致）
        return self.max_iter

    def next(self):
        return self.__next__()

    def to(self, device):
        # device=None 表示自动选择：装好 CuPy 就用 GPU，否则 CPU。
        # 与 cuda.gpu_enable 默认 True 的「默认用 GPU」设计保持一致。
        if device is None:
            device = 'cuda' if cuda.gpu_enable else 'cpu'
        if device == 'cpu' or device == 'cuda':
            self.device = device
        else:
            raise TypeError('{} is not supported'.format(device))


class SeqDataLoader(DataLoader):
    def __init__(self, dataset, batch_size, device=None):
        super().__init__(dataset=dataset, batch_size=batch_size, shuffle=False,
                         device=device)

    def __next__(self):
        if self.iteration >= self.max_iter:
            self.reset()
            raise StopIteration

        jump = self.data_size // self.batch_size
        batch_index = [(i * jump + self.iteration) % self.data_size for i in
                       range(self.batch_size)]
        batch = [self.dataset[i] for i in batch_index]

        if self.device == 'cuda' and not cuda.gpu_enable:
            raise RuntimeError('device="cuda" 需要安装 cupy（如 pip install cupy-cuda12x），当前环境未安装。')
        xp = cuda.cupy if self.device == 'cuda' else np
        if isinstance(batch[0], tuple):
            x = xp.array([example[0] for example in batch])
            t = xp.array([example[1] for example in batch])
        else:
            x = xp.array(batch)
            t = None

        self.iteration += 1
        return x, t