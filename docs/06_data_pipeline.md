# 第 06 章 数据管道：Dataset、DataLoader 与 transform 链

> 阅读本章后，你应该能回答：**数据集抽象如何工作？批量迭代器内部做了什么？图像预处理链是怎么组合的？序列数据用什么迭代器？**

## 6.1 为什么要拆成 Dataset 与 DataLoader

训练框架的数据侧有两个正交的职责：

- **数据在哪、长什么样**（下载、解析、单条访问）→ Dataset
- **怎么按批喂给模型**（打乱、分批、转设备）→ DataLoader

拆开的好处：同一个 DataLoader 可以服务任何数据集；同一个数据集可以换不同批量策略。
PyTorch 的做法完全一致。

## 6.2 Dataset：最小接口 = prepare + __getitem__ + __len__

```python
class Dataset:
    def __init__(self, train=True, transform=None, label_transform=None):
        self.train = train
        self.transform = transform
        self.label_transform = label_transform
        if self.transform is None:
            self.transform = lambda x: x       # 默认恒等
        self.prepare()                        # 子类加载数据的钩子

    def __getitem__(self, index):
        x = self.data[index]
        if self.transform: x = self.transform(x)   # 取数时实时预处理
        return x, self.label[index]

    def __len__(self):
        return len(self.data)
```

关键设计：**transform 在 __getitem__ 时应用，而非 prepare 时**——
数据集里存原始数据（磁盘友好），预处理在取用瞬间做（内存友好、且数据增强每次随机不同）。

## 6.3 DataLoader：批量、打乱、转 Variable、转设备

```python
class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=True, device=None):
        self.dataset, self.batch_size = dataset, batch_size
        self.shuffle = shuffle
        self.to(device)                    # None=自动：装好 CuPy 就用 GPU
        self.max_iter = math.ceil(len(dataset) / batch_size)   # 批次数
        self.reset()

    def reset(self):
        self.iteration = 0
        self.index = np.arange(len(self.dataset))
        if self.shuffle: np.random.shuffle(self.index)   # 每轮重洗

    def __next__(self):
        if self.iteration >= self.max_iter: raise StopIteration
        i = self.iteration; batch_index = self.index[i*N:(i+1)*N]
        batch = [self.dataset[j] for j in batch_index]   # 取样本+transform
        xp = cuda.cupy if self.device == 'cuda' else np   # 设备选择
        x = xp.array([b[0] for b in batch])              # 数据转 ndarray
        t = xp.array([b[1] for b in batch]) if batch[0][1] is not None else None
        self.iteration += 1
        return eustoma.Variable(x), t
```

注意返回的 x 已经包成 Variable（模型入口直接可用）、t 保持 ndarray（标签不需要梯度）。
`device='cuda'` 时用 CuPy 数组，梯度反向时自动落在 GPU（第 10 章）；
`device` 默认 `None` = 自动选择：装好 CuPy 就用 GPU，与 `cuda.gpu_enable` 默认开启的
「默认用 GPU」设计一致（也可随时 `loader.to('cpu')` 切回）。
`__len__` 返回批次数，`__iter__` 先 reset 再返回 self——每轮 epoch 重新打乱。

## 6.4 图像 transform 链（transforms.py）

| transform | 作用 | 实现要点 |
|-----------|------|----------|
| Compose | 串联多个 transform | `for t in transforms: img = t(img)` |
| Resize | 缩放 | PIL resize，默认 BILINEAR 插值 |
| CenterCrop | 中心裁剪 | 计算左上角偏移再 crop |
| ToArray | PIL→ndarray | HWC→CHW 转置；灰度 2D 加通道轴 |
| ToPIL | ndarray→PIL | 逆操作 |
| Normalize | 标准化 | (x - mean) / std，支持逐通道 |
| Flatten | 展平 | 为全连接网络准备 |
| AsType / ToFloat / ToInt | 类型转换 | dtype 指定 |
| RandomHorizontalFlip | 随机水平翻转 | 概率 p 翻转——数据增强 |

典型用法（MNIST 的默认 transform，datasets.py:80）：

```python
transform=Compose([Flatten(), ToFloat(), Normalize(0., 255.)])
# PIL 灰度图 (28,28) → Flatten (784,) → float32 → 除以 255 到 [0,1]
```

Compose 是装饰器模式：每个 transform 是「吃一个、吐一个」的函数，链条就是函数复合。
Normalize 支持标量或逐通道的 mean/std；RandomHorizontalFlip 体现了「增强在取数时发生」——
同一个样本每次取可能不同，等价于数据集无限扩大。

## 6.5 SeqDataLoader：序列数据的批次策略

序列训练（RNN）不能用随机采样（顺序信息会被打碎），SeqDataLoader（dataloaders.py:65）的做法：

```python
jump = len(self.dataset) // self.batch_size      # 每批的起点间隔
batch_index = [(i + j * jump) for j in range(batch_size)]  # 均匀切段
```

每批取 batch_size 个**相距 jump 的连续起点**，各取 data_size 长度。直观理解：
把一长串数据切成 batch_size 段，每段开头对齐，第 i 批取各段的第 i 个位置——
既保住批内时序，又让各批覆盖全数据。`examples/ex03_sin_rnn.py` 演示了它配合 RNNBlock 的用法。

## 6.6 内置数据集一览

| 数据集 | 内容 | 特点 |
|--------|------|------|
| Spiral | 3 类螺旋点 | 玩具分类，可视化教学（get_spiral） |
| MNIST | 手写数字 28×28 | gzip 解析、镜像下载（已切 PyTorch 官方镜像） |
| CIFAR10/100 | 32×32 彩色图 | tarfile+pickle 解析、npz 缓存加速二次加载 |
| SinCurve | 正弦曲线采样 | 序列预测玩具 |
| Shakespear | 莎士比亚文本 | 字符级语言模型（char_to_id） |
| ImageNet | 未实现 | 占位（raise NotImplementedError） |

下载缓存统一放 `~/.eustoma`（utils.py get_file），重复运行不重复下载。
CIFAR 家族还有 save_cache_npz/load_cache_npz：解析过的数据存 npz，第二次秒开。

## 6.7 动手实验：自制数据集

```python
import numpy as np
from eustoma.datasets import Dataset
from eustoma import DataLoader

class ToySet(Dataset):
    def prepare(self):
        self.data = np.random.randn(100, 5).astype(np.float32)
        self.label = np.random.randint(0, 2, size=100)

ds = ToySet()
loader = DataLoader(ds, batch_size=16)
for x, t in loader:      # 7 批
    print(x.shape, t.shape)   # (16,5) (16,)
```

## 6.8 易错点

- DataLoader 返回的 x 已经是 Variable：不要再包一层 Variable（会变成「梯度的梯度」节点）
- transform 在 __getitem__ 里执行：`dataset.data` 永远是**未预处理**的原始数据（本项目 ex04 曾踩坑）
- 测试集不要 shuffle、不要用增强 transform（数据增强只在训练集）
- device='cuda' 但没装 CuPy 时会抛出友好错误（本项目已加提示）
- 自定义 Dataset 时 prepare 里要 `self.data`/`self.label` 两个名字都写对（基类 __getitem__ 依赖它们）

## 本章小结

- Dataset（数据+transform）与 DataLoader（批量+设备）职责分离
- transform 链 = Compose 串联的装饰器；取数时应用 = 数据增强的基础
- SeqDataLoader 用 jump 采样保时序；内置 7 个数据集覆盖教学场景

下一章：[07 训练与推理全流程](07_training_inference.md)
