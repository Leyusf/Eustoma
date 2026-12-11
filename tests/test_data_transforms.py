"""数据管道与变换测试：transforms 各实现、DataLoader 批次逻辑。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

import eustoma
from eustoma import transforms as T
from eustoma.dataloaders import DataLoader, SeqDataLoader
from common import run_all, assert_close


class ToyDataset(eustoma.datasets.Dataset):
    def __init__(self, n=20, train=True, transform=None, label_transform=None):
        super().__init__(train, transform, label_transform)
        self.n = n
        self.data = [np.random.RandomState(i).randn(3, 8, 8).astype(np.float32)
                     for i in range(n)]
        self.labels = [i % 5 for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x, t = self.data[idx], self.labels[idx]
        if self.transform:
            x = self.transform(x)
        if self.label_transform:
            t = self.label_transform(t)
        return x, t


def test_compose():
    f = T.Compose([T.Flatten(), T.AsType(np.float64)])
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    y = f(x)
    assert y.shape == (12,)
    assert y.dtype == np.float64


def test_compose_none_ok():
    # 修复点：Compose 默认参数改为 None
    f = T.Compose()
    x = np.array([1.0])
    assert f(x).shape == (1,)


def test_flatten():
    f = T.Flatten()
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    assert f(x).shape == (24,)


def test_resize_keep_mode():
    # 修复点：Resize 的 self.mode（Pillow 10 起用 Image.Resampling 枚举）
    img = Image.fromarray(np.random.RandomState(0).randint(0, 255, (10, 12, 3),
                                                           dtype=np.uint8))
    f = T.Resize((5, 6), mode=Image.Resampling.NEAREST)
    out = f(img)
    assert out.size == (5, 6)
    # 默认重采样模式应为 BILINEAR
    f2 = T.Resize((5, 6))
    out2 = f2(img)
    assert out2.size == (5, 6)


def test_center_crop():
    img = Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4))
    f = T.CenterCrop((2, 2))
    out = f(img)
    assert out.size == (2, 2)
    arr = np.asarray(out)
    assert arr[0, 0] == 5  # 中心 2x2


def test_to_array_rgb():
    img = Image.fromarray(np.random.RandomState(1).randint(0, 255, (4, 6, 3),
                                                           dtype=np.uint8))
    out = T.ToArray()(img)
    assert out.shape == (3, 4, 6)
    assert out.dtype == np.float32


def test_to_array_gray_2d():
    # 修复点：灰度图（ndim=2）要补 channel 轴
    img = Image.fromarray(np.random.RandomState(2).randint(0, 255, (4, 6),
                                                           dtype=np.uint8))
    out = T.ToArray()(img)
    assert out.shape == (1, 4, 6)


def test_to_pil():
    x = np.random.RandomState(3).randint(0, 255, (3, 5, 7), dtype=np.uint8)
    img = T.ToPIL()(x)
    assert isinstance(img, Image.Image)
    assert img.size == (7, 5)


def test_random_horizontal_flip():
    # 修复点：RandomHorizontalFlip 之前是空壳
    img = Image.fromarray(np.random.RandomState(4).randint(0, 255, (4, 6, 3),
                                                           dtype=np.uint8))
    f = T.RandomHorizontalFlip(p=1.0)  # 必翻转
    out = f(img)
    assert isinstance(out, Image.Image)
    assert np.array_equal(np.array(out), np.array(img)[:, ::-1, :])
    f0 = T.RandomHorizontalFlip(p=0.0)  # 必不翻转
    out0 = f0(img)
    assert np.array_equal(np.array(out0), np.array(img))


def test_normalize():
    x = np.random.RandomState(5).randn(3, 4, 4).astype(np.float32)
    f = T.Normalize(mean=(0.5, 0.4, 0.3), std=(2.0, 2.0, 2.0))
    out = f(x)
    expect = (x - np.array([[[0.5]], [[0.4]], [[0.3]]])) / 2.0
    assert_close(out, expect)


def test_astype_tofloat_toint():
    x = np.array([1.7, -2.3], dtype=np.float32)
    assert T.AsType(np.int32)(x).dtype == np.int32
    assert T.ToFloat()(np.array([1, 2])).dtype == np.float32
    assert T.ToInt()(x).dtype == np.int32


def test_dataloader_basic():
    ds = ToyDataset(n=20)
    loader = DataLoader(ds, batch_size=7, shuffle=False)
    batches = list(loader)
    assert len(batches) == 3  # ceil(20/7)
    assert batches[0][0].shape == (7, 3, 8, 8)
    assert batches[2][0].shape == (6, 3, 8, 8)
    # 标签正确
    assert batches[0][1][0] == 0


def test_dataloader_device_cpu():
    ds = ToyDataset(n=5)
    loader = DataLoader(ds, batch_size=2, shuffle=False, device='cpu')
    x, t = next(iter(loader))
    assert isinstance(x, np.ndarray)


def test_dataloader_device_cuda_without_cupy():
    ds = ToyDataset(n=5)
    loader = DataLoader(ds, batch_size=2, shuffle=False, device='cuda')
    try:
        next(iter(loader))
        raise AssertionError('无 cupy 时 device=cuda 应报错')
    except RuntimeError as e:
        assert 'cupy' in str(e), str(e)


def test_dataloader_no_labels():
    class ToyNoLabel(eustoma.datasets.Dataset):
        def __init__(self, n=10):
            super().__init__(True)
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            return np.ones((2, 2), dtype=np.float32)

    loader = DataLoader(ToyNoLabel(), batch_size=3, shuffle=False)
    batches = list(loader)
    # ceil(10/3) = 4 批：前三批 3 个，最后一批 1 个
    assert len(batches) == 4
    for x, t in batches[:3]:
        assert isinstance(x, np.ndarray)
        assert x.shape == (3, 2, 2)
        assert t is None
    assert batches[3][0].shape == (1, 2, 2)


def test_dataloader_shuffle_seed():
    ds = ToyDataset(n=10)
    l1 = DataLoader(ds, batch_size=10, shuffle=True)
    eustoma.Config.train = True
    x1, _ = next(iter(l1))
    eustoma.Config.train = True
    x2, _ = next(iter(l1))
    assert not np.array_equal(x1, x2), 'shuffle 后两轮顺序应不同'


def test_seq_dataloader():
    class ToySeq(eustoma.datasets.Dataset):
        def __init__(self, n=16):
            super().__init__(True)
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            v = np.array([idx], dtype=np.float32)
            return v, v

    loader = SeqDataLoader(ToySeq(), batch_size=4, device='cpu')
    xs, ts = next(iter(loader))
    assert xs.shape == (4, 1)
    assert ts.shape == (4, 1)
    # jump = 16 // 4 = 4，第一轮取索引 0, 4, 8, 12
    # 用 next(loader) 继续当前轮（iter() 会重置迭代）
    xs2, _ = next(loader)
    assert not np.array_equal(xs, xs2)


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
