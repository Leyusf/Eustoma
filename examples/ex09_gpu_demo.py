"""教学示例：如何用 GPU 跑 Eustoma

框架用 CuPy 做后端，代码 CPU/GPU 通吃。开启 GPU 只需三步：
  1) 环境装好 CuPy：pip install "cupy-cuda12x[ctk]"（[ctk] 带 JIT 编译所需头文件）
  2) DataLoader(..., device='cuda')  让数据批转成 CuPy 数组
  3) model.to('cuda')                让参数上 GPU
训练循环一行都不用改。

运行（用装了 CuPy 的解释器）：python ex09_gpu_demo.py
未装 CuPy 时本脚本自动退化为 CPU 演示，代码完全相同。
"""

import os
import sys
import time

# 保证能从项目根目录 import eustoma（脚本放在 examples/ 下）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import eustoma
import eustoma.functions as F
from eustoma import nn, optimizers
from eustoma import cuda, Variable
from eustoma import DataLoader
from eustoma.datasets import Dataset


class ToySet(Dataset):
    """玩具二分类：x 是 (1,16,16) 噪声图，标签 = 像素均值 > 0。"""

    def __init__(self, n=512, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.data = rng.normal(size=(n, 1, 16, 16)).astype(np.float32)
        self.label = (self.data.mean(axis=(1, 2, 3)) > 0).astype(np.int32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.label[idx]


class ToyCNN(nn.Model):
    """小 CNN：Conv(4,3) -> ReLU -> Pooling(2) -> Flatten -> FC(64) -> FC(2)。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 3)          # 输出 4 通道，3x3 核
        self.pool = nn.Pooling(2, 2)         # 2x2 最大池化，步长 2
        self.fc = nn.Linear(64)              # 输入 196 惰性推断：(16-3+1)/2=7, 4*7*7=196
        self.out = nn.Linear(2, nobias=True) # 输出 logits

    def forward(self, x):
        y = F.relu(self.conv(x))
        y = self.pool(y)
        y = F.flatten(y)
        y = F.relu(self.fc(y))
        return self.out(y)


def main():
    print("=" * 60)
    print("Eustoma GPU 演示")
    print("cuda.gpu_enable =", cuda.gpu_enable)
    if cuda.gpu_enable:
        print("检测到 CuPy；GPU 数量:", cuda.cupy.cuda.runtime.getDeviceCount())
        device = "cuda"
    else:
        print("未安装 CuPy，自动退化为 CPU 演示（代码完全相同）。")
        print('安装 GPU 后端: pip install "cupy-cuda12x[ctk]"')
        device = "cpu"

    train_set = ToySet()
    model = ToyCNN()
    optimizer = optimizers.SGD(model, lr=0.1)

    # ---- 第 1 步：CPU 上先跑一次前向，触发 Linear 惰性初始化 ----------------
    x0 = train_set[0][0][np.newaxis]        # 单样本，作对比基准
    t0 = np.array([train_set[0][1]], dtype=np.int32)
    y_cpu = model(x0)
    loss_cpu = F.softmax_cross_entropy(y_cpu, t0)
    print("CPU 基准 loss:", float(loss_cpu.data))

    # ---- 第 2 步：model.to(device) 把参数（data 和 grad）搬到目标设备 ---------
    model.to(device)

    # ---- 第 3 步：DataLoader(device=device) 让每个批次转成目标设备数组 --------
    loader = DataLoader(train_set, batch_size=64, shuffle=True, device=device)

    if device == "cuda":
        # GPU/CPU 前向一致性：同一份参数在两个设备上各算一次。
        # 注意：model.to 只搬参数，输入数据要自己搬（DataLoader 用 device 参数，
        # 手动喂数据用 cuda.as_cupy）。
        y_gpu = model(cuda.as_cupy(x0))
        diff = float(np.abs(y_gpu.data.get() - y_cpu.data).max())
        print("CPU/GPU 前向最大误差:", diff)

    # ---- 训练循环：与 CPU 完全一致 ------------------------------------------
    start = time.time()
    max_epoch = 3
    for epoch in range(max_epoch):
        sum_loss, n = 0.0, 0
        for x, t in loader:
            y = model(x)
            loss = F.softmax_cross_entropy(y, t)
            model.cleargrads()
            loss.backward()
            optimizer.update()
            sum_loss += float(loss.data)
            n += 1
        print("epoch {}: loss = {:.4f}".format(epoch + 1, sum_loss / n))
    print("{} 训练 3 epoch 耗时: {:.3f} s".format(device, time.time() - start))

    # ---- 第 4 步：模型搬回 CPU，验证训练后的结果 -----------------------------
    model.to("cpu")
    y2 = model(x0)
    print("回 CPU 后 loss:", float(F.softmax_cross_entropy(y2, t0).data))


if __name__ == "__main__":
    main()
