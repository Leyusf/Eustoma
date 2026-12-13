# Eustoma — 从零实现深度学习训练与推理框架

**Eustoma**（桔梗）是一个用 NumPy 手写的微型深度学习框架，目标只有一个：**让你看懂深度学习的每一个细节**。
它实现了自动微分、计算图、CNN、RNN/GRU/LSTM、GPU 后端、数据管道、优化器等框架的全部核心组件，
代码量约 3000 行，是学习「AI 训练与推理框架」内部原理的绝佳教学模板。

```text
  Eustoma 框架全景

  ┌──────────────────────────────────────────────────┐
  │ 训练 = 前向计算 + 反向传播 + 参数更新（优化器）        │
  │ 推理 = 前向计算 + 加载预训练权重（npz）               │
  └──────────────────────────────────────────────────┘
        ▲                          ▲
        │                          │
  ┌─────┴──────────┐        ┌──────┴─────────┐
  │ Variable 变量   │──────▶│ Function 算子    │
  │ （计算图节点）   │        │ （前向+反向规则） │
  └────────────────┘        └────────────────┘
        ▲                          ▲
        │                          │
  Layer（参数管理）←── nn 模型容器 ──▶ Optimizer（参数更新）
  Dataset/DataLoader（数据）   cuda（CPU/GPU 后端）  utils（可视化）
```

## 特性

- **自动微分**：Define-by-Run 动态计算图，支持高阶导数、广播、索引切片
- **算子库**：Reshape/Transpose/Sum/MatMul/Softmax/CrossEntropy/ReLU/Sigmoid/Concat/Stack 等 30+ 个算子，每个都带反向传播实现
- **卷积**：im2col/col2im 教学式实现，Conv2d/Deconv2d/Pooling
- **循环网络**：RNN/GRU/LSTM 逐时间步展开，隐状态手工传递（比 PyTorch 更直观）
- **模型容器**：Sequential/MLP/VGG16，Layer 参数自动管理、权重持久化（npz）
- **优化器**：SGD + 动量，Hook 机制扩展
- **数据管道**：Dataset/DataLoader/SeqDataLoader + 图像 transform 链，内置 MNIST/CIFAR10/CIFAR100/SinCurve/Spiral/Shakespear
- **GPU 后端**：通过 CuPy 透明切换 CPU/GPU
- **可视化**：计算图导出 DOT 格式（Graphviz 渲染）

## 安装

```bash
# 依赖：numpy
pip install numpy

# 开发模式安装（推荐）
cd Eustoma
pip install -e .

# 可选依赖
pip install matplotlib        # 数据集可视化
pip install Pillow graphviz   # 图像 transform 与计算图渲染
pip install "cupy-cuda12x[ctk]"  # GPU 后端（[ctk] 带 JIT 编译所需头文件，按 CUDA 版本选择）
```

## 5 分钟上手

```python
import numpy as np
import eustoma
from eustoma import Variable

x = Variable(np.array(3.0))   # 创建变量（计算图节点）
y = x ** 2 + 5                # 定义计算：y = x² + 5
print(y)                      # variable(14.0)

y.backward()                  # 反向传播：dy/dx = 2x = 6
print(x.grad)                 # 6.0
```

训练一个 MNIST 手写数字识别 MLP（5 个 epoch 即可到 96.6% 准确率）：

```bash
python examples/ex04_mnist_mlp.py
```

## 项目结构

```text
Eustoma/
├── eustoma/                 # 框架源码
│   ├── core.py              # Variable + Function + 自动微分引擎
│   ├── functions.py         # 基础算子（Reshape/MatMul/Softmax/...）
│   ├── functions_conv.py    # 卷积算子（im2col/Conv2d/Pooling/...）
│   ├── layers.py            # Layer 基类 + RNN/GRU/LSTM Block
│   ├── nn.py                # 模型容器（Sequential/MLP/VGG16/...）
│   ├── optimizers.py        # SGD + 动量、Hook
│   ├── dataloaders.py       # DataLoader / SeqDataLoader
│   ├── datasets.py          # MNIST / CIFAR / Spiral / SinCurve / ...
│   ├── transforms.py        # 图像预处理 transform 链
│   ├── cuda.py              # CPU/GPU 后端切换（CuPy）
│   ├── utils.py             # sum_to / 计算图可视化 / 下载缓存
│   ├── config.py            # 全局配置（训练模式/梯度开关）
│   └── evaluate.py          # accuracy 等评估函数
├── tests/                   # 87 个测试（gradcheck/算子/层/优化器/...）
├── examples/                # 9 个可运行教学示例
│   ├── ex01_autograd.py     # 自动微分与高阶导数
│   ├── ex02_spiral_mlp.py   # 螺旋数据集分类
│   ├── ex03_sin_rnn.py      # RNN 拟合正弦曲线
│   ├── ex04_mnist_mlp.py    # MNIST 训练（96.6% 准确率）
│   ├── ex05_vgg16_inference.py  # 加载预训练 VGG16 推理
│   ├── ex06_gradcheck.py    # 数值梯度校验
│   ├── ex07_save_load.py    # 权重持久化
│   ├── ex08_dot_graph.py    # 计算图可视化
│   └── ex09_gpu_demo.py     # GPU 训练演示（CuPy 后端）
├── docs/                    # 分章教学文档（推荐阅读顺序 00→12）
└── pretrain/                # 预训练权重（MLP.npz / VGG16.npz）
```

## 教学文档目录

| 章节 | 内容 |
|------|------|
| [00 总览与架构](docs/00_overview.md) | 框架全景图、数据流、模块依赖 |
| [01 Variable 与计算图](docs/01_variable_and_graph.md) | 张量、计算图节点、Define-by-Run |
| [02 算子与自动微分](docs/02_functions_and_backward.md) | Function 抽象、链式法则、逐算子实现 |
| [03 反向传播引擎](docs/03_backward_engine.md) | 拓扑排序、heapq、弱引用、高阶导数 |
| [04 Layer 与参数管理](docs/04_layers_and_params.md) | 层抽象、参数收集、保存/加载 |
| [05 模型容器与优化器](docs/05_models_and_optimizers.md) | Sequential/MLP/VGG16、SGD+动量 |
| [06 数据管道](docs/06_data_pipeline.md) | Dataset/DataLoader/transform 链 |
| [07 训练与推理全流程](docs/07_training_inference.md) | 完整训练循环拆解、评估 |
| [08 CNN 与 im2col](docs/08_cnn_im2col.md) | 卷积变矩阵乘法、池化、反卷积 |
| [09 RNN/GRU/LSTM](docs/09_rnn.md) | 循环网络逐时间步展开 |
| [10 GPU 后端设计](docs/10_gpu_backend.md) | CuPy 透明切换、ElementwiseKernel |
| [11 持久化与可视化](docs/11_persistence_viz.md) | npz 权重格式、DOT 计算图 |
| [12 练习与扩展](docs/12_exercises.md) | 动手练习、框架扩展方向 |

## 运行测试

```bash
python tests/test_autograd.py        # 自动微分 10 项
python tests/test_operators.py       # 算子 15 项
python tests/test_conv.py            # 卷积 12 项
python tests/test_layers_models.py   # 层与模型 9 项
python tests/test_optimizers.py      # 优化器 5 项
python tests/test_data_transforms.py # 数据 17 项
python tests/test_utils.py           # 工具 10 项
python tests/test_rnn.py             # 循环网络 9 项
```

共 **87 项测试全部通过**，其中 gradcheck 用数值梯度（中心差分）校验每个算子的解析梯度实现。

## 设计哲学

1. **教学优先于性能**：卷积用 im2col 而非 cuDNN，LSTM 不做矩阵融合，每个公式都能在代码里一一对应
2. **小步快跑**：每个抽象只做一件事，读一个文件就能理解一个子系统
3. **真实可跑**：不是玩具——VGG16 能加载预训练权重推理，MLP 能在 MNIST 上到 96.6% 准确率
4. **对齐主流框架**：API 设计对齐 PyTorch，学完无缝迁移

## 修复记录（本项目检查阶段修复的 bug 摘选）

- Variable.backward 计算图节点去重错误 + 叶子节点崩溃
- RNN/GRU/LSTM 的 h2h 等隐状态线性层维度错误，导致循环网络从未跑通
- LSTM 缺少 h2c 层（cell 候选值公式缺失隐状态项）
- 转置算子反向传播参数传错；transpose((1,0)) 元组参数被吞成 None
- SoftmaxCrossEntropy 的 one-hot 用 int64 导致梯度被升为 float64
- ReLU/SoftmaxCrossEntropy 把 ndarray 当 Variable 用（.data 取到 memoryview）
- concat/stack 不支持 axis 参数且反向切片错误；平均池化反向核宽高变量命名颠倒
- 标量无法创建 Variable；None 被转成 object 数组
- SGD 变量名拼写 momentua；CIFAR10 标签拼写 ariplane；CIFAR100 精细标签缺失
- GPU 路径三处（RTX 4080 实测发现）：as_variable 对 CuPy 数组隐式转 numpy 崩溃、
  Linear/Conv2d 的 bias 惰性初始化时设备不同步、Variable.to 不搬梯度
- DataLoader 默认 device 改为自动选择（device=None）：装好 CuPy 即用 GPU，
  与 `cuda.gpu_enable` 默认开启的「默认用 GPU」设计一致

87 项测试全绿；9 个示例全部跑通（ex04 MNIST 测试集 96.9%）；CPU/GPU 前向结果最大误差 1.1e-16（RTX 4080 实测）。
完整细节见各文档与 git 历史。

## 许可与致谢

本项目的架构参考了 DeZero（《深度学习入门 3：框架篇》）与 Chainer 的 im2col 实现，
并在此基础上修复错误、补充测试与教学文档，供 AI 框架学习使用。
