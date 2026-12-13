# 第 00 章 总览与架构：一个训练/推理框架的骨架

> 阅读本章后，你应该能回答：**深度学习框架到底是什么？它由哪几块拼图组成？Eustoma 的代码该按什么顺序读？**

## 0.1 什么是「训练与推理框架」

训练（train）与推理（inference）是深度学习两个最基本的动作：

- **推理**：给定输入 x 和已经学好的参数 θ，算出一个输出 y = f(x; θ)。推理只需要**前向计算**。
- **训练**：给定大量 (x, t) 样本对，反复做「前向计算 → 算损失 → **反向传播**求梯度 → 用梯度**更新参数**」，让损失越来越小。

一个框架（framework）就是把这两件事中所有重复劳动抽象掉的工具。用户只写「模型长什么样」，
框架自动完成求导、更新参数、搬数据、管理设备（CPU/GPU）。
PyTorch、TensorFlow、JAX 都是这样的框架，只是规模和工程复杂度不同。

## 0.2 一个最小框架必须回答的 5 个问题

任何深度学习框架，本质上是在回答 5 个问题。Eustoma 对每个问题的答案，就是它的架构：

| 问题 | Eustoma 的答案 | 代码位置 |
|------|---------------|----------|
| 1. 数据怎么表示？ | `Variable`：带梯度槽位的 NumPy 数组 | core.py:34 |
| 2. 计算怎么组织？ | `Function`：每个算子自带前向+反向规则，调用时自动建图 | core.py:185 |
| 3. 梯度怎么算？ | 反向遍历计算图 + 链式法则（heapq 拓扑序） | core.py:56 |
| 4. 参数怎么管理？ | `Layer` 自动收集 `Parameter`，模型=层的组合 | layers.py:11 |
| 5. 数据怎么流动？ | `Dataset` → `DataLoader` → 模型前向 → `Optimizer` 更新 | dataloaders.py / optimizers.py |

这 5 个答案构成了一个「洋葱结构」：最内层是张量与算子（core/function），
中间层是参数管理与模型容器（layer/nn），外层是数据管道、优化器与后端（dataloader/optimizer/cuda）。

## 0.3 架构全景图

```text
                 ┌────────────────────────────────────────────┐
                 │                  用户代码                   │
                 │   model = MLP(...); optimizer = SGD(...)    │
                 │   for x, t in DataLoader(train_set):        │
                 │       y = model(x); loss = F.softmax_cross_entropy(y, t)
                 │       model.cleargrads(); loss.backward()   │
                 │       optimizer.update()                    │
                 └──────┬─────────────┬────────────┬──────────┘
                        │             │            │
                 ┌──────▼──────┐ ┌────▼─────┐ ┌────▼──────────┐
                 │ dataloaders │ │ nn/layers│ │ optimizers     │
                 │ 数据管道     │ │ 模型容器  │ │ 参数更新(SGD)  │
                 └──────┬──────┘ └────┬─────┘ └────┬──────────┘
                        │             │            │
                 ┌──────▼──────┐ ┌────▼─────┐      │  param.grad
                 │ datasets    │ │ Variable │◄─────┘
                 │ 数据集      │ │ 计算图节点 │
                 └─────────────┘ └────┬─────┘
                                      │ 调用
                               ┌──────▼──────────────┐
                               │ Function（算子）      │
                               │ 前向: x.dot(W)+b      │
                               │ 反向: 链式法则        │
                               └──────┬──────────────┘
                                      │
                        ┌─────────────┼─────────────┐
                        ▼             ▼             ▼
                  functions.py  functions_conv.py  cuda.py
                  (基础算子)     (卷积算子)        (CPU/GPU 后端)
                        │             │             │
                        └──────┬──────┴──────┬──────┘
                               ▼             ▼
                          utils.py      config.py
                     (可视化/工具函数)   (全局配置)
```

箭头方向 = 依赖方向。注意一个重要的设计约束：**core.py 不依赖任何其他模块**——
Variable 和 Function 只认识 NumPy，不知道什么是「层」「模型」「优化器」。
这种「内核最小化」是优秀框架的共同特征（PyTorch 的 ATen、JAX 的 core 也是如此）。

## 0.4 训练时，一个 batch 如何流过整个框架

以 `examples/ex04_mnist_mlp.py`（MNIST 训练）为例，逐步 trace：

```text
1. MNIST(train=True)           datasets.py   下载并解析 60000 张 28×28 手写数字
       │                        （默认 transform: Flatten→ToFloat→Normalize，
       ▼                        在 __getitem__ 时应用）
2. DataLoader(dataset, batch_size=100)
       │                        dataloaders.py  随机打乱索引，每批取 100 个样本
       ▼                        并把 numpy 数组包装成 Variable
3. model(x)                     nn.py: MLP.forward → 逐层 Linear 惰性初始化权重
       │                        （输入 784 → 隐层 1000 → 输出 10，sigmoid 激活）
       ▼
4. loss = F.softmax_cross_entropy(y, t)   functions.py: 数值稳定 softmax + NLL
       │
       ▼
5. loss.backward()              core.py: 从 loss 出发反向遍历计算图，
       │                        每经过一个 Function 就执行它的 backward，
       ▼                        梯度累积到各 Variable.grad
6. optimizer.update()           optimizers.py: param.data += 动量累积的 -lr*grad
```

推理时只需 1→3，然后 `F.softmax(model(x))` 取 argmax 即预测类别——
没有 4/5/6 三步，这就是「推理 = 前向」的直观体现。

## 0.5 模块职责速查表

| 文件 | 职责 | 关键类/函数 |
|------|------|------------|
| core.py | 张量 + 自动微分引擎 | Variable、Function、Parameter、四则运算 |
| functions.py | 基础算子 | Reshape、MatMul、Softmax、SoftmaxCrossEntropy、ReLU、Concat/Stack |
| functions_conv.py | 卷积算子 | Conv2d、Deconv2d、Pooling、AveragePooling、im2col/col2im |
| layers.py | 层抽象与循环单元 | Layer、RNNBlock、GRUBlock、LSTMBlock |
| nn.py | 模型容器 | Model、Sequential、Linear、Conv2d、MLP、VGG16 |
| optimizers.py | 参数更新 | Optimizer、SGD（动量） |
| dataloaders.py | 批量迭代 | DataLoader、SeqDataLoader |
| datasets.py | 数据集 | Dataset、MNIST、CIFAR10/100、Spiral、SinCurve、Shakespear |
| transforms.py | 图像预处理 | Compose、Resize、CenterCrop、ToArray、Normalize、RandomHorizontalFlip |
| cuda.py | 设备后端 | gpu_enable、get_array_module、as_numpy、as_cupy |
| utils.py | 工具 | sum_to、logsumexp、get_dot_graph、plot_dot_graph、get_file、pair |
| config.py | 全局配置 | Config.enable_backprop、Config.train、no_grad、test_mode |
| evaluate.py | 评估 | accuracy |

## 0.6 Eustoma ↔ PyTorch 概念对照

读 Eustoma 时不断做这张表上的映射，能帮助你建立「框架通识」：

| Eustoma | PyTorch | 说明 |
|---------|---------|------|
| Variable | torch.Tensor | 张量。Eustoma 的 Variable 自带 grad 槽位 |
| Function | torch.autograd.Function | 自定义算子的前向+反向 |
| Layer | torch.nn.Module | 参数容器与层的基类 |
| Parameter | torch.nn.Parameter | 需要求梯度的张量 |
| Sequential | torch.nn.Sequential | 顺序容器 |
| DataLoader | torch.utils.data.DataLoader | 批量迭代器 |
| Dataset | torch.utils.data.Dataset | 数据集抽象 |
| Compose | torchvision.transforms.Compose | 预处理链 |
| Config.train | model.train()/eval() | 训练/测试模式（控制 Dropout） |
| no_grad() | torch.no_grad() | 关闭梯度记录 |
| gpu_enable() | tensor.cuda() / .to(device) | 设备切换 |

## 0.7 阅读路线建议

按依赖关系从内到外读，每读一层就动手跑一个例子：

1. **第 01-03 章**（自动微分核心）：读 core.py 全文 + functions.py 前半，跑 ex01/ex06
2. **第 04-05 章**（参数与模型）：读 layers.py、nn.py，跑 ex02（螺旋分类）
3. **第 06-07 章**（数据与训练）：读 dataloaders.py、datasets.py、optimizers.py，跑 ex04（MNIST）
4. **第 08 章**（卷积）：读 functions_conv.py，跑 ex05（VGG16 推理）
5. **第 09 章**（循环网络）：读 layers.py 的 RNN 部分，跑 ex03（正弦拟合）
6. **第 10-11 章**（后端与工程）：读 cuda.py、utils.py，跑 ex07/ex08、ex09（GPU 演示）
7. **第 12 章**：做练习，把框架改造成你自己的

## 0.8 验证环境可用

```bash
cd Eustoma
python -c "import eustoma; print('OK')"      # 应输出 OK
python tests/test_autograd.py                  # 应全部 [PASS]
python examples/ex01_autograd.py               # 应输出 z=225, 梯度 150/90
```

## 本章小结

- 框架 = 张量 + 算子 + 自动微分 + 参数管理 + 数据管道 + 优化器
- Eustoma 内核（core.py）最小且无依赖，其余模块按层叠加
- 训练 = 前向 + 反向 + 更新；推理 = 前向 + 加载权重
- 读代码顺序：core → functions → layers/nn → dataloaders/optimizers → conv/rnn → cuda/utils

下一章：[01 Variable 与计算图](01_variable_and_graph.md)
