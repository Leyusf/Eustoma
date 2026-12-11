# 第 12 章 练习与扩展：把框架变成你自己的

> 学完前 11 章，你应该已经理解了一个微型框架的全部机制。本章给出分级的动手练习与扩展方向——
**动手改代码是学习框架唯一有效的方式**。

## 12.1 练习分级说明

| 级别 | 难度 | 目标 |
|------|------|------|
| 入门 | ★ | 熟悉 API 与调试方法 |
| 进阶 | ★★ | 实现新算子/新层，写测试 |
| 挑战 | ★★★ | 改造框架架构，理解工业级设计 |

## 12.2 入门练习（★）

**1. 画图调试**：给 ex08 的图加一个分支（如 y 同时参与两个运算），观察 DAG 变成树。

**2. 手工验证链式法则**：

```python
# 计算 y = (x1*x2 + sin(x1)) / exp(x2) 在 x1=0.5, x2=1.0 处的两个偏导数
# 用 Eustoma 算一遍，再用纸笔推导对比
```

**3. 观察梯度累积**：同一个 Variable 用两次（z = x + x），backward 后 x.grad 是多少？为什么？

**4. 读 npz**：用 numpy 打开 pretrain/VGG16.npz，列出所有键名和形状，画出模型结构。

## 12.3 进阶练习（★★）

**1. 实现 LeakyReLU 算子**（含 forward/backward/函数入口/测试）：

```python
# 提示：正向 y = x if x > 0 else 0.01*x
#      反向 dy/dx = 1 if x > 0 else 0.01
# 写完用 tests/common.py 的 gradcheck 验证，再跑一遍全量测试确认没破坏别的
```

**2. 实现 BatchNorm 层**：维护 running_mean/running_var，训练/测试两种行为（参考 Dropout 的 Config.train 开关）。

**3. 实现 Adam 优化器**（对比 SGD 只需改 update_one）：

```python
# Adam 公式：m ← β1·m + (1-β1)·g
#           v ← β2·v + (1-β2)·g²
#           θ ← θ - lr·m̂/(√v̂ + ε)
# 用 ex02（螺旋）对比 Adam 与 SGD 的收敛曲线
```

**4. 给 DataLoader 加 num_workers 语义**：用 Python 多进程预取（真实框架的 DataLoader 核心难点）。

**5. 实现 LayerNorm 并训练 Transformer 的单层**（挑战性延伸，见 12.5）。

## 12.4 挑战练习（★★★）

**1. 静态图模式**：给 Function.__call__ 加一个「只记录不计算」的 trace 模式，
实现类似 TensorFlow 1.x 的「先建图后执行」。体会动态图与静态图设计的根本差异。

**2. 拓扑序重写**：当前 backward 依赖 generation。设计一个显式拓扑排序版本（Kahn 算法），
处理「generation 相同但存在真实依赖」的边界情形，并写出反例。

**3. 算子融合**：把 Linear（MatMul+Add）融合成一个算子，benchmark 速度提升。
理解 PyTorch inductor / TensorRT 为什么在融合上投入巨大。

**4. 图优化 pass**：实现常量折叠（x*2+3 中 2*3 提前算）、公共子表达式消除，
观察 get_dot_graph 输出的变化。

**5. 内存池**：backward 里第 ⑩ 步的「用完即弃」是粗粒度策略。
为中间张量实现引用计数 + 内存池，测量训练时的峰值内存变化。

## 12.5 扩展方向地图

| 方向 | 参考实现 | 关键知识点 |
|------|----------|-----------|
| Attention/Transformer | 自实现 scaled dot-product attention | softmax(QKᵀ/√d)V，注意头维度拆分 |
| 混合精度训练 | NVIDIA apex / PyTorch autocast | fp16 前向 + fp32 主权重 + loss scaling |
| 分布式训练 | PyTorch DDP | AllReduce 梯度同步、数据并行 vs 模型并行 |
| 量化推理 | TensorRT / ONNX Runtime | int8 量化、校准、量化感知训练 |
| 算子编译器 | TVM / XLA | 计算图 → 张量表达式 → 代码生成 |
| 自动并行 | Megatron-LM | 张量并行、流水线并行的切分策略 |

每个方向都能在 Eustoma 上做出最小原型——这正是教学框架的价值：**小到能改，大到能懂**。

## 12.6 贡献检查清单

给框架加任何新功能，按这个清单自查（对应本项目修复时的真实经验）：

- [ ] 新算子有 forward/backward 对 + 函数式入口 + `__init__.py` 导出
- [ ] 用 gradcheck（数值梯度）验证 backward，至少 3 个随机方向
- [ ] 覆盖边界情形：标量输入、1D 输入、广播、dtype（float32 不被悄悄升成 float64）
- [ ] 跑全量测试（87 项）确认无回归
- [ ] 加一个 examples/ 脚本演示用法，更新文档对应章节

## 12.7 推荐阅读

- 《深度学习入门 3：框架篇》（斋藤康毅）：DeZero 的完整讲解，本项目的架构来源
- 《ゼロから作る Deep Learning》系列：配套的 NumPy 手写深度学习
- PyTorch 源码导读：torch/autograd（C++ 引擎）、torch/nn/modules（Module 体系）
- Chainer 源码：im2col 与 ElementwiseKernel 的原出处
- micrograd（Karpathy）：更极简的自动微分（约 100 行），先读它再看本项目会有奇效

## 12.8 结语

到这里，你已经走完了一个训练/推理框架的完整旅程：

```text
Variable（砖） → Function（图纸） → backward（施工队）
→ Layer/Parameter（房间） → nn（大楼） → DataLoader（物资）
→ Optimizer（修缮） → CNN/RNN（专业设备） → GPU（加速） → npz/DOT（存档与蓝图）
```

下一步建议：把 12.3 的三项进阶练习全部做完，然后挑一个 12.5 的方向做出最小原型——
你的框架就在这个过程中变成「你自己的」。
