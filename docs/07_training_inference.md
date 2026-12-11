# 第 07 章 训练与推理全流程：把一切串成闭环

> 阅读本章后，你应该能回答：**一个完整的训练脚本由哪几个阶段组成？每个阶段框架内部做了什么？推理与训练的代码差异在哪里？如何评估与调参？**

## 7.1 训练脚本的标准五阶段

`examples/ex04_mnist_mlp.py` 是标准模板，拆开看：

```python
# ── 阶段 1：准备数据 ──────────────────────────────
train_set = MNIST(train=True)         # 下载/缓存/解析 + 默认 transform
test_set  = MNIST(train=False)
train_loader = DataLoader(train_set, batch_size=100)

# ── 阶段 2：构建模型与优化器 ──────────────────────
model = MLP((1000, 10), activation=F.sigmoid)
optimizer = SGD(model, lr=0.5)

# ── 阶段 3：训练循环 ──────────────────────────────
for epoch in range(5):
    sum_loss = 0
    for x, t in train_loader:
        y = model(x)                              # 前向建图
        loss = F.softmax_cross_entropy(y, t)      # 损失
        model.cleargrads()                        # 清梯度
        loss.backward()                           # 反向
        optimizer.update()                        # 更新
        sum_loss += float(loss.data)
    print('epoch {:d}: loss = {:.4f}'.format(epoch+1, sum_loss / len(train_loader)))

# ── 阶段 4：评估 ──────────────────────────────────
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
with eustoma.no_grad():
    ys, ts = [], []
    for x, t in test_loader:
        ys.append(model(x))          # no_grad 下前向：快、省内存
        ts.append(t)
y = F.concat(*ys); t = np.concatenate(ts)
print('准确率: {:.2f}%'.format(float(accuracy(y, t).data) * 100))

# ── 阶段 5：持久化 ────────────────────────────────
model.save_weights('my_mnist_mlp.npz')
```

实际运行结果（5 epoch，约 1 分钟）：loss 0.78 → 0.11，测试准确率 **96.6%**。

## 7.2 训练循环内部：框架在每个阶段做了什么

```text
model(x)          → Sequential 逐层 __call__ → Linear.forward（首次触发参数惰性初始化）
                    → F.linear → MatMul Function.__call__ → 建图节点 +1 层
loss.backward()   → 见第 03 章：堆序逆拓扑逐算子传播，梯度累积到各 Parameter.grad
optimizer.update()→ SGD.update_one 逐参数：v ← momentum·v - lr·grad；data += v
model.cleargrads()→ 所有 Parameter.grad = None（准备下一批）
```

一个 epoch 里，同一张计算图被重建 len(loader) 次——每次前向都新建图，反向后图被 GC。
动态图框架的标准生命周期：**建图 → 用图 → 弃图**。

## 7.3 推理：训练代码的「减法」

推理只需要前向（examples/ex05_vgg16_inference.py）：

```python
model = VGG16()
model.load_weights('pretrain/VGG16.npz')   # 加载学好的参数

x = eustoma.Variable(np.random.rand(4, 1, 28, 28).astype(np.float32))
with eustoma.no_grad():                    # ① 不建图
    with eustoma.test_mode():              # ② Dropout 直通
        y = model(x)
p = F.softmax(y)                           # ③ 概率化
print('预测类别:', p.data.argmax(axis=1))
```

训练与推理的代码差异表：

| 环节 | 训练 | 推理 |
|------|------|------|
| 建图 | 开启（要反向） | no_grad 关闭 |
| Dropout | 随机置零 | test_mode 直通 |
| 梯度 | backward 计算 | 不需要 |
| 参数 | optimizer 更新 | 只读，load_weights 加载 |
| 数据 | 打乱、增强 | 顺序、无增强 |

两个上下文管理器缺一不可：不 no_grad 会徒劳建图，不 test_mode 的 Dropout 会随机丢弃——
推理时输出每次不同，准确率虚低。

## 7.4 评估与诊断

accuracy（evaluate.py:4）只做一件事：argmax 预测与标签比对求均值：

```python
def accuracy(prediction, labels):
    pred = prediction.data.argmax(axis=1).reshape(labels.shape)
    return np.average(pred == labels)
```

训练诊断三板斧（对应第 05 章的 Hook）：

```python
# 1. 梯度范数监控：范数爆炸=学习率过大/梯度爆炸；趋零=梯度消失
def report_grad(params):
    g = np.mean([np.abs(p.grad).mean() for p in params])
    print('avg |grad| =', g)
optimizer.add_hook(report_grad)

# 2. 梯度裁剪：RNN 训练的标配
def clip(params):
    for p in params: np.clip(p.grad, -5.0, 5.0, out=p.grad)
optimizer.add_hook(clip)

# 3. 学习率：太大→loss 变 NaN；太小→loss 不降。二分法粗调再精调
```

## 7.5 超参调优实战经验（基于本项目的实际实验）

| 场景 | 有效配置 | 失败配置 | 教训 |
|------|----------|----------|------|
| 螺旋分类（ex02） | MLP 隐层 10、lr 0.5、300 epoch | — | 玩具数据大学习率可行 |
| 正弦拟合（ex03） | hidden 64、lr 0.01、50 epoch | hidden 128、lr 0.1 | lr 0.1 直接梯度爆炸 loss=NaN |
| MNIST（ex04） | 隐层 1000、lr 0.5、5 epoch | — | 大隐层+大 lr 快速到 96% |

规律：RNN 比 MLP 对学习率敏感得多（梯度沿时间步累积），隐层不是越大越好（过拟合+训练慢）。

## 7.6 动手实验：把训练改成「带验证集的早停」

```python
best_acc, patience = 0, 0
for epoch in range(30):
    # ...训练循环同上...
    val_acc = evaluate(model, val_loader)   # 每轮评估验证集
    if val_acc > best_acc:
        best_acc = val_acc; patience = 0
        model.save_weights('best.npz')      # 保存最佳权重
    else:
        patience += 1
        if patience >= 3:
            print('早停于 epoch', epoch); break
```

这是工业界最常用的防过拟合手段：监控验证集、保存最佳、耐心耗尽即停。

## 7.7 易错点

- 评估时忘开 no_grad/test_mode：图堆积 + Dropout 捣乱
- `sum_loss / len(train_loader)` 用 DataLoader 的 __len__（批次数），不是样本数
- 保存权重前必须至少前向过一次（惰性初始化）
- 训练集与测试集的 transform 必须一致（除增强外）——不一致=分布漂移
- 评估里 `F.concat(*ys)` 沿 axis=0 拼接样本（本项目 concat 默认 axis=0，与 PyTorch 一致）

## 本章小结

- 训练脚本 = 数据 → 模型/优化器 → 训练循环 → 评估 → 持久化，五阶段标准模板
- 训练循环内部：建图-用图-弃图，每批一次轮回
- 推理 = 训练减去反向/更新/Dropout/增强，加 no_grad 与 test_mode
- 诊断三板斧：梯度监控、梯度裁剪、学习率二分

下一章：[08 CNN 与 im2col](08_cnn_im2col.md)
