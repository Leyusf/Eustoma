# 第 11 章 持久化与可视化：权重落盘与计算图导出

> 阅读本章后，你应该能回答：**npz 权重格式的键名规则是什么？保存/加载如何保持前后一致？计算图是怎么导出成 DOT 并用 Graphviz 渲染的？**

## 11.1 权重持久化的需求

训练几小时得到的参数必须能存下来（供推理、供断点续训、供分享）。要求：

- 格式通用（不依赖 Python pickle 的安全性）
- 能表达模型的**层级结构**
- 保存与加载严格互逆

Eustoma 选 npz（NumPy 的 zip 压缩格式），键名编码层级路径。

## 11.2 保存：参数树拍平成键值对（layers.py:57-90）

```python
def _flatten_params(self, params_dict, parent_keys=''):
    for name in self._params:
        obj = self.__dict__[name]
        key = parent_keys + '/' + name
        if isinstance(obj, Layer):
            obj._flatten_params(params_dict, key)    # 子层：键名加路径前缀
        else:
            params_dict[key] = obj.data              # 叶子参数：存数值

def save_weights(self, path):
    self.to('cpu')               # 先回 CPU（npz 只认 NumPy）
    params_dict = {}
    self._flatten_params(params_dict)
    np.savez_compressed(path, **params_dict)
```

```python
def load_weights(self, path):
    npz = np.load(path)
    for key in npz.files:
        obj = self
        for name in key.split('/')[:-1]:   # 沿路径逐级下钻
            obj = obj.__dict__[name]
        leaf_name = key.split('/')[-1]
        obj.__dict__[leaf_name].data = npz[key]   # 覆盖叶子参数数值
```

对称性：保存是「树 → 扁平字典」，加载是「扁平字典 → 沿路径寻址 → 赋值」。
加载不改对象结构（不新建 Parameter），只覆盖 data——模型架构与权重文件天然解耦。

pretrain 下两个现成权重的键名实例：

```text
MLP.npz:    l0/W (784,1000)  l0/b (1000,)  l1/W (1000,10)  l1/b (10,)
VGG16.npz:  blocks/l0/l0/W (16,1,3,3) ... mlp/l1/W (128,640) ... mlp/l6/W (640,10)
```

从 VGG16 的键名能反推出模型结构——**权重文件是模型的另一种描述**。

## 11.3 完整往返测试（tests/test_layers_models.py 的做法）

```python
import tempfile, os, numpy as np
model = MLP((1000, 10))
model(Variable(np.zeros((1, 784), dtype=np.float32)))   # 触发惰性初始化

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'w.npz')
    before = [p.data.copy() for p in model.params()]
    model.save_weights(path)
    for p in model.params(): p.data[...] = 0          # 故意破坏
    model.load_weights(path)
    after = [p.data for p in model.params()]
    assert all(np.array_equal(b, a) for b, a in zip(before, after))
```

保存/加载的正确性测试模板：保存前快照 → 破坏 → 加载 → 逐参数比对。examples/ex07_save_load.py 是完整版。

## 11.4 计算图可视化：DOT 语言（utils.py:7-66）

DOT 是 Graphviz 的图描述语言，极简：

```dot
digraph g {
  x [label="x", color=orange, style=filled]
  f [label="Square", color=lightblue, style=filled, shape=box]
  x -> f -> y
}
```

Eustoma 的 `get_dot_graph(output)` 从输出 Variable 出发，沿 creator 链反向遍历整张图：

```python
def get_dot_graph(output, verbose=True):
    txt = ''
    funcs, seen_set = [], set()
    def add_func(f):
        if f not in seen_set: funcs.append(f); seen_set.add(f)
    add_func(output.creator)               # 叶子（creator=None）有保护：不崩溃
    txt += _dot_var(output, verbose)       # 输出节点（橙色圆）
    while funcs:
        func = funcs.pop()                 # 深度优先收集
        txt += _dot_func(func)             # 函数节点（蓝框）
        for x in func.inputs:              # 每个输入：连线 + 画变量
            txt += _dot_var(x, verbose)
            if x.creator is not None: add_func(x.creator)
    return 'digraph g {' + txt + '}'
```

```python
def plot_dot_graph(output, verbose=True, to_file='graph.png'):
    dot_graph = get_dot_graph(output, verbose)
    tmp_dir = os.path.join(os.path.expanduser('~'), '.eustoma')
    os.makedirs(tmp_dir, exist_ok=True)          # 修复：原 os.mkdir 目录存在时崩溃
    graph_path = os.path.join(tmp_dir, 'tmp_graph.dot')
    with open(graph_path, 'w') as f: f.write(dot_graph)
    try:
        subprocess.run(['dot', graph_path, '-T', 'png', '-o', to_file], check=True)
    except FileNotFoundError:                     # 修复：没装 Graphviz 时报友好错误
        raise RuntimeError('需要安装 graphviz（https://graphviz.org/）才能渲染图片，'
                           '但 DOT 文本仍可通过 get_dot_graph 获取。')
```

本项目修复：叶子节点保护（原实现叶子直接崩）、os.makedirs、subprocess 列表参数
（原用 shell 字符串，Windows 路径带空格时失败）、Graphviz 缺失的友好提示。

`verbose=True` 时变量节点附带 shape 与 dtype，一眼看出数据流维度变化。

## 11.5 动手实验：画一张计算图

```python
import numpy as np
import eustoma
from eustoma import Variable
import eustoma.functions as F
from eustoma.utils import get_dot_graph, plot_dot_graph

x = Variable(np.random.randn(1, 10), name='x')
y = F.tanh(F.matmul(x, Variable(np.random.randn(10, 3), name='W')))
y.name = 'y'

print(get_dot_graph(y, verbose=False))    # 直接打印 DOT 文本
plot_dot_graph(y, verbose=True, to_file='tanh_graph.png')   # 需要 Graphviz
```

examples/ex08_dot_graph.py 是完整示例。

## 11.6 易错点

- load_weights 前必须前向过一次（惰性初始化），否则参数是 None，`obj.__dict__[leaf].data` 崩
- save_weights 内部自动 to('cpu')，但**不会**把模型留在 GPU 的参数搬回来——GPU 训练后注意状态
- 键名与模型结构强绑定：改了层命名（如 l0→conv0）旧权重就加载不上
- get_dot_graph 对「无 creator 的叶子」输出已有保护，但对巨大图会很长——小网络再用

## 本章小结

- 权重持久化 = 路径键名 + npz；保存/加载是树与扁平字典的互逆转换
- 计算图导出 DOT：从输出沿 creator 反向 DFS，变量橙圆、函数蓝框
- 往返测试模板：快照 → 破坏 → 加载 → 逐参数比对

下一章：[12 练习与扩展](12_exercises.md)
