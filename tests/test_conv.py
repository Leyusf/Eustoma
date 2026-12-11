"""卷积与池化测试：im2col、conv2d、max/average pooling。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import eustoma
import eustoma.functions as F
import eustoma.functions_conv as FC
from eustoma import nn, utils
from common import run_all, gradcheck, assert_close

Var = eustoma.Variable


def test_im2col_col2im_exact_roundtrip():
    """stride >= kernel 时窗口无重叠，col2im(im2col(x)) 应精确还原 x。"""
    rng = np.random.RandomState(0)
    img = rng.randn(2, 3, 8, 8).astype(np.float64)
    # stride = kernel = 2：每个像素只属于一个窗口
    for to_matrix in (True, False):
        # 注意：im2col/col2im 是 Function，返回 Variable
        col = FC.im2col(img, kernel_size=2, stride=2, pad=0, to_matrix=to_matrix)
        back = FC.col2im(col, img.shape, kernel_size=2, stride=2, pad=0,
                         to_matrix=to_matrix)
        assert_close(back.data, img,
                     msg='im2col/col2im roundtrip to_matrix={}'.format(to_matrix))


def test_im2col_adjoint():
    """im2col 与 col2im 是伴随算子：<im2col(x), m> == <x, col2im(m)>。

    这是卷积反向传播正确性的数学基础：col2im 把输出梯度散射回
    输入空间，内积守恒保证链式法则成立。
    """
    rng = np.random.RandomState(1)
    img = rng.randn(2, 3, 7, 7).astype(np.float64)
    for to_matrix in (True, False):
        col = FC.im2col_array(img, kernel_size=3, stride=1, pad=1,
                              to_matrix=to_matrix)
        m = rng.randn(*col.shape)
        lhs = float(np.sum(col * m))
        back = FC.col2im_array(m, img.shape, kernel_size=3, stride=1, pad=1,
                               to_matrix=to_matrix)
        rhs = float(np.sum(img * back))
        assert_close(lhs, rhs, msg='adjoint to_matrix={}'.format(to_matrix))


def test_im2col_value():
    # 手工验证 im2col 第一个样本的排列
    rng = np.random.RandomState(1)
    img = rng.randn(1, 1, 4, 4).astype(np.float64)
    col = FC.im2col(img, kernel_size=2, stride=2, pad=0, to_matrix=True).data
    # 输出 (N*OH*OW, C*KH*KW) = (4, 4)
    a = img[0, 0]
    expect = np.array([
        [a[0, 0], a[0, 1], a[1, 0], a[1, 1]],
        [a[0, 2], a[0, 3], a[1, 2], a[1, 3]],
        [a[2, 0], a[2, 1], a[3, 0], a[3, 1]],
        [a[2, 2], a[2, 3], a[3, 2], a[3, 3]],
    ])
    assert_close(col, expect)


def test_conv2d_forward():
    # 单通道 1x3x3 输入、1x1x2x2 卷积核，stride=1 pad=0
    x = Var(np.array([[[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]]]))
    w = Var(np.array([[[[1., 0.], [0., -1.]]]]))
    b = Var(np.array([0.1]))
    y = FC.conv2d(x, w, b, stride=1, pad=0)
    expect = np.array([[[[1 - 5 + 0.1, 2 - 6 + 0.1], [4 - 8 + 0.1, 5 - 9 + 0.1]]]])
    assert_close(y.data, expect)


def test_conv2d_gradcheck():
    rng = np.random.RandomState(2)
    x = Var(rng.randn(1, 2, 6, 6).astype(np.float64))
    w = Var(rng.randn(3, 2, 3, 3).astype(np.float64))
    b = Var(rng.randn(3).astype(np.float64))
    gradcheck(lambda a, k, bb: F.sum(FC.conv2d(a, k, bb, stride=1, pad=1)),
              [x, w, b], eps=1e-5, atol=1e-3)


def test_conv2d_stride_pad():
    rng = np.random.RandomState(3)
    x = Var(rng.randn(2, 2, 8, 8).astype(np.float64))
    w = Var(rng.randn(4, 2, 3, 3).astype(np.float64))
    y = FC.conv2d(x, w, b=None, stride=2, pad=1)
    # 输出尺寸 = (8 + 2 - 3)//2 + 1 = 4
    assert y.shape == (2, 4, 4, 4)
    gradcheck(lambda a, k: F.sum(FC.conv2d(a, k, None, stride=2, pad=1)),
              [x, w], eps=1e-5, atol=1e-3)


def test_pooling_value_and_grad():
    x = Var(np.array([[[[1., 2., 3., 4.],
                        [5., 6., 7., 8.],
                        [9., 10., 11., 12.],
                        [13., 14., 15., 16.]]]]))
    y = FC.pooling(x, kernel_size=2, stride=2, pad=0)
    assert_close(y.data, np.array([[[[6., 8.], [14., 16.]]]]))
    y.backward()
    expect = np.array([[[[0., 0., 0., 0.],
                         [0., 1., 0., 1.],
                         [0., 0., 0., 0.],
                         [0., 1., 0., 1.]]]])
    assert_close(x.grad.data, expect)


def test_pooling_rect_kernel():
    # 非方形核 (2, 3)：KH=2, KW=3
    rng = np.random.RandomState(4)
    x = Var(rng.randn(1, 1, 6, 9).astype(np.float64))
    y = FC.pooling(x, kernel_size=(2, 3), stride=(2, 3), pad=0)
    assert y.shape == (1, 1, 3, 3)
    y.backward()
    assert x.grad.shape == (1, 1, 6, 9)
    assert_close(np.sum(x.grad.data), 9.0, msg='max pooling 梯度元素数 = 输出元素数')


def test_average_pooling_square():
    rng = np.random.RandomState(5)
    x = Var(rng.randn(1, 2, 6, 6).astype(np.float64))
    gradcheck(lambda a: F.sum(FC.average_pooling(a, kernel_size=2, stride=2, pad=0)),
              [x], eps=1e-5, atol=1e-3)


def test_average_pooling_rect_kernel():
    # 修复点：非方形核 (2, 3) 之前会因 KW/KH 错位而越界
    rng = np.random.RandomState(6)
    x = Var(rng.randn(1, 1, 4, 6).astype(np.float64))
    y = FC.average_pooling(x, kernel_size=(2, 3), stride=(2, 3), pad=0)
    assert y.shape == (1, 1, 2, 2)
    y.backward()
    assert x.grad.shape == (1, 1, 4, 6)
    gradcheck(lambda a: F.sum(FC.average_pooling(a, kernel_size=(2, 3), stride=(2, 3), pad=0)),
              [x], eps=1e-5, atol=1e-3)


def test_deconv_output_size():
    y = utils.get_deconv_outsize(4, 3, 2, 1)
    assert y == 2 * (4 - 1) + 3 - 2 * 1


def test_conv_layer_nn():
    rng = np.random.RandomState(7)
    x = Var(rng.randn(2, 3, 8, 8).astype(np.float32))
    layer = nn.Conv2d(out_channels=5, kernel_size=3, stride=1, pad=1, in_channels=3)
    y = layer(x)
    assert y.shape == (2, 5, 8, 8)
    # W 形状 (OC, IC, KH, KW)
    assert layer.W.shape == (5, 3, 3, 3)


if __name__ == '__main__':
    import sys
    sys.exit(run_all(sys.modules[__name__]))
