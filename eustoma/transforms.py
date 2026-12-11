import numpy as np

try:
    import Image
except ImportError:
    from PIL import Image

from eustoma.utils import pair

# Pillow 9.1 起引入 Image.Resampling 枚举；Pillow 10 移除了 Image.BILINEAR
# 等模块级常量。这里统一取 BILINEAR 数值，兼容新旧版本。
if hasattr(Image, 'Resampling'):
    _BILINEAR = Image.Resampling.BILINEAR
else:
    _BILINEAR = Image.BILINEAR

class Compose:
    '''
    一系列的transforms
    '''
    def __init__(self, transforms=None):
        self.transforms = transforms
    
    def __call__(self, img):
        if not self.transforms:
            return img
        for t in self.transforms:
            img = t(img)
        return img

class Convert:
    '''
    图片颜色模式转换
    '''
    def __init__(self, mode="RGB"):
        self.mode = mode
    
    def __call__(self, img):
        if self.mode == 'BGR':
            img = img.convert('RGB')
            r, g, b = img.split()
            img = Image.merge('RGB', (b, g, r))
            return img
        return img.convert(self.mode)


class Resize:
    '''
    改变图片大小
    '''
    def __init__(self, size, mode=_BILINEAR):
        self.size = pair(size)
        self.mode = mode

    def __call__(self, img):
        return img.resize(self.size, self.mode)


class CenterCrop:
    '''
    中心裁剪
    '''
    def __init__(self, size):
        self.size = pair(size)
    
    def __call__(self, img):
        W, H = img.size
        OW, OH = self.size
        left = (W - OW) // 2
        right = W - (left + (W - OW) % 2)
        up = (H - OH) // 2
        bottom = H - (up + (H - OH) % 2)
        return img.crop((left, up, right, bottom))
        

class ToArray:
    '''
    转换PIL图片转换成numpy array
    '''
    def __init__(self, dtype=np.float32):
        self.dtype = dtype
    
    def __call__(self, img):
        if isinstance(img, np.ndarray):
            return img
        if isinstance(img, Image.Image):
            img = np.asarray(img)
            if img.ndim == 2:
                # 灰度图 (H, W) -> 增加通道轴 (1, H, W)
                img = img[np.newaxis, :, :]
            else:
                img = img.transpose(2, 0, 1)  # (H, W, C) -> (C, H, W)
            img = img.astype(self.dtype)
            return img
        else:
            raise TypeError('ToArray 只接受 PIL.Image 或 numpy.ndarray，'
                            '实际类型：{}'.format(type(img)))


class ToPIL:
    def __call__(self, array):
        data = array.transpose(1, 2, 0)
        return Image.fromarray(data)


class RandomHorizontalFlip:
    '''
    以概率 p 对图片做水平翻转（数据增强）
    '''
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        return img


class Normalize:
    def __init__(self, mean=0, std=1):
        self.mean = mean
        self.std = std
    
    def __call__(self, array):
        mean, std = self.mean, self.std
        
        if not np.isscalar(mean):
            # 逐通道归一化：mean 长度 = 通道数，reshape 成 (C, 1, 1, ...) 广播
            mshape = [1] * array.ndim
            mshape[0] = len(mean)
            mean = np.array(mean, dtype=array.dtype).reshape(*mshape)
        if not np.isscalar(std):
            rshape = [1] * array.ndim
            rshape[0] = len(std)
            std = np.array(std, dtype=array.dtype).reshape(*rshape)
        return (array - mean) / std


class Flatten:
    '''
    展平数组
    '''
    def __call__(self, array):
        return array.flatten()


class AsType:
    def __init__(self, dtype=np.float32):
        self.dtype = dtype
    
    def __call__(self, array):
        return array.astype(self.dtype)

ToFloat = AsType


class ToInt(AsType):
    def __init__(self, dtype=np.int32):
        self.dtype = dtype
    