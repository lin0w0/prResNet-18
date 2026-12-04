"""同济掌纹数据集的数据加载和预处理。"""

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PalmprintDataset(Dataset):
    """按清单中的图像路径和标签读取同济掌纹。"""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert('L')), label


class CachedPalmImages(Dataset):
    """按需缓存缩放后的灰度像素；随机翻转在每次取样时执行。"""

    def __init__(self, dataset, training, capacity):
        self.dataset = dataset
        self.resize = transforms.Resize((224, 224))
        self.transform = get_image_transform(training, resized=True)
        size = min(len(dataset), capacity)
        self.pixels = np.empty((size, 224, 224), dtype=np.uint8)
        self.ready = bytearray(size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if index >= len(self.ready):
            return self.dataset[index]
        path, label = self.dataset.samples[index]
        if not self.ready[index]:
            if isinstance(self.dataset, PalmprintDataset):
                with Image.open(path) as image:
                    gray = self.resize(image.convert('L'))
            else:
                # ImageFolder 原流程先缩放 RGB，再转灰度；逐像素灰度转换与翻转可交换。
                with self.dataset.loader(path) as image:
                    gray = self.resize(image).convert('L')
            self.pixels[index] = np.asarray(gray)
            self.ready[index] = 1
        return self.transform(Image.fromarray(self.pixels[index])), label


def get_image_transform(training, resized=False):
    """生成三通道掌纹输入，随机翻转仅用于训练。"""
    operations = [] if resized else [transforms.Resize((224, 224))]
    if training:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations.extend([
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        # 原文未给出归一化常数，采用 torchvision 的 ImageNet 预训练权重约定。
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(operations)


def make_session_dataset(session, root=None):
    """检查文件编号和标签，确保使用完整的指定采集批次。"""
    if session not in (1, 2):
        raise ValueError('采集批次必须为 1 或 2')
    training = session == 1
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    manifest = root / ('train.txt' if training else 'test.txt')
    samples = []
    with manifest.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                path, label = line.rsplit(maxsplit=1)
                samples.append(((root / path).resolve(), int(label)))
    directory = (root / 'data' / 'Tongji' / 'ROI' / f'session{session}').resolve()
    expected = {(directory / f'{i:05d}.bmp', (i - 1) // 10) for i in range(1, 6001)}
    if len(samples) != 6000 or set(samples) != expected:
        raise ValueError(f'{manifest} 与 session{session} 的 600 类、每类 10 张协议不符')
    return PalmprintDataset(samples, get_image_transform(training))
