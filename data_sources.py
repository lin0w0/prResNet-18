"""复现训练的数据集入口。新增数据集时，在 DATASETS 中登记对应的加载函数。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from dataset import get_image_transform, make_session_dataset


@dataclass
class DatasetSplits:
    """classes 的顺序对应分类层的输出编号，标签从 0 开始。"""
    train: Dataset
    val: Dataset
    classes: list
    train_split: str
    val_split: str
    images_per_id: Optional[int] = None


def load_tongji(root=None):
    """清单和相对图像路径均以项目根目录为基准。"""
    train = make_session_dataset(1, root)
    val = make_session_dataset(2, root)
    return DatasetSplits(train, val, list(range(600)), 'session1_all', 'session2_all', 10)


def load_folder(root):
    """读取 train/类别名 和 val/类别名，共用同一套标签编号。"""
    if root is None:
        raise ValueError('目录数据集需要通过 --data-root 指定根目录')
    root = Path(root)
    train = ImageFolder(root / 'train', transform=get_image_transform(True))
    val = ImageFolder(root / 'val', transform=get_image_transform(False))
    if train.class_to_idx != val.class_to_idx:
        raise ValueError('train 和 val 的类别子目录必须一致')
    return DatasetSplits(train, val, train.classes, 'train', 'val')


DATASETS = {'tongji': load_tongji, 'folder': load_folder}
