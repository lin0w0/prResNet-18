"""训练、画图与评估共用的实验目录规则。"""

import hashlib
import os
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
MODEL = 'resnet18'
SAVE_DIR = PROJECT / 'checkpoints' / 'runs'


def dataset_path(dataset, data_root):
    """路径摘要区分不同位置的同名数据集。"""
    if not dataset or not all(c.isalnum() or c in '_-' for c in dataset):
        raise ValueError('数据集名称只能包含字母、数字、下划线和连字符')
    group = Path(MODEL) / dataset
    if data_root is None:
        if dataset == 'folder':
            raise ValueError('查找目录数据集的实验需要指定 --data-root')
        return group
    root = Path(data_root).resolve()
    if dataset == 'tongji' and root == PROJECT:
        return group
    identity = os.path.normcase(str(root)).encode('utf-8')
    digest = hashlib.sha256(identity).hexdigest()[:12]
    return group / f'{root.name or "root"}-{digest}'


def create_run(output, dataset, data_root, resume=None):
    """新建独立实验目录，续训时优先沿用断点所在的输出根目录。"""
    group = dataset_path(dataset, data_root)
    if output is None and resume:
        previous = Path(resume).resolve().parent.parent
        if previous.parts[-len(group.parts):] == group.parts:
            output = previous.parents[len(group.parts) - 1]
    directory = Path(output or SAVE_DIR).resolve() / group
    run = directory / f'epoch-{datetime.now():%Y%m%d-%H%M%S-%f}'
    run.mkdir(parents=True)
    return run


def latest_file(filename, dataset, data_root, output=None):
    """在指定模型、数据集下查找完整轮次实验。"""
    group = dataset_path(dataset, data_root)
    root = Path(output or SAVE_DIR)
    files = sorted((root / group).glob(f'epoch-*/{filename}'))
    if files:
        return files[-1]

    raise ValueError(f'在 {root / group} 找不到完整轮次实验的 {filename}')
