"""读取实验配置，并解析相对于配置文件的路径。"""

import math
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).with_name('config.yaml')


def load_settings(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    with path.open(encoding='utf-8') as file:
        settings = yaml.safe_load(file)
    if isinstance(settings, dict):
        if isinstance(settings.get('dataset'), dict):
            settings['dataset'].setdefault('cache_mib', 640)
        if isinstance(settings.get('output'), dict):
            settings['output'].setdefault('compact_archives', True)
            settings['output'].setdefault('min_val_acc', 90.0)
            settings['output'].setdefault('keep_archives', 3)
    fields = {
        'dataset': {'name', 'root', 'cache_mib'},
        'training': {'epochs', 'batch_size', 'learning_rate', 'lr_decay_every',
                     'lr_decay_factor', 'pretrained', 'seed'},
        'output': {'root', 'save_every', 'compact_archives', 'min_val_acc', 'keep_archives'},
    }
    if not isinstance(settings, dict) or settings.keys() != fields.keys():
        raise ValueError(f'{path} 需要 dataset、training、output 三个配置段')
    for section, keys in fields.items():
        values = settings[section]
        if not isinstance(values, dict) or values.keys() != keys:
            raise ValueError(f'{section} 配置项应为 {", ".join(sorted(keys))}')

    threshold = settings['output']['min_val_acc']
    if type(threshold) not in (float, int) or not 0 <= threshold <= 100:
        raise ValueError('min_val_acc 必须是 0 到 100 之间的百分数')
    keep = settings['output']['keep_archives']
    if type(keep) is not int or keep < 1:
        raise ValueError('keep_archives 必须为正整数')
    cache = settings['dataset']['cache_mib']
    if type(cache) is not int or cache < 0:
        raise ValueError('cache_mib 必须是非负整数')
    if type(settings['output']['compact_archives']) is not bool:
        raise ValueError('compact_archives 应填写 true 或 false')
    training = settings['training']
    for key in ('epochs', 'batch_size', 'lr_decay_every', 'seed', 'save_every'):
        value = settings['output'][key] if key == 'save_every' else training[key]
        minimum = 0 if key == 'seed' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key} 必须为大于等于 {minimum} 的整数')
    for key in ('learning_rate', 'lr_decay_factor'):
        try:
            value = float(training[key])
        except (ValueError, TypeError) as error:
            raise ValueError(f'{key} 必须为数值') from error
        if isinstance(training[key], bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} 必须为有限正数')
        training[key] = value
    if training['lr_decay_factor'] > 1:
        raise ValueError('lr_decay_factor 不能大于 1')
    if type(training['pretrained']) is not bool:
        raise ValueError('pretrained 应填写 true 或 false')
    if not isinstance(settings['dataset']['name'], str):
        raise ValueError('dataset.name 应填写数据集名称')

    for section in ('dataset', 'output'):
        root = settings[section]['root']
        if section == 'dataset' and root is None:
            continue
        if not isinstance(root, str) or not root.strip():
            raise ValueError(f'{section}.root 应填写目录路径')
        settings[section]['root'] = str((path.parent / root).resolve())
    return settings
