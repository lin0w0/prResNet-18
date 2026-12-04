"""评估 ResNet-18 在 session2 上的单张识别率和每只手掌 10 张图的融合识别率。

运行 python test.py 评估最近完成的完整轮次实验。新协议使用 Session 2 作为验证集。也可用 --checkpoint 指定权重。
"""

import argparse
from pathlib import Path

from run_paths import latest_file
from settings import DEFAULT_CONFIG, load_settings

import torch

from data_sources import DATASETS
from dataset import make_session_dataset
from metrics import evaluate
from model import build_resnet18

# ==================== 测试参数 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='覆盖权重记录的数据集根目录')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='查找实验使用的 YAML 配置')
    parser.add_argument('--dataset', help='覆盖查找实验的数据集类型')
    parser.add_argument('--output', type=Path, help='与训练时相同的实验输出根目录')
    parser.add_argument('--checkpoint', type=Path, help='指定 last_model.pth 路径')
    args = parser.parse_args()
    path = args.checkpoint
    if path is None:
        try:
            settings = load_settings(args.config)
            dataset = args.dataset or settings['dataset']['name']
            root = args.data_root or settings['dataset']['root']
            summary = latest_file('validation.json', dataset, root, args.output or settings['output']['root'])
            path = summary.with_name('last_model.pth')
            if not path.is_file():
                path = summary.with_name('best_model.pth')
            if not path.is_file():
                parser.error(f'{summary.parent} 的验证准确率未达保存门槛，没有可评估的权重')
        except ValueError as error:
            parser.error(str(error))
    print(f'加载权重 {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = build_resnet18(checkpoint['num_classes'], pretrained=False)
    model.load_state_dict(checkpoint['model'])
    config = checkpoint['config']
    del checkpoint
    root = args.data_root or config['data_root']
    if config['dataset'] == 'tongji':
        dataset = make_session_dataset(2, root)
        images_per_id = 10
    else:
        splits = DATASETS[config['dataset']](root)
        if config['classes'] != splits.classes:
            raise ValueError('评估数据集的类别顺序与保存的权重不同')
        dataset, images_per_id = splits.val, splits.images_per_id
    evaluate(model.to(DEVICE), dataset, DEVICE, images_per_id=images_per_id)


if __name__ == '__main__':
    main()
