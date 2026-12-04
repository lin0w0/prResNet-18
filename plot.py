"""从 history.csv 重画损失和准确率曲线。运行 python plot.py --history 文件路径。"""

import argparse
import csv
from pathlib import Path

from run_paths import latest_file
from settings import DEFAULT_CONFIG, load_settings
import matplotlib
import matplotlib.pyplot as plt


def plot_curves(history_path):
    """绘制每轮训练与验证的损失和准确率。"""
    matplotlib.use('Agg')
    history_path = Path(history_path)
    with history_path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError('日志中还没有训练指标')

    x_values = [int(row['epoch']) for row in rows]
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, key, val_key, ylabel in zip(axes, ['train_loss', 'train_acc'], ['val_loss', 'val_acc'], ['损失', 'Top-1 准确率 (%)']):
        axis.plot(x_values, [float(row[key]) for row in rows], label='训练', marker='.')
        axis.plot(x_values, [float(row[val_key]) for row in rows], label='验证', color='darkorange', marker='.')
        axis.set_xlabel('Epoch')
        axis.set_ylabel(ylabel)
        axis.legend()
        axis.grid(alpha=0.3)
    fig.tight_layout()
    path = history_path.with_name('loss_acc_curves.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'曲线已保存到 {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='查找实验使用的 YAML 配置')
    parser.add_argument('--dataset', help='覆盖查找实验的数据集类型')
    parser.add_argument('--output', type=Path, help='与训练时相同的实验输出根目录')
    parser.add_argument('--data-root', type=Path, help='与训练时相同的数据集根目录')
    parser.add_argument('--history', type=Path, help='训练生成的 history.csv')
    args = parser.parse_args()
    path = args.history
    if path is None:
        try:
            settings = load_settings(args.config)
            dataset = args.dataset or settings['dataset']['name']
            root = args.data_root or settings['dataset']['root']
            path = latest_file('history.csv', dataset, root, args.output or settings['output']['root'])
        except ValueError as error:
            parser.error(str(error))
    plot_curves(path)


if __name__ == '__main__':
    main()
