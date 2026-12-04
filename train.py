"""按 Jia 等人（2021）的设置训练 ResNet-18 做同济掌纹分类。

Session 1 全部用于训练，每轮在完整的 Session 2 上验证并选择最佳模型。
在项目根目录运行 python train.py。断点续训使用 python train.py --resume 断点路径。
"""

import argparse
import csv
import json
from pathlib import Path

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from checkpoint_io import atomic_save, link_weights
from data_sources import DATASETS
from dataset import CachedPalmImages
from model import build_resnet18
from plot import plot_curves
from run_paths import create_run, dataset_path
from settings import DEFAULT_CONFIG, load_settings
from metrics import evaluate

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_one_epoch(model, loader, optimizer, criterion, epoch, total_epochs):
    """训练一个完整轮次，按样本数汇总损失和准确率。"""
    model.train()
    total_loss = 0.0
    correct = count = 0
    for images, labels in tqdm(loader, desc=f'Epoch {epoch}/{total_epochs}', leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, 100 * correct / count, count


@torch.inference_mode()
def validate(model, loader, criterion):
    """按图像数汇总验证交叉熵与单张 Top-1 百分比。"""
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        labels = labels.to(DEVICE)
        outputs = model(images.to(DEVICE))
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, 100 * correct / count


def save_resume(path, model, optimizer, loader, steps, config, history, best):
    """写完临时文件再替换，避免训练中断时损坏上一次断点。"""
    state = dict(config=config, steps=steps, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), history=history, best=best,
                 shuffle_rng=loader.generator.get_state(), cpu_rng=torch.get_rng_state())
    if best is not None and best['epoch'] == history[-1][0]:
        # 同一轮的最佳和当前权重共享序列化存储，断点仍可单文件携带。
        state['best'] = dict(best, model=state['model'])
    if DEVICE.type == 'cuda':
        state['cuda_rng'] = torch.cuda.get_rng_state()
    atomic_save(state, path)


def run_training(iterations=None, output=None, resume=None, dataset=None, data_root=None,
                 config_path=DEFAULT_CONFIG):
    state = torch.load(resume, map_location='cpu', weights_only=True) if resume else None
    saved_config = state['config'] if state else {}
    if state is None:
        settings = load_settings(config_path)
    elif 'settings' in saved_config:
        # 训练参数由断点恢复，单独读取本次保存权重的门槛。
        settings = saved_config['settings']
    else:
        # 已有完整轮次断点使用原先记录的参数和当时固定的归档、衰减设置。
        steps_per_epoch = saved_config['optimizer_steps'] // saved_config['iterations']
        settings = dict(
            dataset=dict(name=saved_config['dataset'], root=saved_config['data_root']),
            training=dict(epochs=saved_config['iterations'], batch_size=saved_config['batch_size'],
                          learning_rate=saved_config['lr'], seed=saved_config['seed'], pretrained=True,
                          lr_decay_every=saved_config['decay_steps'] // steps_per_epoch, lr_decay_factor=0.1),
            output=dict(root=None, save_every=10),
        )
    training = settings['training']
    if iterations is not None:
        training['epochs'] = iterations
    iterations = training['epochs']
    dataset = dataset or settings['dataset']['name']
    data_root = data_root if data_root is not None else settings['dataset']['root']
    data_root = str(Path(data_root).resolve()) if data_root is not None else None
    if dataset not in DATASETS:
        raise ValueError(f'未知数据集 {dataset}，可选 {", ".join(DATASETS)}')
    settings['dataset'].update(name=dataset, root=data_root)
    cache_mib = settings['dataset'].setdefault('cache_mib', 640)
    if state is not None and Path(config_path).is_file():
        settings['output']['min_val_acc'] = load_settings(config_path)['output']['min_val_acc']
    threshold = settings['output'].setdefault('min_val_acc', 90.0)
    keep_archives = settings['output'].setdefault('keep_archives', 3)
    compact = settings['output'].setdefault('compact_archives', True)
    output = output if output is not None else settings['output']['root']
    seed = training['seed']
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    # ---- 准备数据集和模型 ----
    splits = DATASETS[dataset](data_root)
    train_set, val_set = splits.train, splits.val
    if cache_mib and dataset in ('tongji', 'folder'):
        # 两个子集平分总缓存预算，超出容量的样本沿用原读取路径。
        capacity = cache_mib * 1024**2 // (2 * 224 * 224)
        train_set = CachedPalmImages(train_set, True, capacity)
        val_set = CachedPalmImages(val_set, False, capacity)
    num_classes = len(splits.classes)
    if state and saved_config.get('validation_split') != splits.val_split:
        raise ValueError('断点的验证集划分与本次实验不同。新划分请从头启动训练。')
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False,
                            generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(train_set, batch_size=training['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = build_resnet18(num_classes, pretrained=resume is None and training['pretrained']).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=training['learning_rate'], foreach=False)
    criterion = nn.CrossEntropyLoss()

    # ---- 计算更新次数，记录本次实验的实际配置 ----
    target_steps = iterations * len(loader)
    decay_steps = training['lr_decay_every'] * len(loader)
    config = dict(model='resnet18', iteration_unit='epoch', iterations=iterations,
                  optimizer_steps=target_steps, lr=training['learning_rate'], decay_steps=decay_steps,
                  batch_size=training['batch_size'], seed=seed, input_size=224, normalization='ImageNet',
                  flip_probability=0.5, precision='float32', optimizer='Adam', device=str(DEVICE),
                  num_classes=num_classes, doi='10.1007/s11633-020-1257-9')
    config.update(dataset=dataset, data_root=data_root, classes=splits.classes,
                  training_split=splits.train_split, validation_split=splits.val_split)
    steps, history, best = 0, [], None
    if state is not None:
        if {k: v for k, v in saved_config.items() if k != 'settings'} != config:
            raise ValueError('断点中的模型和训练配置必须与当前设置一致')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        loader.generator.set_state(state['shuffle_rng'])
        torch.set_rng_state(state['cpu_rng'])
        if DEVICE.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
        steps, history = state['steps'], state['history']
        completed_epoch = history[-1][0]
        print(f'已恢复第 {completed_epoch} 轮的训练状态。', flush=True)
        best = state['best']
        if best is not None and not best['val_acc'] >= threshold:
            best = None
        if best is None and history[-1][7] >= threshold:
            # 降低门槛后可从现有断点开始记录最佳权重。
            best = dict(model=state['model'], num_classes=num_classes, config=config,
                        epoch=completed_epoch, val_loss=history[-1][6], val_acc=history[-1][7])
        del state

    run_dir = create_run(output, dataset, data_root, resume)
    group = dataset_path(dataset, data_root)
    settings['output']['root'] = str(run_dir.parent.parents[len(group.parts) - 1])
    config['settings'] = settings
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True),
                                         encoding='utf-8')
    if resume and history:
        save_resume(run_dir / 'resume.pth', model, optimizer, loader, steps, config, history, best)
    if best is not None:
        atomic_save(best, run_dir / 'best_model.pth')
    metadata = dict(config, start_step=steps, resumed_from=str(resume) if resume else None)
    (run_dir / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'设备 {DEVICE} | {dataset} | 训练 {len(train_set)} 张 | 验证 {len(val_set)} 张 | 输出 {run_dir}',
          flush=True)

    # ---- 开始训练，每轮写入指标 ----
    archives = []
    history_path = run_dir / 'history.csv'
    with history_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['epoch', 'optimizer_step', 'samples_seen', 'lr', 'train_loss', 'train_acc',
                         'val_loss', 'val_acc'])
        writer.writerows(history)
        for epoch in range(steps // len(loader) + 1, iterations + 1):
            lr = optimizer.param_groups[0]['lr']
            loss, acc, count = train_one_epoch(model, loader, optimizer, criterion, epoch, iterations)
            steps += len(loader)
            if epoch % training['lr_decay_every'] == 0:
                for group in optimizer.param_groups:
                    group['lr'] *= training['lr_decay_factor']
            val_loss, val_acc = validate(model, val_loader, criterion)
            samples_seen = (history[-1][2] if history else 0) + count
            row = [epoch, steps, samples_seen, lr, loss, acc, val_loss, val_acc]
            history.append(row)
            writer.writerow(row)
            file.flush()
            print(f'Epoch {epoch}/{iterations} | 步数 {steps} | 初始 lr={lr:.2g} | '
                  f'训练损失 {loss:.4f} | 准确率 {acc:.2f}%', flush=True)
            print(f'验证损失 {val_loss:.4f} | 验证准确率 {val_acc:.2f}%', flush=True)
            eligible = val_acc >= threshold
            is_archive = eligible and epoch % settings['output']['save_every'] == 0
            archive = run_dir / f'model_epoch_{epoch:03d}.pth'
            if eligible:
                weights = dict(model=model.state_dict(), num_classes=num_classes, config=config,
                               epoch=epoch, val_loss=val_loss, val_acc=val_acc)
                if is_archive:
                    atomic_save(weights, archive, compact=compact)
                if best is None or (val_acc, -val_loss) > (best['val_acc'], -best['val_loss']):
                    # 保存独立副本，让后续训练和跨目录续训都能保留历史最佳权重。
                    best = dict(weights, model={k: v.detach().to('cpu', copy=True)
                                                for k, v in weights['model'].items()})
                    if is_archive:
                        link_weights(archive, run_dir / 'best_model.pth')
                    else:
                        atomic_save(best, run_dir / 'best_model.pth')
            save_resume(run_dir / 'resume.pth', model, optimizer, loader, steps, config, history, best)
            print(f'第 {epoch} 轮续训断点已保存，可以安全停止训练。', flush=True)
            if is_archive:
                # 新断点提交成功后才清理本次运行亲自创建的周期归档。
                archives.append(archive)
                if len(archives) > keep_archives:
                    archives.pop(0).unlink()


    # ---- 保存最后一轮权重，并汇总其在验证集上的识别率 ----
    if history[-1][7] >= threshold:
        final = dict(model=model.state_dict(), num_classes=num_classes, config=config,
                     epoch=history[-1][0], val_loss=history[-1][6],
                     val_acc=history[-1][7])
        archive = run_dir / f"model_epoch_{final['epoch']:03d}.pth"
        last_path = run_dir / 'last_model.pth'
        if archive.is_file():
            link_weights(archive, last_path)
        elif best is not None and best['epoch'] == final['epoch']:
            link_weights(run_dir / 'best_model.pth', last_path)
        else:
            atomic_save(final, last_path, compact=compact)
    result = evaluate(model, val_set, DEVICE, images_per_id=splits.images_per_id)
    (run_dir / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    plot_curves(history_path)


def find_resume(args):
    """按本次启动的实际配置查找断点，跳过尚未写出第一份断点的目录。"""
    settings = load_settings(args.config)
    if args.dataset is not None:
        settings['dataset']['name'] = args.dataset
    if args.data_root is not None:
        settings['dataset']['root'] = str(args.data_root.resolve())
    if args.iterations is not None:
        settings['training']['epochs'] = args.iterations
    if args.output is not None:
        settings['output']['root'] = str(args.output.resolve())
    dataset = settings['dataset']
    group = Path(settings['output']['root']) / dataset_path(dataset['name'], dataset['root'])
    for path in sorted(group.glob('epoch-*/resume.pth'), reverse=True):
        snapshot = path.with_name('config.yaml')
        if not snapshot.is_file():
            continue
        previous = load_settings(snapshot)
        # 只改变保存门槛时仍可接续训练，其余配置继续逐项匹配。
        previous['output']['min_val_acc'] = settings['output']['min_val_acc']
        if previous == settings:
            if path.with_name('validation.json').is_file():
                break
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='新训练的 YAML 配置文件')
    parser.add_argument('--dataset', choices=DATASETS, help='覆盖 YAML 中的数据集类型')
    parser.add_argument('--data-root', type=Path, help='数据集根目录')
    parser.add_argument('--iterations', type=int, help='完整训练轮数')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fresh', action='store_true', help='忽略已有断点，从第 1 轮开始')
    mode.add_argument('--resume', type=Path, help='从 resume.pth 恢复训练')
    parser.add_argument('--output', type=Path, help='覆盖实验输出根目录')
    args = parser.parse_args()
    if args.iterations is not None and args.iterations < 1:
        parser.error('训练次数必须为正')
    resume = args.resume
    if resume is None and not args.fresh:
        resume = find_resume(args)
    if resume is None:
        print('开始新实验，从第 1 轮训练。', flush=True)
    else:
        print(f'加载续训断点 {resume}', flush=True)
    run_training(args.iterations, args.output, resume, args.dataset, args.data_root, args.config)


if __name__ == '__main__':
    main()
