"""分类模型在验证集上的单张识别率和可选的同一手掌多图融合识别率。"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.inference_mode()
def evaluate(model, dataset, device, images_per_id=None):
    """按图像数汇总准确率，类别数从模型输出读取。"""
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    correct = top_correct = total = 0
    prob_sums = counts = None
    for images, labels in tqdm(loader, desc='评估', leave=False):
        logits = model(images.to(device)).float().cpu()
        classes = logits.size(1)
        k = min(5, classes)
        correct += (logits.argmax(1) == labels).sum().item()
        top_correct += (logits.topk(k).indices == labels[:, None]).any(1).sum().item()
        total += labels.size(0)
        if images_per_id:
            if prob_sums is None:
                prob_sums = torch.zeros(classes, classes)
                counts = torch.zeros(classes, dtype=torch.long)
            prob_sums.index_add_(0, labels, logits.softmax(dim=1))
            counts.index_add_(0, labels, torch.ones_like(labels))

    if total == 0:
        raise ValueError('评估数据集为空')
    result = dict(correct=correct, total=total, top1_pct=100 * correct / total)
    result[f'top{k}_pct'] = 100 * top_correct / total
    print(f"单张图片 Top-1 {result['top1_pct']:.2f}%（{correct}/{total}），"
          f"Top-{k} {100 * top_correct / total:.2f}%")
    if counts is not None:
        group_labels = (counts == images_per_id).nonzero(as_tuple=True)[0]
        if len(group_labels):
            scores = prob_sums[group_labels] / images_per_id
            hits = scores.argmax(1) == group_labels
            top_hits = (scores.topk(k).indices == group_labels[:, None]).any(1)
            result['group_top1_pct'] = 100 * hits.sum().item() / len(group_labels)
            result[f'group_top{k}_pct'] = 100 * top_hits.sum().item() / len(group_labels)
            print(f"每只手掌 {images_per_id} 张图平均 Top-1 {result['group_top1_pct']:.2f}%，"
                  f"Top-{k} {result[f'group_top{k}_pct']:.2f}%")
    return result
