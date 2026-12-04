"""ResNet-18 模型定义。"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes=600, pretrained=True):
    """创建三通道掌纹分类模型，按数据集类别数设置分类层。"""
    if pretrained:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = resnet18(weights=None)

    # ---- 修改全连接层，输出当前数据集的类别数 ----
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
