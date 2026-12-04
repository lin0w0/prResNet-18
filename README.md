# prResNet-18

## Jia 等人（2021）的同济掌纹实验

在项目根目录手动启动本项目的 ResNet-18 训练。数据清单缺失时先运行 `python genText.py`。

```powershell
D:/code/envs/prResNet/python.exe train.py
```

直接运行 `python train.py` 会在本模型、本数据集和输出目录中查找配置相同的最近断点。未完成的实验从已保存轮次的下一轮继续；续训输出写入新的时间目录。没有匹配断点或最近的匹配实验已经完成时，从第 1 轮开始。使用 `python train.py --fresh` 可主动重新训练，使用 `--resume` 可指定断点。

训练参数集中在项目根目录的 `config.yaml`。默认配置如下。Session 1 的 6000 张图全部用于训练，每轮在 Session 2 的全部 6000 张图上验证。两组均包含 600 只手掌，每只 10 张。验证使用确定性预处理。模型使用三通道 ImageNet 预训练权重，全网络以 Adam 微调，初始学习率为 5e-5，批量为 4，使用普通交叉熵和 FP32。训练时随机水平翻转。最后一轮的验证汇总输出单张 Top-1、Top-5 和同一只手掌 10 张图的平均概率识别率。

本实现按 **500 个完整 epoch** 解释论文的 500 iterations，每 100 轮把学习率乘 0.1。224×224 双线性缩放、翻转概率 0.5、ImageNet 归一化和种子 9527 是本地实现选择。[论文第 5 节与表 8](https://doi.org/10.1007/s11633-020-1257-9)

同济实验写到 `checkpoints/runs/resnet18/tongji/epoch-<时间>/`。目录中保存配置、逐轮 CSV、损失与准确率曲线、最终权重和验证结果 `validation.json`。每轮记录 `val_loss` 和 `val_acc`（百分比），画图时与训练曲线叠加。每轮验证结束后原子更新一份 `resume.pth`。看到当轮断点已保存的提示后可按 Ctrl+C 停止。恢复时从最近成功保存轮次的下一轮开始，中途停止的轮次重新训练。用于评估的权重按未舍入的单张验证 Top-1 与 `output.min_val_acc`（默认 90.0）比较。达标权重中准确率最高者保存为 `best_model.pth`，同分取验证损失较低者。每逢 `save_every` 的整倍数且当轮达标时另存周期归档，成功写入新断点后只保留本次目录最近 `keep_archives` 份（默认 3）。最后一轮达标才保存 `last_model.pth`，训练日志、曲线及最终验证汇总正常生成。续训新建实验目录并继承断点。请从同一数据划分的断点续训。论文将 Session 2 用作测试集，本项目用它逐轮选模，最佳准确率应报告为跨 Session 验证结果。

```powershell
python train.py --resume "实际实验目录/resume.pth"
python test.py
python plot.py
```

`test.py` 自动选择最近一次已完成实验的最终权重，若最终轮未达标则使用该实验的最佳权重，`plot.py` 自动选择最近一次 epoch 日志。

## 训练配置

修改 `config.yaml` 后运行 `python train.py`。在 `dataset` 中选择数据集，在 `training` 中设置轮数、批量、学习率、衰减间隔和系数、预训练开关与种子，在 `output` 中设置保存根目录和归档间隔。YAML 中的相对路径以配置文件所在目录为准。读取 YAML 依赖 PyYAML，可用 `python -m pip install PyYAML` 安装。

另存配置后可运行 `python train.py --config "另一份配置.yaml"`。显式命令行参数优先。每次实验的 `config.yaml` 记下实际生效的参数，`config.json` 另外记录类别顺序和数据划分。续训时保存门槛取当前 YAML 的值，单独调整门槛仍可自动匹配断点。训练参数、权重与优化器从断点恢复，直接运行 `python train.py --resume "实际实验目录/resume.pth"`。画图和评估默认按 YAML 查找实验，也支持 `--config`。

## 提速与磁盘占用

`dataset.cache_mib` 指定内置数据集缩放后灰度像素的总内存预算，训练集和验证集各分一半，默认 640 MiB。首次取样建立内存缓存，后续取样仍重新随机翻转，超过预算的样本直接读图。设为 0 可关闭。缓存随进程退出释放。

`output.compact_archives` 默认为 true，在支持的 Windows 文件系统上对定期归档使用 LZX 无损压缩。同轮归档、最佳或最终权重在可用时共享硬链接，其他文件系统可回退到普通副本。所有文件仍为标准 PyTorch 格式；`resume.pth` 可以单独复制后恢复，当前轮同时为最佳轮时断点只写一份模型张量。其他轮次的独立最佳权重仍随断点保存。原子替换期间需要临时写入空间。

## 实验保存路径

其他目录数据集使用 `checkpoints/runs/resnet18/folder/<数据目录名>-<路径摘要>/epoch-<时间>/`。同名数据集位于不同位置时各自保存。每次训练和续训都会新建时间目录，同一次实验的权重、断点、日志、曲线和验证结果放在一起。`--output` 可以指定公共输出根目录，其下仍按模型和数据集划分。

```powershell
python train.py --dataset folder --data-root "D:/datasets/MyPalm" --output "D:/experiments"
python plot.py --dataset folder --data-root "D:/datasets/MyPalm" --output "D:/experiments"
python test.py --dataset folder --data-root "D:/datasets/MyPalm" --output "D:/experiments"
```

直接指定 `--history` 或 `--checkpoint` 可打开指定实验的文件。

## 接入其他掌纹数据集

默认运行 `python train.py` 使用同济数据。新数据可按 `train/类别名/图片` 和 `val/类别名/图片` 摆放在同一个根目录，两个子集的类别名须一致。下面的命令会为该数据集创建独立实验目录，并按实际类别数创建分类层。

```powershell
python train.py --dataset folder --data-root "D:/datasets/MyPalm"
python train.py --resume "实际实验目录/resume.pth"
python test.py --checkpoint "实际实验目录/best_model.pth"
```

`data_sources.py` 管理划分和类别顺序，`dataset.py` 管理图像读取和预处理，`model.py` 定义网络，`metrics.py` 汇总识别率。目录数据集默认使用与同济相同的三通道灰度预处理。权重记录数据集类型、路径和类别顺序，数据搬迁后可给 `test.py` 传入 `--data-root`。

对于其他清单格式，在 `data_sources.py` 增加加载函数并登记到 `DATASETS`。函数接受数据根目录，返回 `DatasetSplits(train, val, classes, train_split, val_split)`。两个子集返回图像张量和从零开始的类别编号，`classes[i]` 对应标签 i。仅在验证协议规定每类固定张数做概率融合时填写 `images_per_id`。
