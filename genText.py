"""生成数据集的 txt 文件，每行是 "图片路径 标签"。

直接运行：
    python genText.py

会在仓库根目录生成 train.txt 和 test.txt，供 dataset.py 读取。
"""

import os

# ==================== 数据路径 ====================
DATA_ROOT = 'data/Tongji/ROI'
TRAIN_DIR = os.path.join(DATA_ROOT, 'session1')
TEST_DIR = os.path.join(DATA_ROOT, 'session2')

TRAIN_TXT = 'train.txt'
TEST_TXT = 'test.txt'

IMAGES_PER_ID = 10          # 每个人有 10 张图片


def write_txt(image_dir, txt):
    """把一个 session 文件夹下的所有图片写进 txt。"""
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f'找不到文件夹: {image_dir}')

    names = sorted(name for name in os.listdir(image_dir) if name.endswith('.bmp'))
    with open(txt, 'w') as f:
        for name in names:
            # 文件名是 00001.bmp ~ 06000.bmp，第 n 张图的标签是 (n - 1) // 10
            file_id = int(os.path.splitext(name)[0])
            label = (file_id - 1) // IMAGES_PER_ID
            # 统一写成正斜杠，Linux 和 Windows 上都能直接读
            path = os.path.join(image_dir, name).replace('\\', '/')
            f.write(f'{path} {label}\n')

    print(f'{txt}: {len(names)} 行')


def main():
    write_txt(TRAIN_DIR, TRAIN_TXT)
    write_txt(TEST_DIR, TEST_TXT)


if __name__ == '__main__':
    main()
