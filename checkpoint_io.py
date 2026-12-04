"""以标准 PyTorch 格式原子保存权重，同轮文件可共享磁盘空间。"""

import os
import shutil
import subprocess
import warnings
from pathlib import Path

import torch


def atomic_save(state, path, compact=False):
    temporary = path.with_suffix('.tmp')
    try:
        torch.save(state, temporary)
        if compact and os.name == 'nt' and temporary.stat().st_size >= 65536:
            # 归档使用文件系统透明压缩，普通 torch.load 仍可直接读取。
            program = Path(os.environ['SystemRoot']) / 'System32' / 'compact.exe'
            try:
                subprocess.run([str(program), '/C', '/EXE:LZX', str(temporary.resolve())],
                               check=True, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            except (OSError, subprocess.CalledProcessError):
                warnings.warn('当前目录无法使用 Windows 透明压缩，权重按普通文件保存。')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def link_weights(source, target):
    """先建立新链接再替换旧名称，后续覆盖最佳模型不会改变已归档的文件。"""
    temporary = target.with_suffix('.linktmp')
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
