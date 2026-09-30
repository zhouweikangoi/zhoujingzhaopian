#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
basicsr 兼容性补丁（幂等）

pip 版 basicsr 1.4.2 的 degradations.py 使用了
`from torchvision.transforms.functional_tensor import rgb_to_grayscale`，
该模块在 torchvision>=0.17 中已移除。补丁改为标准导入路径。

用法：装完 gfpgan（会带上 basicsr）后执行一次
    python pipeline/patch_basicsr.py
"""
import sys
from pathlib import Path

TARGET = Path(sys.prefix) / "Lib" / "site-packages" / "basicsr" / "data" / "degradations.py"
OLD = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
NEW = "from torchvision.transforms.functional import rgb_to_grayscale"


def main() -> None:
    if not TARGET.exists():
        sys.exit(f"未找到 {TARGET}，请先 pip install basicsr/gfpgan")
    src = TARGET.read_text(encoding="utf-8")
    if NEW in src:
        print("已打过补丁，跳过")
        return
    if OLD not in src:
        print("未发现目标导入语句（版本不同？），跳过")
        return
    TARGET.write_text(src.replace(OLD, NEW), encoding="utf-8")
    print(f"补丁完成：{TARGET}")


if __name__ == "__main__":
    main()
