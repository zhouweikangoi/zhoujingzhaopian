#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DepthFlow 1.0.1 兼容性补丁（幂等，可重复执行）

本项目在 Python 3.10 + 新版 cyclopts 下运行 depthflow 1.0.1 需要两处修正：
1. CLI 注册代码与新版 cyclopts 不兼容（BrokenTyper 缺少 version 属性、
   command() 不支持 result_action），DepthScene 实例化即崩溃。
   -> 跳过 commands() 的 CLI 注册，只保留 Python API 渲染路径
   （本项目渲染全部走 pipeline/render_parallax.py）。
2. int.to_bytes(8) 在 Python 3.11+ 才默认字节序，3.10 需显式传 "big"。

用法：装完 depthflow 后执行一次
    python pipeline/patch_depthflow.py
"""
import sys
from pathlib import Path

PKG = Path(sys.prefix) / "Lib" / "site-packages" / "depthflow"

PATCHES = [
    # (文件, 原文, 替换, 已打标记)
    (
        "scene.py",
        "self.cli.version = depthflow.__version__",
        'hasattr(self.cli, \'version\') and setattr(self.cli, \'version\', depthflow.__version__)',
        None,
    ),
    (
        "scene.py",
        "self.cli.command(self.input)",
        None,  # 特殊处理：整个 commands() 函数体置空
        "pass  # [patched] CLI setup skipped, render via Python API",
    ),
    (
        "estimators/__init__.py",
        "self.__hash__().to_bytes(8)",
        'self.__hash__().to_bytes(8, "big")',
        None,
    ),
]


def patch_commands_noop(scene_py: Path) -> None:
    """把 commands() 函数体整体替换为 pass"""
    import re

    src = scene_py.read_text(encoding="utf-8")
    mark = "pass  # [patched] CLI setup skipped, render via Python API"
    if mark in src:
        print("scene.py commands() 已跳过，跳过")
        return
    pattern = r"(    def commands\(self\):\n)(.*?)(\n    def input)"
    new, n = re.subn(pattern, rf"\1        {mark}\n\3", src, flags=re.S)
    if n != 1:
        sys.exit(f"补丁失败：commands() 匹配到 {n} 处，请人工检查 {scene_py}")
    scene_py.write_text(new, encoding="utf-8")
    print("scene.py commands() 已跳过")


def main() -> None:
    if not PKG.exists():
        sys.exit(f"未找到 {PKG}，请确认已在项目 venv 中执行本脚本")

    # 补丁 1+2：scene.py
    scene_py = PKG / "scene.py"
    src = scene_py.read_text(encoding="utf-8")
    src = src.replace(
        "self.cli.version = depthflow.__version__",
        "hasattr(self.cli, 'version') and setattr(self.cli, 'version', depthflow.__version__)",
    )
    scene_py.write_text(src, encoding="utf-8")
    patch_commands_noop(scene_py)

    # 补丁 3：estimators/__init__.py 的 to_bytes
    est = PKG / "estimators" / "__init__.py"
    esrc = est.read_text(encoding="utf-8")
    if '.to_bytes(8, "big")' in esrc:
        print("estimators/__init__.py 已补丁，跳过")
    elif "self.__hash__().to_bytes(8)" in esrc:
        est.write_text(esrc.replace(
            "self.__hash__().to_bytes(8)",
            'self.__hash__().to_bytes(8, "big")',
        ), encoding="utf-8")
        print("estimators/__init__.py to_bytes 已补丁")
    else:
        print("estimators/__init__.py 未发现目标代码（版本不同？），跳过")

    print("全部补丁完成")


if __name__ == "__main__":
    main()

