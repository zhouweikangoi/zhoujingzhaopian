#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Flash3D Windows 适配补丁（幂等）

本机策略（详见 docs/8周排期.md W6）：
- 不编译 diff-gaussian-rasterization（需 CUDA Toolkit+MSVC）；渲染层由
  pipeline/l2_flash3d.py 直接调用 gsplat（官方 win 轮子）替代
- UniDepth 经 torch.hub 加载：关掉 force_reload（首次已手动把仓库放入
  models/torch_hub/hub/UniDepth_main，绕开 GitHub 直连不稳）

用法：.venv-3d/Scripts/python.exe pipeline/patch_flash3d.py
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TARGET = PROJECT / "third_party" / "Flash3D" / "models" / "encoder" / "unidepth_encoder.py"
MARK = "# [patched] force_reload off for offline hub cache"


def install_dgr_stub() -> None:
    """models/model.py 顶层 import diff_gaussian_rasterization（即使不走其渲染路径）。
    本机不编译该 CUDA 扩展，放置同名 stub 模块占位；真正渲染走 gsplat。"""
    stub = PROJECT / ".venv-3d" / "Lib" / "site-packages" / "diff_gaussian_rasterization.py"
    if stub.exists():
        print("stub 已存在，跳过")
        return
    stub.write_text(
        "# [zhoujingzhaopian stub] 本机不编译 diff-gaussian-rasterization，"
        "渲染由 pipeline/l2_flash3d.py 调 gsplat 完成；此处仅满足模块级 import。\n"
        "class GaussianRasterizationSettings:\n"
        "    def __init__(self, *a, **k):\n"
        "        raise RuntimeError(\"diff_gaussian_rasterization stub: 不应被调用，渲染请走 gsplat\")\n\n"
        "class GaussianRasterizer:\n"
        "    def __init__(self, *a, **k):\n"
        "        raise RuntimeError(\"diff_gaussian_rasterization stub: 不应被调用，渲染请走 gsplat\")\n",
        encoding="utf-8")
    print(f"stub 已安装：{stub.name}")


def main() -> None:
    if not TARGET.exists():
        sys.exit(f"未找到 {TARGET}，请先解包 Flash3D 到 third_party/Flash3D")
    src = TARGET.read_text(encoding="utf-8")
    if MARK in src:
        print("hub 补丁已打过，跳过")
    else:
        old = 'force_reload=True'
        new = 'force_reload=False  ' + MARK
        if old not in src:
            sys.exit("补丁失败：未找到 force_reload=True（上游更新？）")
        TARGET.write_text(src.replace(old, new), encoding="utf-8")
        print(f"补丁完成：{TARGET.name}（force_reload -> False）")

    # torch.hub.load 默认仍会访问 github API（本机 403 限流）——改为 source="local"
    # 直接加载我们预置的 models/torch_hub/hub/UniDepth_main
    src = TARGET.read_text(encoding="utf-8")
    local_mark = 'source="local"  # [patched] github api 403, use local hub cache'
    if local_mark not in src:
        if "from pathlib import Path" not in src:
            src = src.replace("import torch\n", "import torch\nfrom pathlib import Path\n", 1)
        old_arg = '"lpiccinelli-eth/UniDepth", "UniDepth",'
        new_arg = ("str(Path(__file__).resolve().parents[4] / \"models\" / \"torch_hub\" / \"hub\" / \"UniDepth_main\"),"
                   " \"UniDepth\", source=\"local\",  " + local_mark)
        if old_arg not in src:
            sys.exit("补丁失败：未找到 torch.hub.load 的 GitHub 参数串")
        TARGET.write_text(src.replace(old_arg, new_arg), encoding="utf-8")
        print("补丁完成：torch.hub 改为 source=local 加载本地 UniDepth")
    else:
        print("local 补丁已打过，跳过")

    install_dgr_stub()


if __name__ == "__main__":
    main()
