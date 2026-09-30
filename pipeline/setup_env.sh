#!/usr/bin/env bash
# 《走进一张照片》一键环境搭建（Windows + Git Bash）
# 用法: bash pipeline/setup_env.sh
# 依赖锁: requirements.txt / requirements-voice.txt（pip freeze 生成）
#         + constraints.txt（depthflow 兼容钉版）；torch 由 PyTorch cu126 源单独安装
set -e
cd "$(dirname "$0")/.."

MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
PY=".venv/Scripts/python.exe"
PYV=".venv-voice/Scripts/python.exe"

echo "== 1/9 主虚拟环境 =="
[ -d .venv ] || python -m venv .venv
"$PY" -m pip install -q -U pip -i "$MIRROR"

echo "== 2/9 CUDA torch 全家（4060 推理用；纯 CPU 机器把索引换成 .../cpu）=="
"$PY" -m pip install -q --upgrade torch torchvision torchaudio --index-url "$TORCH_INDEX"

echo "== 3/9 主依赖（锁定版：depthflow/gradio/修复上色栈/bge 依赖链）=="
# numpy/opencv 先钉死：basicsr/gfpgan 栈的兼容组合
"$PY" -m pip install -q "numpy==1.26.4" "opencv-python==4.10.0.84" "opencv-python-headless==4.10.0.84" -i "$MIRROR"
"$PY" -m pip install -q -r requirements.txt -c pipeline/constraints.txt -i "$MIRROR"

echo "== 4/9 兼容补丁（幂等）=="
"$PY" pipeline/patch_depthflow.py
"$PY" pipeline/patch_basicsr.py

echo "== 5/9 深度/检索模型（镜像站离线缓存）=="
"$PY" pipeline/download_models.py

echo "== 6/9 修复/上色权重（DDColor + GFPGANv1.4）=="
[ -d third_party/DDColor ] || git clone --depth 1 https://github.com/piddnad/DDColor third_party/DDColor
mkdir -p models/ddcolor models/gfpgan
[ -f models/ddcolor/ddcolor_modelscope.bin ] || curl -sL -o models/ddcolor/ddcolor_modelscope.bin \
  "https://hf-mirror.com/piddnad/ddcolor_modelscope/resolve/main/pytorch_model.bin"
[ -f models/gfpgan/GFPGANv1.4.pth ] || curl -sL -o models/gfpgan/GFPGANv1.4.pth \
  "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"

echo "== 7/9 声音栈虚拟环境（.venv-voice）=="
[ -d .venv-voice ] || python -m venv .venv-voice
"$PYV" -m pip install -q -U pip -i "$MIRROR"
"$PYV" -m pip install -q --upgrade torch torchvision torchaudio --index-url "$TORCH_INDEX"
"$PYV" -m pip install -q -r requirements-voice.txt -i "$MIRROR"

echo "== 8/9 声音第三方源码 + 权重 =="
[ -d third_party/CosyVoice ] || git clone --depth 1 https://github.com/FunAudioLLM/CosyVoice third_party/CosyVoice
[ -d third_party/CosyVoice ] && git -C third_party/CosyVoice submodule update --init --recursive || true
[ -d third_party/GPT-SoVITS ] || git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS third_party/GPT-SoVITS
"$PYV" pipeline/download_voice_models.py all

echo "== 9/9 冒烟自检 =="
HF_HOME="$PWD/models/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TURBOPIPE=0 \
  "$PY" pipeline/render_parallax.py assets/photos/test_old_photo.jpg -m fly-in -t 2 -r 640x360 --fps 24 \
  || echo "（渲染自检失败：检查显卡/OpenGL，不影响其余环境）"
"$PY" pipeline/app_chat.py --cli "红军哪一年到达陕北？" \
  || echo "（交互自检失败：检查 gradio/bge，详见 output/ 日志）"

echo ""
echo "✅ 环境就绪。常用命令:"
echo "   渲染: .venv/Scripts/python pipeline/render_parallax.py assets/photos/test_old_photo.jpg -m fly-in"
echo "   交互: .venv/Scripts/python pipeline/app_chat.py  (http://127.0.0.1:7860)"
