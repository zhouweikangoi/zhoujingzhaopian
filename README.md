# 《走进一张照片》

> 智能媒体技术基础课程大作业（原竞赛选题，现按课程大作业推进）
>
> 一句话：一张先烈的老照片，修复、上色，镜头飞入 3D 化的照片世界，照片里的人用复原的声音开口，观众可以与"他"对话；镜头退回，照片合拢，留下他的原话。

## 作品叙事（三幕）

1. **入**：老照片（修复 → 上色）→ 镜头缓缓飞入 3D 化的照片世界（视差/3D 场景）；
2. **醒**：照片里的场景"活"了——人物用复原的声音开口，观众可与"他"对话（RAG 智能体，语料全部出自文献记载，史实可溯源）；
3. **归**：镜头退回，照片合拢，落幅一句他的原文。

## 当前进度

- ✅ **L1 视差管线已跑通**：照片 → Depth-Anything-V2 深度估计 → GPU 视差着色 → 相机运动视频
  - 成品示例：`output/test_old_photo_fly-in.mp4`（1280×720，8s，v2 飞入+运动模糊）
- ✅ **L1.5 上色管线已跑通**（DDColor 上色 + 六项优化，CUDA）：
  `python pipeline/restore_photo.py <照片...>`（**默认只上色**）→ `<名>_color.jpg`
  - 人脸修复（GFPGAN）是**按需可选阶段**：`--stage all` 先修复人脸再上色 → `<名>_restored.jpg` → `<名>_restored_color.jpg`
  - 默认关闭修复的依据（E052，10 图 × 7 退化 = 70 条件）：修复只改人脸（0.21–5.71% 像素），
    对上色指标无系统性增益（12 项无一显著改善），耗时 +38%；无脸街景更是零收益纯耗时
  - 需要人脸近景/放大/成片特写时，再临时加 `--stage all`（修复混合 0.85 保留 15% 颗粒）
  - **默认即最优档 `--preset best`**（E048~E050 实测）：modelscope 权重 + 置信度门控 + 暗部补色 1.4
    + 高光中性化（按高光面积自适应）+ 人脸语义约束 + 皮肤彩度补偿 1.8
  - 需要与历史结果严格对齐或做对照实验时用 `--preset none` 回到出厂裸跑（逐像素一致，零回归）
  - 每个开关都能在预设档之上单独关闭：`--no-gate` / `--no-neutral-high` / `--no-face-parse`
    / `--dark-boost 0`（三态语义：`None`=用预设值，显式值=用户优先）
  - 相对上游原版（147 行 / 3 个参数）的实测收益：高亮区假色 −16~40%、暗部实色 +10~44%，
    耗时 23.0s → 26.8s / 3 张（+17%）。详见 `docs/colorization-notes.md`
  - 全链路成品：`output/test_old_photo_restored_color_fly-in.mp4`（1930 北平：修复→上色→3D 飞入）
- ✅ **交互链已跑通**：Gradio 文字提问 → 文字+语音回答（RAG 检索 + LLM API/离线双模 + 拒答边界 + 出处脚注），`selftest.py` 一键自检（5/5）
- ✅ **声音后端就绪**：CosyVoice2 零样本克隆（等表演者 10 秒参考句即可换声）→ GPT-SoVITS 微调（等完整表演录音）
- ✅ **语料/素材合规线**：公开高置信史料为主线（馆方函降为可选加分）；Commons 抓取器带协议过滤
- ✅ **成片剪辑链已跑通**（W7）：`pipeline/make_film.py` 把各段产物剪成三幕成片
  - 三幕结构：一·入（原照→修复→上色→飞入）· 二·醒（人物→提问→史料回答）· 三·归（退回→落幅）
  - 字幕用 ASS 精确排版；片名卡 + 落幅卡 + 幕间转场
  - 落幅卡含史料原话（宋体）+ 出处 + 声音表演者署名
  - 幕间黑场转场、语音按幕定位（超长自动截断，不串到三幕）
  - 产物：`output/film/成片_带语音.mp4`（1280×720@30，64.7s，语音落在 23–50s 三幕静音）
- ⬜ 数字人口播（老照片 + 音频驱动，W5）
- ⬜ L2 单图→3D 高斯场景（Flash3D / AnySplat，W6）

## 目录结构

```
zhoujingzhaopian/
├── README.md
├── requirements.txt          # 锁定版本（cyclopts/imgui-bundle 已按兼容版本钉死）
├── pipeline/
│   ├── setup_env.sh          # 一键环境（Git Bash）
│   ├── patch_depthflow.py    # depthflow 1.0.1 兼容补丁（幂等）
│   ├── download_models.py    # 模型离线下载（镜像站直连，组装 HF 本地缓存）
│   ├── render_parallax.py    # L1 渲染驱动 + 自主设计相机运动
│   └── make_film.py          # 成片剪辑（三幕拼接 + 字幕 + 落幅）
├── assets/photos/            # 原始/修复后照片
├── assets/music/             # 配乐（注意版权！）
├── models/hf/                # 模型本地缓存（HF_HOME 指向这里，离线运行）
├── output/                   # 渲染成品
└── docs/                     # 课程大作业供稿 / 素材清单 / 授权清单
```

## 快速开始（Windows + Git Bash）

```bash
# 1) 环境（只需要一次）
bash pipeline/setup_env.sh

# 2) 从 Pexels 抓测试/配图素材（key 在 pipeline/pexels_api.key，勿外传）
.venv/Scripts/python pipeline/fetch_photos.py "old town street china" -n 5
#    下载记录（摄影师/来源页/日期）自动写入 assets/photos/pexels/manifest.json

# 2b) 从 Wikimedia Commons 检索公有领域历史照片（正式素材路线，已验证）
.venv/Scripts/python pipeline/fetch_commons.py "Mao Zedong 1936" -n 6
#    只放行 PD/CC0/CC BY(-SA)，拒绝 NC/ND；授权元数据写入 assets/photos/commons/manifest.json

# 3) LLM 配置（GLM-4-Flash 对个人免费）：open.bigmodel.cn 注册 → API Keys → 复制
echo "你的key" > pipeline/llm_api.key    # 一行即可（GLM 地址与模型已内置默认）

# 4) 一键自检（交互链三路径 + TTS，演示/答辩前必跑）
.venv/Scripts/python pipeline/selftest.py

# 5) 渲染一张照片的视差视频
.venv/Scripts/python pipeline/render_parallax.py assets/photos/test_old_photo.jpg -m fly-in -t 6 -r 1280x720

# 6) 剪成三幕成片（字幕 + 落幅；--voice 接语音，--music 接配乐）
.venv/Scripts/python pipeline/make_film.py --list                    # 先看分镜表
.venv/Scripts/python pipeline/make_film.py --voice output/voice_reply.wav
#    → output/film/成片.mp4
```

选图经验（对视差效果影响最大）：**有纵深层次的街巷/廊道 > 正面平视的建筑立面**；人物当前景会有边缘拖影，正式镜头尽量避开或用 sway 小幅运动。

渲染脚本会自动设置好的环境变量（如果手动跑 python，需要）：

```
HF_HOME=<项目>/models/hf   HF_HUB_OFFLINE=1   TRANSFORMERS_OFFLINE=1   TURBOPIPE=0
```

### 相机运动（pipeline/render_parallax.py 内自主实现）

| 运动 | 用途 |
|---|---|
| `fly-in` | **主叙事镜头**（v2）：缓入-高速冲刺-缓出，zoom 深入 38%，带路径弧线 |
| `push-out` | **结尾落幅**：从照片深处退回表面，照片"合拢" |
| `sway` | 人像"呼吸感"轻摆（对话段人物开口时用） |
| `circle` / `dolly` | 环绕 / 推轨变焦，转场与情绪镜头备用 |

速度感配方（对齐参考片《星月夜》飞入）：`-t 8 --fps 60 --motion-blur 3`——
高帧率渲染后帧混合降帧，快速段自动出现"速度线"，静止段模糊消失。
选材口诀：**有引导线深入的照片（路/巷/廊）> 正面平视图；人物别当最近的前景。**
参考片分析存档：`assets/ref/vangogh_reference.mp4`（30s，AI 图生视频，详见 git 记录与答辩材料）。

## 已知问题与补丁（pipeline/patch_depthflow.py 自动处理）

depthflow 1.0.1 在本环境（Python 3.10 + 新版 cyclopts）下有两处不兼容：

1. CLI 注册代码崩溃（`BrokenTyper` 缺 `version` 属性、`command()` 不支持 `result_action`）→ 补丁跳过其 CLI 注册，渲染全部走我们的 Python API 驱动；
2. `int.to_bytes(8)` 需要 Python 3.11+ 的默认字节序 → 补丁显式传 `"big"`。

依赖版本已钉死在 requirements.txt（`cyclopts<3`、`imgui-bundle==1.1.0` 避免 sdist 打包 bug）。**重装环境后必须重跑补丁脚本。**

## 路线图（对齐竞赛评分）

| 阶段 | 内容 | 主要得分点 |
|---|---|---|
| W1-W2 | L1 管线打磨 + 老照片修复/上色段 | 完成度 |
| W3-W4 | 声音复原（方言捐赠音色微调）+ RAG 对话智能体 | 创新+技术 |
| W5 | 数字人口播 + 对话段整合 | 创新+完成度 |
| W6 | L2 关键镜头（单图 3D 场景） | 技术 |
| W7 | 成片剪辑、配乐、字幕 | 展示 |
| W8 | 提交材料、授权归档 | 规范 |

详见 docs/8周排期.md、docs/课程大作业-给B的素材与跑图任务.md、docs/授权要点清单.md。
