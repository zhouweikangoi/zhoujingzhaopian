# 课程大作业供稿（B · 素材与跑图）

> 智能媒体技术基础课程大作业 · 老照片上色
> 供稿人：B（仓库作者，负责素材与跑图管线）
> 用途：郑可直接摘录进报告。所有数据均为本机实测，非估算。

---

## 1. 编程环境配置清单（可直接抄进报告）

本机环境：操作系统 Windows 10（版本 10.0.26100，64 位）；Python 3.10.11；PyTorch 2.14.0+cu126，CUDA 12.6（可用）；GPU 为 NVIDIA GeForce RTX 4060 Laptop，显存 8 GB。关键依赖：OpenCV 4.10.0、NumPy 1.26.4、BasicSR 1.4.2、facexlib 0.3.0、GFPGAN v1.4、RealESRGAN-x4plus；Pillow 12.3.0、imageio-ffmpeg 0.6.0。模型权重：GFPGAN v1.4（`models/gfpgan/GFPGANv1.4.pth`）、人脸检测 ResNet50 与解析 ParseNet 权重（`gfpgan/weights/`）、DDColor 三套权重（`models/ddcolor/`，默认 modelscope）。环境复现方式为仓库内 `pipeline/setup_env.sh`，依赖清单见 `requirements.txt` 与 `requirements-voice.txt`。

---

## 2. 素材来源与功能介绍

本作选用 6 张 Wikimedia Commons 公版（Public domain）真黑白老照片，避开政治人物与原图水印，年代地点均可查：

| # | 文件 | 内容 / 年代 | 来源 |
|---|---|---|---|
| 1 | shanghai_bund_1930 | 上海外滩全景（有轨电车），1930 | [1930_Shanghai.jpg](https://commons.wikimedia.org/wiki/File:1930_Shanghai.jpg) |
| 2 | shanghai_bund_1930s | 外滩街景（电车、遮阳篷），1930s | [1930s_shanghai_city.jpg](https://commons.wikimedia.org/wiki/File:1930s_shanghai_city.jpg) |
| 3 | nanking_road_1930s | 上海南京路街景，约 1930 | [Nanking_Road](https://commons.wikimedia.org/wiki/File:Nanking_Road,_Shanghai,_circa_1930s.jpg) |
| 4 | nanking_road_street_1930s | 南京路店铺街景，1930s | [Shanghai_Nanking_Road_1930s](https://commons.wikimedia.org/wiki/File:Shanghai_Nanking_Road_1930s.jpeg) |
| 5 | metropole_hotel_1930 | Metropole 酒店施工街景，1930-09-15 | [Metropole_Hotel](https://commons.wikimedia.org/wiki/File:Metropole_Hotel_under_construction,_Shanghai,_15_September_1930.jpg) |
| 6 | woman_pongee_1920s | 绸衫女子（普通人像），1920s | [Woman_in_Pongee_clothes_1920s](https://commons.wikimedia.org/wiki/File:Woman_in_Pongee_clothes_1920s.jpg) |

功能定位：5 张街景作为"老上海城市记忆"的上色主体，展示建筑、街巷与市井细节的还原；1 张普通人像用于演示人脸解析肤色约束与皮肤彩度补偿。完整清单与弃用素材判定见 `docs/课程大作业-素材清单与授权.md`。

> 关于人脸修复（GFPGAN）：本课程主题为"老照片上色"，修复不是必需步骤。E052 用 10 张带脸照片 × 7 退化档 = 70 条件做 A/B 对照（A 直接上色 / B 先修复再上色），12 项指标经 Holm 校正后无一支持"修复提升上色效果"，且耗时 +38%，5 张无脸街景更是零收益。因此管线默认只上色（`--stage color`），修复改为按需可选（`--stage all`），仅在人脸近景/放大/成片特写时启用。

---

## 3. 上色过程 + 原理图 + 前后对比图

**流程图**（文字版，绘图可直接照此画）：

```
原图（黑白）
  │
  ├─[可选阶段 faces｜仅 --stage all] GFPGAN v1.4 人脸修复  →  <名>_restored.jpg
  │        （默认跳过；无人脸则原样通过）
  │
  └─[默认阶段 color] DDColor(modelscope) ─┬─ 置信度门控（4路推理）
                                          ├─ 暗部补色 ×1.4
                                          ├─ 高光中性化
                                          ├─ 人脸解析语义约束
                                          └─ 皮肤彩度补偿  →  <名>_color.jpg
                                                 （--stage all 时为 <名>_restored_color.jpg）
```

原理要点：DDColor 在 Lab 空间预测 ab 色度通道；本管线在其上叠加 6 项优化（门控 / 暗部补色 / 高光中性化 / 人脸解析 / 皮肤补偿 / 修复混合；其中修复混合仅在 `--stage all` 时生效），核心是抑制"高光发黄、暗部失色、肤色失真"三类典型伪影。原理与开关设计依据详见 `docs/colorization-notes.md` 第三节。

**阶段默认值**：默认 `--stage color`（只上色，默认即最优档 `--preset best`）；`--stage all` 才先跑 GFPGAN 修复。依据 E052：修复只改动人脸 0.21–5.71% 像素（中位 1.07%），唯一的可见作用是改变人脸纹理/清晰度（70 条件皮肤纹理中位 133.9 → 364.0，大脸被抹平、小脸被锐化），对上色指标没有系统性增益。

**前后对比图**：见 `output/coursework/compare/对比_<素材名>.jpg`，共 6 张三栏对比图（原图→修复→上色）；每张素材的三态原图见 `output/coursework/`——`*_orig.jpg`（原图）、`*_restored.jpg`（修复）、`*_restored_color.jpg`（上色）。该批图以 `--stage all` 跑出（当时默认）；其中 5 张街景未检出人脸，`_restored.jpg` 与原图几乎一致（差 <0.1% 像素），只有绸衫女子人像有可见修复效果。报告可直接引用对比图，或照此自行重排。

---

## 4. 遇到的问题及解决过程 + 版本对比表

**问题与解决**：

| 问题 | 解决 |
|---|---|
| 仓库原素材全不可用（政治人物 / 彩色现代街景 / 带水印） | 改用 Wikimedia Commons 公版街景 + 普通人像，6 张全部无水印、可溯源 |
| 本机代理无法直连 Wikimedia（429 限流 + 网络不通） | 改用 GitHub Actions 由 GitHub 服务器下载后提交回仓库，加 429 重试 |
| 上游 DDColor 高光区偏黄、暗部失色 | 叠加"高光中性化 + 暗部补色"两项优化，实测高光 C* 降 28–40%、暗部升 10–44% |
| 人脸区域被误上色、肤色失真 | 引入置信度门控 + 人脸解析语义约束 + 皮肤彩度补偿 |
| git push 被本机代理拦截（502 / 弹窗卡死） | 定位为代理对 git smart HTTP 的 DPI 拦截 + credential 弹窗；改用 token Basic 认证直推 |

**版本对比表**（Lab 彩度 C*，越低越接近真实；详见 `docs/colorization-notes.md`）：

| 照片 | 指标 | 上游原版 | 本版默认档 |
|---|---|---|---|
| s1_1920 | 高亮区 C* | 21.20 | **12.77（−40%）** |
| s1_1920 | 暗部 C* | 11.79 | **16.94（+44%）** |
| s2_1936 | 高亮区 C* | 13.85 | **9.91（−28%）** |
| s3_pair | 皮肤 C* | 29.44 | **23.87（−19%）** |
| 耗时（3张） | — | 23.0s | 26.8s（+17%，可接受） |

消融实验证明：关闭全部优化时本版与上游原版逐像素一致（maxdiff=0），所有差异均来自优化本身。

---

## 5. 结论及分析

6 张素材全部以最优档（`--preset best`）跑通，无失败案例，单张耗时 22–25s（RTX 4060 8GB）。从成图看：DDColor 上色后砖墙、天空、招牌色彩自然，高光不过曝发黄；普通人像经人脸解析约束后肤色稳定，避免了"红脸/黄脸"伪影。由于只有 1 张人像含脸，5 张街景在 `--stage all` 下并未得到修复收益，却仍付了 faces 阶段的耗时，因此从 2026-12-18 起默认只上色（`--stage color`），修复改为按需可选（`--stage all`）；E052 的 70 条件 A/B 对照也表明修复对上色指标没有系统性增益（12 项指标无一经校正显著）。相比上游原版，本版在"高光中性化、暗部补色、肤色保真"三处改进最明显，代价是约 17% 的额外耗时，属于可接受的精度换时间。结论：优化后的管线在真黑白历史照片上具备稳定、可复现的上色能力（人脸修复可按需启用），满足课程大作业对"技术实现"与"完成度"的要求。

---

## 附：本次跑图实测记录

命令：`restore_photo.py <照片> --stage all --preset best --force`（失败回退 `--preset none`，本次无回退）。该批跑图时默认阶段仍是 `--stage all`；2026-12-18 起默认改为 `--stage color`（只上色），本表为历史记录。

| 素材 | 结果 | 耗时 |
|---|---|---|
| metropole_hotel_1930 | OK(best) | 24s |
| nanking_road_1930s | OK(best) | 25s |
| nanking_road_street_1930s | OK(best) | 23s |
| shanghai_bund_1930 | OK(best) | 23s |
| shanghai_bund_1930s | OK(best) | 22s |
| woman_pongee_1920s | OK(best) | 24s |

日志见 `output/coursework/run_log.txt`。
