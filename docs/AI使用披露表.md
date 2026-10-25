# AI 工具使用披露表

> 依据竞赛《评分标准》第九条"人工智能工具使用作品的评价"：如实说明工具/模型名称、使用环节、主要工作流程、输入素材及必要参数；说明人工筛选、修改、重构、编程、系统整合与二次创作；生成合成内容按规定标识。**此表随开发进度持续更新，报名时按组委会统一模板誊抄。**

## 一、模型与工具清单

| # | 工具/模型 | 版本 | 使用环节 | 输入 | 输出 | 参数要点 | 授权方式 |
|---|---|---|---|---|---|---|---|
| 1 | DepthFlow（开源视差渲染框架） | 1.0.1 | 照片三维化（视差渲染） | 修复上色后的照片 + 深度图 | 视差视频段落 | quality=80，libx264 crf20 | MIT License（注：其依赖 shaderflow/broken 同为开源） |
| 2 | Depth-Anything-V2-Small（HuggingFace 权重） | - | 单目深度估计 | 照片 | 深度图 | 默认 | Apache-2.0 |
| 3 | FFmpeg（BrokenSource 自动获取的 GPL 构建） | master | 视频编码 | 帧序列 | mp4 | yuv420p faststart | GPL（仅生成产物，不随作品分发二进制） |
| 4 | PyTorch | 2.14.0+cpu | 深度推理 | - | - | - | BSD |
| 5 | GFPGAN v1.4（TencentARC） | 1.3.8 | 老照片人脸修复（无人脸自动跳过） | 原始老照片 | 修复照 `_restored.jpg` | arch=clean, channel_multiplier=2, upscale=1, paste_back=True；质量 95 JPEG | Apache-2.0（附 basicsr 1.4.2，Apache-2.0，其 torchvision 兼容问题已由团队打补丁修复，见 pipeline/patch_basicsr.py） |
| 6 | DDColor（ICCV 2023, piddnad） | ddcolor_modelscope | 黑白照上色（彩色图自动跳过；只对灰度图生效） | 修复照 | 彩色照 `_color.jpg` | input_size=512, model_size=large, CUDA 推理；质量 95 JPEG | Apache-2.0（vendored basicsr 随仓库携带） |
| 7 | Wikimedia Commons API（团队自研抓取 `pipeline/fetch_commons.py`） | - | 老照片检索与入库 | 检索词 + 协议白名单 | PD 照片 + `assets/photos/commons/manifest.json`（标题/作者/协议/来源页逐张留痕） | 仅放行 Public domain / CC0 / CC BY / CC BY-SA（拒绝 NC/ND），限流退避；API 免费开放，内容授权逐张随协议 | 各照片随其协议（当前入库 12 张均为 Public domain） |
| ⬜ | GPT-SoVITS / CosyVoice2 | 仓库已克隆（`third_party/`）+ 权重已就位：GPT-SoVITS 预训练 1.2G（hubert/roberta/gsv-v2final）+ CosyVoice2-0.5B 4.6G（llm/flow/hift/tokenizer），hf-mirror 断点续传下载，核验 0 失败 0 残留 | 声音拟真（表演型：影视作品仅作表演风格参考，不提取任何影片音频，见 docs/声源方案-表演型拟真.md） | 表演者录音（团队成员表演/委托配音，含书面授权）+ 台词文稿 | 音频 | 待记录 | 待记录 |
| 8 | BAAI/bge-small-zh-v1.5（检索向量模型） | - | RAG 检索向量化 | 史料片段与问题文本 | 句向量（余弦 top-3） | [CLS] 归一化；本地快照加载（models/hf，无联网） | MIT |
| 9 | TTS 后端：Windows SAPI（测试）/ edge-tts（备选）/ CosyVoice2-0.5B（主，待表演者录音） | gradio 环境内 SAPI 系统自带；edge-tts GPL-3.0；CosyVoice2 Apache-2.0 | 回答语音合成 | 回答文本 | 分句合成 + ffmpeg 拼接 24k 单声道 | 界面常驻"AI 合成音"标识；声源方案见《声源方案-表演型拟真》 | 随后端 |
| 10 | Gradio | 6.29.0 | 展陈交互网页界面 | 观众文字提问 | 对话 + 音频播放 demo（127.0.0.1:7860） | 常驻 AI 生成内容标识 | Apache-2.0 |
| ⬜ | LLM API（OpenAI 兼容：DeepSeek/通义/智谱均可，拟用 ⬜） | 接口已封装 `pipeline/llm_client.py`，密钥待填 `pipeline/llm_api.key`（第1行key/第2行base_url/第3行model） | 对话智能体（RAG 受限生成：仅依据检索史料 + 拒答词表） | 观众问题 + 检索史料片段 | 回答文本（附出处） | temperature 0.3 / max_tokens 400；无密钥时离线摘引史料 | 按所选 API 服务条款 |
| ⬜ | Wav2Lip / EchoMimic | - | 数字人口播 | 修复照 + 音频 | 口播视频 | 待记录 | 待记录 |
| 11 | FFmpeg（成片剪辑，团队自研驱动 `pipeline/make_film.py`） | 7.1（imageio-ffmpeg 内置）+ PIL 12.3.0 绘制片名卡/落幅卡/角标 | 成片剪辑：三幕拼接、字幕烧录、AI 标识落版、语音定位混音 | 各段落产物（修复照/上色照/视差镜头/语音） | 成片 mp4（1280×720@30） | ASS 字幕精确排版；幕间黑场转场；语音按幕定位（超长截断不串段）；片头统一声明 + 「AI 合成」角标 + 落幅标识 | FFmpeg LGPL/GPL（随 imageio-ffmpeg 分发），PIL HPND |
| 12 | Flash3D（NeurIPS 2024, eldar/flash3d）+ UniDepth v1 vitl14（lpiccinelli-eth） | 论文官方权重 model_re10k_v2.pth（690MB，hf-mirror 获取）；UniDepth 权重 HF lpiccinelli/unidepth-v1-vitl14 | L2 单图→3D 高斯场景（"真走进去"环绕镜头） | 单张照片 | 28.7 万高斯 → gsplat 渲染环绕/推进视频 | 输入 384×256（pad→448×320）；推理 1.1s；峰值显存 2.28GB；关闭上游渲染路径，自研 gsplat 渲染层与相机轨迹（`pipeline/l2_flash3d.py`） | Flash3D 学术许可（非商业，参赛/教育用途）；UniDepth MIT |
| 13 | gsplat（nerfstudio-project） | 1.4.0+pt22cu118 官方 Windows 轮子 | 高斯泼溅光栅化（替代需本机编译 CUDA 扩展的 diff-gaussian-rasterization） | 高斯参数 + 相机轨迹 | 渲染帧 | SH 度 1；render_mode=RGB；分块渲染控显存 | Apache-2.0 |

## 二、人工实质性贡献说明（重点）

1. **相机运动全部自主编码**：`pipeline/render_parallax.py` 中 fly-in（飞入）、push-out（退回合拢）、sway 等镜头由团队以代码设计缓动曲线与相机参数，非软件预设一键生成；
2. **管线整合**：修复 → 上色 → 深度 → 视差 → 剪辑的流水线由团队搭建（`pipeline/` 目录）；为使 depthflow 1.0.1 在本项目环境可用，团队定位并修复了其与新版 cyclopts 及 Python 3.10 的两处兼容性问题（`pipeline/patch_depthflow.py`），并实现了镜像站模型离线下载（`pipeline/download_models.py`）；
3. **语料建设**：先烈史料的人工收集、筛选、结构化与出处标注（RAG 知识库）为团队原创工作；
4. **内容控制**：对话人设、拒答边界、审核词表、成片剪辑与叙事结构为人工创作；
5. **素材入库与图源评估**：`pipeline/fetch_commons.py`（Wikimedia Commons 检索 + 协议白名单 + 限流退避 + manifest 留痕）为团队编写；"时光图书馆 atimebook.com"经评估**仅作线索检索、不作素材来源**（灰色聚合分发、无法追溯逐张出处，评估记录见 docs/授权要点清单.md）；
6. **交互链四模块自研**：`rag_store.py`（bge 本地快照检索 + 关键词兜底）、`llm_client.py`（API/离线双模 + 拒答词表 + 出处脚注）、`tts_wrap.py`（分句合成 + 多后端 + 拼接）、`app_chat.py`（界面）均为团队编写，含"本地快照直载绕开 hub 联网判定"等工程修复；
7. **成片剪辑链自研**：`pipeline/make_film.py` 为团队编写的剪辑驱动（FFmpeg + PIL），含三幕分镜表、ASS 字幕排版、幕间黑场转场、语音按幕定位混音（超长自动截断避免串段）、片名卡/落幅卡/「AI 合成」角标绘制；三幕叙事结构与镜头衔接方案为人工设计；
8. 对 AI 生成段落的筛选、重渲染与人工修整记录：⬜（随制作填写，保留修改前后对比素材）

## 三、生成合成内容标识

- 成片所有 AI 生成/合成段落：片头统一声明 + 段落角标"AI 合成"；
- 声音复原段落叠加字幕："本声音为 AI 复原拟真，非本人原声，内容出自史料记载"；
- 对话演示界面常驻"AI 生成内容"标识；
- **测试素材声明**：`output/` 中 `pd_Mao_Zedong_1936_*`、`test_old_photo_*` 等系列为**管线验证测试素材**（人物仅为公版照片测试样本），不属于成片内容候选；正式选题照片按《授权要点清单》第 1 节流程另行确定并逐张留痕。

## 四、运行环境

- Windows 11 / Python 3.10.11 / RTX 4060 Laptop 8GB（视差渲染 OpenGL 着色器；修复/上色/语音 CUDA 推理，torch 2.14.0+cu126）
- 环境复现：`pipeline/setup_env.sh`；依赖锁定：`requirements.txt`（主栈）+ `requirements-voice.txt`（声音栈）+ `constraints.txt`（depthflow 兼容钉版）
- 架构说明：GFPGAN（pip 版 basicsr）与 DDColor（自带 vendored basicsr）的 basicsr 不兼容，`pipeline/restore_photo.py` 以子进程分阶段隔离运行（团队工程决策）
- 第三方源码锚点（可复现）：CosyVoice @ `074ca6d`、GPT-SoVITS @ `48b1a01`、DDColor @ `2adb63f`；三个兼容补丁均为幂等脚本：`patch_depthflow.py` / `patch_basicsr.py` / `patch_cosyvoice.py`（torchaudio 2.11 移除本地音频解码后端的适配）
