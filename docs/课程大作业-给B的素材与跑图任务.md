# 给 B：素材与跑图任务

> 智能媒体技术基础课程大作业 · 老照片上色
> 你是仓库作者，最熟管线、有现成环境，所以素材和跑图全程由你负责。

## P0 — 定素材，这是最卡人的一步

仓库里现有素材**全不能用**：

- Commons 那 12 张全是政治人物
- Pexels 那 8 张是彩色现代街景
- 唯一能用的 `test_old_photo.jpg` 右下角有原图自带水印

去 Wikimedia Commons 搜这些关键词：

```
old Shanghai street 1930
Beijing alley 1920
old Chinese town street
historic street architecture China
```

**筛选标准**：真黑白、无水印、年代地点可查、建筑街景为主 + 1 张普通人像。

存到 `haunjing/assets/photos/`，逐张记来源链接、年代、授权。

## P1 — 跑图

用搭好的管线，每张照片跑完整流程：

```bash
cd "D:/作业/智能媒体技术基础/haunjing"
venv/Scripts/python.exe pipeline/restore_photo.py <照片> --stage all --preset best
```

跑不通就退 `--preset none`。每张留：原图 / 修复图 / 上色图 / 失败案例。记下参数、耗时、出问题的地方。

> 2026-12-18 更新：`--stage` 默认已改为 `color`（只上色），只有需要人脸修复时才加 `--stage all`；本任务执行时默认仍是 `all`，历史产物不变。

## P2 — 供稿（给郑做文档用）

每人交 100～200 字原始材料，你负责这几块：

- **编程环境配置清单**（见下）
- 素材来源与功能介绍文字（含来源链接）
- 上色过程文字 + 原理图 + 前后对比图
- "遇到的问题及解决过程"文字 + 版本对比表
- "结论及分析"文字（结合成图结果写）

## 编程环境配置清单（必交）

报告必写"编程环境介绍"，**统一写你的环境**（你熟，答辩能讲细节）。我这边 `haunjing` 那套留作备份验证，不写进报告。

请按下面字段写一份，100～200 字即可，郑直接抄进报告：

- 操作系统与版本
- Python 版本
- PyTorch 版本 + CUDA 版本
- GPU 型号与显存
- 关键依赖及版本：opencv、numpy、basicsr、gfpgan、facexlib、realesrgan
- 模型及权重：GFPGAN v1.4、DDColor（modelscope 权重），版本/来源写清
- 环境复现方式：仓库 `pipeline/setup_env.sh`

## 注意

- 避开政治人物题材
- 避开带水印的图
- 任何产物不加 AI 水印或生成标识
