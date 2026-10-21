#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《走进一张照片》 W7 管线 · 成片剪辑（FFmpeg 驱动）

把各段管线产物（修复照 / 上色照 / 视差镜头 / 语音）剪成三幕成片：
    一·入  老照片原状 -> 修复 -> 上色 -> 镜头飞入照片世界
    二·醒  人物开口（语音+字幕）-> 观众提问 -> 史料回答
    三·归  镜头退回照片表面 -> 落幅：他的原话 + 出处 + AI 标识

规范依据（docs/AI使用披露表.md 第三节「生成合成内容标识」）：
    - 成片所有 AI 生成/合成段落：片头统一声明 + 段落角标「AI 合成」
    - 声音复原段落叠加字幕：「本声音为 AI 复原拟真，非本人原声，内容出自史料记载」

用法：
    python pipeline/make_film.py                      # 用默认分镜出片
    python pipeline/make_film.py --list               # 打印分镜表
    python pipeline/make_film.py --out output/film/成片.mp4
    python pipeline/make_film.py --no-sub             # 不烧字幕
    python pipeline/make_film.py --voice output/voice_reply.wav   # 替换二幕语音

字幕用 ASS（Advanced SubStation）而非 drawtext：ASS 能精确控制位置、
描边、多行、自动换行，中文在 msyh.ttc 下渲染稳定。
角标与落幅卡用 PIL 画成 PNG 再 overlay 叠加，避免 ffmpeg 中文转义地狱。
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "output" / "film"
WORK_DIR = PROJECT / "output" / "film_work"
FONT_REG = "C:/Windows/Fonts/msyh.ttc"          # 微软雅黑（正文）
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"        # 微软雅黑粗体
FONT_SERIF = "C:/Windows/Fonts/simsun.ttc"       # 宋体（落幅原文用，衬线更正式）

# 全片统一的 AI 合成标识文案（与披露表一致，勿随意改）
AI_BANNER = "AI 合成内容 · 本片为数字作品，AI 参与生成"
AI_BADGE = "AI 合成"
VOICE_DISCLAIMER = "本声音为 AI 复原拟真，非本人原声，内容出自史料记载"


# ---------------------------------------------------------------- 分镜定义 #

class Shot:
    """一个镜头段落。

    kind: video=已有视频片段 / photo=静照(做 ken-burns) / card=纯色卡
    """

    def __init__(self, act, kind, src, dur, note="", subtitle=None,
                 badge=False, ai_banner=False, transition_in="fade",
                 voice_segment=False):
        self.act = act
        self.kind = kind
        self.src = src
        self.dur = dur
        self.note = note
        self.subtitle = subtitle or []   # [(开始秒, 结束秒, 文本)]
        self.badge = badge               # 是否加「AI 合成」角标
        self.ai_banner = ai_banner       # 是否加全片 AI 声明条
        self.transition_in = transition_in
        self.voice_segment = voice_segment  # 是否为「声音复原」段（叠免责声明）


def default_shots(voice_path: Path | None = None) -> list[Shot]:
    """默认三幕分镜。

    素材依赖：output/ 下已有的管线产物。缺件时该镜头自动跳过（并在报告里列出）。
    """
    o = PROJECT / "output"
    a = PROJECT / "assets" / "photos"
    # 主体照片：与二幕（sway）、三幕（push-out）同源 1936 肖像，
    # 保证三幕是「同一张照片」而不是两张照片拼接
    MAIN = a / "commons" / "pd_Mao_Zedong_1936_jpg.jpg"
    MAIN_R = a / "commons" / "pd_Mao_Zedong_1936_jpg_restored.jpg"
    MAIN_C = a / "commons" / "pd_Mao_Zedong_1936_jpg_restored_color.jpg"
    shots: list[Shot] = []

    # ---------------- 一·入 ----------------
    shots.append(Shot(
        act="一·入", kind="card", src=None, dur=3.0, note="黑场留白，片名浮现",
        ai_banner=True,
    ))
    shots.append(Shot(
        act="一·入", kind="photo", src=MAIN, dur=4.0,
        note="老照片原状（未修复）",
        subtitle=[(0.6, 3.4, "1936年，一张照片被留在了历史里。")],
    ))
    shots.append(Shot(
        act="一·入", kind="photo", src=MAIN_R, dur=4.0,
        note="GFPGAN 人脸修复后", badge=True,
        subtitle=[(0.6, 3.4, "划痕与污渍褪去，面容重新浮现。")],
    ))
    shots.append(Shot(
        act="一·入", kind="photo", src=MAIN_C, dur=4.0,
        note="DDColor 上色后", badge=True,
        subtitle=[(0.6, 3.4, "黑白被重新赋予了颜色。")],
    ))
    shots.append(Shot(
        act="一·入", kind="video", src=o / "film_src" / "1936_fly-in.mp4",
        dur=8.0, note="镜头飞入照片世界", badge=True,
    ))

    # ---------------- 二·醒 ----------------
    # 二幕长度按语音时长预留：默认给到 30s（够放一段完整回答 + 呼吸），
    # --voice 传入真实语音时由 place_audio 按二幕实际长度截断。
    shots.append(Shot(
        act="二·醒", kind="video", src=o / "pd_Mao_Zedong_1936_jpg_restored_color_sway.mp4",
        dur=5.0, note="人物开口前的气口（呼吸感轻摆）", badge=True,
    ))
    shots.append(Shot(
        act="二·醒", kind="card", src=None, dur=7.0, note="他说：自我介绍（史料原文）",
        voice_segment=True,
        subtitle=[(0.5, 6.6, "我是毛泽东。\n1936年，我在这里。")],
    ))
    shots.append(Shot(
        act="二·醒", kind="card", src=None, dur=9.0, note="观众提问 -> 史料回答",
        voice_segment=True,
        subtitle=[(0.4, 2.2, "观众：红军哪一年到达陕北？"),
                  (2.4, 8.6, "1935年10月，中央红军到达陕北吴起镇，\n与陕北红军会师。")],
    ))
    shots.append(Shot(
        act="二·醒", kind="card", src=None, dur=9.0, note="答不准时明说",
        voice_segment=True,
        subtitle=[(0.4, 8.6, "这个问题我答不准。\n史料里没有记载，我就不说。")],
    ))

    # ---------------- 三·归 ----------------
    shots.append(Shot(
        act="三·归", kind="video", src=o / "film_src" / "1936_push-out.mp4",
        dur=6.0, note="镜头退回照片表面，照片合拢", badge=True,
    ))
    shots.append(Shot(
        act="三·归", kind="card", src=None, dur=6.0, note="落幅：原话 + 出处 + 标识",
    ))
    return shots


# ------------------------------------------------------------------ 字幕轨 #

def esc_ass(text: str) -> str:
    """转义 ASS 控制字符。ASS 里 { } 是样式开关，\\N 是换行。"""
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", "\\N")


def build_ass(shots: list[Shot], total: float, used: set[int] | None = None) -> str:
    """生成 ASS 字幕文件。

    样式：
      0 Dialogue  旁白/台词（底部，白字黑边）
      1 Dialogue  声音免责声明（声音段落专用，小字，底部上移）
      2 Dialogue  片头 AI 声明（顶部）

    used: 实际渲染的段落下标集合。缺素材被跳过的段落不参与时间轴，
          否则后续字幕会整体错位（时间轴必须与成片一致）。
    """
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Microsoft YaHei,34,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2.2,1.2,2,60,60,52,1
Style: Note,Microsoft YaHei,21,&H00C8C8C8,&H00C8C8C8,&H00000000,&H78000000,0,0,0,0,100,100,0,0,1,1.6,0.6,2,60,60,26,1
Style: Banner,Microsoft YaHei,20,&H0033CCFF,&H0033CCFF,&H00000000,&H78000000,0,0,0,0,100,100,0,0,1,1.6,0.6,8,60,60,26,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []

    def ts(sec: float) -> str:
        sec = max(0.0, sec)
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec % 60
        return f"{h:d}:{m:02d}:{s:05.2f}"

    t = 0.0
    for idx, sh in enumerate(shots):
        if used is not None and idx not in used:
            continue   # 跳过的段落不进时间轴
        for (a, b, txt) in sh.subtitle:
            lines.append(
                f"Dialogue: 0,{ts(t + a)},{ts(t + b)},Main,,0,0,0,,{esc_ass(txt)}"
            )
        # 声音段落：免责声明小字常驻在台词上方
        # 触发条件：段落备注标记为声音段（"他说"开头）或显式带 voice 标记
        is_voice_shot = sh.note.startswith("他说") or sh.voice_segment
        if is_voice_shot:
            lines.append(
                f"Dialogue: 1,{ts(t)},{ts(t + sh.dur)},Note,,0,0,0,,{esc_ass(VOICE_DISCLAIMER)}"
            )
        # 注：片头的「片头统一声明」由 PIL 画的片名卡承载（见 make_title_card），
        # 这里不再用 ASS 重复烧一条，避免同一句话在片头出现两次。
        t += sh.dur
    return head + "\n".join(lines) + "\n"


# ------------------------------------------------------------ 落幅卡绘制 #

def make_end_card(out_png: Path, quote: str, source: str, credit: str,
                  w: int = 1280, h: int = 720) -> None:
    """生成落幅卡：史料原话 + 出处 + AI 标识 + 署名。

    用 PIL 直接画，避免 ffmpeg 侧中文与排版不可控。
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (w, h), (14, 14, 16))
    d = ImageDraw.Draw(img)

    # 顶部细线 + 标题
    d.rectangle([0, 0, w, 4], fill=(140, 40, 40))
    f_title = ImageFont.truetype(FONT_BOLD, 30)
    f_quote = ImageFont.truetype(FONT_SERIF, 44)
    f_src = ImageFont.truetype(FONT_REG, 22)
    f_badge = ImageFont.truetype(FONT_REG, 19)

    d.text((w // 2, 92), "他留下的话", font=f_title, fill=(225, 225, 228), anchor="mm")

    # 引号（大号淡色装饰）
    f_q = ImageFont.truetype(FONT_SERIF, 150)
    d.text((w // 2, 210), "「", font=f_q, fill=(52, 52, 58), anchor="mm")

    # 正文（按 \n 手动分行 + 居中）
    y = 300
    for line in quote.split("\n"):
        d.text((w // 2, y), line, font=f_quote, fill=(238, 232, 220), anchor="mm")
        y += 68

    # 分隔线
    d.rectangle([w // 2 - 60, y + 6, w // 2 + 60, y + 8], fill=(120, 120, 126))

    # 出处
    d.text((w // 2, y + 46), f"史料出处：{source}", font=f_src, fill=(168, 168, 176), anchor="mm")

    # 底部 AI 标识条（规范要求：显著标识）
    bar_h = 74
    d.rectangle([0, h - bar_h, w, h], fill=(24, 24, 28))
    d.rectangle([0, h - bar_h, w, h - bar_h + 2], fill=(140, 40, 40))
    d.text((w // 2, h - bar_h / 2 - 10), "AI 合成内容 · 声音为 AI 复原拟真，非本人原声",
           font=f_badge, fill=(226, 226, 230), anchor="mm")
    d.text((w // 2, h - bar_h / 2 + 16), f"声音表演者：{credit}", font=f_badge,
           fill=(140, 140, 148), anchor="mm")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def make_title_card(out_png: Path, title: str, subtitle: str,
                    w: int = 1280, h: int = 720) -> None:
    """片名卡：作品名 + 一句话说明 + AI 声明条。

    片头统一声明是规范要求（「成片所有 AI 生成/合成段落：片头统一声明」），
    所以声明做成独立色块，不依赖 ASS 烧录（避免首帧字体未就绪）。
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (w, h), (12, 12, 14))
    d = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(FONT_BOLD, 62)
    f_sub = ImageFont.truetype(FONT_REG, 24)
    f_note = ImageFont.truetype(FONT_REG, 18)

    # 顶部红线
    d.rectangle([0, 0, w, 4], fill=(140, 40, 40))

    d.text((w // 2, h // 2 - 46), title, font=f_title, fill=(240, 240, 243), anchor="mm")
    d.rectangle([w // 2 - 44, h // 2 + 6, w // 2 + 44, h // 2 + 8], fill=(120, 120, 126))
    d.text((w // 2, h // 2 + 52), subtitle, font=f_sub, fill=(168, 168, 176), anchor="mm")

    # 片头 AI 统一声明（规范硬性要求：「成片所有 AI 生成/合成段落：片头统一声明」）
    bar_h = 70
    d.rectangle([0, h - bar_h, w, h], fill=(26, 26, 30))
    d.rectangle([0, h - bar_h, w, h - bar_h + 2], fill=(140, 40, 40))
    d.text((w // 2, h - bar_h / 2 - 10), AI_BANNER,
           font=f_note, fill=(230, 230, 234), anchor="mm")
    d.text((w // 2, h - bar_h / 2 + 16), "内容出自公开史料记载 · 详见片尾与披露表",
           font=f_note, fill=(140, 140, 148), anchor="mm")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def make_ai_badge_png(out_png: Path, w: int = 1280, h: int = 720) -> None:
    """「AI 合成」角标（右上角），透明底 PNG，供 overlay 叠加。"""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT_REG, 19)
    tw = d.textlength(AI_BADGE, font=f)
    pad = 12
    bw = int(tw) + pad * 2
    bh = 30
    x0, y0 = w - bw - 28, 24
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=6, fill=(140, 40, 40, 205))
    d.text((x0 + bw / 2, y0 + bh / 2), AI_BADGE, font=f, fill=(255, 255, 255), anchor="mm")
    img.save(out_png)


# ---------------------------------------------------------------- ffmpeg #

def ff() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd: list[str], desc: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        print(f"[失败] {desc}")
        print(r.stderr[-2500:])
        raise SystemExit(1)
    print(f"[完成] {desc}")


def probe(path: Path) -> tuple[float, int, int]:
    """返回 (时长秒, 宽, 高)。"""
    exe = ff()
    r = subprocess.run([exe, "-i", str(path)], capture_output=True, text=True,
                       encoding="utf-8", errors="ignore")
    err = r.stderr
    dur = 0.0
    w = h = 0
    import re
    for line in err.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            hh, mm, ss = t.split(":")
            dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
        m = re.search(r"(\d{2,5})x(\d{2,5})", line)
        if m and "Video:" in line:
            w, h = int(m.group(1)), int(m.group(2))
    return dur, w, h


def build_segment_clip(sh: Shot, out_mp4: Path, w: int, h: int, fps: int,
                       badge_png: Path | None, endcard_png: Path | None,
                       title_png: Path | None = None,
                       fade_in: float = 0.0, fade_out: float = 0.0) -> float:
    """把一个分镜段落渲染成统一规格的片段（无声）。

    fade_in/fade_out: 首尾淡入淡出秒数（0 = 硬切）。
    幕与幕之间用淡出->淡入形成黑场过渡，幕内用短淡入淡出柔化硬切。

    返回：片段的实际时长（秒）。源视频比预期短时以实际为准，
    调用方须用它回写 shot.dur，否则字幕时间轴会整体错位。
    """
    exe = ff()
    common = ["-y", "-loglevel", "error"]

    if sh.kind == "video":
        src = sh.src
        if not src or not src.exists():
            raise FileNotFoundError(f"缺素材：{src}")
        dur, _, _ = probe(src)
        # 源视频比预期短：截断到实际长度，段落时长随之缩短（回写给调用方）
        use = min(sh.dur, dur) if dur > 0 else sh.dur
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,"
              f"crop={w}:{h},fps={fps},setsar=1")
        cmd = [exe, *common, "-i", str(src), "-t", f"{use:.3f}", "-vf", vf,
               "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-an", str(out_mp4)]
        run(cmd, f"片段 {sh.note}")
        sh.dur = use

    elif sh.kind == "photo":
        src = sh.src
        if not src or not src.exists():
            raise FileNotFoundError(f"缺素材：{src}")
        # Ken-Burns：先放大到 1.18 倍（留出平移余量），再用 crop 做缓慢横移。
        # 不用 zoompan——它的 d=帧数 会与 -t 时长叠加出时长漂移。
        big_w, big_h = int(w * 1.18), int(h * 1.18)
        dx = (big_w - w) // 2
        # 起始裁切点偏左，缓慢推向右侧（每段位移 0，静止照片也有"呼吸"）
        x0 = 0
        crop = (f"crop={w}:{h}:{x0}:{(big_h - h) // 2}")
        vf = (f"scale={big_w}:{big_h}:force_original_aspect_ratio=increase,"
              f"{crop},fps={fps},setsar=1")
        cmd = [exe, *common, "-loop", "1", "-t", f"{sh.dur:.3f}", "-i", str(src),
               "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-an", str(out_mp4)]
        run(cmd, f"片段 {sh.note}")

    else:  # card
        # card 段按用途取底图：
        #   片名段 -> PIL 片名卡（含片头 AI 统一声明）
        #   落幅段 -> PIL 落幅卡（引文/出处/标识）
        #   其余   -> 纯深色底 + 字幕承载文字
        bg = None
        if sh.note.startswith("落幅") and endcard_png and endcard_png.exists():
            bg = str(endcard_png)
        elif sh.note.startswith("黑场") and title_png and title_png.exists():
            bg = str(title_png)
        if bg:
            cmd = [exe, *common, "-loop", "1", "-t", f"{sh.dur:.3f}", "-i", bg,
                   "-vf", f"scale={w}:{h},fps={fps},setsar=1",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-an", str(out_mp4)]
        else:
            # 纯色卡 + 居中文字（用 ASS 字幕承载文字，正片再烧）
            lavfi = f"color=c=0x0e0e10:s={w}x{h}:d={sh.dur:.3f}:r={fps}"
            cmd = [exe, *common, "-f", "lavfi", "-i", lavfi,
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-an", str(out_mp4)]
        run(cmd, f"片段 {sh.note}")

    # 角标叠加
    if sh.badge and badge_png and badge_png.exists():
        tmp = out_mp4.with_name(out_mp4.stem + "_badge.mp4")
        cmd = [exe, *common, "-i", str(out_mp4), "-i", str(badge_png),
               "-filter_complex", f"[0:v][1:v]overlay=0:0:format=auto",
               "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-an", str(tmp)]
        run(cmd, f"角标 {sh.note}")
        shutil.move(tmp, out_mp4)

    # 淡入淡出（叠在最后，统一处理；st 用回写后的实际时长）
    if fade_in > 0 or fade_out > 0:
        tmp = out_mp4.with_name(out_mp4.stem + "_fade.mp4")
        parts = []
        if fade_in > 0:
            parts.append(f"fade=t=in:st=0:d={min(fade_in, sh.dur / 2):.3f}")
        if fade_out > 0:
            d_out = min(fade_out, sh.dur / 2)
            parts.append(f"fade=t=out:st={max(0.0, sh.dur - d_out):.3f}:d={d_out:.3f}")
        cmd = [exe, *common, "-i", str(out_mp4), "-vf", ",".join(parts),
               "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-an", str(tmp)]
        run(cmd, f"转场 {sh.note}")
        shutil.move(tmp, out_mp4)

    return sh.dur


def concat_clips(clips: list[Path], out_mp4: Path, work: Path) -> None:
    """concat demuxer 拼接（片段已统一规格，参数一致，最稳）。"""
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    cmd = [ff(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(lst), "-c", "copy", str(out_mp4)]
    run(cmd, "拼接全部片段")


def burn_subs(video: Path, ass: Path, out_mp4: Path, work: Path) -> None:
    """烧录 ASS 字幕。路径需转义（Windows 反斜杠 + 冒号）。"""
    ass_esc = str(ass).replace("\\", "/").replace(":", "\\:")
    vf = f"ass='{ass_esc}'"
    cmd = [ff(), "-y", "-loglevel", "error", "-i", str(video), "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-c:a", "copy", str(out_mp4)]
    run(cmd, "烧录字幕")


def probe_audio(path: Path) -> float:
    """返回音频时长（秒）。"""
    exe = ff()
    r = subprocess.run([exe, "-i", str(path)], capture_output=True, text=True,
                       encoding="utf-8", errors="ignore")
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            hh, mm, ss = t.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
    return 0.0


def make_silence(path: Path, dur: float) -> None:
    cmd = [ff(), "-y", "-loglevel", "error", "-f", "lavfi",
           "-i", f"anullsrc=channel_layout=stereo:sample_rate=44100",
           "-t", f"{dur:.3f}", "-c:a", "aac", "-b:a", "128k", str(path)]
    run(cmd, f"静音轨 {dur:.1f}s")


def place_audio(voice: Path, out_m4a: Path, segments: list[tuple[float, float]],
                total: float) -> None:
    """把语音按时间轴摆到对应位置。

    segments: [(该音频起点秒, 该音频时长秒)]，按起点排序。
    做法：生成一条与成片等长的立体声底轨（静音），
    再用 adelay 把每段语音延迟到对应起点后混合。
    好处：语音可以只覆盖二幕，不必整片铺满，也不会因拼接错位。
    """
    exe = ff()
    if not segments:
        make_silence(out_m4a, total)
        return
    cmd = [exe, "-y", "-loglevel", "error",
           "-f", "lavfi", "-i",
           "anullsrc=channel_layout=stereo:sample_rate=44100:d=" + f"{total:.3f}"]
    for (start, dur) in segments:
        cmd += ["-i", str(voice)]
    # 每路：重采样到 44.1k 立体声 -> 延迟到起点 -> 截断到该段长度
    filters = []
    labels = []
    for i, (start, dur) in enumerate(segments):
        idx = i + 1
        filters.append(
            f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
            f"atrim=0:{dur:.3f},asetpts=N/SR/TB,adelay={int(start * 1000)}|{int(start * 1000)}[v{i}]"
        )
        labels.append(f"[v{i}]")
    mix_in = "".join(labels)
    filters.append(f"{mix_in}amix=inputs={len(segments)}:normalize=0[mix]")
    filters.append(f"[0:a][mix]amix=inputs=2:normalize=0[out]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[out]",
            "-t", f"{total:.3f}", "-c:a", "aac", "-b:a", "192k", str(out_m4a)]
    run(cmd, f"语音定位混合（{len(segments)} 段）")


def mux_audio(video: Path, audio: Path, out_mp4: Path) -> None:
    cmd = [ff(), "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4)]
    run(cmd, "合成音轨")


# ------------------------------------------------------------------ 主流程 #

def main() -> None:
    ap = argparse.ArgumentParser(description="《走进一张照片》成片剪辑（三幕）")
    ap.add_argument("--out", default=str(OUT_DIR / "成片.mp4"), help="成片输出路径")
    ap.add_argument("--voice", default=None, help="二幕语音 wav（替换默认静音）")
    ap.add_argument("--music", default=None, help="配乐 wav（可选）")
    ap.add_argument("--no-sub", action="store_true", help="不烧字幕")
    ap.add_argument("--list", action="store_true", help="只打印分镜表")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--quote", default="1935年10月，\n中央红军到达陕北吴起镇，\n与陕北红军会师。",
                    help="落幅引用的史料原话")
    ap.add_argument("--source", default="公版史料条目 c03（待替换为馆方审定出处）",
                    help="落幅出处")
    ap.add_argument("--credit", default="待定（表演者署名）", help="声音表演者署名")
    ap.add_argument("--title", default="走进一张照片", help="片名")
    ap.add_argument("--title-sub", default="修复 · 上色 · 复原声音 · 对话",
                    help="片名副标题")
    args = ap.parse_args()

    voice = Path(args.voice) if args.voice else None
    shots = default_shots(voice)

    print("=" * 68)
    print("《走进一张照片》成片分镜")
    print("=" * 68)
    t = 0.0
    for i, sh in enumerate(shots):
        print(f"{i:>2}  {sh.act:<6} {sh.dur:>5.1f}s  {sh.note}")
        for (a, b, x) in sh.subtitle:
            print(f"      └ 字幕 {t + a:>5.1f}s-{t + b:>5.1f}s  {x.splitlines()[0][:40]}")
        t += sh.dur
    total = t
    print("-" * 68)
    print(f"总时长 {total:.1f}s | 段落 {len(shots)} | 规格 {args.width}x{args.height}@{args.fps}")
    if args.list:
        return

    # 预检素材
    missing = []
    for sh in shots:
        if sh.kind in ("video", "photo"):
            if not sh.src or not sh.src.exists():
                missing.append(f"{sh.note}（{sh.src}）")
    if missing:
        print("\n[警告] 以下段落素材缺失，将跳过：")
        for m in missing:
            print("   -", m)
        if len(missing) > len(shots) * 0.4:
            print("\n[中止] 缺失过多，先补素材。")
            return

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 角标 + 片名卡 + 落幅卡
    badge_png = WORK_DIR / "badge.png"
    make_ai_badge_png(badge_png, args.width, args.height)
    title_png = WORK_DIR / "title.png"
    make_title_card(title_png, args.title, args.title_sub, args.width, args.height)
    endcard_png = WORK_DIR / "endcard.png"
    make_end_card(endcard_png, args.quote, args.source, args.credit, args.width, args.height)

    # 逐段渲染
    clips = []
    used_idx: set[int] = set()
    actual_total = 0.0
    prev_act = None
    for i, sh in enumerate(shots):
        if sh.kind in ("video", "photo") and (not sh.src or not sh.src.exists()):
            continue
        c = WORK_DIR / f"seg_{i:02d}.mp4"
        # 转场：幕首用长淡入（形成黑场），幕内短淡入淡出柔化硬切
        if prev_act is None or prev_act != sh.act:
            fi, fo = 0.9, 0.6
        else:
            fi, fo = 0.35, 0.35
        try:
            real_dur = build_segment_clip(
                sh, c, args.width, args.height, args.fps,
                badge_png, endcard_png, title_png, fi, fo)
            clips.append(c)
            used_idx.add(i)
            actual_total += real_dur
            prev_act = sh.act
        except FileNotFoundError as e:
            print(f"[跳过] {e}")

    if not clips:
        print("[中止] 无可用片段")
        return

    # 时间轴以实际渲染的段落为准（跳过的段不占时间，字幕才不会错位）
    total = actual_total
    if abs(total - sum(s.dur for s in shots)) > 0.01:
        print(f"[提示] 实际时长 {total:.1f}s（分镜表 {sum(s.dur for s in shots):.1f}s，"
              f"差额为跳过段）")

    # 拼接
    silent = WORK_DIR / "silent.mp4"
    concat_clips(clips, silent, WORK_DIR)

    # 字幕
    final_tmp = WORK_DIR / "final.mp4"
    if not args.no_sub:
        ass = WORK_DIR / "subs.ass"
        ass.write_text(build_ass(shots, total, used_idx), encoding="utf-8")
        burn_subs(silent, ass, final_tmp, WORK_DIR)
    else:
        shutil.copy(silent, final_tmp)

    # 音频：配乐 / 语音 / 静音
    audio = WORK_DIR / "audio.m4a"
    if args.music and Path(args.music).exists():
        shutil.copy(args.music, audio)
        print(f"[完成] 配乐 {args.music}")
    elif voice and voice.exists():
        # 语音摆到二幕（人物开口段），且不得溢出到三幕
        voice_dur = probe_audio(voice)
        # 二幕起止时间
        act2_start = act2_end = 0.0
        acc = 0.0
        for idx in sorted(used_idx):
            sh = shots[idx]
            if sh.act == "二·醒":
                if act2_start == 0.0:
                    act2_start = acc
                act2_end = acc + sh.dur
            acc += sh.dur
        act2_len = max(act2_end - act2_start, 0.0)
        # 语音优先放二幕；放不下就截断（宁可少说，不可串到三幕）
        seg_dur = min(voice_dur, act2_len) if act2_len > 0 else 0.0
        if seg_dur > 0:
            segs = [(act2_start, seg_dur)]
            place_audio(voice, audio, segs, total)
            note = "" if seg_dur >= voice_dur else f"（原音频 {voice_dur:.1f}s，超出二幕已截断至 {seg_dur:.1f}s）"
            print(f"[完成] 语音 {voice}（{voice_dur:.1f}s）-> 二幕 {act2_start:.1f}s{note}")
        else:
            make_silence(audio, total)
            print("[提示] 二幕时长为 0，输出静音轨")
    else:
        make_silence(audio, total)
        print("[提示] 无配乐/语音，输出静音轨")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mux_audio(final_tmp, audio, out)

    d, w, h = probe(out)
    print("=" * 68)
    print(f"成片输出：{out}")
    print(f"实际规格：{w}x{h}，时长 {d:.1f}s")
    print(f"字幕：{'已烧录' if not args.no_sub else '未烧录'}")
    print("=" * 68)


if __name__ == "__main__":
    main()
