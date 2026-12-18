#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成去标签 A/B 盲评页（单文件 HTML，base64 内嵌图）。
选对策略（18 对）：
  - 6 对 blur 组（blur22/blur12，B 结构预期更清晰）
  - 6 对非 blur 组（orig/fade/jpeg22/noise12/lowres50，差异小，测可分辨性）
  - 6 对全条件盲抽
左右顺序随机化（种子固定，映射写 pairs.json，页面不含 A/B 信息）。
评分：左更好 / 无差别 / 右更好 → 结果码 AB1+18 字符（L/R/N）。
解析侧用 parse_results.py + pairs.json 还原。"""
import base64
import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "order_ab3"
OUT = HERE
OUT.mkdir(exist_ok=True)

LONG = 640  # 显示长边
JQ = 82


def b64_jpg(p: Path) -> str:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = LONG / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JQ])
    return base64.b64encode(buf.tobytes()).decode()


def pick_pairs():
    d = json.loads((SRC / "report.json").read_text(encoding="utf-8"))
    conds = sorted(d.keys())
    blur = [c for c in conds if "blur" in c.split("__")[1]]
    other = [c for c in conds if "blur" not in c.split("__")[1]]
    rng = random.Random(20261218)
    chosen = (rng.sample(blur, 6) + rng.sample(other, 6) + rng.sample(conds, 6))
    chosen = list(dict.fromkeys(chosen))  # 去重保持顺序
    rng.shuffle(chosen)
    pairs = []
    for i, c in enumerate(chosen):
        b_left = rng.random() < 0.5
        pairs.append({
            "pos": i, "cond": c, "photo": c.split("__")[0], "degrade": c.split("__")[1],
            "left_is": "B" if b_left else "A",
            "faces_in": d[c].get("faces_in", 0),
        })
    return pairs


def build(pairs):
    cells = []
    for p in pairs:
        left = SRC / ("restore_first" if p["left_is"] == "B" else "direct") / (
            f"{p['cond']}_restored_color.jpg" if p["left_is"] == "B" else f"{p['cond']}_color.jpg")
        right = SRC / ("direct" if p["left_is"] == "B" else "restore_first") / (
            f"{p['cond']}_color.jpg" if p["left_is"] == "B" else f"{p['cond']}_restored_color.jpg")
        cells.append((b64_jpg(left), b64_jpg(right)))

    items = "\n".join(
        f'''    {{ "pos": {p["pos"]}, "l": "data:image/jpeg;base64,{cells[p["pos"]][0]}", "r": "data:image/jpeg;base64,{cells[p["pos"]][1]}" }},'''
        for p in pairs)
    html = HTML_TMPL.replace("__ITEMS__", items.rstrip(","))
    (OUT / "blind_ab.html").write_text(html, encoding="utf-8")
    (OUT / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    total_kb = (OUT / "blind_ab.html").stat().st_size / 1024
    print(f"pairs {len(pairs)} -> blind_ab.html ({total_kb:.0f} KB), pairs.json")
    for p in pairs:
        print(f"  #{p['pos']:02d} {p['cond']:28s} left={p['left_is']} faces={p['faces_in']}")


HTML_TMPL = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>照片上色盲评</title>
<style>
  body { font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; background: #10151d; color: #e8ecf2; margin: 0; }
  .wrap { max-width: 900px; margin: 0 auto; padding: 18px 14px 60px; }
  h1 { font-size: 22px; margin: 8px 0 4px; }
  .sub { color: #9aa7b8; font-size: 14px; line-height: 1.6; }
  .card { background: #1a2230; border-radius: 12px; padding: 14px; margin: 16px 0; }
  .imgs { display: flex; gap: 8px; align-items: center; }
  .imgs figure { flex: 1; margin: 0; text-align: center; }
  .imgs img { width: 100%; border-radius: 8px; display: block; }
  .tag { font-size: 15px; font-weight: 700; margin-top: 6px; }
  .btns { display: flex; gap: 8px; margin-top: 10px; }
  .btns button { flex: 1; padding: 10px 4px; border-radius: 8px; border: 1px solid #3a4a63; background: #223045; color: #dfe7f2; font-size: 15px; cursor: pointer; }
  .btns button.sel { background: #2f6fd0; border-color: #2f6fd0; font-weight: 700; }
  .done-bar { position: sticky; bottom: 0; background: #10151d; padding: 12px 0; }
  .done-btn { width: 100%; padding: 14px; border: 0; border-radius: 10px; background: #2f9e63; color: #fff; font-size: 17px; font-weight: 700; cursor: pointer; }
  .done-btn:disabled { background: #2c3646; color: #7c8798; }
  #result { background: #14202e; border: 1px solid #2f9e63; border-radius: 10px; padding: 14px; margin-top: 12px; word-break: break-all; font-family: monospace; font-size: 15px; }
  #copy { margin-top: 8px; padding: 10px 16px; border-radius: 8px; border: 0; background: #2f6fd0; color: #fff; font-size: 15px; cursor: pointer; }
  .prog { font-size: 13px; color: #9aa7b8; }
</style>
</head>
<body>
<div class="wrap">
  <h1>老照片上色效果盲评</h1>
  <p class="sub">下面每组是<b>同一张老照片、同一种上色方法</b>的两个结果（可能来自两条不同处理流水线）。请凭观感选择<b>哪一张更好</b>——彩色自然、不过分、人脸舒服的算好。没有对错，凭直觉即可。共 __N__ 组，约 5 分钟。全部选完点底部按钮，把出现的<b>结果码</b>复制发给收集人。</p>
  <p class="prog" id="prog">已完成 0 / __N__</p>
  <div id="cards"></div>
  <div class="done-bar">
    <button class="done-btn" id="done" disabled>全部选完 · 生成结果码</button>
    <div id="result" style="display:none"></div>
    <button id="copy" style="display:none">复制结果码</button>
  </div>
</div>
<script>
const ITEMS = [
__ITEMS__
];
const N = ITEMS.length;
const ans = new Array(N).fill(null);
const cards = document.getElementById('cards');
ITEMS.forEach((it, i) => {
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `<div class="imgs">
      <figure><img src="${it.l}"><div class="tag">①</div></figure>
      <figure><img src="${it.r}"><div class="tag">②</div></figure>
    </div>
    <div class="btns">
      <button data-v="L">① 更好</button>
      <button data-v="N">差不多</button>
      <button data-v="R">② 更好</button>
    </div>`;
  card.querySelectorAll('button').forEach(b => b.onclick = () => {
    card.querySelectorAll('button').forEach(x => x.classList.remove('sel'));
    b.classList.add('sel');
    ans[i] = b.dataset.v;
    prog();
  });
  cards.appendChild(card);
});
function prog() {
  const n = ans.filter(Boolean).length;
  document.getElementById('prog').textContent = `已完成 ${n} / ${N}`;
  document.getElementById('done').disabled = n < N;
}
document.getElementById('done').onclick = () => {
  const code = 'AB1' + ans.join('');
  const r = document.getElementById('result');
  r.style.display = 'block'; r.textContent = code;
  const c = document.getElementById('copy'); c.style.display = 'inline-block';
  c.onclick = () => { navigator.clipboard.writeText(code); c.textContent = '已复制'; };
  document.getElementById('done').textContent = '已完成，谢谢参与！';
  window.scrollTo(0, document.body.scrollHeight);
};
prog();
</script>
</body>
</html>
"""


def main():
    pairs = pick_pairs()
    html = HTML_TMPL  # 占位替换在 build 内
    import sys
    # build 里用 __N__ 占位
    src = HTML_TMPL
    src = src.replace("__N__", str(len(pairs)))
    globals()["HTML_TMPL"] = src
    build(pairs)


if __name__ == "__main__":
    main()
