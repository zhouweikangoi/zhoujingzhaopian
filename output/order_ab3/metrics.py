# -*- coding: utf-8 -*-
"""E052 指标计算：70 条件（10 照片 × 7 退化档）的 A/B 对照指标。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from restore_photo import _FaceParser  # noqa: E402

OUT = Path(__file__).parent
meta = json.loads((OUT / "conditions.json").read_text(encoding="utf-8"))
SKIN_HUE_PRIOR = 52.0


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def lab_parts(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0] * 2.55
    a, b = lab[:, :, 1], lab[:, :, 2]
    return L, a, b


def colorfulness(img):
    B, G, R = cv2.split(img.astype(np.float32))
    rg, yb = np.abs(R - G), np.abs(0.5 * (R + G) - B)
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def angdiff(x, y):
    return float((x - y + 180.0) % 360.0 - 180.0)


def metrics(img, skin):
    L, a, b = lab_parts(img)
    C = np.sqrt(a * a + b * b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    m = skin > 0.5
    out = {
        "C_all": round(float(C.mean()), 2),
        "C_high": round(float(C[L > 175].mean()) if (L > 175).any() else float("nan"), 2),
        "C_shadow": round(float(C[L < 80].mean()) if (L < 80).any() else float("nan"), 2),
        "colorfulness": round(colorfulness(img), 2),
        "lapvar": round(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1),
    }
    if m.sum() >= 50:
        cm, hm = C[m], h[m]
        mean_h = float(np.degrees(np.arctan2(np.sin(np.radians(hm)).mean(),
                                            np.cos(np.radians(hm)).mean())) % 360.0)
        R = float(np.hypot(np.cos(np.radians(hm)).mean(), np.sin(np.radians(hm)).mean()))
        disp = float(np.degrees(np.sqrt(-2 * np.log(np.clip(R, 1e-6, 1.0)))))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        out.update({
            "skin_C": round(float(cm.mean()), 2),
            "skin_C_cv": round(float(cm.std() / (cm.mean() + 1e-6)), 3),
            "skin_hue_deg": round(mean_h, 1),
            "skin_hue_err": round(abs(angdiff(mean_h, SKIN_HUE_PRIOR)), 1),
            "skin_hue_disp": round(disp, 2),
            "skin_lapvar": round(float(lap[m].var()), 1),
        })
    return out


def pdiff(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return {"mad": round(float(d.mean()), 2), "max": int(d.max()),
            "pct_gt12": round(float((d > 12).mean() * 100), 3)}


def face_stats(parser, img):
    with torch.inference_mode():
        bbs = parser.det.detect_faces(img, 0.5, 0.9)
    if bbs is None or len(bbs) == 0:
        return 0, 0.0
    confs = [float(b[4]) for b in bbs]
    return int(len(bbs)), round(float(max(confs)), 4)


parser = _FaceParser(ROOT / "gfpgan" / "weights", torch.device("cuda"))
# ROI：每张原图（未退化）上的人脸解析掩码，几何与退化输入一致
roi = {}
for p in meta["photos"]:
    raw = rd(OUT / "orig" / f"{p['name']}.jpg")
    masks, n = parser.masks(raw, torch)
    roi[p["name"]] = masks.get("skin", np.zeros(raw.shape[:2], np.float32))
    print(f"[ROI] {p['name']:<24} parsed_faces={n} skin_px={int((roi[p['name']] > 0.5).sum())}")

rep = {}
for c in meta["conditions"]:
    cond, photo = c["cond"], c["photo"]
    orig_d = rd(OUT / "direct" / f"{cond}.jpg")            # 退化后的输入（两组相同）
    A = rd(OUT / "direct" / f"{cond}_color.jpg")
    B = rd(OUT / "restore_first" / f"{cond}_restored_color.jpg")
    B_res = rd(OUT / "restore_first" / f"{cond}_restored.jpg")
    skin = roi[photo]
    n_in, c_in = face_stats(parser, orig_d)
    n_A, c_A = face_stats(parser, A)
    n_B, c_B = face_stats(parser, B)
    rep[cond] = {
        "photo": photo, "degrade": c["degrade"], "size": c["size"],
        "faces_in": n_in, "face_conf_in": c_in, "faces_A": n_A, "faces_B": n_B,
        "face_conf_A": c_A, "face_conf_B": c_B,
        "restore_change": pdiff(orig_d, B_res),
        "diff_A_vs_B": pdiff(A, B),
        "A": metrics(A, skin),
        "B": metrics(B, skin),
    }
    print(f"{cond:<34} in={n_in} A={n_A} B={n_B} "
          f"restore_mad={rep[cond]['restore_change']['mad']:<5} diff_mad={rep[cond]['diff_A_vs_B']['mad']:<5}")

(OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved", OUT / "report.json", "n=", len(rep))
