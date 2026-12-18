#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053 训练 learned refiner（v4：以手调启发式 H 为底座的增量修正）。
  输入 [L_norm, ab_raw/30, conf/10, ab_H/30] (5ch) → 预测 Δab（Lab 单位，×15）
  pred_ab = ab_H + Δab；零初始化 → 起始 = H（cr 0.70 保底，不塌灰）。
  动机：v3 缩放器直接从 ab_raw 学"哪里该保留颜色"需要语义判别，
  0.9M 小模型学不动（cr 卡 0.11）；H 已给出 decent 先验
  （neutral_C 11.1 / cr 0.70），网络只学增量：中性区再压、彩色区少动。
  损失：类平衡解耦（彩色区保真 + 中性区压彩度 + 色相），各类内归一。
  X 用 float16 存（5ch 855 张 ≈ 2.2GB），batch 内转 float32。
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Refiner(nn.Module):
    """5ch 输入 → Δab（×out_scale）。零初始化 head → 起始 Δ=0 → pred=底座。"""

    def __init__(self, base=32, out_scale=15.0, in_ch=6):
        super().__init__()
        self.out_scale = out_scale
        self.in_ch = in_ch
        b = base
        self.e1 = ConvBlock(in_ch, b)
        self.e2 = ConvBlock(b, b * 2)
        self.e3 = ConvBlock(b * 2, b * 3)
        self.e4 = ConvBlock(b * 3, b * 4)
        self.u3 = nn.ConvTranspose2d(b * 4, b * 3, 2, stride=2)
        self.d3 = ConvBlock(b * 6, b * 3)
        self.u2 = nn.ConvTranspose2d(b * 3, b * 2, 2, stride=2)
        self.d2 = ConvBlock(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.d1 = ConvBlock(b * 2, b)
        self.head = nn.Conv2d(b, 2, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1) * self.out_scale


def norm_input5(L, ab_raw, conf, ab_H):
    """(N,512,512)/(N,2,512,512)/(N,512,512)/(N,2,512,512) → float16 (N,5,512,512)"""
    xL = (L.astype(np.float32) - 127.5) / 127.5
    xa = ab_raw.astype(np.float32) / 30.0
    xc = (conf.astype(np.float32) / 10.0)[:, None]
    xh = ab_H.astype(np.float32) / 30.0
    x = np.concatenate([xL[:, None], xa, xc, xh], 1)
    return x.astype(np.float16)


def refiner_loss(pred, y, chr_w=2.5, eps=1e-3):
    """类平衡解耦损失：彩色区保真 / 中性区去假色，各类内归一化后加权。
    v2 像素级解耦 → GT 中性像素占 ~92%，l_neu 梯度压过 l_chr，
    彩色区也被压灰（cr 0.168、C_all 2.19）。v3 按类内均值计权。"""
    da, db = pred[:, 0] - y[:, 0], pred[:, 1] - y[:, 1]
    Cp = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + eps)
    Cg = torch.sqrt(y[:, 0] ** 2 + y[:, 1] ** 2 + eps)
    wc = torch.clamp(Cg / 12.0, 0.0, 1.0)
    nw = 1.0 - wc
    n_c = torch.clamp(wc.sum(), min=1.0)
    n_n = torch.clamp(nw.sum(), min=1.0)
    l_chr = (wc * (da.abs() + db.abs()) * 0.5).sum() / n_c
    l_neu = (nw * Cp).sum() / n_n
    cos = (pred[:, 0] * y[:, 0] + pred[:, 1] * y[:, 1]) / (Cp * Cg)
    l_hue = (wc * Cg * (1.0 - torch.clamp(cos, -1.0, 1.0))).sum() / n_c
    # v5：彩色区 ×2.5——H 增彩启发式在合成域与 GT 相悖（chr 19.4 vs raw 9.6），
    # 1:1 权重下 40ep 只撤掉 1 分；加重让网络优先撤销增彩、恢复彩色区保真。
    return chr_w * l_chr + 1.0 * l_neu + 0.3 * l_hue


def load_split(split):
    files = sorted((DATA / split).glob("*.npz"))
    L, ab_raw, conf, ab_H, ab_gt = [], [], [], [], []
    for f in files:
        d = np.load(f)
        if "ab_H" not in d:
            raise RuntimeError(f"{f} 缺 ab_H，先跑 build_dataset_v2.py")
        L.append(d["L"])
        ab_raw.append(d["ab_raw"].astype(np.float16))
        conf.append(d["conf"].astype(np.float16))
        ab_H.append(d["ab_H"].astype(np.float16))
        ab_gt.append(d["ab_gt"].astype(np.float16))
    X = norm_input5(np.stack(L), np.stack(ab_raw), np.stack(conf), np.stack(ab_H))
    Y = np.stack(ab_gt).astype(np.float32).transpose(0, 3, 1, 2)
    BH = np.stack(ab_H).astype(np.float32)
    return X, Y, BH, [f.stem for f in files]


def load_split_packed(split, full=True):
    """v6：从 packed/{split}.npy (N,8,512,512) f16 memmap 加载。
    full=True  返回 (mmap, X_norm, Y, BH, ids)——val/test 全量 evaluate 用
    full=False 返回 (mmap, None, None, None, ids)——train 侧 memmap crop，省内存"""
    import json
    f = DATA.parent / "packed" / f"{split}.npy"
    big = np.load(f, mmap_mode="r")
    ids = json.loads((DATA.parent / "packed" / f"{split}_ids.json").read_text())
    if not full:
        return big, None, None, None, ids
    n = big.shape[0]
    X = np.empty((n, 6, 512, 512), dtype=np.float16)
    Y = np.empty((n, 2, 512, 512), dtype=np.float16)
    BH = np.empty((n, 2, 512, 512), dtype=np.float16)
    for i in range(n):
        s = big[i]
        L = s[0].astype(np.float32)
        X[i] = np.concatenate([
            ((L - 127.5) / 127.5)[None],
            s[1:3].astype(np.float32) / 30.0,
            (s[3].astype(np.float32) / 10.0)[None],
            s[4:6].astype(np.float32) / 30.0,
        ]).astype(np.float16)
        Y[i] = s[6:8]
        BH[i] = s[4:6]
    return big, X, Y, BH, ids


def crop_batch_packed(X10, idx, c, rng):
    """memmap (N,8,512,512) f16 → 随机 crop → 归一化 → float32 tensors (x, y, ab_H)。"""
    xs, ys, hs = [], [], []
    for j in idx:
        y0 = rng.integers(0, 512 - c + 1)
        x0 = rng.integers(0, 512 - c + 1)
        s = np.asarray(X10[j, :, y0:y0 + c, x0:x0 + c], dtype=np.float16)
        L = s[0].astype(np.float32)
        abr = s[1:3].astype(np.float32)
        cf = s[3].astype(np.float32)
        abh = s[4:6].astype(np.float32)
        x = np.concatenate([
            ((L - 127.5) / 127.5)[None], abr / 30.0, (cf / 10.0)[None], abh / 30.0
        ], 0)
        xs.append(x)
        ys.append(s[6:8].astype(np.float32))
        hs.append(abh)
    return (torch.from_numpy(np.stack(xs)),
            torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(hs)))


def crop_batch(X, Y, BH, idx, c, rng):
    xs, ys, hs = [], [], []
    for j in idx:
        y0 = rng.integers(0, 512 - c + 1)
        x0 = rng.integers(0, 512 - c + 1)
        xs.append(X[j, :, y0:y0 + c, x0:x0 + c])
        ys.append(Y[j, :, y0:y0 + c, x0:x0 + c])
        hs.append(BH[j, :, y0:y0 + c, x0:x0 + c])
    return (torch.from_numpy(np.stack(xs).astype(np.float32)),
            torch.from_numpy(np.stack(ys).astype(np.float32)),
            torch.from_numpy(np.stack(hs).astype(np.float32)))


@torch.no_grad()
def evaluate(model, X, Y, BH, device, bs=8):
    """返回 (l1_all, l1_chr, l_neu, cr)。选型判据 l1_chr + l_neu（类平衡）。"""
    model.eval()
    s_all = s_chr = s_neu = s_cr = s_cgt = 0.0
    n_all = n_chr = n_neu = 0.0
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs].astype(np.float32)).to(device)
        ab_H = torch.from_numpy(BH[i:i + bs].astype(np.float32)).to(device)
        y = torch.from_numpy(Y[i:i + bs].astype(np.float32)).to(device)
        # 注意：Y/BH 若以 f16 进入，CUDA half 求和 >65504 会溢出 inf，
        # 导致 chr/neu/cr 全 0（v6 冒烟实测踩坑）；统一 float32。
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            pred = ab_H + model(x)
        pred = pred.float()
        Cg = torch.sqrt(y[:, 0] ** 2 + y[:, 1] ** 2)
        Cp = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2)
        err = (pred - y).abs().mean(1)
        wc = torch.clamp(Cg / 12.0, 0.0, 1.0)
        nw = 1.0 - wc
        s_all += err.sum().item()
        n_all += err.numel()
        s_chr += (err * wc).sum().item()
        n_chr += wc.sum().item()
        s_neu += (Cp * nw).sum().item()
        n_neu += nw.sum().item()
        s_cr += (Cp * wc).sum().item()
        s_cgt += (Cg * wc).sum().item()
    cr = s_cr / max(s_cgt, 1e-6)
    return s_all / max(n_all, 1), 2.0 * s_chr / max(n_chr, 1), s_neu / max(n_neu, 1), cr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crops-per-img", type=int, default=2)
    ap.add_argument("--init", default=None, help="warm-start 权重路径")
    ap.add_argument("--out", default="refiner_h.pt")
    ap.add_argument("--packed", action="store_true",
                    help="从 packed/{split}.npy memmap 加载（v6 大数据集）")
    ap.add_argument("--amp", action="store_true", help="bf16 自动混合精度")
    ap.add_argument("--loss-chr", type=float, default=2.5,
                    help="彩色区保真项权重（v5 起 2.5）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    t0 = time.time()
    if args.packed:
        big_tr, _, _, _, ids_tr = load_split_packed("train", full=False)
        n_train = big_tr.shape[0]
        _, Xva, Yva, Hva, _ = load_split_packed("val", full=True)
        print(f"packed: train {n_train} imgs, val {Xva.shape} load {time.time()-t0:.1f}s", flush=True)
    else:
        Xtr, Ytr, Htr, _ = load_split("train")
        n_train = len(Xtr)
        Xva, Yva, Hva, _ = load_split("val")
        print(f"train {Xtr.shape} val {Xva.shape} load {time.time()-t0:.1f}s", flush=True)

    # 基线：H 底座（不修正）与 raw
    with torch.no_grad():
        base_H = F.l1_loss(torch.from_numpy(Hva), torch.from_numpy(Yva)).item()
        base_raw = F.l1_loss(torch.from_numpy(Xva[:, 1:3].astype(np.float32) * 30.0),
                             torch.from_numpy(Yva)).item()
        zero_out = torch.nn.Module()
        zero_out.forward = lambda x: torch.zeros(x.shape[0], 2, x.shape[2], x.shape[3], device=x.device)
        _, b_chr, b_neu, b_cr = evaluate(zero_out, Xva, Yva, Hva, device)
    print(f"baseline val: H L1 {base_H:.4f} raw L1 {base_raw:.4f} | H chr {b_chr:.3f} neu {b_neu:.3f} cr {b_cr:.3f} crit {b_chr + b_neu:.3f}", flush=True)

    model = Refiner(base=args.base).to(device)
    if args.init:
        sd = torch.load(HERE / args.init, map_location=device, weights_only=False)["state_dict"]
        model.load_state_dict(sd)
        print("warm-start from", args.init, flush=True)
    nparam = sum(p.numel() for p in model.parameters())
    print("params", nparam, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(n_train * args.crops_per_img / args.bs)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.01)
    rng = np.random.default_rng(0)

    best = 1e9
    hist = []
    c = args.crop
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        idx = np.repeat(perm, args.crops_per_img)
        if len(idx) % args.bs:
            idx = np.concatenate([idx, idx[: args.bs - len(idx) % args.bs]])
        rng.shuffle(idx)
        run = 0.0
        for s in range(0, len(idx), args.bs):
            if args.packed:
                x, y, ab_H = crop_batch_packed(big_tr, idx[s:s + args.bs], c, rng)
            else:
                x, y, ab_H = crop_batch(Xtr, Ytr, Htr, idx[s:s + args.bs], c, rng)
            x, y, ab_H = x.to(device), y.to(device), ab_H.to(device)
            if rng.random() < 0.5:
                x = torch.flip(x, [3])
                y = torch.flip(y, [3])
                ab_H = torch.flip(ab_H, [3])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = ab_H + model(x)
                loss = refiner_loss(pred, y, chr_w=args.loss_chr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(x)
        vl, vl_chr, vl_neu, vl_cr = evaluate(model, Xva, Yva, Hva, device)
        tr = run / len(idx)
        hist.append({"epoch": ep, "train_loss": tr, "val_l1_all": vl,
                     "val_l1_chr": vl_chr, "val_neu_C": vl_neu, "val_cr": vl_cr})
        crit = vl_chr + vl_neu
        flag = ""
        if crit < best:
            best = crit
            torch.save({"state_dict": model.state_dict(), "base_ch": args.base,
                        "kind": "residual_H", "out_scale": model.out_scale,
                        "loss_chr": args.loss_chr, "packed": args.packed,
                        "val_crit": crit, "epoch": ep}, HERE / args.out)
            flag = " *best"
        print(f"ep {ep:03d}/{args.epochs} train {tr:.4f} val_l1 {vl:.3f} chr {vl_chr:.3f} neu {vl_neu:.3f} cr {vl_cr:.3f}{flag}", flush=True)
    (HERE / f"train_hist_{Path(args.out).stem}.json").write_text(json.dumps(
        {"baseline_H_l1": base_H, "baseline_crit": b_chr + b_neu, "best_val_crit": best,
         "params": nparam, "args": vars(args), "hist": hist}, indent=1))
    print("done best_crit", best)


if __name__ == "__main__":
    main()
