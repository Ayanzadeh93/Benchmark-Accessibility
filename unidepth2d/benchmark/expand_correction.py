"""v2-correction Phase 0 / D3: post-hoc DE-COMPRESSION about each image's own median (no GT at inference).

Why: the student compresses depth (log-log slope 0.47-0.83 vs teacher 0.84-0.98). The failed v1-correction
LUT was a function of absolute depth, so fixing the near end moved the ~2.5 m pivot and broke 2-10 m.
Here the pivot is each image's OWN median prediction m = median(log p) over all predicted pixels:
    within : log p' = m + k_w (log p - m)                       (per-image median unchanged)
    both   : additionally m' = mu + k_b (m - mu)                 (between-image expansion about mu)
k_w = OLS slope of (log g - median log g) on (log p - m) pooled over pixels (GT-on-pred calibration slope);
k_b, mu from OLS of median log g on m across images. FITTED ONLY ON ARKitScenes DEV videos
(crc32(video) % 5 == 1); test videos (% 5 == 0) and the 5 benchmarks are never used for fitting.
Caveat: 'both' fits mu on ARKit dev, whose scenes are small, so it can import ARKit's scene-depth prior
(the v1-correction failure mode); 'within' is centred per image and does not depend on that prior.

  python -m benchmark.expand_correction --model student:<ckpt> ...   -> corrections_expand/<model>.json
  range_eval --expand-dir corrections_expand  -> rows '<model>+xp-within', '<model>+xp-both'
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def dev_rows():
    from benchmark.near_correction import arkit_rows
    return [r for r in arkit_rows() if zlib.crc32(r["video"].encode()) % 5 == 1]


def apply_expand(depth, params, variant):
    d = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0)
    if ok.sum() == 0:
        return depth
    ld = np.log(np.where(ok, d, 1.0))
    m = float(np.median(ld[ok]))
    y = m + params["k_w"] * (ld - m)
    if variant == "both":
        y = y + (params["mu"] + params["k_b"] * (m - params["mu"]) - m)
    return np.where(ok, np.exp(y), d).astype(np.float32)


def load_expand(path):
    return json.load(open(path, encoding="utf-8"))


def main():
    from benchmark.near_correction import load_arkit
    from benchmark.run_bench import build_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "corrections_expand"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = dev_rows()
    print(f"ARKit dev: {len(rows)} images, {len({r['video'] for r in rows})} videos", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    for spec in a.model:
        m = build_model(spec, dev, False, None)
        wx, wy, mp_all, mg_all = [], [], [], []
        for r in rows:
            rgb, gt, K, mask = load_arkit(r)
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            okp = np.isfinite(p) & (p > 0)
            ok = mask & okp
            if ok.sum() < 500:
                continue
            mp = float(np.median(np.log(p[okp])))          # inference-time pivot: prediction only
            lp, lg = np.log(p[ok]), np.log(gt[ok])
            mg = float(np.median(lg))
            i = rng.choice(len(lp), min(3000, len(lp)), replace=False)
            wx.append(lp[i] - mp); wy.append(lg[i] - mg)
            mp_all.append(mp); mg_all.append(mg)
        x, y = np.concatenate(wx), np.concatenate(wy)
        x0 = x - x.mean()
        k_w = float((x0 * (y - y.mean())).sum() / (x0 * x0).sum())
        mp_a, mg_a = np.array(mp_all), np.array(mg_all)
        b, c = np.polyfit(mp_a, mg_a, 1)
        mu = float(c / (1 - b)) if abs(1 - b) > 1e-3 else float(np.median(mp_a))
        out = {"model": m.name, "spec": spec, "k_w": k_w, "k_b": float(b), "mu": mu,
               "mu_m": float(np.exp(mu)), "n_images": len(mp_all), "fit": "ARKitScenes dev videos crc32%5==1",
               "date": time.strftime("%Y-%m-%d %H:%M")}
        json.dump(out, open(os.path.join(a.out_dir, f"{m.name}.json"), "w", encoding="utf-8"), indent=1)
        print(f"{m.name}: k_w {k_w:.3f}  k_b {b:.3f}  pivot {np.exp(mu):.2f} m  (n={len(mp_all)})", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
