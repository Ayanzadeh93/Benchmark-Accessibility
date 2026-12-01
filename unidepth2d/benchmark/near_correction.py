"""Post-hoc near-range depth correction (correction branch, experiment C1).

Problem (docs/RANGE_RESULTS.md): b20dws v2 predicts near obstacles (GT < 2 m) too FAR more often than
DepthART on IBims / DIODE / NYU. This tests the cheapest possible fix: a fixed, monotone per-pixel
remap of the predicted depth, d' = f(d), fitted ONCE per checkpoint and shipped as a lookup table
(no retraining, ~0 cost on the phone).

Leakage rule: f is fitted ONLY on ARKitScenes (iPhone wide camera + Faro laser GT, the xarkit rows of
Z:/Datasets/student_gt_extra/manifest_plus.csv). b20dws v2 never trained on ARKitScenes (v2 mix = own /
nyu / sun), and none of the 5 benchmark sets are touched by the fit. ARKit videos are split by
crc32(video) % 5: == 0 -> held-out ARKit check, else -> fit.

Variants (all are the same LUT format: log-depth grid -> corrected log-depth, monotone by PAV):
  global   : one scale factor (median log ratio over all fit pixels) - tests "is it just scale?"
  rev-*    : offset = median(log g - log p | log p) ("reverse" regression). FLAGGED, record only: it
             learns the calibration set's distance prior (ARKit rooms are small -> far predictions are
             pulled to ~1.5 m; held-out ARKit delta1 beyond 2 m collapses to ~0).
  inv-*    : classical (inverse) calibration: forward bias h(log g) = log g + median(log p - log g | log g),
             monotone, inverted -> corrected = h^-1(log p). Conditions on the TRUE depth, so the fit
             does not import the calibration set's distance distribution.
             FLAGGED: v2's log p vs log g slope on ARKit is ~0.4 (compressed + noisy), so the inverse
             amplifies noise (held-out ARKit 1-2 m delta1 50 -> 30).
  flat-near: reverse regression with every GT-distance bin weighted equally (removes the room-size
             prior of (a)), near-only.
  *-full   : applied at all ranges;  *-near : applied for d <= 2 m, tapered linearly (in log d) to zero
             at 3 m, identity beyond (protects the 2-10 m range where v2 is already strong)

  python -m benchmark.near_correction --model student:<ckpt> [--model ...]
      -> corrections/<model name>.json   (+ held-out ARKit table printed and stored in the file)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import zlib

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = "Z:/Datasets/student_gt_extra/manifest_plus.csv"
GRID = np.linspace(np.log(0.05), np.log(80.0), 600)    # LUT abscissa, log metres
EDGES = np.linspace(np.log(0.2), np.log(10.0), 51)      # fitting bins, log metres
NEAR_LO, NEAR_HI = 2.0, 3.0                             # taper of the "near" variant, metres
PX_PER_IMAGE = 3000
MIN_PX_BIN = 300


def arkit_rows(manifest=MANIFEST):
    rows = []
    with open(manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == "xarkit":
                r["video"] = r["id"].split("_")[1]
                r["heldout"] = zlib.crc32(r["video"].encode()) % 5 == 0
                rows.append(r)
    return rows


def load_arkit(r):
    bgr = cv2.imread(r["img"], cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gt = cv2.imread(r["depth"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    h, w = gt.shape
    K = np.array([[float(r["fx"]) * w, 0, float(r["cx"]) * w],
                  [0, float(r["fy"]) * h, float(r["cy"]) * h], [0, 0, 1]], dtype=np.float64)
    mask = np.isfinite(gt) & (gt >= float(r["dmin"])) & (gt <= float(r["dmax"]))
    return rgb, gt, K, mask


def pav(y, w):
    """Weighted pool-adjacent-violators: monotone non-decreasing fit of y."""
    y, w = [float(v) for v in y], [float(v) for v in w]
    blocks = []                                          # [value, weight, length]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, l2 = blocks.pop()
            v1, w1, l1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, l1 + l2])
    out = []
    for v, _, l in blocks:
        out += [v] * l
    return np.array(out)


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def fit_offsets(lp, lg, w=None):
    """Binned (weighted) median of log(g/p) given log p -> (centres, offsets, counts) on supported bins."""
    r = lg - lp
    idx = np.digitize(lp, EDGES) - 1
    c, b, n = [], [], []
    for k in range(len(EDGES) - 1):
        m = idx == k
        if m.sum() >= MIN_PX_BIN:
            c.append(np.median(lp[m]))
            b.append(np.median(r[m]) if w is None else wmedian(r[m], w[m]))
            n.append(int(m.sum()))
    c, b, n = np.array(c), np.array(b), np.array(n)
    if len(b) >= 3:                                      # 3-bin running median (robust smoothing)
        bp = np.pad(b, 1, mode="edge")
        b = np.median(np.stack([bp[:-2], bp[1:-1], bp[2:]]), axis=0)
    return c, b, n


def build_luts(lp, lg):
    taper = np.clip((np.log(NEAR_HI) - GRID) / (np.log(NEAR_HI) - np.log(NEAR_LO)), 0.0, 1.0)
    # (a) "reverse" regression: median(log g | log p). FLAGGED: it absorbs the calibration set's depth
    #     prior (ARKit rooms are small, so a 5 m prediction maps to ~2 m) - kept only as the record.
    c, b, n = fit_offsets(lp, lg)
    off_rev = np.interp(GRID, c, b)
    # (b) classical / inverse calibration: forward bias curve h(log g) = log g + median(log p - log g | log g),
    #     made monotone, then inverted: corrected = h^-1(log p). Conditions on the TRUE depth, so it does
    #     not import the calibration set's distance distribution (errors-in-variables safe).
    cg, bg, ng = fit_offsets(lg, lp)                     # median(log p - log g) per GT bin
    h = pav(cg + bg, ng)                                 # forward map at GT bin centres, monotone
    h = h + np.arange(len(h)) * 1e-9                     # strictly increasing for interpolation
    inv_y = np.interp(GRID, h, cg)                       # h^-1 on the dense grid (inside the fitted range)
    inv_y = np.where(GRID < h[0], GRID - (h[0] - cg[0]), inv_y)      # constant-offset extrapolation
    inv_y = np.where(GRID > h[-1], GRID - (h[-1] - cg[-1]), inv_y)
    off_inv = inv_y - GRID
    # (c) reverse regression with the calibration set's distance prior removed: each pixel weighted by
    #     1 / (share of fit pixels in its GT-distance bin), so every GT distance counts equally.
    gb = np.clip(np.digitize(lg, EDGES) - 1, 0, len(EDGES) - 2)
    cnt = np.bincount(gb, minlength=len(EDGES) - 1).astype(float)
    cw, bw, _ = fit_offsets(lp, lg, w=1.0 / cnt[gb])
    off_revw = np.interp(GRID, cw, bw)
    luts = {"global": GRID + float(np.median(lg - lp)),
            "rev-full": GRID + off_rev,
            "rev-near": GRID + off_rev * taper,
            "inv-full": GRID + off_inv,
            "inv-near": GRID + off_inv * taper,
            "flat-near": GRID + off_revw * taper}
    # monotone (a correction must never reorder depths); uniform weights on the dense grid
    luts = {k: pav(v, np.ones_like(v)) for k, v in luts.items()}
    return luts, {"rev": {"centres_log_m": c.tolist(), "offsets_log": b.tolist(), "counts": n.tolist()},
                  "inv": {"gt_centres_log_m": cg.tolist(), "bias_log": bg.tolist(), "counts": ng.tolist()}}


def apply_lut(depth, lut_y):
    """depth (metres) -> corrected depth; linear in log space, slope-1 extrapolation off the grid."""
    d = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0)
    ld = np.log(np.where(ok, d, 1.0))
    y = np.interp(ld, GRID, lut_y)
    y = np.where(ld < GRID[0], ld + (lut_y[0] - GRID[0]), y)
    y = np.where(ld > GRID[-1], ld + (lut_y[-1] - GRID[-1]), y)
    return np.where(ok, np.exp(y), d).astype(np.float32)


def load_correction(path):
    J = json.load(open(path, encoding="utf-8"))
    return {k: np.array(v) for k, v in J["luts"].items()}


def main():
    from benchmark.range_eval import image_bins, pool
    from benchmark.run_bench import build_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "corrections"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = arkit_rows()
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)]
    fit_rows = [r for r in rows if not r["heldout"]]
    ho_rows = [r for r in rows if r["heldout"]]
    print(f"ARKit rows: fit {len(fit_rows)} ({len({r['video'] for r in fit_rows})} videos), "
          f"held-out {len(ho_rows)} ({len({r['video'] for r in ho_rows})} videos)", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    for spec in args.model:
        m = build_model(spec, dev, False, None)
        rng = np.random.default_rng(0)
        LP, LG, t0 = [], [], time.time()
        for i, r in enumerate(fit_rows):
            rgb, gt, K, mask = load_arkit(r)
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = mask & np.isfinite(p) & (p > 0)
            ii = np.flatnonzero(mask)
            if len(ii) > PX_PER_IMAGE:
                ii = rng.choice(ii, PX_PER_IMAGE, replace=False)
            LP.append(np.log(p.ravel()[ii]))
            LG.append(np.log(gt.ravel()[ii]))
            if (i + 1) % 500 == 0:
                print(f"  [{m.name}] fit {i + 1}/{len(fit_rows)} {time.time() - t0:.0f}s", flush=True)
        luts, diag = build_luts(np.concatenate(LP), np.concatenate(LG))
        # held-out ARKit videos: raw vs each variant, per GT-distance bin
        ho = {"raw": []} | {k: [] for k in luts}
        for r in ho_rows:
            rgb, gt, K, mask = load_arkit(r)
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            ho["raw"].append(image_bins(gt, p, mask))
            for k, lut in luts.items():
                ho[k].append(image_bins(gt, apply_lut(p, lut), mask))
        ho_pooled = {k: pool(v) for k, v in ho.items()}
        out = {"model": m.name, "spec": spec, "fit_source": "ARKitScenes xarkit (crc32(video)%5!=0)",
               "n_fit_images": len(fit_rows), "n_heldout_images": len(ho_rows),
               "grid_log_m": GRID.tolist(), "luts": {k: v.tolist() for k, v in luts.items()},
               "near_taper_m": [NEAR_LO, NEAR_HI], "global_scale": float(np.exp(luts["global"][0] - GRID[0])),
               "fit_diag": diag, "heldout_arkit": ho_pooled, "date": time.strftime("%Y-%m-%d %H:%M")}
        p = os.path.join(args.out_dir, f"{m.name}.json")
        json.dump(out, open(p, "w", encoding="utf-8"))
        print(f"wrote {p}  global scale x{out['global_scale']:.3f}", flush=True)
        for k, v in ho_pooled.items():
            print(f"  held-out ARKit {k:6s} " + "  ".join(
                f"{b}:{v[b]['d1'] * 100:5.1f}" for b in v if v[b].get("n_px")), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
