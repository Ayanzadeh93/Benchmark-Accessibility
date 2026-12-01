"""Accuracy by ground-truth distance range + near-field safety records, several models, one pass.

Why: for blind / low-vision navigation the near range matters most (an obstacle at 1 m predicted
at 1.5 m is a safety problem; 8 m predicted at 9 m is not). Whole-image delta1 hides that.

Per image, per model (prediction bilinear-resized to GT, exactly as run_bench):
  * GT-distance bins BINS (metres, half-open [lo, hi)): pixel counts and sums for
    delta1 (max(p/g, g/p) < 1.25), AbsRel |p-g|/g, squared error, signed log error ln p - ln g
    (> 0 = predicted too FAR, the dangerous direction for obstacle warnings);
  * benchmark/safety.py near_field_counts (SF1 over-estimation < 2 m, SF2 miss rates per band,
    near-field bias) and corridor_stats (SF3 corridor-alert inputs) - the SAME functions and
    default config as the safety harness, so definitions do not drift.
Valid GT pixels: valid & finite & gt > 0 & gt <= sample.max_depth (run_bench convention).
Non-finite or non-positive predictions are counted and treated as wrong (and +inf = far).

  python -m benchmark.range_eval --dataset ibims --model student:<ckpt> --model depthart-s ...
      -> results_range/<dataset>__<model>.json  (summary + per-image bin rows + safety records)
Summaries / paired tests / figure: scripts/range_report.py
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from benchmark import safety
from benchmark.run_bench import LOADERS, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, float("inf"))]


def bin_key(lo, hi):
    return f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+"


def image_bins(gt, pred, mask):
    g = gt.astype(np.float64)
    p = pred.astype(np.float64)
    good = np.isfinite(p) & (p > 0)
    out = {}
    for lo, hi in BINS:
        m = mask & (g >= lo) & (g < hi)
        n = int(m.sum())
        if n == 0:
            out[bin_key(lo, hi)] = {"n": 0}
            continue
        gb, pb, ok = g[m], p[m], good[m]
        n_bad = int((~ok).sum())
        pg = np.where(ok, pb, np.inf)                       # bad prediction = infinitely far
        ratio = np.maximum(pg / gb, gb / np.where(ok, pb, 1.0))
        ratio = np.where(ok, ratio, np.inf)
        are = np.where(ok, np.abs(pb - gb) / gb, np.nan)
        se = np.where(ok, (pb - gb) ** 2, np.nan)
        sl = np.where(ok, np.log(np.where(ok, pb, 1.0)) - np.log(gb), np.nan)
        out[bin_key(lo, hi)] = {"n": n, "n_bad": n_bad, "d1_hits": int((ratio < 1.25).sum()),
                                "arel_sum": float(np.nansum(are)), "se_sum": float(np.nansum(se)),
                                "slog_sum": float(np.nansum(sl)), "n_ok": int(ok.sum())}
    return out


def pool(rows):
    """Pooled-pixel statistics per bin over a list of image_bins rows."""
    res = {}
    for lo, hi in BINS:
        k = bin_key(lo, hi)
        n = sum(r[k]["n"] for r in rows)
        if n == 0:
            res[k] = {"n_px": 0, "n_images": 0}
            continue
        nok = sum(r[k].get("n_ok", 0) for r in rows)
        res[k] = {"n_px": n, "n_images": sum(1 for r in rows if r[k]["n"] > 0),
                  "d1": sum(r[k].get("d1_hits", 0) for r in rows) / n,
                  "arel": sum(r[k].get("arel_sum", 0.0) for r in rows) / max(1, nok),
                  "rmse": float(np.sqrt(sum(r[k].get("se_sum", 0.0) for r in rows) / max(1, nok))),
                  "signed_log": sum(r[k].get("slog_sum", 0.0) for r in rows) / max(1, nok),
                  "n_bad_px": sum(r[k].get("n_bad", 0) for r in rows)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS))
    ap.add_argument("--variant", default="")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results_range"))
    ap.add_argument("--correction-dir", default="",
                    help="correction branch: also score each model's prediction after the post-hoc "
                         "near-range LUTs in <dir>/<model name>.json (benchmark/near_correction.py), "
                         "written as '<model>+nc-<variant>' next to the raw row from the SAME pass")
    ap.add_argument("--correction-variants", default="global,full,near")
    ap.add_argument("--expand-dir", default="",
                    help="v2-correction D3: also score per-image de-compression about the image median "
                         "(benchmark/expand_correction.py) as '<model>+xp-within' / '<model>+xp-both'")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = safety.default_config()
    models = [build_model(m, dev, False, None) for m in args.model]
    kw = {}
    if args.variant:
        kw["variant"] = args.variant
    if args.limit:
        kw["limit"] = args.limit
    luts = {}                                            # model name -> {variant: lut}
    if args.correction_dir:
        from benchmark.near_correction import load_correction
        for m in models:
            p = os.path.join(args.correction_dir, f"{m.name}.json")
            if not os.path.exists(p):
                raise SystemExit(f"no correction file for {m.name}: {p}")
            L = load_correction(p)
            luts[m.name] = {v: L[v] for v in args.correction_variants.split(",")}
    xps = {}                                             # model name -> expand params
    if args.expand_dir:
        from benchmark.expand_correction import load_expand
        for m in models:
            p = os.path.join(args.expand_dir, f"{m.name}.json")
            if not os.path.exists(p):
                raise SystemExit(f"no expand file for {m.name}: {p}")
            xps[m.name] = load_expand(p)
    names = ([m.name for m in models] + [f"{n}+nc-{v}" for n, d in luts.items() for v in d]
             + [f"{n}+xp-{v}" for n in xps for v in ("within", "both")])
    acc = {n: {"bins": [], "near": [], "corr": [], "ids": []} for n in names}

    def score(name, sid, gt, pred, mask):
        a = acc[name]
        a["ids"].append(sid)
        row = image_bins(gt, pred, mask)
        # per-image near (GT < 2 m) over-estimation counts, relative (SF1: p > 1.25 g) and absolute
        # (p - g > 0.2 m, Safe-Depth style), so reports can bootstrap them (v2-correction protocol)
        nm = mask & (gt < 2.0)
        pn = pred[nm].astype(np.float64)
        gn = gt[nm].astype(np.float64)
        okn = np.isfinite(pn) & (pn > 0)
        row["_near"] = {"n": int(nm.sum()), "over_rel": int(((pn > 1.25 * gn) | ~okn).sum()),
                        "over_abs": int(((pn - gn > 0.2) | ~okn).sum())}
        a["bins"].append(row)
        a["near"].append(safety.near_field_counts(gt, pred, mask, cfg))
        a["corr"].append({"id": sid, "group": sid, **safety.corridor_stats(gt, pred, mask, cfg)})
    t0, n = time.time(), 0
    for s in LOADERS[args.dataset](**kw):
        gt, valid = s.gt, s.valid
        h, w = gt.shape
        mask = valid.astype(bool) & np.isfinite(gt) & (gt > 0)
        if s.max_depth:
            mask &= gt <= s.max_depth
        for m in models:
            pred = np.asarray(m.predict(s.rgb, s.K)["depth"], dtype=np.float32)
            if pred.shape != (h, w):
                pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
            score(m.name, str(s.id), gt, pred, mask)
            for v, lut in luts.get(m.name, {}).items():
                from benchmark.near_correction import apply_lut
                score(f"{m.name}+nc-{v}", str(s.id), gt, apply_lut(pred, lut), mask)
            if m.name in xps:
                from benchmark.expand_correction import apply_expand
                for v in ("within", "both"):
                    score(f"{m.name}+xp-{v}", str(s.id), gt, apply_expand(pred, xps[m.name], v), mask)
        n += 1
        if n % 50 == 0:
            print(f"[{args.dataset}] {n} images, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    ds = args.dataset + (f"-{args.variant}" if args.variant else "")
    for name, a in acc.items():
        near = safety.summarize_near_field(a["near"], cfg)
        is_cal = safety.split_calibration([r["group"] for r in a["corr"]], cfg["sf3"]["cal_mod"])
        sf3 = safety.sf3_corridor_alert([r for r, c in zip(a["corr"], is_cal) if c],
                                        [r for r, c in zip(a["corr"], is_cal) if not c], cfg)
        out = {"dataset": ds, "model": name, "n_images": len(a["ids"]), "bins_m": [bin_key(*b) for b in BINS],
               "pooled": pool(a["bins"]), "near_field": near, "sf3": sf3,
               "safety_claim_level": safety.claim_label(cfg),
               "per_image": [{"id": i, **b} for i, b in zip(a["ids"], a["bins"])],
               "corridor": a["corr"], "date": time.strftime("%Y-%m-%d %H:%M")}
        p = os.path.join(args.out_dir, f"{ds}__{name}.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f)
        print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
