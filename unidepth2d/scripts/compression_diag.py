"""Diagnostic: is a model's depth compression BETWEEN images (per-image scale tracks the scene's true
depth too weakly) or WITHIN images (relative depth layout is flattened)? Suggested by the near-range
research (losses_and_heads.md, question 2): low between-image slope -> scale / prior problem (loss scale
term, imbalance); low within-image slope -> head / capacity problem (inverse-depth loss, bins).

Per image: m_p = median log pred, m_g = median log GT over valid pixels.
  between slope = OLS slope of m_p on m_g across images
  within slope  = OLS slope of (log p - m_p) on (log g - m_g), pooled over pixels (3000/image)
Perfect model: both 1.0.
    python -m scripts.compression_diag --dataset ibims --model v2-l --model student:<ckpt>
    python -m scripts.compression_diag --dataset arkit-heldout ...
      -> results_range/compression__<dataset>__<model>.json
"""
import argparse, json, os

import cv2
import numpy as np
import torch

from benchmark.run_bench import LOADERS, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def samples(dataset, variant):
    if dataset == "arkit-heldout":
        from benchmark.near_correction import arkit_rows, load_arkit
        for r in arkit_rows():
            if r["heldout"]:
                rgb, gt, K, mask = load_arkit(r)
                yield rgb, gt, K, mask
        return
    kw = {"variant": variant} if variant else {}
    for s in LOADERS[dataset](**kw):
        mask = s.valid.astype(bool) & np.isfinite(s.gt) & (s.gt > 0)
        if s.max_depth:
            mask &= s.gt <= s.max_depth
        yield s.rgb, s.gt, s.K, mask


def slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / max(1e-12, (x * x).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--model", action="append", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [build_model(m, dev, False, None) for m in a.model]
    acc = {m.name: {"mp": [], "mg": [], "wp": [], "wg": []} for m in models}
    rng = np.random.default_rng(0)
    for rgb, gt, K, mask in samples(a.dataset, a.variant):
        for m in models:
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            ok = mask & np.isfinite(p) & (p > 0)
            if ok.sum() < 100:
                continue
            lp, lg = np.log(p[ok]), np.log(gt[ok])
            mp, mg = np.median(lp), np.median(lg)
            i = rng.choice(len(lp), min(3000, len(lp)), replace=False)
            A = acc[m.name]
            A["mp"].append(mp); A["mg"].append(mg)
            A["wp"].append(lp[i] - mp); A["wg"].append(lg[i] - mg)
    ds = a.dataset + (f"-{a.variant}" if a.variant else "")
    for name, A in acc.items():
        mp, mg = np.array(A["mp"]), np.array(A["mg"])
        wp, wg = np.concatenate(A["wp"]), np.concatenate(A["wg"])
        out = {"dataset": ds, "model": name, "n_images": len(mp),
               "between_slope": slope(mg, mp), "within_slope": slope(wg, wp),
               "median_scale_bias_log": float(np.median(mp - mg)),
               "between_corr": float(np.corrcoef(mg, mp)[0, 1]), "within_corr": float(np.corrcoef(wg, wp)[0, 1])}
        json.dump(out, open(os.path.join(ROOT, "results_range", f"compression__{ds}__{name}.json"), "w"))
        print(f"{ds:14s} {name:34s} between slope {out['between_slope']:.2f} (r {out['between_corr']:.2f})  "
              f"within slope {out['within_slope']:.2f} (r {out['within_corr']:.2f})  "
              f"scale bias x{np.exp(out['median_scale_bias_log']):.2f}", flush=True)


if __name__ == "__main__":
    main()
