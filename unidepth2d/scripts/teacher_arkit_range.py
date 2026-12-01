"""Diagnostic: is v2's near-range / ARKit scale bias inherited from the teacher?
Scores any model (default: the teacher UniDepthV2-L, 'v2-l', own camera estimate like range_eval) on the
held-out ARKitScenes videos (crc32(video) % 5 == 0, the same split as benchmark/near_correction.py) by
GT distance, plus the global log-scale bias.
    python -m scripts.teacher_arkit_range --model v2-l --model student:<ckpt>
      -> results_range/arkit-heldout__<model>.json
"""
import argparse, json, os, time

import cv2
import numpy as np
import torch

from benchmark.near_correction import arkit_rows, load_arkit
from benchmark.range_eval import image_bins, pool, BINS, bin_key
from benchmark.run_bench import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--use-gt-cam", action="store_true", help="official models: feed GT K")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for r in arkit_rows() if r["heldout"]]
    for spec in a.model:
        m = build_model(spec, dev, a.use_gt_cam, None)
        per, slog = [], []
        for r in rows:
            rgb, gt, K, mask = load_arkit(r)
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            per.append(image_bins(gt, p, mask))
            ok = mask & np.isfinite(p) & (p > 0)
            slog.append(float(np.median(np.log(p[ok]) - np.log(gt[ok]))))
        name = m.name                       # official models already carry "+gtcam" when GT K is used
        out = {"dataset": "arkit-heldout", "model": name, "n_images": len(rows),
               "bins_m": [bin_key(*b) for b in BINS], "pooled": pool(per),
               "median_image_log_bias": float(np.median(slog)), "date": time.strftime("%Y-%m-%d %H:%M")}
        p = os.path.join(ROOT, "results_range", f"arkit-heldout__{name}.json")
        json.dump(out, open(p, "w", encoding="utf-8"))
        print(f"{name}: scale bias x{np.exp(out['median_image_log_bias']):.3f}  " + "  ".join(
            f"{k}:{v['d1'] * 100:.1f}/{v['signed_log']:+.2f}" for k, v in out["pooled"].items() if v.get("n_px")),
            flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
