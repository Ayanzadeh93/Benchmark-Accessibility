"""Qualitative depth panel for slides: RGB | GT | teacher | v2 | DepthART-S | DepthART-L on IBims-1.

Two-env tool (the teacher needs the `depth` conda env):
  python -m scripts.qual_panel predict --models student:<ckpt>,depthart-s,depthart-l
  conda run -n depth python -m scripts.qual_panel predict --models v2-l
  python -m scripts.qual_panel compose      -> docs/figures/fig_qual.png
Predictions are raw metric (GT intrinsics), no alignment; one shared colour scale per row (GT 2-98 %),
so a too-far or too-near prediction shows as a colour shift. Images: fixed IBims ids (QUAL_IDX), not
cherry-picked by error.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "qual")
QUAL_IDX = [15, 30, 55, 80]         # spaced over the 100 sorted IBims images (5 = a flat door, dropped)
COLS = [("gt", "Ground truth"), ("v2-l", "Teacher UniDepthV2-L (354M)"),
        ("v2", "b20dws v2 (5.0M, ours)"), ("depthart-s", "DepthART-S (6.0M)"), ("depthart-l", "DepthART-L (32.6M)")]


def samples():
    from benchmark.datasets_tier1 import LOADERS
    for i, s in enumerate(LOADERS["ibims"]()):
        if i in QUAL_IDX:
            yield i, s
        if i > max(QUAL_IDX):
            break


def predict(models):
    import cv2, torch
    from benchmark.run_bench import build_model
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = list(samples())
    for i, s in data:
        np.save(f"{OUT}/rgb_{i}.npy", s.rgb); np.save(f"{OUT}/gt_{i}.npy", np.where(s.valid, s.gt, np.nan))
    for spec in models:
        key = "v2" if spec.startswith("student:") else spec
        m = build_model(spec, dev, True, None)
        for i, s in data:
            p = np.asarray(m.predict(s.rgb, s.K)["depth"], np.float32)
            if p.shape != s.gt.shape:
                p = cv2.resize(p, (s.gt.shape[1], s.gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            np.save(f"{OUT}/{key}_{i}.npy", p)
        print("done", key, flush=True)
        del m; torch.cuda.empty_cache()


def compose():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.paper_figures import save
    n = len(QUAL_IDX)
    F, ax = plt.subplots(n, len(COLS) + 1, figsize=(2.3 * (len(COLS) + 1), 1.8 * n + 0.5))
    for r, i in enumerate(QUAL_IDX):
        gt = np.load(f"{OUT}/gt_{i}.npy")
        lo, hi = np.nanpercentile(gt, [2, 98])
        med = np.nanmedian(gt)                      # at least x1.6 around the median, so a flat scene
        lo, hi = min(lo, med / 1.6), max(hi, med * 1.6)   # does not saturate every prediction
        ax[r, 0].imshow(np.load(f"{OUT}/rgb_{i}.npy"))
        for c, (k, lab) in enumerate(COLS, 1):
            f = f"{OUT}/{k}_{i}.npy"
            d = np.load(f) if os.path.exists(f) else np.full_like(gt, np.nan)
            im = ax[r, c].imshow(d, cmap="turbo_r", vmin=lo, vmax=hi)
            if k != "gt":
                ok = np.isfinite(gt) & np.isfinite(d) & (d > 0)
                d1 = 100 * np.mean(np.maximum(d[ok] / gt[ok], gt[ok] / d[ok]) < 1.25) if ok.any() else np.nan
                ax[r, c].text(0.03, 0.05, f"δ1 {d1:.0f}%", transform=ax[r, c].transAxes, fontsize=7,
                              color="white", bbox=dict(fc="#14213D", ec="none", alpha=0.75, pad=1.5))
            if r == 0:
                ax[r, c].set_title(lab, fontsize=7.5)
        ax[r, 0].set_title("RGB" if r == 0 else "", fontsize=7.5)
        cb = F.colorbar(im, ax=ax[r, -1], fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6); cb.set_label("m", fontsize=6)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    F.tight_layout()
    save(F, "fig_qual")


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[sys.argv.index("--models") + 1].split(","))
    else:
        compose()
