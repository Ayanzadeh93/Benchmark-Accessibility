"""v2-correction Phase 4: offline simulation of per-frame metric scale correction from sparse phone
anchors (ARKit feature points) for b20dws v2, on ARKitScenes TEST videos (crc32(video) % 5 == 0; never
used for fitting or training).

Anchors: N GT pixels per frame drawn from textured pixels (top-30 % image gradient, where VIO features
live), depth noise log-normal sigma 0.05, an outlier fraction replaced by uniform 0.3-8 m.
Estimator (single log-scale; v2 is already metric): 1-point RANSAC (64 hypotheses, inlier |r - h| < 0.2
log) then median of inlier residuals r = log z_anchor - log z_pred. GUARD: accept only with >= 10
inliers and inlier ratio >= 0.5; clamp scale to [0.7, 1.4]; per-video gated EMA (0.7 old / 0.3 new on
accepted frames, otherwise decay 10 % toward 1.0); before any accepted frame -> raw model (fallback).
Also: 'oracle' = exact per-image GT median scale (upper bound for any single-scale method).
Literature basis: Marsal et al. arXiv 2412.14103 (per-image RANSAC alignment), VI-Depth ICRA 2023,
Yang et al. arXiv 2509.08159 (>= 10 features/frame).
    python -m scripts.anchor_sim  -> docs/ANCHOR_SIM_RESULTS.md, docs/figures/fig_anchor_sim.{png,pdf}
"""
import json, os, time

import cv2
import numpy as np
import torch

from benchmark.near_correction import arkit_rows, load_arkit
from benchmark.range_eval import image_bins, pool
from benchmark.run_bench import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = "C:/Tim/nature/unidepth2d/outputs/checkpoints"
SEEDS = [0, 1, 2]
CONDS = [(20, 0.1), (50, 0.1), (150, 0.1), (50, 0.3)]
KEYS = ["0-1", "1-2", "2-3", "3-5"]


def ransac_scale(r, rng, thr=0.2, hyp=64):
    if len(r) == 0:
        return None, 0
    best = None
    for h in r[rng.integers(0, len(r), min(hyp, len(r)))]:
        inl = np.abs(r - h) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    return float(np.median(r[best])), int(best.sum())


def main():
    rows = sorted([r for r in arkit_rows() if r["heldout"]], key=lambda r: r["id"])   # video, then time
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}            # (seed, cond) -> {"raw": [...bins], "anch": [...], "acc": n_accept}
    for sd in SEEDS:
        m = build_model(f"student:{CK}/b20dws_v2_s{sd}_last/best.pt", dev, False, None)
        rng = np.random.default_rng(sd)
        state = {c: {"vid": None, "s": 0.0, "have": False} for c in CONDS + ["oracle"]}
        R = {c: {"raw": [], "cor": [], "acc": 0, "n": 0} for c in CONDS + ["oracle"]}
        t0 = time.time()
        for r in rows:
            rgb, gt, K, mask = load_arkit(r)
            p = np.asarray(m.predict(rgb, K)["depth"], dtype=np.float32)
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            raw_bins = image_bins(gt, p, mask)
            okp = np.isfinite(p) & (p > 0) & mask
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gm = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            cand = np.flatnonzero(okp & (gm >= np.percentile(gm[okp], 70) if okp.any() else okp))
            for c in CONDS + ["oracle"]:
                st = state[c]
                if st["vid"] != r["video"]:
                    st.update(vid=r["video"], s=0.0, have=False)
                if c == "oracle":
                    s = float(np.median(np.log(gt[okp]) - np.log(p[okp]))) if okp.any() else 0.0
                    corr = p * np.exp(s)
                    R[c]["acc"] += 1
                else:
                    N, q = c
                    acc = False
                    if len(cand) >= 10:
                        idx = rng.choice(cand, min(N, len(cand)), replace=False)
                        z = gt.ravel()[idx] * np.exp(rng.normal(0, 0.05, len(idx)))
                        out = rng.random(len(idx)) < q
                        z[out] = rng.uniform(0.3, 8.0, out.sum())
                        rr = np.log(z) - np.log(p.ravel()[idx])
                        s_hat, n_in = ransac_scale(rr, rng)
                        if s_hat is not None and n_in >= 10 and n_in / len(idx) >= 0.5:
                            s_hat = float(np.clip(s_hat, np.log(0.7), np.log(1.4)))
                            st["s"] = s_hat if not st["have"] else 0.7 * st["s"] + 0.3 * s_hat
                            st["have"] = acc = True
                    if not acc:
                        st["s"] *= 0.9
                    R[c]["acc"] += int(acc)
                    corr = p * np.exp(st["s"]) if st["have"] else p
                R[c]["n"] += 1
                R[c]["raw"].append(raw_bins)
                R[c]["cor"].append(image_bins(gt, corr, mask))
        print(f"seed {sd}: {len(rows)} frames {time.time() - t0:.0f}s", flush=True)
        for c in R:
            res[(sd, c)] = R[c]
        del m
        torch.cuda.empty_cache()
    report(res)


def boot(raw, cor, k, B=2000, seed=0):
    h_a = np.array([r[k].get("d1_hits", 0) for r in raw], float)
    h_b = np.array([r[k].get("d1_hits", 0) for r in cor], float)
    n = np.array([r[k]["n"] for r in raw], float)
    keep = n > 0
    h_a, h_b, n = h_a[keep], h_b[keep], n[keep]
    if n.sum() == 0:
        return "-"
    idx = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))
    d = (h_b[idx].sum(1) - h_a[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return "better" if lo > 0 else "worse" if hi < 0 else "tie"


def report(res):
    name = lambda c: "oracle (GT median scale)" if c == "oracle" else f"{c[0]} anchors, {int(100 * c[1])}% outliers"
    L = ["# Per-frame anchor scale correction on the phone (simulation, ARKitScenes test videos)", "",
         "Generated by `python -m scripts.anchor_sim`. b20dws v2 (3 seeds) on ARKitScenes TEST videos "
         "(iPhone, never used for training or fitting). Sparse metric anchors simulate ARKit feature points: "
         "textured pixels, depth noise σ 0.05 log, outliers uniform 0.3–8 m. Single log-scale per frame via "
         "1-point RANSAC + median, guarded (≥10 inliers, inlier ratio ≥ 0.5, clamp ×0.7–1.4, per-video gated "
         "EMA, fallback to the raw model). Raw metric δ1 (%) by GT distance, mean of 3 seeds; tests = paired "
         "image bootstrap corrected vs raw per seed [better/tie/worse]. Simulation only: real ARKit feature "
         "noise and counts differ by device and scene.", "",
         "| condition | accepted frames | " + " | ".join(f"{k} m raw → corrected (tests)" for k in KEYS) + " |",
         "|---|---|" + "---|" * len(KEYS)]
    conds = CONDS + ["oracle"]
    fig = {}
    for c in conds:
        rows = [res[(s, c)] for s in SEEDS]
        acc = np.mean([r["acc"] / r["n"] for r in rows])
        cells, fig[name(c)] = [], []
        for k in KEYS:
            ra = np.mean([pool(r["raw"])[k]["d1"] * 100 for r in rows])
            co = np.mean([pool(r["cor"])[k]["d1"] * 100 for r in rows])
            t = [boot(r["raw"], r["cor"], k) for r in rows]
            cells.append(f"{ra:.1f} → {co:.1f} ({t.count('better')}/{t.count('tie')}/{t.count('worse')})")
            fig[name(c)].append(co - ra)
        L.append(f"| {name(c)} | {100 * acc:.0f}% | " + " | ".join(cells) + " |")
    bias = {c: (np.mean([pool(res[(s, c)]['raw'])['0-1']['signed_log'] for s in SEEDS]),
                np.mean([pool(res[(s, c)]['cor'])['0-1']['signed_log'] for s in SEEDS])) for c in conds}
    L += ["", "0–1 m signed log bias (> 0 = too far), raw → corrected: "
          + "; ".join(f"{name(c)}: {b[0]:+.2f} → {b[1]:+.2f}" for c, b in bias.items()), "",
          "Any 'worse' test count ≥ 2 in a bin is a FLAG for that condition."]
    out = os.path.join(ROOT, "docs", "ANCHOR_SIM_RESULTS.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump({k: v for k, v in fig.items()}, open(os.path.join(ROOT, "outputs", "anchor_sim_fig.json"), "w"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.paper_figures import BLUE, ORANGE, AQUA, YELLOW, INK2, SURF, save
    F, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    for (lab, ys), col in zip(fig.items(), [AQUA, BLUE, YELLOW, ORANGE, INK2]):
        ax.plot(range(len(KEYS)), ys, color=col, lw=1.6, marker="o", ms=4, mec=SURF, mew=0.8, label=lab,
                ls=(0, (3, 2)) if lab.startswith("oracle") else "-")
    ax.set_xticks(range(len(KEYS)), KEYS)
    ax.set_xlabel("GT distance (m)")
    ax.set_ylabel("Δ raw δ1 vs no anchors (points)")
    ax.legend(fontsize=6.5, frameon=False)
    F.tight_layout()
    save(F, "fig_anchor_sim")


if __name__ == "__main__":
    main()
