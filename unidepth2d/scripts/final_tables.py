"""Paper-style comparison tables: our students next to every baseline, zero-shot sets first.

  python -m scripts.final_tables      -> writes docs/FINAL_RESULTS.md

Reads the per-run JSON aggregates ('depth' block) from results_bench / results_bf1v2 /
results_ablation. One row per model; a missing file prints '—'. Nothing is recomputed.
Main model = b20dws v2 (results_v2, seeds 0/1/2) with a mean ± half-range row. v1 (b20dws +
abl_rep1 + abl_rep2) is shown as one draft-record mean row; its per-run rows live in
docs/drafts/FINAL_RESULTS_v1.md.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = ["results_bench", "results_ablation", "results_bf1v2", "results_v2"]

# (file tag, display name, params M, GPU ms @640x480, group). Params/latency from docs/ALL_RESULTS.md
# and the fps bench; None = not measured.
MODELS = [
    ("v2-l+r9", "UniDepthV2-L (teacher)", 354, 132.7, "Foundation (no GT K)"),
    ("v2-b+r9", "UniDepthV2-B", 97, 65.7, "Foundation (no GT K)"),
    ("v2-s+r9", "UniDepthV2-S", 34, 34.7, "Foundation (no GT K)"),
    ("moge2-l+r9", "MoGe-2-L", 326, 195.2, "Foundation (no GT K)"),
    ("moge2-b+r9", "MoGe-2-B", 104, 105.1, "Foundation (no GT K)"),
    ("moge2-s+r9", "MoGe-2-S", 35, 82.9, "Foundation (no GT K)"),
    ("unik3d-b+r9", "UniK3D-B", None, 66.6, "Foundation (no GT K)"),
    ("unik3d-s+r9", "UniK3D-S", None, 36.6, "Foundation (no GT K)"),
    ("yolo26n-depth+768", "YOLO26n-depth", 6.36, None, "Small baseline"),
    ("student-S16_prox", "S16 (ours, earlier)", 15.5, 20.2, "Our students (GT K)"),
    ("student-S21_scale2", "S21 (ours, earlier)", 15.5, None, "Our students (GT K)"),
    ("student-b1_mix", "b1_mix", 5.1, 10.0, "Our students (GT K)"),
    ("student-b10_last", "b10", 5.12, 15.2, "Our students (GT K)"),
    ("student-b20core_last", "b20core", 5.18, 13.1, "Our students (GT K)"),
    ("student-b20dws_v2_s0_last", "b20dws v2 (seed 0)", 5.04, 14.9, "Our students (GT K)"),
    ("student-b20dws_v2_s1_last", "b20dws v2 (seed 1)", 5.04, 14.9, "Our students (GT K)"),
    ("student-b20dws_v2_s2_last", "b20dws v2 (seed 2)", 5.04, 14.9, "Our students (GT K)"),
]
# v2 = main model (v1 recipe minus fov, seeds 0/1/2). v1 = previous recipe, shown only as one mean row;
# its per-run tables are kept in docs/drafts/FINAL_RESULTS_v1.md.
MEANS = [
    ("**b20dws v2 (main), mean of {k} seeds ± half-range**",
     ["student-b20dws_v2_s0_last", "student-b20dws_v2_s1_last", "student-b20dws_v2_s2_last"]),
    ("b20dws v1 (draft record), mean of {k} runs ± half-range",
     ["student-b20dws_last", "student-abl_rep1_last", "student-abl_rep2_last"]),
]
ZS = [("ibims", "IBims-1", 100), ("diode", "DIODE val/indoors", 325), ("eth3d", "ETH3D indoor", 219)]
INDOM = [("nyu-filled", "NYU-v2 654 (filled)", 654), ("sun-raw", "SUN RGB-D (raw)", 4396)]
METRICS = [("d1", True, "δ1 ↑"), ("arel", False, "AbsRel ↓"), ("rmse", False, "RMSE ↓"), ("d1_si", True, "δ1-SI ↑")]


def load(ds, tag):
    """depth block (+ bF1 v2 if present) for one dataset/model, first source that has it."""
    out = None
    for d in SRC:
        p = os.path.join(ROOT, d, f"{ds}__{tag}.json")
        if not os.path.exists(p):
            continue
        j = json.load(open(p, encoding="utf-8"))
        if out is None and "depth" in j:
            out = dict(j["depth"])
        agg = (j.get("boundary_f1") or {}).get("aggregate") or {}
        v2 = (agg.get("bf1_si_v2") or {}).get("bf1")
        if out is not None and v2 is not None:
            out["bf1"] = v2
    return out


def fmt(v, pct):
    if v is None:
        return "—"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def mean_row(ds, tags):
    runs = [m for m in (load(ds, t) for t in tags) if m]
    if len(runs) < 2:
        return None, 0
    res = {}
    for k, pct, _ in METRICS + [("bf1", True, "")]:
        vals = [r[k] for r in runs if r.get(k) is not None]
        if len(vals) == len(runs):
            res[k] = (sum(vals) / len(vals), max(vals) - min(vals))
    return res, len(runs)


def table(sets, with_bf1):
    lines = []
    for ds, name, n in sets:
        bf = with_bf1 and ds == "ibims"
        head = "| Group | Model | Params (M) | GPU ms | " + " | ".join(h for _, _, h in METRICS) + (" | bF1 ↑ |" if bf else " |")
        lines += [f"### {name} (n={n})", "", head, "|" + "---|" * (head.count("|") - 1)]
        for tag, disp, par, ms, grp in MODELS:
            m = load(ds, tag)
            if m is None:
                continue
            cells = [fmt(m.get(k), pct) for k, pct, _ in METRICS]
            if bf:
                cells.append(fmt(m.get("bf1"), True) if m.get("bf1") is not None else "—")
            lines.append(f"| {grp} | {disp} | {par if par is not None else '—'} | {ms if ms is not None else '—'} | "
                         + " | ".join(cells) + " |")
        for label, tags in MEANS:
            mr, k = mean_row(ds, tags)
            if not mr:
                continue
            cells = [f"{fmt(mr[key][0], pct)} ± {fmt(mr[key][1] / 2, pct)}" if key in mr else "—"
                     for key, pct, _ in METRICS]
            if bf:
                cells.append(f"{fmt(mr['bf1'][0], True)}" if "bf1" in mr else "—")
            lines.append(f"| Our students (GT K) | {label.format(k=k)} | 5.04 | 14.9 | "
                         + " | ".join(cells) + " |")
        lines.append("")
    return lines


def main():
    out = ["# Final comparison tables (auto-generated by scripts/final_tables.py)", "",
           "δ1, δ1-SI and bF1 in %; AbsRel unitless; RMSE in m. δ1/AbsRel/RMSE are raw metric depth "
           "(no alignment). δ1-SI = after median scale alignment (shape only, uses GT). bF1 = boundary F1 v2 "
           "(scale-invariant). Students get GT intrinsics; foundation models predict their own camera. "
           "GPU ms at 640×480; students timed from a prepared tensor, foundation models through their "
           "native infer() (not identical protocols). '—' = not measured.", "",
           "**Main model: b20dws v2** = the v1 recipe minus fov (3 seeds; the leave-one-out ablation showed fov "
           "hurts DIODE). v1 is kept as a draft record: one mean row here, full per-run tables in "
           "docs/drafts/FINAL_RESULTS_v1.md. v1 vs v2 paired tests: python -m scripts.v1_vs_v2.", "",
           "## Zero-shot sets (no image from these datasets in any student's training)", ""]
    out += table(ZS, with_bf1=True)
    out += ["## In-domain for our students (NYU-v2 and SUN RGB-D are in the v1 training mix)", "",
            "Not a zero-shot comparison: our students saw NYU/SUN training images (and 50 NYU-test ids via "
            "own rows). Foundation models also trained on NYU-like data in some cases.", ""]
    out += table(INDOM, with_bf1=False)
    txt = "\n".join(out)
    open(os.path.join(ROOT, "docs", "FINAL_RESULTS.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
