"""Paper figures (static, print / light mode) from the result JSONs - no numbers typed by hand.

  fig_acc_vs_params : raw metric delta1 vs parameters (log x), one panel per zero-shot set.
                      Ours = b20dws v2 (mean of 3 seeds, bar = seed range), DepthART S/B/L (same harness,
                      GT intrinsics), other baselines in grey (foundation models get no GT K).
  fig_scale_vs_shape: raw metric delta1 vs scale+shift-aligned delta1 (d1_ssi), v2 vs DepthART S/B/L,
                      zero-shot sets and the NYU-like sets (in-domain for DepthART's NYU fine-tune).
  fig_latency       : (if outputs/latency_fair.json exists) ETH3D raw delta1 vs end-to-end latency on
                      this machine's GPU, same protocol (benchmark/latency_fair.py).
    python -m scripts.paper_figures      -> docs/figures/*.png + *.pdf
"""
import glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
SRC = ["results_v2", "results_depthart", "results_bench", "results_bf1v2", "results_ablation"]

# validated reference palette (dataviz skill, light mode), slots 1-4 in fixed order
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
})

V2 = [f"student-b20dws_v2_s{s}_last" for s in range(3)]
DA = [("depthart-s-indoor", "DepthART-S", 8.07), ("depthart-b-indoor", "DepthART-B", 15.20),
      ("depthart-l-indoor", "DepthART-L", 39.61)]       # params counted on the checkpoint we ran
OTHERS = [("v2-l+r9", "UniDepthV2-L", 354), ("v2-b+r9", "UniDepthV2-B", 97), ("v2-s+r9", "UniDepthV2-S", 34),
          ("moge2-l+r9", "MoGe-2-L", 326), ("moge2-b+r9", "MoGe-2-B", 104), ("moge2-s+r9", "MoGe-2-S", 35),
          ("yolo26n-depth+768", "YOLO26n-depth", 6.36)]
ZS = [("ibims", "IBims-1"), ("diode", "DIODE indoor"), ("eth3d", "ETH3D indoor")]
ALL = ZS + [("sun-raw", "SUN RGB-D*"), ("nyu-filled", "NYU-v2*")]


def depth(ds, tag):
    for d in SRC:
        p = os.path.join(ROOT, d, f"{ds}__{tag}.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))["depth"]
    return None


def v2stat(ds, key):
    v = [depth(ds, t)[key] * 100 for t in V2]
    m = sum(v) / len(v)
    return m, m - min(v), max(v) - m


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))


SHORT = {"UniDepthV2-L": "UDv2-L", "UniDepthV2-B": "UDv2-B", "UniDepthV2-S": "UDv2-S", "MoGe-2-L": "MoGe-L",
         "MoGe-2-B": "MoGe-B", "MoGe-2-S": "MoGe-S", "YOLO26n-depth": "YOLO26n"}


def _declutter(ax, pts, min_dx=0.16, min_dy=4.0):
    """Label points (x log-scaled) left to right, nudging a label down/up when it would hit the previous
    one (|dlog10 x| < min_dx and |dy| < min_dy). Returns nothing; draws annotations."""
    import math
    placed = []
    for x, y, lab in sorted(pts, key=lambda t: (t[0], -t[1])):
        dy = 3
        for (px, py, pdy) in placed:
            if abs(math.log10(x) - math.log10(px)) < min_dx and abs(y - py) < min_dy:
                dy = pdy - 9 if y <= py else pdy + 9
        placed.append((x, y, dy))
        ax.annotate(lab, (x, y), xytext=(3, dy), textcoords="offset points", fontsize=5.5, color=INK2)


def fig_acc_vs_params():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=False)
    for ax, (ds, title) in zip(axes, ZS):
        pts = []
        for tag, lab, p in OTHERS:
            d = depth(ds, tag)
            if d:
                ax.scatter(p, d["d1"] * 100, s=18, color=MUTED, zorder=2, edgecolor=SURF, linewidth=1)
                pts.append((p, d["d1"] * 100, SHORT[lab]))
        _declutter(ax, pts)
        xs, ys = [], []
        for tag, lab, p in DA:
            y = depth(ds, tag)["d1"] * 100
            xs.append(p); ys.append(y)
        for i, (x, y) in enumerate(zip(xs, ys)):
            ax.annotate("DA-" + "SBL"[i], (x, y), xytext=(0, -9), textcoords="offset points",
                        fontsize=6, color=INK2, ha="center")
        lo_y = min(ys + [p[1] for p in pts])
        ax.set_ylim(lo_y - 6, None)
        ax.plot(xs, ys, color=ORANGE, lw=1.5, zorder=3)
        ax.scatter(xs, ys, s=24, color=ORANGE, zorder=4, edgecolor=SURF, linewidth=1.2, label="DepthART S/B/L")
        m, lo, hi = v2stat(ds, "d1")
        ax.errorbar(5.04, m, yerr=[[lo], [hi]], color=BLUE, lw=1.2, capsize=2, zorder=5)
        ax.scatter([5.04], [m], s=40, color=BLUE, zorder=6, edgecolor=SURF, linewidth=1.2,
                   label="b20dws v2 (ours, 3 seeds)")
        ax.annotate("ours", (5.04, m), xytext=(4, 4), textcoords="offset points", fontsize=6.5,
                    color=INK, weight="bold")
        ax.set_xscale("log")
        ax.set_xlim(3.5, 700)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Parameters (M, log)")
    axes[0].set_ylabel("Raw metric δ1 (%) ↑")
    h, l = axes[0].get_legend_handles_labels()
    gh = plt.Line2D([], [], marker="o", ls="", color=MUTED, markersize=4)
    fig.legend(h + [gh], l + ["other baselines (no GT K)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout()
    save(fig, "fig_acc_vs_params")


def fig_scale_vs_shape():
    series = [("v2", "b20dws v2 (ours, 5.0M)", BLUE)] + \
             [(t, f"{lab} ({p:.1f}M)", c) for (t, lab, p), c in zip(DA, (ORANGE, AQUA, YELLOW))]
    # dot plot (not bars): the y axes do not start at 0, which is only honest for position marks
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=False)
    w = 0.16
    names = [n.replace(" indoor", "\nindoor").replace(" RGB-D", "\nRGB-D") for _, n in ALL]
    for ax, (key, title, ylim) in zip(axes, [("d1", "Raw metric δ1 (metres, no alignment)", (28, 100)),
                                            ("d1_ssi", "Aligned δ1 (scale + shift fitted per image)", (82, 99))]):
        for j, (tag, lab, col) in enumerate(series):
            xs = [i + (j - 1.5) * w for i in range(len(ALL))]
            if tag == "v2":
                st = [v2stat(ds, key) for ds, _ in ALL]
                ys = [s[0] for s in st]
                ax.errorbar(xs, ys, yerr=[[s[1] for s in st], [s[2] for s in st]], fmt="none",
                            ecolor=col, lw=1.0, capsize=1.5, zorder=4)
                ax.scatter(xs, ys, s=30, color=col, label=lab, zorder=5, edgecolor=SURF, linewidth=1.2)
            else:
                ys = [depth(ds, tag)[key] * 100 for ds, _ in ALL]
                ax.scatter(xs, ys, s=22, color=col, label=lab, zorder=3, edgecolor=SURF, linewidth=1)
        ax.axvline(2.5, color=AXIS, lw=0.8, ls=(0, (3, 2)))
        top = ylim[1] - 0.04 * (ylim[1] - ylim[0])
        ax.text(1.0, top, "zero-shot", ha="center", fontsize=6.5, color=INK2)
        ax.text(3.5, top, "NYU-like*", ha="center", fontsize=6.5, color=INK2)
        ax.set_xticks(range(len(ALL)), names, fontsize=6.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("δ1 (%) ↑")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09), fontsize=7)
    fig.tight_layout()
    save(fig, "fig_scale_vs_shape")


def fig_latency():
    p = os.path.join(ROOT, "outputs", "latency_fair.json")
    if not os.path.exists(p):
        print("skip fig_latency (no outputs/latency_fair.json yet)")
        return
    lat = json.load(open(p))
    rows = {(r["model"], r["precision"], r["scope"]): r for r in lat["rows"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, prec in zip(axes, ("fp32", "fp16")):
        v2ms = sorted(rows[(f"b20dws-v2-s{s}", prec, "e2e")]["median_ms"] for s in range(3))[1]
        m, lo, hi = v2stat("eth3d", "d1")
        xs, ys, lbs = [], [], []
        for tag, lab, _ in DA:
            sz = tag.split("-")[1]
            r, r0 = rows.get((f"depthart-{sz}", prec, "e2e")), rows.get((f"depthart-{sz} scan=0", prec, "e2e"))
            y = depth("eth3d", tag)["d1"] * 100
            ax.plot([r0["median_ms"], r["median_ms"]], [y, y], color=ORANGE, lw=1.5, alpha=0.6, zorder=2)
            ax.scatter([r["median_ms"]], [y], s=24, color=ORANGE, zorder=3, edgecolor=SURF, linewidth=1)
            ax.scatter([r0["median_ms"]], [y], s=24, facecolor=SURF, edgecolor=ORANGE, linewidth=1.2, zorder=3)
            off = {"s": (0, -10), "b": (0, 5), "l": (0, -10)}[sz]
            ax.annotate(lab, (r["median_ms"], y), xytext=off, textcoords="offset points", fontsize=6,
                        color=INK2, ha="right" if sz == "l" else "center")
        ax.errorbar(v2ms, m, yerr=[[lo], [hi]], color=BLUE, lw=1.2, capsize=2, zorder=4)
        ax.scatter([v2ms], [m], s=40, color=BLUE, zorder=5, edgecolor=SURF, linewidth=1.2)
        ax.annotate(f"ours ({v2ms:.1f} ms)", (v2ms, m), xytext=(5, 4), textcoords="offset points",
                    fontsize=6.5, color=INK, weight="bold")
        ax.set_xlim(0, None)
        ax.set_ylim(42, 62)
        ax.set_title(f"{prec.upper()}, end-to-end, batch 1, 640×480", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel(f"Median latency (ms) on {lat['env']['gpu'].replace('NVIDIA GeForce ', '')}")
    axes[0].set_ylabel("ETH3D raw metric δ1 (%) ↑")
    hs = [plt.Line2D([], [], marker="o", ls="", color=BLUE, markersize=5),
          plt.Line2D([], [], marker="o", ls="", color=ORANGE, markersize=4),
          plt.Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=ORANGE, markersize=4)]
    fig.legend(hs, ["b20dws v2 (ours)", "DepthART, as run (PyTorch scan)",
                    "DepthART, scan time removed (lower bound)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout()
    save(fig, "fig_latency")


if __name__ == "__main__":
    fig_acc_vs_params()
    fig_scale_vs_shape()
    fig_latency()
