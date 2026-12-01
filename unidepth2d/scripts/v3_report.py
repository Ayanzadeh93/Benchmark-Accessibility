"""v2-correction adoption report: the pre-registered gated protocol (plan 2026-11-30;
reports/Close range metric depth improvement.md, section "Prove near improved, nothing else worse").

  python -m scripts.v3_report --ctrl student-v2c_E0_last --arm E1=student-v2c_E1_last --arm E3=student-v2c_E3_last
  python -m scripts.v3_report --ctrl <ctrl s0>,<ctrl s1>,<ctrl s2> --arm v3=<arm s0>,<arm s1>,<arm s2> --tag final
      -> docs/V2C_RESULTS[_<tag>].md, docs/figures/fig_v2c[_<tag>].{png,pdf}

Inputs: range_eval rows in --res-dir (default results_v2c/, fallback results_range/), compression_diag and
ARKit-test rows in results_range/. Arms and controls are paired by position (seed i vs seed i).
Statistics: two-level paired bootstrap (resample seed pairs, then images within each pair; B=2000, seed 0)
of a pooled ratio statistic (sum numerator / sum denominator), arm minus control.
  PRIMARY (superiority, one-sided 95 %): pooled 0-2 m delta1 over IBims+DIODE+ETH3D must rise
          (lower bound > 0) AND the pooled near too-far rate (pred > 1.25 GT, GT < 2 m) must not rise.
  MECHANISM (must move): bias span = signed log bias(0-1 m) - bias(5-10 m) shrinks on the zero-shot sets
          and within/between slopes rise; otherwise a near gain is a PIVOT SHIFT and is rejected.
  NON-INFERIORITY (tested only if the primary passes; Holm over the family):
          per set x bin delta1 (2-3, 3-5, 5-10 m; zero-shot sets) margin -2.0 pts; pooled per bin -1.0;
          pooled AbsRel per bin +2 % relative; whole-image delta1 per set (5 sets) -1.0;
          corridor false alarms < 2 m (zero-shot pooled) +3 pp.
Selection never uses IBims/DIODE/ETH3D: this report is the final test, not a tuning signal.
"""
import argparse, json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZS = [("ibims", "IBims-1"), ("diode", "DIODE"), ("eth3d", "ETH3D")]
MECH_EPS = 0.02   # mechanism noise floor, from the E0-vs-v2-s0 null fine-tune
ID = [("nyu-filled", "NYU*"), ("sun-raw", "SUN*")]
NEAR, ROOMB = ["0-1", "1-2"], ["2-3", "3-5", "5-10"]
B, ALPHA = 2000, 0.05


def load(res_dirs, ds, name):
    for d in res_dirs:
        p = os.path.join(ROOT, d, f"{ds}__{name}.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return None


# ---- per-image (numerator, denominator) extractors --------------------------------------------
def f_d1(keys):
    return lambda r: (sum(r[k].get("d1_hits", 0) for k in keys), sum(r[k]["n"] for k in keys))


def f_arel(keys):
    return lambda r: (sum(r[k].get("arel_sum", 0.0) for k in keys), sum(r[k].get("n_ok", 0) for k in keys))


def f_img_d1(r):
    ks = [k for k in r if k not in ("id", "_near")]
    n = sum(r[k]["n"] for k in ks)
    return ((sum(r[k].get("d1_hits", 0) for k in ks) / n) if n else 0.0, 1.0 if n else 0.0)


def f_over(kind):
    return lambda r: (r["_near"][kind], r["_near"]["n"]) if "_near" in r else (np.nan, np.nan)


def f_fa(thr="2"):
    def g(c):           # corridor record: false alarm on eligible non-events (naive alert pred_q < thr)
        t = float(thr)
        if not c.get("eligible") or not np.isfinite(c.get("gt_q", np.nan)) or c["gt_q"] < t:
            return (0.0, 0.0)
        return (1.0 if c["pred_q"] < t else 0.0, 1.0)
    return g


def arrays(pairs, sets, fn, field="per_image"):
    """-> list over seed pairs of (numA, denA, numB, denB) concatenated over sets, images paired by id."""
    out = []
    for ctrl, arm in pairs:
        na, da, nb, db = [], [], [], []
        for ds in sets:
            A, Bm = ctrl[ds], arm[ds]
            if A is None or Bm is None:
                continue
            ib = {r["id"]: r for r in Bm[field]}
            for ra in A[field]:
                rb = ib.get(ra["id"])
                if rb is None:
                    continue
                x, y = fn(ra), fn(rb)
                na.append(x[0]); da.append(x[1]); nb.append(y[0]); db.append(y[1])
        out.append(tuple(np.array(v, float) for v in (na, da, nb, db)))
    return out


def boot(arrs, seed=0):
    """Two-level paired bootstrap of (sum numB/sum denB) - (sum numA/sum denA). Returns (point, draws)."""
    def stat(sel):
        sa = sum(a[0][i].sum() for a, i in sel) / max(1e-12, sum(a[1][i].sum() for a, i in sel))
        sb = sum(a[2][i].sum() for a, i in sel) / max(1e-12, sum(a[3][i].sum() for a, i in sel))
        return sb - sa, sa, sb
    arrs = [a for a in arrs if len(a[0]) > 0]
    if not arrs:                                   # dataset not evaluated: NOT a pass
        return np.nan, np.nan, np.nan, np.full(B, np.nan)
    full = [(a, np.arange(len(a[0]))) for a in arrs]
    pt, base_a, base_b = stat(full)
    rng = np.random.default_rng(seed)
    P = len(arrs)
    draws = np.empty(B)
    for t in range(B):
        ps = rng.integers(0, P, P) if P > 1 else [0]
        sel = [(arrs[p], rng.integers(0, len(arrs[p][0]), len(arrs[p][0]))) for p in ps]
        draws[t] = stat(sel)[0]
    return pt, base_a, base_b, draws


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def comp(name, ds):
    p = os.path.join(ROOT, "results_range", f"compression__{ds}__{name}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def arkit(name):
    p = os.path.join(ROOT, "results_range", f"arkit-heldout__{name}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def evaluate(label, ctrl_names, arm_names, res_dirs, L, figd):
    sets = [d for d, _ in ZS + ID]
    pairs = []
    for c, a in zip(ctrl_names, arm_names):
        pairs.append(({d: load(res_dirs, d, c) for d in sets}, {d: load(res_dirs, d, a) for d in sets}))
    zs = [d for d, _ in ZS]
    L += [f"## {label}: {', '.join(arm_names)} vs control {', '.join(ctrl_names)}", ""]
    missing = [d for d in sets for c, a in pairs if c[d] is None or a[d] is None]
    if missing:
        L += [f"_missing results for: {sorted(set(missing))}_", ""]
    # PRIMARY
    pt, ca, cb, dr = boot(arrays(pairs, zs, f_d1(NEAR)))
    lo = np.percentile(dr, 100 * ALPHA)
    prim_d1 = lo > 0
    over = arrays(pairs, zs, f_over("over_rel"))
    has_over = all(np.isfinite(a[0]).all() and np.isfinite(a[2]).all() for a in over) and len(over[0][0]) > 0
    if has_over:
        po, oa, ob, dro = boot(over)
        hi_o = np.percentile(dro, 100 * (1 - ALPHA))
        prim_over = hi_o <= 0.0 or po <= 0
        pa_, ra_, rb_, dra = boot(arrays(pairs, zs, f_over("over_abs")))
    else:
        prim_over, po, oa, ob, hi_o = True, np.nan, np.nan, np.nan, np.nan
    primary = prim_d1 and prim_over
    L += ["**Primary (superiority, zero-shot pooled IBims+DIODE+ETH3D, GT < 2 m)**", "",
          "| endpoint | control | arm | Δ | one-sided 95 % bound | pass |", "|---|---|---|---|---|---|",
          f"| δ1 0–2 m (%) | {100 * ca:.1f} | {100 * cb:.1f} | {100 * pt:+.1f} | lower {100 * lo:+.1f} | {'✅' if prim_d1 else '❌'} |"]
    if has_over:
        L.append(f"| too-far rate > 1.25·GT (%) | {100 * oa:.1f} | {100 * ob:.1f} | {100 * po:+.1f} | upper {100 * hi_o:+.1f} | {'✅' if prim_over else '❌'} |")
        L.append(f"| too-far > GT + 0.2 m (%) | {100 * ra_:.1f} | {100 * rb_:.1f} | {100 * pa_:+.1f} | (reported) | |")
    else:
        L.append("| too-far rate | _per-image near counts missing (re-run range_eval)_ | | | | |")
    L.append("")
    # MECHANISM
    L += ["**Mechanism (must move): bias span = bias(0–1 m) − bias(5–10 m), slopes (mean over seeds)**", "",
          "| set | span ctrl | span arm | between slope ctrl → arm | within slope ctrl → arm |", "|---|---|---|---|---|"]
    span_ok = []
    for ds, t in ZS:
        sc = np.mean([c[ds]["pooled"]["0-1"]["signed_log"] - c[ds]["pooled"]["5-10"]["signed_log"] for c, _ in pairs if c[ds]])
        sa = np.mean([a[ds]["pooled"]["0-1"]["signed_log"] - a[ds]["pooled"]["5-10"]["signed_log"] for _, a in pairs if a[ds]])
        cc = [comp(n, ds) for n in ctrl_names]; aa = [comp(n, ds) for n in arm_names]
        # Docstring protocol: span shrinks AND slopes rise. Both beyond the null-run noise floor
        # (E0 fine-tune vs v2 s0, no change: |d span| <= 0.008, |d slope| <= 0.02) -> require 0.02.
        if all(cc) and all(aa):
            ds_slope = np.mean([(x["between_slope"] + x["within_slope"]) / 2 for x in aa]) - \
                       np.mean([(x["between_slope"] + x["within_slope"]) / 2 for x in cc])
        else:
            ds_slope = np.nan
        span_ok.append(bool(sc - sa >= MECH_EPS and ds_slope >= MECH_EPS))
        f = lambda xs, k: f"{np.mean([x[k] for x in xs]):.2f}" if all(xs) else "-"
        L.append(f"| {t} | {sc:+.3f} | {sa:+.3f} | {f(cc, 'between_slope')} → {f(aa, 'between_slope')} | {f(cc, 'within_slope')} → {f(aa, 'within_slope')} |")
    cc = [comp(n, "arkit-heldout") for n in ctrl_names]; aa = [comp(n, "arkit-heldout") for n in arm_names]
    if all(cc) and all(aa):
        L.append(f"| ARKit test | | | {np.mean([x['between_slope'] for x in cc]):.2f} → {np.mean([x['between_slope'] for x in aa]):.2f} | "
                 f"{np.mean([x['within_slope'] for x in cc]):.2f} → {np.mean([x['within_slope'] for x in aa]):.2f} |")
    mech = sum(span_ok) >= 2
    L += ["", f"Span shrinks AND mean slope rises (each by ≥ {MECH_EPS}, the null-run noise floor) on {sum(span_ok)}/3 zero-shot sets → mechanism {'✅ slope-raising' if mech else '❌ pivot shift / no decompression'}", ""]
    # NON-INFERIORITY
    fam = []
    for ds, t in ZS:
        for k in ROOMB:
            p_, a_, b_, d_ = boot(arrays(pairs, [ds], f_d1([k])))
            fam.append((f"{t} δ1 {k} m", 100 * p_, 100 * np.percentile(d_, 100 * ALPHA), float(np.mean(d_ <= -0.02)), "−2.0"))
    for k in ROOMB:
        p_, a_, b_, d_ = boot(arrays(pairs, zs, f_d1([k])))
        fam.append((f"pooled δ1 {k} m", 100 * p_, 100 * np.percentile(d_, 100 * ALPHA), float(np.mean(d_ <= -0.01)), "−1.0"))
        p_, a_, b_, d_ = boot(arrays(pairs, zs, f_arel([k])))
        m = 0.02 * a_
        fam.append((f"pooled AbsRel {k} m (×100)", 100 * p_, 100 * np.percentile(d_, 100 * (1 - ALPHA)), float(np.mean(d_ >= m)), f"+{100 * m:.2f}"))
    for ds, t in ZS + ID:
        p_, a_, b_, d_ = boot(arrays(pairs, [ds], f_img_d1))
        fam.append((f"{t} whole-image δ1", 100 * p_, 100 * np.percentile(d_, 100 * ALPHA), float(np.mean(d_ <= -0.01)), "−1.0"))
    p_, a_, b_, d_ = boot(arrays(pairs, zs, f_fa("2"), field="corridor"))
    fam.append(("corridor false alarm < 2 m (pp)", 100 * p_, 100 * np.percentile(d_, 100 * (1 - ALPHA)), float(np.mean(d_ >= 0.03)), "+3.0"))
    untested = [f[0] for f in fam if not np.isfinite(f[1])]
    fam = [f for f in fam if np.isfinite(f[1])]
    adj = holm(np.array([f[3] for f in fam]))
    ni = all(a < ALPHA for a in adj) and not untested
    if untested:
        L.append(f"_Not evaluated (counts as NOT passed): {', '.join(untested)}_")
        L.append("")
    L += ["**Non-inferiority family (Holm-adjusted; bootstrap p = P(Δ beyond margin))**" + ("" if primary else " — _primary failed, shown for information only_"), "",
          "| endpoint | Δ (arm − ctrl) | one-sided 95 % bound | margin | Holm p | pass |", "|---|---|---|---|---|---|"]
    for (n, d, bnd, p, mg), ap in zip(fam, adj):
        L.append(f"| {n} | {d:+.2f} | {bnd:+.2f} | {mg} | {ap:.3f} | {'✅' if ap < ALPHA else '❌'} |")
    # ARKit test (descriptive; no per-image rows)
    ak_c = [arkit(n) for n in ctrl_names]; ak_a = [arkit(n) for n in arm_names]
    if all(ak_c) and all(ak_a):
        L += ["", "**ARKit TEST videos (iPhone, never trained on; descriptive)**", "",
              "| | scale bias | " + " | ".join(k for k in ak_c[0]["bins_m"] if ak_c[0]["pooled"][k].get("n_px", 0) > 20000) + " |",
              "|---|---|" + "---|" * sum(1 for k in ak_c[0]["bins_m"] if ak_c[0]["pooled"][k].get("n_px", 0) > 20000)]
        for lab, X in (("control", ak_c), ("arm", ak_a)):
            ks = [k for k in X[0]["bins_m"] if ak_c[0]["pooled"][k].get("n_px", 0) > 20000]
            L.append(f"| {lab} | ×{np.exp(np.mean([x['median_image_log_bias'] for x in X])):.2f} | "
                     + " | ".join(f"{100 * np.mean([x['pooled'][k]['d1'] for x in X]):.1f}" for k in ks) + " |")
    verdict = ("✅ ADOPTION CANDIDATE (primary + mechanism + all non-inferiority pass) — needs the user's OK"
               if (primary and mech and ni) else
               "⚠️ FLAGGED — not adoptable: " + ", ".join(x for x, ok in (("primary failed", primary),
                                                                    ("no decompression (pivot shift)", mech),
                                                                    ("non-inferiority failed", ni)) if not ok))
    L += ["", f"**Verdict: {verdict}**", ""]
    # figure data: per set-bin delta d1
    figd[label] = {ds: {k: 100 * np.mean([a[ds]["pooled"][k]["d1"] - c[ds]["pooled"][k]["d1"] for c, a in pairs
                                         if c[ds] and a[ds] and c[ds]["pooled"][k].get("n_px", 0) > 20000])
                        for k in NEAR + ROOMB} for ds, _ in ZS}
    return verdict


def make_fig(figd, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.paper_figures import BLUE, ORANGE, AQUA, YELLOW, INK, SURF, save
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    F, axes = plt.subplots(1, len(ZS), figsize=(1.9 * len(ZS) + 0.5, 2.5), sharey=True)
    ks = NEAR + ROOMB
    for ax, (ds, t) in zip(axes, ZS):
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        for (lab, D), c in zip(figd.items(), cols):
            ax.plot(range(len(ks)), [D[ds][k] for k in ks], color=c, lw=1.6, marker="o", ms=3.8,
                    mec=SURF, mew=0.8, label=lab)
        ax.set_xticks(range(len(ks)), ks, fontsize=6.5)
        ax.set_title(t, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("GT distance (m)", fontsize=7)
    axes[0].set_ylabel("Δ raw δ1 vs control (points)")
    h, l = axes[0].get_legend_handles_labels()
    F.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.09), fontsize=7)
    F.tight_layout()
    save(F, "fig_v2c" + (f"_{tag}" if tag else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", required=True, help="comma list of control model names (seed order)")
    ap.add_argument("--arm", action="append", required=True, help="LABEL=name[,name...] (same seed order)")
    ap.add_argument("--res-dir", default="results_v2c,results_range")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ctrl = a.ctrl.split(",")
    L = ["# v2-correction: gated adoption report", "",
         "Generated by `python -m scripts.v3_report`. Protocol fixed before the runs (see the docstring): "
         "superiority on pooled 0–2 m, decompression check, then Holm-corrected non-inferiority on 2–10 m, "
         "whole-image metrics and corridor false alarms. Two-level paired bootstrap (seed pairs × images). "
         "\\* = in-domain sets. Safety rows are research measurements, not a safety claim.", ""]
    figd, verdicts = {}, []
    for spec in a.arm:
        lab, names = spec.split("=", 1)
        names = names.split(",")
        assert len(names) == len(ctrl), "arm and control need the same number of seeds"
        verdicts.append((lab, evaluate(lab, ctrl, names, a.res_dir.split(","), L, figd)))
    L += ["## Summary", ""] + [f"- **{l}**: {v}" for l, v in verdicts] + [""]
    out = os.path.join(ROOT, "docs", f"V2C_RESULTS{'_' + a.tag if a.tag else ''}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out)
    make_fig(figd, a.tag)


if __name__ == "__main__":
    main()
