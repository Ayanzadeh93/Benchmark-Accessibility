"""b20dws v2 (3 seeds) vs DepthART S/B/L (ACM MM 2026, indoor metric), all run in OUR harness.

DepthART rows come from scripts/run_depthart.sh (results_depthart/). Prints, per set:
raw-metric d1 / RMSE / AbsRel, aligned d1_si (median scale) and d1_ssi (scale+shift),
NYU also on the clean-602 split; then paired-bootstrap verdicts of each DepthART size
against each v2 seed (3 pairs per size, B = DepthART).
    python -m scripts.v2_vs_depthart
"""
import glob, json, os, subprocess, sys
from benchmark import protocol

def clean_keep(n):
    # same keep-index list as scripts/v1_vs_v2.py and nyu_clean_rescore (NYU clean-602)
    from scripts.nyu_clean_rescore import leaked_ids
    test, by = leaked_ids()
    leaked = set().union(*by.values())
    return [i for i, t in enumerate(test) if t not in leaked]


def stats(vals):
    m = sum(vals) / len(vals)
    return m, (max(vals) - min(vals)) / 2


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["ibims", "nyu-filled", "diode", "eth3d", "sun-raw"]
V2 = [f"student-b20dws_v2_s{s}_last" for s in range(3)]
DA = {s: f"depthart-{s}-indoor" for s in "sbl"}
METRICS = [("d1", 100, "%.1f"), ("rmse", 1, "%.3f"), ("arel", 1, "%.3f"),
           ("d1_si", 100, "%.1f"), ("d1_ssi", 100, "%.1f")]


def find(ds, model):
    hits = sorted(glob.glob(os.path.join(ROOT, "results_*", f"{ds}__{model}.json")))
    return hits[0] if hits else None


keep = None


def agg(ds, model):
    global keep
    src = "nyu-filled" if ds == "nyu-clean" else ds
    f = find(src, model)
    if not f:
        return None
    pi = json.load(open(f))["per_image"]
    if ds == "nyu-clean":
        keep = keep or clean_keep(len(pi))
        pi = [pi[i] for i in keep]
    return protocol.aggregate(pi)


for ds in SETS + ["nyu-clean"]:
    print(f"\n== {ds}")
    print(f"  {'model':16s} " + " ".join(f"{m:>13s}" for m, _, _ in METRICS))
    v2 = [a for a in (agg(ds, m) for m in V2) if a]
    cells = []
    for m, sc, fmt in METRICS:
        vals = [a[m] * sc for a in v2 if a.get(m) is not None]
        cells.append(((fmt + "±" + fmt) % stats(vals)) if vals else "-")
    print(f"  {'v2 (3 seeds)':16s} " + " ".join(f"{c:>13s}" for c in cells))
    for s, name in DA.items():
        a = agg(ds, name)
        if not a:
            continue
        print(f"  {'DepthART-' + s.upper():16s} " + " ".join(
            f"{(fmt % (a[m] * sc)) if a.get(m) is not None else '-':>13s}" for m, sc, fmt in METRICS))

print("\npaired bootstrap, DepthART vs each v2 seed (A = v2, B = DepthART): [v2 better / tie / DepthART better]")
for ds in SETS:
    for s, name in DA.items():
        line = []
        for metric in ("d1", "rmse"):
            cnt = {"A better": 0, "no detectable difference": 0, "B better": 0}
            for a in V2:
                fa, fb = find(ds, a), find(ds, name)
                if not (fa and fb):
                    continue
                out = subprocess.run([sys.executable, "-m", "benchmark.compare_paired", fa, fb, "--metric", metric],
                                     capture_output=True, text=True, cwd=ROOT).stdout
                for ln in out.splitlines():
                    if ln.startswith(metric + " "):
                        for k in cnt:
                            if ln.rstrip().endswith(k):
                                cnt[k] += 1
            line.append(f"{metric} {cnt['A better']}/{cnt['no detectable difference']}/{cnt['B better']}")
        print(f"  {ds:11s} DepthART-{s.upper()}  " + "   ".join(line))
