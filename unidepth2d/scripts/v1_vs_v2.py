"""v1 vs v2 comparison of the b20dws student (3 runs each).

v1 = full recipe (with fov): b20dws (results_bench), abl_rep1, abl_rep2 (results_ablation).
v2 = v1 minus fov, seeds 0/1/2 (results_v2).
Prints mean +- half-range per set for d1 / RMSE, NYU also on the clean-602 split, and the
pair-wise paired-bootstrap verdicts (9 pairs per set).
    python -m scripts.v1_vs_v2
"""
import glob, json, os, subprocess, sys
from benchmark import protocol

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["ibims", "nyu-filled", "diode", "eth3d", "sun-raw"]


def find(ds, model):
    hits = sorted(glob.glob(os.path.join(ROOT, "results_*", f"{ds}__student-{model}.json")))
    return hits[0] if hits else None


V1 = ["b20dws_last", "abl_rep1_last", "abl_rep2_last"]
V2 = [f"b20dws_v2_s{s}_last" for s in range(3)]
lk = json.load(open(os.path.join(ROOT, "outputs", "nyu_leaked_test_ids.json")))


def clean_keep(n):
    # rebuild the keep-index list the same way nyu_clean_rescore does
    from scripts.nyu_clean_rescore import leaked_ids
    test, by = leaked_ids()
    leaked = set().union(*by.values())
    return [i for i, t in enumerate(test) if t not in leaked]


def stats(vals):
    m = sum(vals) / len(vals)
    return m, (max(vals) - min(vals)) / 2


keep = None
print(f"{'set':12s} {'v1 d1':>14s} {'v2 d1':>14s} {'v1 rmse':>16s} {'v2 rmse':>16s}")
for ds in SETS + ["nyu-clean"]:
    src = "nyu-filled" if ds == "nyu-clean" else ds
    row = {}
    for tag, models in (("v1", V1), ("v2", V2)):
        d1s, rms = [], []
        for m in models:
            f = find(src, m)
            if not f:
                continue
            pi = json.load(open(f))["per_image"]
            if ds == "nyu-clean":
                keep = keep or clean_keep(len(pi))
                pi = [pi[i] for i in keep]
            a = protocol.aggregate(pi)
            d1s.append(a["d1"] * 100); rms.append(a["rmse"])
        row[tag] = (d1s, rms)
    s = lambda v, f: ("%s n=%d" % (f % stats(v), len(v))) if v else "-"
    print(f"{ds:12s} {s(row['v1'][0], '%.1f±%.1f'):>14s} {s(row['v2'][0], '%.1f±%.1f'):>14s} "
          f"{s(row['v1'][1], '%.3f±%.3f'):>16s} {s(row['v2'][1], '%.3f±%.3f'):>16s}")
    print(f"{'':12s} v1 runs d1 {[round(x,1) for x in row['v1'][0]]} rmse {[round(x,3) for x in row['v1'][1]]}")
    print(f"{'':12s} v2 runs d1 {[round(x,1) for x in row['v2'][0]]} rmse {[round(x,3) for x in row['v2'][1]]}")

print("\npaired bootstrap, v2 seed vs v1 run (B = v2): counts of [B better / no diff / A better]")
for ds in SETS:
    for metric in ("d1", "rmse"):
        cnt = {"B better": 0, "no detectable difference": 0, "A better": 0}
        for a in V1:
            for b in V2:
                fa, fb = find(ds, a), find(ds, b)
                if not (fa and fb):
                    continue
                out = subprocess.run([sys.executable, "-m", "benchmark.compare_paired", fa, fb, "--metric", metric],
                                     capture_output=True, text=True, cwd=ROOT).stdout
                for line in out.splitlines():
                    if line.startswith(metric + " "):
                        for k in cnt:
                            if line.rstrip().endswith(k):
                                cnt[k] += 1
        print(f"  {ds:11s} {metric:5s} v2 better {cnt['B better']}  tie {cnt['no detectable difference']}  v1 better {cnt['A better']}")
