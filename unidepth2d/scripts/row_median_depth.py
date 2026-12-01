"""v2-correction 'nearos' helper: median label depth (m) of every training row -> outputs/row_median_depth.json.
Reads the 16-bit mm depth png of each manifest row (Z:/Datasets/student_gt_extra/manifest_plus.csv covers
own / nyu / sun / xarkit / xhyper; own rows keep their id under ownar, so the same key works).
Also prints, per source, the share of rows with median < 1.5 m (the oversampling threshold).
    python -m scripts.row_median_depth
"""
import csv, json, os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = "Z:/Datasets/student_gt_extra/manifest_plus.csv"


def med(row):
    d = cv2.imread(row["depth"], cv2.IMREAD_UNCHANGED)
    if d is None:
        return row["id"], row["source"], None
    v = d[d > 0].astype(np.float32) / 1000.0
    return row["id"], row["source"], (float(np.median(v)) if v.size else None)


def main():
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(med, rows))
    out = {i: m for i, _, m in res if m is not None}
    json.dump(out, open(os.path.join(ROOT, "outputs", "row_median_depth.json"), "w", encoding="utf-8"))
    by = {}
    for _, s, m in res:
        if m is not None:
            by.setdefault(s, []).append(m)
    for s, v in sorted(by.items()):
        v = np.array(v)
        print(f"{s:7s} n={len(v):6d}  median {np.median(v):.2f} m  share<1.5m {np.mean(v < 1.5):.3f}  share<1.0m {np.mean(v < 1.0):.3f}")
    print(f"missing: {sum(1 for r in res if r[2] is None)}")


if __name__ == "__main__":
    main()
