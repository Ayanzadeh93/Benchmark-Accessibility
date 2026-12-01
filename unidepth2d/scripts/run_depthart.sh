#!/bin/bash
# DepthART (ACM MM 2026) indoor metric S/B/L through OUR harness, same sets/variants/envs as
# scripts/run_v2.sh, so rows are directly comparable with b20dws v2. Adapter: benchmark/run_bench.py
# DepthARTMetric (gets GT intrinsics, the repo's own 640x480 preprocessing). Results -> results_depthart/.
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/depthart_eval.log
O=C:/Tim/nature/unidepth2d/results_depthart
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
mkdir -p $O
have(){ [ -f "$O/$1__depthart-$2-indoor.json" ]; }

log "===== DEPTHART START ====="
for s in s b l; do
  M="--model depthart-$s"
  have ibims $s || { python -u -m benchmark.run_bench --out-dir $O --dataset ibims --boundary --save-per-image $M >> $L 2>&1; log "$s ibims rc=$?"; }
  have nyu-filled $s || { python -u -m benchmark.run_bench --out-dir $O --dataset nyu --variant filled --save-per-image $M >> $L 2>&1; log "$s nyu rc=$?"; }
  have diode $s || { conda run --no-capture-output -n depth python -u -m benchmark.run_bench --out-dir $O --dataset diode --save-per-image $M >> $L 2>&1; log "$s diode rc=$?"; }
  have eth3d $s || { conda run --no-capture-output -n depth python -u -m benchmark.run_bench --out-dir $O --dataset eth3d --save-per-image $M >> $L 2>&1; log "$s eth3d rc=$?"; }
  have sun-raw $s || { python -u -m benchmark.run_bench --out-dir $O --dataset sun --variant raw --save-per-image $M >> $L 2>&1; log "$s sun rc=$?"; }
  log "DONE $s"
done
log "DEPTHART_ALLDONE"
