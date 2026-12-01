#!/bin/bash
# Distance-range accuracy + near-field safety records: b20dws v2 (3 seeds) vs DepthART S/B/L,
# same sets / variants / envs as scripts/run_v2.sh and run_depthart.sh (zero-shot sets first).
# One process per dataset runs all 6 models on the same images. -> results_range/
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/range_eval.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_range
M=""
for s in 0 1 2; do M="$M --model student:$C/b20dws_v2_s${s}_last/best.pt"; done
for s in s b l; do M="$M --model depthart-$s"; done
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
have(){ [ -f "$O/$1__depthart-l-indoor.json" ]; }
log "===== RANGE START ====="
have ibims || { python -u -m benchmark.range_eval --out-dir $O --dataset ibims $M >> $L 2>&1; log "ibims rc=$?"; }
have diode || { conda run --no-capture-output -n depth python -u -m benchmark.range_eval --out-dir $O --dataset diode $M >> $L 2>&1; log "diode rc=$?"; }
have eth3d || { conda run --no-capture-output -n depth python -u -m benchmark.range_eval --out-dir $O --dataset eth3d $M >> $L 2>&1; log "eth3d rc=$?"; }
have nyu-filled || { python -u -m benchmark.range_eval --out-dir $O --dataset nyu --variant filled $M >> $L 2>&1; log "nyu rc=$?"; }
have sun-raw || { python -u -m benchmark.range_eval --out-dir $O --dataset sun --variant raw $M >> $L 2>&1; log "sun rc=$?"; }
log "RANGE_ALLDONE"
