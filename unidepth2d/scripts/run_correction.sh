#!/bin/bash
# Correction branch, experiment C1: post-hoc near-range LUTs (fitted on ARKitScenes only,
# benchmark/near_correction.py -> corrections/) scored on the 5 benchmark sets by GT distance,
# raw and corrected from the SAME forward pass. -> results_correction/   report: scripts/correction_report.py
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/correction_eval.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_correction
R="--out-dir $O --correction-dir C:/Tim/nature/unidepth2d/corrections --correction-variants global,rev-near,inv-near,flat-near"
V="" ; for s in 0 1 2; do V="$V --model student:$C/b20dws_v2_s${s}_last/best.pt"; done
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
mkdir -p $O
log "===== CORRECTION EVAL START ====="
python -u -m benchmark.range_eval --dataset ibims $R $V >> $L 2>&1; log "ibims rc=$?"
python -u -m benchmark.range_eval --dataset nyu --variant filled $R $V >> $L 2>&1; log "nyu rc=$?"
python -u -m benchmark.range_eval --dataset sun --variant raw $R $V >> $L 2>&1; log "sun rc=$?"
conda run --no-capture-output -n depth python -u -m benchmark.range_eval --dataset diode $R $V >> $L 2>&1; log "diode rc=$?"
conda run --no-capture-output -n depth python -u -m benchmark.range_eval --dataset eth3d $R $V >> $L 2>&1; log "eth3d rc=$?"
log "CORRECTION_ALLDONE"
