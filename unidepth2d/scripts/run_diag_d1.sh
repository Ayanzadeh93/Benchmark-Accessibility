#!/bin/bash
# v2-correction Phase 0 / D1: which recipe component sets the student's range compression?
# Distance-binned accuracy (benchmark/range_eval.py -> results_range/) and between/within-image slopes
# (scripts/compression_diag.py -> results_range/compression__*) for the leave-one-out ablation
# checkpoints already on disk (v1 recipe minus one component) and two identical full-recipe replicas.
# ARKit held-out videos are valid for these checkpoints (none trained on xarkit).
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/diag_d1.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
M=""; for n in abl_no_trim abl_no_dsh abl_no_own abl_no_ownar abl_rep1 abl_rep2; do M="$M --model student:$C/${n}_last/best.pt"; done
py(){ conda run --no-capture-output -n depth python -u "$@" >> $L 2>&1; }
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
log "===== D1 START ====="
for d in ibims diode eth3d; do py -m benchmark.range_eval --dataset $d $M; log "range $d rc=$?"; done
for d in ibims diode eth3d arkit-heldout; do py -m scripts.compression_diag --dataset $d $M; log "comp $d rc=$?"; done
log "D1_ALLDONE"
