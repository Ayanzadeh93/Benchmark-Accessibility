#!/bin/bash
# EXPANDED WORK (not part of the main leave-one-out ablation): does the dsh scale head help
# when the model is NOT given the camera intrinsics?
# Models: b20dws (run 1), abl_rep1 (run 2, same recipe), abl_no_dsh (dsh removed).
# K policy: --no-k --k-none-policy default_k (one assumed DEFAULT_K for rays/FiLM/k_embed/cstm,
# i.e. what a deployed model without calibration would do). Zero-shot sets only.
# Eval only; shares the GPU with the ablation training queue (small slowdown, no interference
# with its files). Results -> results_expanded/noK/, log -> outputs/expanded_noK_dsh.log.
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/expanded_noK_dsh.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_expanded/noK
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
M="--model student:$C/b20dws_last/best.pt --model student:$C/abl_rep1_last/best.pt --model student:$C/abl_no_dsh_last/best.pt"
K="--no-k --k-none-policy default_k --tag expanded --out-dir $O --save-per-image"
log "===== EXPANDED noK dsh START ====="
python -u -m benchmark.run_bench --dataset ibims --boundary $K $M >> $L 2>&1; log "ibims rc=$?"
conda run --no-capture-output -n depth python -u -m benchmark.run_bench --dataset diode $K $M >> $L 2>&1; log "diode rc=$?"
conda run --no-capture-output -n depth python -u -m benchmark.run_bench --dataset eth3d $K $M >> $L 2>&1; log "eth3d rc=$?"
log "EXPANDED_NOK_DONE"
