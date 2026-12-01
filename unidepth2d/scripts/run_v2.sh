#!/bin/bash
# b20dws v2 = the v1 recipe minus fov (the leave-one-out ablation showed fov hurts DIODE, significant
# against all 3 full-recipe runs). Everything else is identical to v1 / the ablation runs (same data,
# config, backbone, 40 epochs, same eval harness), so v1 vs v2 is a one-change comparison.
# New vs v1: fixed seeds (--seed 0/1/2) and live W&B logging (no --no-wandb).
# v1 is kept as the record: nothing here writes to v1 checkpoints, results_bench/ or results_ablation/.
#   checkpoints -> outputs/checkpoints/b20dws_v2_s{0,1,2}[_last]
#   results     -> results_v2/
#   log         -> outputs/v2_train.log
# After each seed's eval, scripts.wandb_sync --once attaches the eval results to that seed's W&B run.
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/v2_train.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_v2
V2="s4,s5,ray,range,prox,ownar,cstm,dsh,trim,dws4,selgt"     # v1 FULL minus fov
COMMON="--config config.yaml --data gt --use-intrinsics --backbone efficientvit_b1.r224_in1k"
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
mkdir -p $O

ev(){ # $1 = seed
  local d=b20dws_v2_s$1_last; mkdir -p $C/$d; cp $C/b20dws_v2_s$1/last.pt $C/$d/best.pt
  local M="--model student:$C/$d/best.pt"
  python -u -m benchmark.run_bench --out-dir $O --dataset ibims --boundary --save-per-image $M >> $L 2>&1; log "  ibims rc=$?"
  python -u -m benchmark.run_bench --out-dir $O --dataset nyu --variant filled --save-per-image $M >> $L 2>&1; log "  nyu rc=$?"
  conda run --no-capture-output -n depth python -u -m benchmark.run_bench --out-dir $O --dataset diode --save-per-image $M >> $L 2>&1; log "  diode rc=$?"
  conda run --no-capture-output -n depth python -u -m benchmark.run_bench --out-dir $O --dataset eth3d --save-per-image $M >> $L 2>&1; log "  eth3d rc=$?"
  python -u -m benchmark.run_bench --out-dir $O --dataset sun --variant raw --save-per-image $M >> $L 2>&1; log "  sun rc=$?"
}

run(){ # $1 = seed
  local n=b20dws_v2_s$1
  if [ -f $C/$n/last.pt ] && grep -q "EVAL_DONE s$1\$" $L 2>/dev/null; then log "SKIP s$1 (done)"; return; fi
  log "START s$1 recipe=$V2 seed=$1"
  python -u -m distill.train $COMMON --recipe $V2 --seed $1 --ckpt-subdir $n --name b20dws-v2-s$1 >> $L 2>&1; local rc=$?
  log "END train s$1 rc=$rc"
  if [ $rc -eq 0 ] && [ -f $C/$n/last.pt ]; then
    ev $1; log "EVAL_DONE s$1"
    python -u -m scripts.wandb_sync --once >> outputs/wandb_sync.log 2>&1; log "  wandb rc=$?"
  else log "FAILED s$1"; fi
}

log "===== V2 START ====="
run 0
run 1
run 2
log "V2_ALLDONE"
