#!/bin/bash
# b20dws v2 + Hypersim, trained FROM SCRATCH exactly like v2 (user request 2026-12-01: the E6 screen was a
# 10-epoch fine-tune from the v2 checkpoint; the own-data gain only showed in from-scratch training, so
# test Hypersim the same way). One change vs scripts/run_v2.sh: data = own + NYU + SUN + Hypersim
# (configs/finetune_extra.yaml = config.yaml with manifest_plus.csv; same 12,000 samples/epoch, 40 epochs,
# lr 3e-4, same recipe and seeds). Mix keeps v2's own:nyu:sun = 2:2:1, Hypersim takes 15 %.
#   checkpoints -> outputs/checkpoints/b20dws_v2hyp_s{0,1,2}[_last]
#   results     -> results_v2hyp/ (whole-image, run_bench, same as results_v2/)
#                  results_v2c/ (range_eval) + results_range/ (compression, ARKit test) for v3_report
#   log         -> outputs/v2hyp_train.log      markers: EVAL_DONE s<n>, V2HYP_ALLDONE
# Compare: python -m scripts.v3_report --ctrl student-b20dws_v2_s0_last,...s1,...s2
#          --arm v2hyp=student-b20dws_v2hyp_s0_last,...  --res-dir results_v2c,results_range --tag v2hyp
# Never edit this file while it is running.
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/v2hyp_train.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_v2hyp
R=C:/Tim/nature/unidepth2d/results_v2c
V2="s4,s5,ray,range,prox,ownar,cstm,dsh,trim,dws4,selgt"
COMMON="--config configs/finetune_extra.yaml --data gt --use-intrinsics --backbone efficientvit_b1.r224_in1k"
MIX="own:0.34,nyu:0.34,sun:0.17,xhyper:0.15"
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
py(){ conda run --no-capture-output -n depth python -u "$@" >> $L 2>&1; }
mkdir -p $O $R

ev(){ # $1 = seed
  local d=b20dws_v2hyp_s$1_last; mkdir -p $C/$d; cp $C/b20dws_v2hyp_s$1/last.pt $C/$d/best.pt
  local M="--model student:$C/$d/best.pt"
  python -u -m benchmark.run_bench --out-dir $O --dataset ibims --boundary --save-per-image $M >> $L 2>&1; log "  ibims rc=$?"
  python -u -m benchmark.run_bench --out-dir $O --dataset nyu --variant filled --save-per-image $M >> $L 2>&1; log "  nyu rc=$?"
  py -m benchmark.run_bench --out-dir $O --dataset diode --save-per-image $M; log "  diode rc=$?"
  py -m benchmark.run_bench --out-dir $O --dataset eth3d --save-per-image $M; log "  eth3d rc=$?"
  python -u -m benchmark.run_bench --out-dir $O --dataset sun --variant raw --save-per-image $M >> $L 2>&1; log "  sun rc=$?"
  py -m benchmark.range_eval --out-dir $R --dataset ibims $M; py -m benchmark.range_eval --out-dir $R --dataset diode $M
  py -m benchmark.range_eval --out-dir $R --dataset eth3d $M; py -m benchmark.range_eval --out-dir $R --dataset nyu --variant filled $M
  py -m benchmark.range_eval --out-dir $R --dataset sun --variant raw $M
  for ds in ibims diode eth3d arkit-heldout; do py -m scripts.compression_diag --dataset $ds $M; done
  py -m scripts.teacher_arkit_range $M
}

run(){ # $1 = seed
  local n=b20dws_v2hyp_s$1
  if [ -f $C/$n/last.pt ] && grep -q "EVAL_DONE s$1\$" $L 2>/dev/null; then log "SKIP s$1 (done)"; return; fi
  log "START s$1 recipe=$V2 mix=$MIX seed=$1"
  python -u -m distill.train $COMMON --recipe $V2 --mix $MIX --seed $1 --ckpt-subdir $n --name b20dws-v2hyp-s$1 >> $L 2>&1; local rc=$?
  log "END train s$1 rc=$rc"
  if [ $rc -eq 0 ] && [ -f $C/$n/last.pt ]; then
    ev $1; log "EVAL_DONE s$1"
    python -u -m scripts.wandb_sync --once >> outputs/wandb_sync.log 2>&1; log "  wandb rc=$?"
  else log "FAILED s$1"; fi
}

log "===== V2HYP START ====="
SEEDS="$*"; [ -z "$SEEDS" ] && SEEDS="0 1 2"
for s in $SEEDS; do run $s; done
log "V2HYP_ALLDONE"
