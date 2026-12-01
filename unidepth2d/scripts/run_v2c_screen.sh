#!/bin/bash
# v2-correction Phase 2: single-factor screens as a 10-epoch fine-tune from b20dws v2 seed 0 (last.pt),
# lr 2e-5 (the setting whose control fine-tune was a clean null, docs/B20_FINETUNE_RESULTS.md).
# Each arm = v2 recipe + ONE change. Evaluation per arm:
#   range_eval (5 sets) -> results_v2c/, compression_diag (IBims/DIODE/ETH3D/ARKit-test) -> results_range/,
#   teacher_arkit_range (ARKit TEST videos, never trained on: arkvid excludes crc32%5==0) -> results_range/.
# Selection never uses IBims/DIODE/ETH3D. Report: scripts/v3_report.py
#   bash scripts/run_v2c_screen.sh E0 E1 E3      (arms run in the given order; finished arms are skipped)
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/v2c_screen.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_v2c
INIT=$C/b20dws_v2_s0_last/best.pt
V2="s4,s5,ray,range,prox,ownar,cstm,dsh,trim,dws4,selgt"
BASE="--data gt --use-intrinsics --backbone efficientvit_b1.r224_in1k --init-from $INIT --epochs 10 --lr 2e-5 --seed 0"
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
py(){ conda run --no-capture-output -n depth python -u "$@" >> $L 2>&1; }
mkdir -p $O

arm(){ # $1 name  $2 config  $3 recipe  $4 extra args
  local n=v2c_$1 d=v2c_$1_last
  if grep -q "ARM_DONE $1\$" $L 2>/dev/null; then log "SKIP $1"; return; fi
  log "START $1 cfg=$2 recipe=$3 $4"
  python -u -m distill.train --config $2 $BASE --recipe $3 $4 --ckpt-subdir $n --name b20dws-$n >> $L 2>&1
  local rc=$?; log "END train $1 rc=$rc"
  [ $rc -eq 0 ] && [ -f $C/$n/last.pt ] || { log "FAILED $1"; return; }
  mkdir -p $C/$d; cp $C/$n/last.pt $C/$d/best.pt
  local M="--model student:$C/$d/best.pt"
  py -m benchmark.range_eval --out-dir $O --dataset ibims $M; py -m benchmark.range_eval --out-dir $O --dataset diode $M
  py -m benchmark.range_eval --out-dir $O --dataset eth3d $M; py -m benchmark.range_eval --out-dir $O --dataset nyu --variant filled $M
  py -m benchmark.range_eval --out-dir $O --dataset sun --variant raw $M
  for ds in ibims diode eth3d arkit-heldout; do py -m scripts.compression_diag --dataset $ds $M; done
  py -m scripts.teacher_arkit_range $M
  log "ARM_DONE $1"
  python -u -m scripts.wandb_sync --once >> outputs/wandb_sync.log 2>&1
}

for a in "$@"; do
  case $a in
    E0) arm E0 config.yaml "$V2" "" ;;                                           # control (same schedule)
    E1) arm E1 config.yaml "$V2,invl1" "" ;;                                     # trimmed inverse-depth L1
    E2) arm E2 config.yaml "$V2,invl1,trimnear" "" ;;                            # + near-exempt own trim
    E3) arm E3 configs/finetune_extra.yaml "$V2,arkvid,nearos" "--mix own:0.3,nyu:0.3,sun:0.15,xarkit:0.25" ;;
    # E5 (added after D1: removing own teacher-labelled data compresses much more, e.g. ARKit between
    # slope .44 -> .21, so teacher-labelled data is what decompresses; test a higher own share)
    E5) arm E5 config.yaml "$V2" "--mix own:0.6,nyu:0.25,sun:0.15" ;;
    E0x) arm E0x configs/finetune_extra.yaml "$V2,arkvid" "--mix own:0.3,nyu:0.3,sun:0.15,xarkit:0.25" ;;  # E3 data w/o nearos
    # E6 (2026-12-01): + Hypersim GT (7,013 rows, 120 scenes, training-only in the literature, never a
    # zero-shot benchmark); own:nyu:sun kept at v2's 2:2:1 ratio, xhyper takes 15 %
    E6) arm E6 configs/finetune_extra.yaml "$V2" "--mix own:0.34,nyu:0.34,sun:0.17,xhyper:0.15" ;;
    *) log "unknown arm $a" ;;
  esac
done
log "SCREEN_PASS_DONE $*"
