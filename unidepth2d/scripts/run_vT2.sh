#!/bin/bash
# b20dws-vT2 ("golden" candidate) = v2 recipe + more TRAINING-ONLY metric data:
#   own (teacher labels) + NYU + SUN  (v2 data)   [Hypersim tested in E6 and dropped: flagged]
#   +  HM3D rendered views (xhm3d, scripts/render_hm3d.py: walking height, phone intrinsics, ~60 % 0.3-2 m)
# No ARKitScenes rows: E3 showed they shift scale "too near" (DIODE -9) and ARKit test must stay zero-shot.
# None of the added sets is a zero-shot depth benchmark in the literature (clean comparisons).
#
# Stages (each stage skips itself if its marker is already in the log):
#   E7  screen: 10-ep fine-tune from v2 s0 with the full vT2 mix   -> v3_report vs E0 control
#   FULL 40-ep retrain, seeds 0/1/2                                -> v3_report vs v2 (3 seeds)
# FULL runs ONLY when called with "full" (after E6/E7 are reviewed and the user says go).
#   bash scripts/run_vT2.sh e7          bash scripts/run_vT2.sh full
# Never edit this file while it is running (bash reads scripts incrementally).
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/vT2.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_v2c
V2="s4,s5,ray,range,prox,ownar,cstm,dsh,trim,dws4,selgt"
# xhyper DROPPED after E6 (2026-12-01, docs/V2C_RESULTS_e6.md): Hypersim (median 4.2 m) pushed 0-2 m
# further too far (pooled 0-2 m d1 -6.3, too-far +8.1 pp) while helping 3-5 m -> pivot shift, flagged.
MIX="own:0.34,nyu:0.29,sun:0.12,xhm3d:0.25"
CFG=configs/vT2.yaml
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
py(){ conda run --no-capture-output -n depth python -u "$@" >> $L 2>&1; }
mkdir -p $O

[ -f Z:/Datasets/student_gt_extra/manifest_plus_hm3d.csv ] || { log "NO HM3D MANIFEST - run render_hm3d.py + --append-to first"; exit 1; }

evaluate(){ # $1 = checkpoint dir name
  local M="--model student:$C/$1/best.pt"
  py -m benchmark.range_eval --out-dir $O --dataset ibims $M; py -m benchmark.range_eval --out-dir $O --dataset diode $M
  py -m benchmark.range_eval --out-dir $O --dataset eth3d $M; py -m benchmark.range_eval --out-dir $O --dataset nyu --variant filled $M
  py -m benchmark.range_eval --out-dir $O --dataset sun --variant raw $M
  for ds in ibims diode eth3d arkit-heldout; do py -m scripts.compression_diag --dataset $ds $M; done
  py -m scripts.teacher_arkit_range $M
}

run(){ # $1 tag  $2 seed  $3 extra args
  local n=$1 d=$1_last
  if grep -q "RUN_DONE $n\$" $L 2>/dev/null; then log "SKIP $n"; return; fi
  log "START $n seed=$2 mix=$MIX $3"
  python -u -m distill.train --config $CFG --data gt --use-intrinsics --backbone efficientvit_b1.r224_in1k \
      --recipe $V2 --mix $MIX --seed $2 $3 --ckpt-subdir $n --name b20dws-$n >> $L 2>&1
  local rc=$?; log "END train $n rc=$rc"
  [ $rc -eq 0 ] && [ -f $C/$n/last.pt ] || { log "FAILED $n"; return; }
  mkdir -p $C/$d; cp $C/$n/last.pt $C/$d/best.pt
  evaluate $d
  log "RUN_DONE $n"
  python -u -m scripts.wandb_sync --once >> outputs/wandb_sync.log 2>&1
}

for a in "$@"; do
  case $a in
    e7)   run v2c_E7 0 "--init-from $C/b20dws_v2_s0_last/best.pt --epochs 10 --lr 2e-5" ;;
    full) for s in 0 1 2; do run b20dws_vT2_s$s $s "--epochs 40"; done ;;
    *) log "unknown stage $a" ;;
  esac
done
log "VT2_PASS_DONE $*"
