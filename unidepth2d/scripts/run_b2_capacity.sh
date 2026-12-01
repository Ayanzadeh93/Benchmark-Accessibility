#!/bin/bash
# v2-correction capacity test: is the 5M student's depth-range compression a capacity limit?
# One change vs b20dws v2 seed 0: backbone EfficientViT-B2 + decoder 128 (~15.7M, the planned "M" size).
# Same data (existing own/NYU/SUN), recipe, 40 epochs, seed 0. Compare against v2 s0 with
# scripts/v3_report.py (range_eval + compression_diag + ARKit test), same harness as the screens.
# NOTE: this is the capacity test only; the full S/M/L/XL family still waits for the new own captures.
#   bash scripts/run_b2_capacity.sh        -> outputs/b2_capacity.log
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/b2_capacity.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_v2c
V2="s4,s5,ray,range,prox,ownar,cstm,dsh,trim,dws4,selgt"
n=b20dws_v2b2_s0; d=${n}_last
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
py(){ conda run --no-capture-output -n depth python -u "$@" >> $L 2>&1; }

log "START $n backbone=efficientvit_b2.r224_in1k dec=128 recipe=$V2"
python -u -m distill.train --config config.yaml --data gt --use-intrinsics \
  --backbone efficientvit_b2.r224_in1k --decoder-channels 128 \
  --recipe $V2 --seed 0 --ckpt-subdir $n --name b20dws-v2b2-s0 >> $L 2>&1
rc=$?; log "END train rc=$rc"
[ $rc -eq 0 ] && [ -f $C/$n/last.pt ] || { log "FAILED"; exit 1; }
mkdir -p $C/$d; cp $C/$n/last.pt $C/$d/best.pt
M="--model student:$C/$d/best.pt"
py -m benchmark.range_eval --out-dir $O --dataset ibims $M; py -m benchmark.range_eval --out-dir $O --dataset diode $M
py -m benchmark.range_eval --out-dir $O --dataset eth3d $M; py -m benchmark.range_eval --out-dir $O --dataset nyu --variant filled $M
py -m benchmark.range_eval --out-dir $O --dataset sun --variant raw $M
for ds in ibims diode eth3d arkit-heldout; do py -m scripts.compression_diag --dataset $ds $M; done
py -m scripts.teacher_arkit_range $M
# control v2 s0 re-scored with the same range_eval (per-image near counts) into results_v2c
M0="--model student:$C/b20dws_v2_s0_last/best.pt"
for a in "ibims" "diode" "eth3d" "nyu --variant filled" "sun --variant raw"; do py -m benchmark.range_eval --out-dir $O --dataset $a $M0; done
log "B2_DONE"
python -u -m scripts.wandb_sync --once >> outputs/wandb_sync.log 2>&1
