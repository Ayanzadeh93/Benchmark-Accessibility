#!/bin/bash
# Intrinsics robustness (step A3): b20dws v2 (3 seeds) and DepthART S/B/L given a WRONG focal length
# (fx, fy x 0.8 / 0.9 / 1.1 / 1.2, principal point unchanged), plus v2 with NO intrinsics
# (--no-k, default_k policy = assume the training default K; DepthART cannot run without K).
# Clean (x1.0) rows are results_v2/ and results_depthart/. -> results_kpert/
cd /c/Tim/nature/unidepth2d
export PYTHONPATH=C:/Tim/nature/unidepth2d HF_HUB_OFFLINE=1 PYTHONUTF8=1
L=outputs/kpert_eval.log
C=C:/Tim/nature/unidepth2d/outputs/checkpoints
O=C:/Tim/nature/unidepth2d/results_kpert
V="" ; for s in 0 1 2; do V="$V --model student:$C/b20dws_v2_s${s}_last/best.pt"; done
D="--model depthart-s --model depthart-b --model depthart-l"
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
mkdir -p $O
run(){ # $1 dataset  $2 extra args  $3 env(base|depth)  $4 marker file
  [ -f "$O/$4" ] && return
  if [ "$3" = depth ]; then
    conda run --no-capture-output -n depth python -u -m benchmark.run_bench --out-dir $O --save-per-image --dataset $1 $2 >> $L 2>&1
  else
    python -u -m benchmark.run_bench --out-dir $O --save-per-image --dataset $1 $2 >> $L 2>&1
  fi
  log "$1 [$2] rc=$?"
}
log "===== KPERT START ====="
for k in 0.8 1.2 0.9 1.1; do
  run ibims "--k-scale $k $V $D" base "ibims__depthart-l-indoor__kscale$k.json"
  run diode "--k-scale $k $V $D" depth "diode__depthart-l-indoor__kscale$k.json"
  run eth3d "--k-scale $k $V $D" depth "eth3d__depthart-l-indoor__kscale$k.json"
  run nyu "--variant filled --k-scale $k $V $D" base "nyu-filled__depthart-l-indoor__kscale$k.json"
done
run ibims "--no-k --k-none-policy default_k $V" base "ibims__student-b20dws_v2_s2_last+kdef__noK.json"
run diode "--no-k --k-none-policy default_k $V" depth "diode__student-b20dws_v2_s2_last+kdef__noK.json"
run eth3d "--no-k --k-none-policy default_k $V" depth "eth3d__student-b20dws_v2_s2_last+kdef__noK.json"
run nyu "--variant filled --no-k --k-none-policy default_k $V" base "nyu-filled__student-b20dws_v2_s2_last+kdef__noK.json"
log "KPERT_ALLDONE"
