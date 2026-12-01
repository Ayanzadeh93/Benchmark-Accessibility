# b20dws v2 — run status and v1 vs v2 vs ablation summary (2026-11-30, not committed)

## Run status (scripts/run_v2.sh)
- **Finished.** `outputs/v2_train.log` ends with `EVAL_DONE s2` / `V2_ALLDONE` at 2026-11-29 10:51.
- All 3 seeds trained 40 epochs (W&B `epoch` = 39, 0-indexed) and finished: s0 `zjgv9kdj`, s1 `lboji8v8`, s2 `lsxmcq2i`
  (project UnidepthV2+). Checkpoints: `outputs/checkpoints/b20dws_v2_s{0,1,2}/last.pt` (+ `_last/best.pt` copies).
- Zero-shot eval had already run in the same queue with the v1/ablation harness (`benchmark.run_bench`: IBims --boundary,
  NYU filled, DIODE, ETH3D, SUN raw) → `results_v2/`. I did not re-run it; the GPU is in use by other jobs
  (run_kpert.sh, near_correction) that read these checkpoints.
- No training is running now. No crash.

## Comparison (mean ± sample std; v1 = b20dws, abl_rep1, abl_rep2; v2 = seeds 0/1/2; ablations = single runs)
δ1 / δ1-SI / bF1 in %, AbsRel unitless, RMSE in m. δ1-SI = median-scale aligned (`d1_si`). bF1 = bf1_si_v2 (v1 n=2: b20dws_last has no v2 bF1).
Regression rule: v2 worse than v1 by more than the pooled std of the two groups.

| Set | Metric | v1 (3 runs) | v2 (3 seeds) | Δ v2−v1 | verdict | no_fov | no_dsh | no_cstm | no_ownar | no_trim | no_own |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IBims | d1 | 75.3 ± 0.8 | 77.4 ± 2.4 | +2.121 | v2 better | 76.7 | 73.4 | 75.7 | 72.6 | 74.9 | 62.5 |
| IBims | arel | 0.185 ± 0.008 | 0.175 ± 0.001 | -0.010 | v2 better | 0.184 | 0.182 | 0.182 | 0.186 | 0.181 | 0.201 |
| IBims | rmse | 0.747 ± 0.016 | 0.715 ± 0.015 | -0.032 | v2 better | 0.711 | 0.773 | 0.727 | 0.799 | 0.725 | 0.954 |
| IBims | d1_si | 86.3 ± 0.3 | 87.9 ± 0.2 | +1.576 | v2 better | 87.7 | 86.8 | 87.3 | 86.3 | 88.4 | 84.9 |
| IBims | bf1 | 1.0 ± 0.1 | 1.0 ± 0.0 | +0.017 | within noise | 1.1 | 0.7 | 1.2 | 0.8 | 1.3 | 1.2 |
| DIODE | d1 | 35.8 ± 2.9 | 39.0 ± 1.1 | +3.247 | v2 better | 39.0 | 35.0 | 39.2 | 36.9 | 39.1 | 34.0 |
| DIODE | arel | 0.334 ± 0.008 | 0.319 ± 0.005 | -0.015 | v2 better | 0.320 | 0.346 | 0.312 | 0.327 | 0.328 | 0.346 |
| DIODE | rmse | 1.805 ± 0.044 | 1.693 ± 0.025 | -0.112 | v2 better | 1.684 | 1.808 | 1.664 | 1.820 | 1.728 | 2.105 |
| DIODE | d1_si | 83.7 ± 0.1 | 83.9 ± 0.3 | +0.161 | within noise | 83.1 | 84.3 | 83.4 | 84.0 | 84.1 | 82.4 |
| ETH3D | d1 | 60.0 ± 4.1 | 59.6 ± 1.5 | -0.439 | within noise | 56.2 | 57.9 | 56.5 | 60.5 | 57.0 | 41.5 |
| ETH3D | arel | 0.225 ± 0.011 | 0.228 ± 0.005 | +0.003 | within noise | 0.239 | 0.230 | 0.237 | 0.227 | 0.230 | 0.297 |
| ETH3D | rmse | 1.295 ± 0.059 | 1.278 ± 0.033 | -0.017 | within noise | 1.280 | 1.300 | 1.325 | 1.301 | 1.275 | 1.732 |
| ETH3D | d1_si | 87.5 ± 0.7 | 87.7 ± 1.0 | +0.126 | within noise | 87.4 | 88.0 | 86.6 | 86.2 | 88.4 | 79.9 |
| NYU | d1 | 86.0 ± 0.7 | 86.5 ± 0.2 | +0.442 | within noise | 86.3 | 86.3 | 86.1 | 85.8 | 86.0 | 85.9 |
| NYU | arel | 0.119 ± 0.003 | 0.118 ± 0.001 | -0.002 | within noise | 0.119 | 0.116 | 0.119 | 0.121 | 0.120 | 0.117 |
| NYU | rmse | 0.444 ± 0.008 | 0.440 ± 0.001 | -0.004 | within noise | 0.442 | 0.454 | 0.442 | 0.455 | 0.440 | 0.454 |
| NYU | d1_si | 89.9 ± 0.4 | 90.1 ± 0.1 | +0.275 | within noise | 89.9 | 90.4 | 90.0 | 89.6 | 90.1 | 90.1 |
| SUN | d1 | 83.1 ± 0.4 | 83.5 ± 0.2 | +0.376 | v2 better | 83.5 | 83.4 | 83.2 | 82.9 | 83.2 | 83.7 |
| SUN | arel | 0.137 ± 0.002 | 0.136 ± 0.001 | -0.001 | within noise | 0.136 | 0.135 | 0.137 | 0.139 | 0.138 | 0.134 |
| SUN | rmse | 0.400 ± 0.004 | 0.398 ± 0.001 | -0.002 | within noise | 0.397 | 0.397 | 0.396 | 0.405 | 0.396 | 0.392 |
| SUN | d1_si | 90.6 ± 0.3 | 90.9 ± 0.0 | +0.309 | v2 better | 90.8 | 91.1 | 90.8 | 90.2 | 90.7 | 91.0 |

## Regressions
**None.** No metric on any set has v2 worse than v1 beyond seed std.
- v2 better beyond noise: IBims δ1 (+2.1), AbsRel (−0.010), RMSE (−0.032), δ1-SI (+1.6); DIODE δ1 (+3.2), AbsRel (−0.015),
  RMSE (−0.112); SUN δ1 (+0.4), δ1-SI (+0.3).
- Within noise: all ETH3D metrics (δ1 −0.4 vs v1 std 4.1), all NYU metrics, IBims bF1, DIODE δ1-SI, SUN AbsRel/RMSE.
- Caveat: v2 seed spread on IBims δ1 is large (76.2 / 80.2 / 75.8, std 2.4).
- Caveat: NYU/SUN are in-domain for both v1 and v2 (training mix unchanged; 52 leaked NYU-test ids still in training).

## W&B
- Comparison run with the full table: https://wandb.ai/aydina1-university-of-maryland-baltimore-county/UnidepthV2%2B/runs/xipbmj47
- A W&B *Report* was not created: the installed wandb has no Report API (needs the `wandb-workspaces` package, not installed;
  not installed per the no-downloads rule).
