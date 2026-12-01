# Expanded work (separate from the main results)

Experiments here are **extra analysis**, not part of the main tables (`docs/FINAL_RESULTS.md`) or
the leave-one-out ablation (`scripts/run_ablation_b20.sh`, `results_ablation/`). Each has its own
script under `scripts/expanded/`, its own results folder under `results_expanded/`, and its own log.

## E1 — Does the dsh scale head help without camera intrinsics? (started 2026-11-27)

**Why.** In the main ablation (GT intrinsics given), removing dsh made no detectable difference
(IBims paired bootstrap vs both full-recipe runs: CI includes zero; DIODE/ETH3D/NYU/SUN within
run-to-run noise). dsh takes a camera embedding as input, so its value may only appear when the
true K is missing, which is the realistic phone/robot setting.

**Setup.**
- Models: b20dws (run 1), abl_rep1 (run 2, identical recipe), abl_no_dsh (dsh removed).
- `--no-k --k-none-policy default_k`: no dataset K is passed; every K consumer uses the one
  assumed DEFAULT_K = (0.8, 1.08, 0.5, 0.5). GT K is still used for 3D metrics only.
- Sets: IBims-1, DIODE val/indoors, ETH3D (zero-shot only).
- Script `scripts/expanded/run_noK_dsh.sh`, results `results_expanded/noK/`, log `outputs/expanded_noK_dsh.log`.

**Decision rule.** dsh "helps without K" only if no_dsh is worse than BOTH full-recipe runs by more
than their run-to-run gap, and the paired bootstrap CI excludes zero against both.

**Result (2026-11-27 23:07).** Raw δ1 in %, RMSE in m, no K given:

| Set | b20dws | rep1 | no_dsh | GT-K δ1 (b20dws / rep1 / no_dsh) |
|---|---|---|---|---|
| IBims | 70.6 / 0.799 | 71.6 / 0.802 | **68.0 / 0.842** | 74.8 / 76.2 / 73.4 |
| DIODE | 33.6 / 1.822 | 28.8 / 1.884 | 30.9 / 1.890 | 36.9 / 32.5 / 35.0 |
| ETH3D | 50.0 / 1.362 | 46.9 / 1.333 | 50.5 / 1.313 | 56.6 / 58.9 / 57.9 |

Paired bootstrap of no_dsh against each full run (95% CI of no_dsh − full):
- IBims: δ1 −2.6 [−6.4, +1.3] and −3.6 [−7.6, +0.4]; RMSE +0.043 [+0.004, +0.085] (significant) and
  +0.040 [−0.000, +0.083] (borderline). no_dsh is worse than both runs by more than their gap (1.0).
- DIODE: no_dsh lies between the two full runs (noise). Note the bootstrap calls b20dws vs no_dsh
  "significant" here although rep1 vs no_dsh is not: image-level bootstrap ignores seed noise.
- ETH3D: no_dsh is as good or better (significantly better δ1 than rep1).

**Verdict: weak / mixed — FLAGGED.** Without K, dsh helps on IBims only (about −3 δ1 and +0.04 m
RMSE when removed), not on DIODE or ETH3D. Not strong enough to claim dsh as a contribution.
Side finding: removing K costs every model about the same (IBims −4 to −5, DIODE −3 to −4,
ETH3D −7 to −12 δ1), so robustness to missing K does not come from dsh. Shape (δ1-SI) is unchanged
without K for all three models (≤0.6).
