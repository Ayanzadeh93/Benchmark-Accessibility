# FAILURES — failed approaches, negative results and wrong actions (unidepth2d)

Compiled 2026-11-30 from git history/reflog, the W&B project `UnidepthV2+`, local logs under `outputs/`, the
result JSONs (`results_bench/`, `results_ablation/`, `results_v2/`, `results_finetune/`,
`results_tta/`, `results_expanded/`) and the docs they back. Every number below is copied from
one of those sources (cited per entry), not re-measured. Metric units follow
`docs/FINAL_RESULTS.md`: δ1 in %, AbsRel unitless, RMSE in m, raw metric depth unless stated.

Baseline for the most recent work: **b20dws v1** = 3 runs of the full recipe
`s4,s5,ray,range,prox,ownar,fov,cstm,dsh,trim,dws4,selgt` (b20dws, abl_rep1, abl_rep2).
Current main model: **b20dws v2** = v1 minus `fov`, seeds 0/1/2 (`scripts/run_v2.sh`, commit `ad354b0`).

Legend: **DROPPED** = removed from the recipe/tables; **NEGATIVE** = tried, did not help, kept only
as a reported negative result; **BUG** = wrong code/protocol, fixed; **WRONG ACTION** = an
operational mistake; **OPEN** = unresolved.

---

## 1. Recipe components and training changes

### 1.1 `fov` (zoom-out uncrop augmentation) — DROPPED (v1 → v2)
- **Tried:** FoV augmentation (random uncrop, intrinsics updated) as part of the b20dws recipe.
- **Where:** recipe tag `fov` in `distill/train.py`; leave-one-out run `abl_no_fov`
  (`scripts/run_ablation_b20.sh`, W&B run `abl-no_fov-2026-11-28`, results `results_ablation/`).
- **Result:** removing it *improved* zero-shot sets. no_fov vs v1 (mean ± std of 3 runs):
  DIODE δ1 39.0 vs 35.8 ± 2.9, RMSE 1.684 vs 1.805 ± 0.044; IBims δ1 76.7 vs 75.3 ± 0.8,
  RMSE 0.711 vs 0.747 ± 0.016. ETH3D δ1 56.2 vs 60.0 ± 4.1 (inside v1 noise).
- **Confirmed by v2 (3 seeds, same harness):** DIODE δ1 39.0 ± 1.1, RMSE 1.693 ± 0.025;
  IBims δ1 77.4 ± 2.4, AbsRel 0.175 vs 0.185, RMSE 0.715 ± 0.015; ETH3D/NYU/SUN within noise.
- **Why dropped:** the ablation showed fov hurts DIODE (significant against all 3 full-recipe
  runs per `scripts/run_v2.sh` header); v2 without it is better or equal everywhere.

### 1.2 `rep4` multi-branch re-param block (b20) — DROPPED
- **Tried:** b20 = b20core + multi-branch rep4 decoder blocks (W&B run `54e73nhr` "b20").
- **Result:** training unstable, the scale-head loss diverged after ~epoch 10. Final (last)
  checkpoint: IBims δ1 62.8 / AbsRel 0.244 / RMSE 1.032 vs b20dws 74.8 / 0.179 / 0.735
  (`docs/B20_RESULTS.md`, `docs/RESULTS_MASTER.md` §3). Branch name records it:
  `orx/b20-rep4-multi-branch-unstable`.
- **Why dropped:** not usable; `dws4` replaced it at identical deploy cost. rep4 itself remains
  unproven in isolation (OPEN).

### 1.3 Leave-one-out components that were *kept* (removal hurt) — for the record
Single runs vs v1 mean ± std (`results_ablation/summary.csv`):
- **no_own** (drop ~7k teacher-pseudo-labelled own images): IBims δ1 62.5 (v1 75.3), ETH3D δ1
  41.5 (v1 60.0), RMSE 1.732 (v1 1.295). Strongest component. Kept.
- **no_ownar** (drop aspect-true own rows): IBims δ1 72.6, RMSE 0.799 (v1 0.747). Kept.
- **no_dsh** (drop decoupled scale head): IBims δ1 73.4, RMSE 0.773; DIODE δ1 35.0. Kept, but see 1.4.
- **no_cstm**, **no_trim**: within run-to-run noise on all sets (no_cstm DIODE δ1 39.2,
  no_trim 39.1; IBims 75.7 / 74.9). **Plan deviation:** `docs/B20DWS_V2_IMPROVED_PLAN.md` rule 3
  says to drop components within noise, but v2 kept cstm and trim (only fov was removed).

### 1.4 dsh scale head as a "works without intrinsics" claim — NEGATIVE (weak/mixed)
- **Tried:** E1 in `docs/EXPANDED_WORK.md` (`scripts/expanded/run_noK_dsh.sh`,
  `results_expanded/noK/`, log `outputs/expanded_noK_dsh.log`), eval with `--no-k`.
- **Result:** without K, dsh helps on IBims only (no_dsh δ1 68.0 vs 70.6/71.6; RMSE +0.04 m),
  not on DIODE (no_dsh between the two full runs) or ETH3D (no_dsh as good or better).
- **Why dropped as a claim:** not strong enough to present dsh as a contribution.

### 1.5 Fine-tuning b20dws on more data — NEGATIVE / partly DROPPED
`docs/B20_FINETUNE_RESULTS.md`, `scripts/run_finetune_all.sh`, `run_finetune_extra.sh`,
`run_finetune_hyper.sh`, logs `outputs/finetune_*.log`, results `results_finetune/`.
- **Control ft (lr 2e-5, original data, 10 ep):** statistically identical to the original
  (IBims RMSE −0.003 [−0.013, +0.006]). Fine-tuning alone does nothing.
- **All-data ft (+ARKitScenes +Hypersim):** IBims RMSE 0.735 → 0.706 (significant), but
  in-domain gets worse: NYU δ1 85.4 → 85.0 (doc: 0.854 → 0.850), RMSE 0.449 → 0.460;
  SUN δ1 83.0 → 82.7. Flagged, not adopted as the main model.
- **ctrl ft lr 1e-4** (`b20dws_ft_ctrl`): DROPPED — worse everywhere (IBims δ1 73.9, RMSE 0.749).
- **Hypersim-only ft lr 1e-4** (`b20dws_ft_hyper`): DROPPED — worse everywhere (IBims RMSE
  0.769, NYU δ1 84.1, SUN δ1 82.3).

### 1.6 Per-image scale losses on S16 (S19-sced, S21-scale2 probes) — NEGATIVE
`docs/RESULTS_DIGEST.md` "After Phase 4"; scripts `run_s19_probe.ps1`, `run_s21_probe.ps1`.
- **S19-sced** (`scale,sced`, warm-start S16, +15 ep lr 1e-4): failed its gate (NYU ≥ 88.0 AND
  IBims > 74.5). IBims δ1 68.94 vs S16 70.68 (worse); NYU 88.54; SUN flat.
- **S21-scale2:** NYU 88.79, SUN 86.09, IBims 68.89 (worse than S16, −1.8 δ1).
- **Why dropped:** in-domain scale supervision does not transfer out of domain; a view-variance
  probe showed only 11% of scale-error variance is view-dependent, so consistency losses
  (sced/ICD) and multi-crop TTA are dead ends. Also confounded: +15 extra epochs vs S16.

### 1.7 Earlier S-series recipe ablations that did not help
`outputs/checkpoints/ablation_table.md`, `benchmark/registry.json`, `docs/EXPERIMENTS.md`.
- **S8-assist:** clearly worse (NYU AbsRel 0.1311 vs S2-mix 0.1181; ownAbsRel_vsT 0.498). Dropped.
- **S6-unc, S7-task:** worse than S2-mix on NYU (0.1207 / 0.125 vs 0.1181); weak test because
  they predate a loss-weighting fix (`docs/RESULTS_MASTER.md` §7.1).
- **S9-ultra (B1, s4,s5,ray,range):** NYU AbsRel 0.122, worse than S2-mix 0.1181 on B1; only
  helped once moved to B2 (S10).
- **S13-norm, S12-bins, S11-ray, S14-range:** within ±0.004 AbsRel of S2-mix (no clear gain).
- **S15-anch-icd** (affine + ICD): ≈ S10, "adds ~nothing measurable" (`docs/RESULTS_DIGEST.md` C3).
- **S18-zsclean** (no SUN in mix): SUN δ1 85.5 → 81.7, IBims did not improve (67.7). Showed the
  S-series SUN numbers were partly in-domain; not a better model.
- **S17-anchloss:** DEFERRED — own corpus objects are 99.5% class-less, only ~70 usable objects.

### 1.8 Training-free / inference-time ideas — NEGATIVE
- **SMA size-prior anchoring:** V2-L AbsRel 7.8 → 17.0 on SUN (occluded boxes shrink h_px).
  Semantic size anchor in `docs/EXPERIMENTS.md`: AbsRel 0.09 → 0.45.
- **Ground-lock on students:** S10 AbsRel 0.1255 → 0.140 (only proxF1@1m improves). Helps V2-L only.
- **Resolution marginalization (A3-lite):** never beats the best single level (IBims V2-L AbsRel
  0.0859 vs 0.0848) at 2.4× compute. Null.
- **TTA multi-scale:** no gain (IBims δ1 74.8 → 75.1, RMSE 0.735 → 0.739). **Larger input
  576×768:** hurts (IBims 74.8 → 69.7, NYU 85.4 → 77.6). Flip only: small gain.
  (`docs/B20_FINETUNE_RESULTS.md`, `results_tta/`, `scripts/run_tta_eval.sh`).

### 1.9 Quantization — NEGATIVE
`docs/RESULTS_DIGEST.md` "8-bit compression".
- **Full int8 (ONNX static QDQ):** destroys both models. IBims δ1 b1 60.40 → 24.02, S16 70.68 →
  16.38; δ1_ssi falls ~38 points. CPU time did not improve for b1 (65 → 73 ms).
- **6-bit / 4-bit weights:** S16 6-bit −3.24 δ1 [−4.96, −1.51]; 4-bit collapses (22.9).
- Only 8-bit weights with float activations is shippable.

---

## 2. Runs that were broken, incomplete or tainted

| Run | What went wrong | Evidence | Status |
|---|---|---|---|
| S5_crop, S6_unc, S7_task, S8_assist `*_TAINTED_concurrent_run` | Trained while another job shared the GPU/data | `outputs/checkpoints/*_TAINTED_concurrent_run`, `docs/RESULTS_MASTER.md` §1 | Kept for reference only, never in tables |
| S21-scale2-full (40 ep from scratch) | Died once (07-20 09:21), relaunched 07-21 04:15, then deliberately killed at epoch 5 (fairness reset) | `outputs/s21full_only.log`, `ssdi_s21full.log`; `checkpoints/S21_scale2_full/best.pt` is an early ckpt (val AbsRel .140) | Do not use |
| P-series ladder (P0–P5) | Only step C0 (consensus scale) ran; no P* checkpoints | `scripts/run_p_series.ps1`, `outputs/consensus_scale_build.log` | Never trained |
| b20 (rep4) | Scale-head loss diverged after ~ep 10 | §1.2 | Dropped |
| `run_finetune_extra.sh` | Log says `END ctrl rc=0` on 2026-11-26 03:31, but a bash process for the script (PID 22188, started 2026-11-26 01:21) is still alive on 2026-11-30 | `outputs/finetune_extra.log`, process list | Orphaned shell; not using the GPU; left untouched |
| WANDB-SMOKE (W&B `n81lll3t`) | Smoke run, 1 epoch | W&B | Test only |

---

## 3. Evaluation and protocol bugs (fixed)

- **Leaked train/test numbers mixed in one column** — `benchmark/ablation_table.py` read
  teacher-agreement numbers measured on training images and produced the false conclusion
  "auxiliary losses hurt". Fixed: leaked cells blanked and flagged `LEAKED`
  (`docs/EXPERIMENTS.md` §6).
- **NYU test leakage via training data** — 52 NYU-654 test ids are in training (50 via own rows,
  3 via NYU-train rows, overlap 1). NYU must be compared on the clean 602 split
  (`docs/NYU_CLEAN_RESCORE.md`, `outputs/nyu_leaked_test_ids.json`). Still present in v1 and v2
  training data (the v2 plan's zero-shot-clean data change was not carried out — see §4).
- **Model selection on in-domain val** — `select_metric` defaulted to "mixed", so even S18-zsclean
  picked its epoch on NYU/SUN val rows. Fixed: `config.yaml select_metric: "own"`.
- **Unfair S-series comparison** — S-students trained on NYU 40% / SUN 20% with real GT were
  compared with zero-shot UniDepthV2 on NYU/SUN. Reframed as in-domain; zero-shot claims moved to
  IBims/DIODE/ETH3D. SSDI hybrid (S21 + V2-L donor, 369.5M) vs V2-S (34M) also unfair.
- **gate_check bugs (twice):** compared `d1_ssi` instead of raw δ1 (would have failed V2-L
  spuriously); `+rN` suffixed runs were invisible (SUN reported "NOT RUN")
  (`docs/AUDIT_STATUS_2026-07-13.md`).
- **Latent cv2 resize bug** in `run_bench.py` point resizing (`docs/AUDIT_STATUS_2026-07-13.md`).
- **Legacy boundary F1 biased upward** (skips images where the prediction has no edge). Replaced
  by `bf1_si_v2` (A04, `docs/B20_EVAL_FIXES.md`, branch `b20-lossfix`).
- **Two K-resolution paths** (FiLM skipped but rays/cstm use DEFAULT_K when K=None). Unified with
  `k_none_policy` (A05).
- **Resume on CUDA broken** — RNG state restore; fixed in commit `9c115c7`.
- **Unseeded F_A subsample / mismatched UniDepth output sizes accepted silently** — fixed in `e33f645`.
- **v1 had no seeds** — rep1 showed raw δ1 moving up to 4.4 points between identical runs. v2
  added `--seed` (commit `ad354b0`).

---

## 4. Wrong actions and plan deviations

- **xformers install broke all V2 inference.** Installing xformers 0.0.35 (to run V1-L) silently
  switched the attention path; uninstalled. Rule: never add xformers to env `depth`. V1-L
  measured rows dropped (cannot run in this env).
- **v2 did not follow its written plan.** `docs/B20DWS_V2_IMPROVED_PLAN.md` planned (1) no NYU/SUN
  in training and removal of the 50 leaked own rows, (3) dropping every within-noise component.
  `scripts/run_v2.sh` only removed `fov` and added seeds; NYU/SUN and the leaked rows are still in
  the v2 mix, so NYU/SUN remain in-domain for v2.
- **Ablations trained with `--no-wandb`** — curves synced post hoc by `scripts/wandb_sync.py`
  instead of logged live; duplicate `results_snapshot_20261128_2123` runs (`5x29mntv`, `ah7h6x0s`).
- **Credentials handling:** a hard-coded API key had to be removed from a script in the parent
  repo (commit `21059a3`, 2026-03-17), and an API key was once shared in a chat. Both keys should
  be rotated if that has not been done.
- **Git history:** a `pull --rebase origin main` was aborted on 2026-03-17 (`601cbf1`) and the
  project was re-imported as a fresh initial commit (`501a353`). No commits have been reverted
  on the unidepth2d branches since (`git reflog`).
- **MoGe-2-L under-reproduces** (IBims 74.0/0.146 vs 83.0/0.136 published in DepthMaster Tab. A1):
  OPEN, unexplained (input resolution or `apply_mask=False`). Resolve before citing MoGe-2 rows.
- **UniDepthV2 reproduction gate:** only IBims V2-L δ1 passes; AbsRel is +0.7–1.0 pt off
  everywhere (V2-S HF checkpoint drift suspected). Measured baselines are used in all tables.

---

## 5. v2 vs v1 — regressions check (zero-shot + in-domain, same harness)

Mean ± sample std of 3 runs (v1) and 3 seeds (v2). A regression = v2 worse than v1 by more than
the pooled std. **No metric regressed.** v2 is better beyond noise on IBims δ1/AbsRel/RMSE/δ1-SI,
DIODE δ1/AbsRel/RMSE and SUN δ1/δ1-SI; everything else (ETH3D, NYU) is within noise.
Source: `results_bench/`, `results_ablation/`, `results_v2/`.

---

## 6. Close-range (0–2 m) fixes for v2 — all NEGATIVE (2026-11-30 … 12-01)

Problem: v2 predicts 0–2 m too far. The teacher (UniDepthV2-L) is unbiased there, so the cause is
student **depth compression** (log–log slopes teacher → v2: IBims .92 → .76, DIODE .97 → .58,
ETH3D .95 → .63, ARKit .85 → .44). Positive diagnostics (range eval, compression, teacher check,
phone anchor-scale sim, gated protocol `scripts/v3_report.py`) are on `main`. Everything below
failed the gated protocol (primary: pooled 0–2 m δ1 + too-far rate; mechanism: span shrinks AND
slope rises ≥ 0.02; Holm non-inferiority at 2–10 m) and is kept here only.

| # | Tried | Files | Result |
|---|---|---|---|
| 6.1 | C1 post-hoc per-pixel near LUT fitted on ARKitScenes (global / reverse / inverse / flat-prior) | `benchmark/near_correction.py`, `scripts/run_correction.sh`, `scripts/correction_report.py`, `corrections/`, `results_correction/`, `docs/CORRECTION_RESULTS.md` | 0/20 set×variant cells adoptable: 0–1 m +16…+31 δ1 but 1–10 m loses more (global −22…−47 room δ1) |
| 6.2 | D3 per-image median-pivot expansion (xp-within / xp-both) | `benchmark/expand_correction.py`, `corrections_expand/`, `results_d3/`, `docs/V2C_RESULTS_d3.md` | within ≈ no-op (k ≈ 1.00–1.04); both −16.5 near, NI fails |
| 6.3 | E1 trimmed inverse-depth L1 (`invl1`), 10-ep fine-tune | `scripts/run_v2c_screen.sh`, `docs/V2C_RESULTS_e1.md` | +0.3 near δ1, slopes unchanged → no decompression |
| 6.4 | E3 ARKitScenes by-video + near oversampling (`arkvid,nearos`) | `scripts/row_median_depth.py`, `docs/V2C_RESULTS_e3.md` | pivot shift to too-near: DIODE scale ×0.74, DIODE −9.2, pooled 2–3 m −11, corridor FA +11.5 pp |
| 6.5 | E5 own-heavy mix (own .6 / NYU .25 / SUN .15) | `docs/V2C_RESULTS_screen.md` | near +0.4 (n.s.), slopes unchanged, 2–10 m −1…−2 |
| 6.6 | B2 capacity: EfficientViT-B2 + dec 128 (15.7M), 40 ep | `scripts/run_b2_capacity.sh`, `docs/V2C_RESULTS_b2.md` | in-domain better (NYU +1.6, SUN +2.1), slopes unchanged 0/3, pooled 3–5 m −6.9 → compression is NOT a capacity limit |
| 6.7 | E6 + Hypersim GT 15 % (7,013 frames), 10-ep fine-tune | `docs/V2C_RESULTS_e6.md` | pooled 0–2 m δ1 −6.3, too-far +8.1 pp, ARKit ×1.25 → ×1.30; 3–5 m +4.9 → pivot shift toward far |
| 6.8 | WiSE-FT interpolation | `scripts/wise_ft.py` | never run (no arm improved near enough to interpolate) |

E0 (control fine-tune, `V2C_RESULTS_e0check.md`) and the protocol self-test (`V2C_RESULTS_selftest.md`)
belong to the screen series and are stored with it. Training-code options used only by these
runs (`invl1`, `trimnear`, `arkvid`, `nearos`, `--enc-lr-mult`, `--decoder-channels`) are off by
default; the code stays in `distill/` on both branches so the runs are reproducible.

Still open (not failures): v2 + Hypersim trained **from scratch** (`scripts/run_v2hyp_scratch.sh`,
running 2026-12-01) and HM3D close-range renders (`scripts/render_hm3d.py`, `scripts/run_vT2.sh`).
Earlier failures moved off `main` on 2026-12-01: `results_finetune/`, `results_tta/`,
`results_expanded/`, `scripts/expanded/`, `scripts/run_finetune_*.sh`, `scripts/compare_finetune.py`,
`scripts/run_tta_eval.sh`, `scripts/run_s19_probe.ps1`, `scripts/run_s21_probe.ps1`,
`docs/B20_FINETUNE_RESULTS.md` (sections 1.4, 1.5, 1.6, 1.8 above).
