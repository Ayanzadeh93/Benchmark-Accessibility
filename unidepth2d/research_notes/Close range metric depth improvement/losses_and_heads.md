# Training-time losses and output heads for close-range (0–2 m) metric depth in compact / distilled models

Scope note: what b20dws v2 already has is listed in the brief (SILog λ=0.85, multi-scale gradient loss, EG-SSI aux, proximity-weighted SILog with 2x gain under 2 m, range-band reweighting). These notes aim to explain the observed near-too-far bias and the compression (log-log slope ~0.4 on ARKitScenes), and to rank candidate changes. Evidence labels: **[direct]** = measured in a paper; **[indirect]** = measured in a related setting; **[inference]** = my reasoning, not measured. About 16 searches/fetches were done; claims I did not re-fetch in this session say so.

---

## Q1. How does SILog's λ (variance vs mean term) affect absolute scale and range-dependent bias?

### Takeaway
SILog = Var(log error) + (1−λ)·Mean(log error)². At λ=0.85, only 15% of the weight constrains each image's overall log-scale offset, so the loss barely penalizes a whole-image "too far" shift. That matches the symptom on close-range images (every pixel near, every pixel predicted too far). The teacher (UniDepthV2) uses the same weighting. No paper I found measures λ against range-dependent bias directly, so this is an evidence gap.

### Cited Findings
- SILog can be rewritten as the variance of the log error plus (1−λ) times its squared mean. λ=1 is fully scale-invariant and λ=0 is plain L2 in log space. λ=0.5 (Eigen et al.) was chosen to balance absolute scale against relative structure, and later work (BTS onward) uses λ=0.85, which shifts the weight toward the variance term. — [Scale invariant log loss derivation (blog)](https://guillesanbri.github.io/Scale-Invariant-Loss/); [BTS, arXiv 1907.10326](https://arxiv.org/pdf/1907.10326); [UniDAC, arXiv 2603.27105](https://arxiv.org/pdf/2603.27105) (secondary summaries of the formula, not re-derived from Eigen 2014 in this session)
- UniDepthV2's depth loss is L_λMSE = ‖V[ε]‖₁ + λ·E[ε]² in log-depth space, with λ_z = 0.15. In Eigen's notation that is SILog with λ = 0.85, the same weighting as our student. The total loss is L_λMSE + 0.1·L_con + 1.0·L_EG-SSI + 0.1·L_uncert. — [UniDepthV2, arXiv 2502.20110](https://arxiv.org/html/2502.20110v2)
- UniDepthV2 ablation (ViT-S, 100k steps, zero-shot): adding EG-SSI raised δ1 from 55.3 to 60.0 and lowered SI_log from 16.2 to 15.3. λ itself was not ablated. — [UniDepthV2](https://arxiv.org/html/2502.20110v2)
- Implementation detail: per-image variance with the unbiased (n−1) estimator returns NaN when a single valid pixel remains. Use `unbiased=False`. This matters if near-range masks get sparse. — [Analysis of NaN divergence in MDE training, arXiv 2311.03938](https://arxiv.org/pdf/2311.03938)

### Inferences
- [inference] With λ=0.85, a per-image log offset b costs only 0.15·b². For b = 0.3 (≈ +35% too far, the size of our 0–1 m bias), that is ≈0.0135, about the same as a 0.12 per-pixel log noise standard deviation. The loss treats a whole-image scale error as cheap, so a capacity-limited student can trade scale accuracy for structure. Lowering λ to 0.5, or adding an explicit per-image scale term (|mean log error| or L1 on the log median ratio) with weight about 0.3–0.5, raises the cost of exactly this error. Far-range accuracy should be largely unaffected because the variance term is unchanged. This is untested; ablate λ ∈ {0.5, 0.7, 0.85} plus a "scale term" arm.
- [inference] Global compression (near too far, far too near) can come from two sources: (a) within-image compression, which the variance term already penalizes fully; (b) across-image compression, where whole close-up scenes are pulled toward the dataset's typical scene scale, which is the mean term at only 15% weight. A cheap diagnostic: on ARKitScenes, fit the log-pred vs log-GT slope (i) on per-image medians and (ii) on per-pixel values after subtracting each image's median. If (i) is far below 1 and (ii) is near 1, the problem is scale or regression-to-mean across images (fix with λ, a scale term or balancing). If (ii) is also low, it is a within-image head or capacity problem (fix with bins or inverse-depth supervision). This also fits the failed post-hoc monotone remap: a per-image scale error cannot be fixed by one global function.
- [inference] Teacher pseudo-labels from UniDepthV2-L were trained with the same weak mean term. Any teacher scale bias on phone close-ups is inherited directly. Check the teacher's own signed bias at 0–1 m on ARKitScenes or our GT before blaming the student.

### Gaps
- I found no paper reporting a λ sweep broken down by distance band or reporting signed bias against λ. The λ=0.5 vs 0.85 preference in the literature is convention, not a range-specific measurement.
- Eigen et al. 2014 (NeurIPS, arXiv 1406.2283) was not re-fetched. The λ=0.5 attribution comes from secondary sources.

---

## Q2. Inverse-depth / disparity-space vs log-depth losses for near range; hybrid losses

### Takeaway
The strongest direct evidence is Depth Pro's controlled ablation. With the architecture and loss type held fixed, supervising inverse depth instead of log depth gains about +3 δ1 points at 0–1 m and +2.6 at 1–2 m, while ≥4 m stays within 0.2 points. That is the pattern we want: near improves, far is unhurt. Depth Pro's whole objective is built on canonical inverse depth for this reason.

### Cited Findings
- Depth Pro: "We train with several objectives, all based on canonical inverse depth, because this prioritizes areas close to the camera over farther areas or the whole scene." Metric datasets use MAE on canonical inverse depth, discarding the top 20% of per-pixel errors per image for real (not synthetic) data. Non-metric data is normalized by mean absolute deviation from the median. First- and second-order multi-scale derivative losses are added in stage 2. — [Depth Pro, ICLR 2025, arXiv 2410.02073](https://arxiv.org/html/2410.02073v2)
- Depth Pro Appendix B.4, Table 10 (Hypersim, ViT+DPT, MAE only, δ1 by distance band):

  | Output/loss space | 0–1 m | 1–2 m | 2–4 m | 4–8 m | 8–16 m | >16 m |
  |---|---|---|---|---|---|---|
  | Inverse depth | 0.730 | 0.833 | 0.896 | 0.921 | 0.922 | 0.922 |
  | Log depth | 0.700 | 0.807 | 0.892 | 0.919 | 0.920 | 0.920 |
  | Depth | 0.657 | 0.716 | 0.819 | 0.853 | 0.850 | 0.850 |

  The authors write: "predicting inverse depth works best, with the largest difference in the regions close to the camera." — [Depth Pro](https://arxiv.org/html/2410.02073v2)
- Depth Pro Appendix B.5: loss combinations that include gradient terms beat plain absolute error (1A). For example, on Apolloscape AbsRel was 0.339 for 1A vs 0.235 for 1C, and on Hypersim δ1 was 75.4 vs 79.9. Stage-2 first plus second derivative losses (2A) were "best on balance." — [Depth Pro](https://arxiv.org/html/2410.02073v2)
- Relative-depth distillers also work in inverse-depth (disparity) space. ZipDepth (6.1M params, distilled from DAv2-L on 14.1M pseudo-labelled images) outputs affine-invariant inverse depth and trains with SSI-MAE (weight 1.0) plus a multi-scale gradient loss (weight 2.0), following Depth Anything V2. — [ZipDepth, arXiv 2607.08771](https://www.alphaxiv.org/abs/2607.08771.md)

### Inferences
- [indirect] The Depth Pro result is one setting (Hypersim, a large ViT, MAE). In that setting it is still the best evidence that the loss/output space alone moves near-range accuracy by about 3 δ1 points with no measurable far-range cost.
- [inference] Practical hybrid for b20dws: keep the log-depth SILog (it anchors 2–10 m) and add an L1 term on canonical inverse depth (1/z_canonical), trimmed at the top 20% per image, with weight about 0.5–1.0. An L1 error on inverse depth Δ(1/z) ≈ Δz/z², so a fixed relative error at 0.5 m costs 16x more than the same relative error at 2 m and 400x more than at 10 m. That is a far stronger near emphasis than our current 2x proximity gain, and it comes from the geometry rather than a hand-tuned band. Our range clamps at 0.2 m, so 1/z ≤ 5 m⁻¹. Check that the 0.2–0.4 m pixels (noisy teacher labels) do not dominate. Top-20% trimming is Depth Pro's own guard against that.
- [inference] An alternative is to switch the head output to inverse depth (Depth Pro style) instead of only adding a loss. Riskier for far range in a 5M model, so try the loss-only hybrid first.

### Gaps
- No paper found that ablates log + inverse hybrids by distance band in a compact (≤20M) model.
- Metric3D v2, Marigold-metric and PatchFusion loss definitions were not fetched in this session. I cannot report their near-range evidence.

---

## Q3. Classification / ordinal / bin heads vs regression for small models

### Takeaway
Bin heads beat a naive regression head on NYU in ZoeDepth: REL 0.096 → 0.075 (−22%), RMSE 0.335 → 0.270. Imbalanced-regression work shows classification helps mainly for rare target values (the tails, such as very near pixels), and can hurt when targets are balanced. I found no study measuring bin heads in a ≤20M mobile model by distance band, so the expected size of the gain for b20dws is uncertain.

### Cited Findings
- ZoeDepth Table 5 (ZoeD-M12-N, NYU-v2): naive regression conv head REL 0.096 / RMSE 0.335. LocalBins-style splitter 0.085 / 0.301. Exponential attractor 0.086 / 0.305. Inverse attractor {16,8,4,1} 0.075 / 0.270, which is 11.7% better than the splitter. 64 bins in total. A log-binomial output beat softmax (REL 0.075 vs 0.077, about 2%). Pixel loss is SILog (λ not stated in the fetched text). — [ZoeDepth, arXiv 2302.12288](https://ar5iv.labs.arxiv.org/html/2302.12288)
- "A step towards understanding why classification helps regression" (Pintea et al., ICCV 2023). On imbalanced data, adding a training-only classification loss to a regression loss helps, especially in the sparse "Few" regions. On NYUD2-DIR (ResNet-50, 3 seeds), Few RMSE went from 2.171 (regression) to 2.077 (reg + 10 balanced classes) and All from 1.499 to 1.454. On balanced data it did not help: NYUD2 RMSE was 1.492 (reg) vs 1.593 (reg+cls). The authors note gains are small relative to seed variance. — [Pintea et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Pintea_A_step_towards_understanding_why_classification_helps_regression_ICCV_2023_paper.pdf); [ar5iv](https://ar5iv.labs.arxiv.org/html/2308.10603)
- DORN's spacing-increasing (log) discretization recasts depth as ordinal regression. AdaBins replaces fixed bins with adaptive per-image bins. — [search summary pointing to DORN / AdaBins](https://arxiv.org/pdf/2006.15350.pdf) (primary papers not re-fetched: DORN CVPR 2018, arXiv 1806.02446; AdaBins CVPR 2021, arXiv 2011.14141)

### Inferences
- [indirect] Pintea et al. use the classification branch only at training time. For a mobile model, that is a free auxiliary loss: add an N-way (for example 10–32 log-spaced bins over [0.2, 30] m) per-pixel classification head from the decoder, used only during training. Cost at inference is zero, and the cited evidence says it helps the rare-target tail. 0–1 m pixels are rare in NYU/SUN.
- [inference] A full ZoeDepth-style bin head with softmax-weighted bin centres costs a 1×1 conv to N channels plus a softmax and weighted sum at full or half resolution. For N=64 at 240×320 that is small relative to EfficientViT-B1, but it adds memory traffic on iPhone. Measure it rather than assume. Log-spaced bins (DORN-style SID) put more bins near, which directly targets 0–2 m resolution.
- [inference] Softmax-weighted expectation over bins can itself shrink toward the middle when the distribution is broad, so bins are not automatically a cure for compression. Pair them with a sharpening or ordinal loss.

### Gaps
- No distance-banded comparison of bin vs regression heads was found. No mobile latency figures for bin heads were found.
- LocalBins, BinsFormer, IEBins and iDisc numbers were not fetched.

---

## Q4. Range-aware / distance-weighted losses: which weightings help near range, and why 2x may be too little

### Takeaway
Theory and the depth-specific imbalanced-regression benchmark (NYUD2-DIR) say an MSE/L1 regressor trained on a skewed depth histogram is biased toward the frequent depths. Rebalancing (Balanced MSE) cut overall RMSE by about 15% and Few-region RMSE by about 20%, but it worsened the Many region (0.591 → 0.692 RMSE). That is the near-vs-mid trade-off we are worried about. A 2x near gain is a modest reweighting next to the density ratios involved.

### Cited Findings
- Balanced MSE (Ren et al., CVPR 2022): an MSE-trained model learns p_train(y|x), which is proportional to p_bal(y|x)·p_train(y), so predictions are pulled toward frequent training labels. The proposed loss adds a balancing term log∫N(y'; ŷ, σ²)p_train(y')dy'. For NYUD2-DIR, σ was fixed at 1. — [Balanced MSE, arXiv 2203.16427](https://ar5iv.labs.arxiv.org/html/2203.16427)
- NYUD2-DIR results (RMSE All / Many / Med / Few; δ1 All / Many / Med / Few). Vanilla: 1.477 / 0.591 / 0.952 / 2.123; 0.677 / 0.777 / 0.693 / 0.570. +LDS: 1.387 / 0.671 / 0.913 / 1.954. Balanced MSE (GAI): 1.251 / 0.692 / 0.959 / 1.703; 0.702 / 0.676 / 0.734 / 0.715. Many-shot accuracy drops: δ1 0.777 → 0.676. — [Balanced MSE](https://ar5iv.labs.arxiv.org/html/2203.16427)
- NYUD2-DIR is built from NYU-v2 with a balanced test set (9,357 test pixels sampled per depth bin from 654 images). LDS/FDS come from the original DIR paper. ConR (contrastive regularizer) reports further reductions on top of LDS, FDS and Balanced MSE. — [Delving into Deep Imbalanced Regression, ICML 2021, arXiv 2102.09554](https://arxiv.org/pdf/2102.09554); [ConR, ICLR 2024, arXiv 2309.06651](https://arxiv.org/pdf/2309.06651); [HCA, arXiv 2310.17154](https://arxiv.org/pdf/2310.17154) (numbers from search summaries, not re-fetched)
- Inverse-depth L1 implicitly weights by about 1/z² in relative-error terms, and empirically helps 0–2 m without far cost (Depth Pro Table 10, see Q2). — [Depth Pro](https://arxiv.org/html/2410.02073v2)

### Inferences
- [inference] Why 2x is likely too little: if 0–1 m pixels are, say, 5–10x rarer than 2–4 m pixels in the training mix (check our own histogram), a 2x gain still leaves the near band under-represented in the gradient. Inverse-frequency (or square-root inverse-frequency) weighting from the actual log-depth histogram is the principled version. LDS (smoothing the histogram with a Gaussian kernel before inverting) avoids exploding weights in empty bins.
- [inference] Pixel-level reweighting fixes within-image imbalance, but the bias may be per image (close-up scenes are rare as whole images). Image-level balancing may be the missing lever: oversample or upweight images whose median depth is < 1.5 m (phone close-ups, ARKit-like scenes).
- [indirect] Far-range risk is real: Balanced MSE's Many-region δ1 fell about 10 points on NYUD2-DIR. Mitigations: use square-root rather than full inverse frequency, cap the weight ratio (for example ≤5x), and keep the unweighted SILog term as an anchor. Our 2–10 m band is the dense "Many" region here.
- [inference] Focal-style hard-pixel weighting would chase label noise at near range (teacher pseudo-labels are least reliable at 0.2–0.5 m), so I rank it below histogram balancing and inverse-depth L1. Depth Pro's opposite choice, trimming the worst 20%, is evidence that robustness to noisy real labels matters.

### Gaps
- No paper found that reports distance-banded metrics for histogram-balanced depth losses in metric MDE, or the specific depth ranges of NYUD2-DIR's Few bins (the Balanced MSE paper does not define them in the fetched text).

---

## Q5. Asymmetric losses that penalize over-estimation (safety / conservative depth)

### Takeaway
I found no peer-reviewed monocular-depth paper that proposes and evaluates an asymmetric (over-estimation-penalizing) or quantile depth loss with reported effect sizes. The idea is well motivated but unvalidated for MDE.

### Cited Findings
- Robotics work argues that standard surrogate L1/L2 depth losses ignore the asymmetric cost of missing an obstacle, and that a loss reflecting this is hard to write down. No such loss is proposed there. — [Robust Monocular Flight in Cluttered Outdoor Environments, arXiv 1604.04779](https://arxiv.org/pdf/1604.04779)
- Uncertainty-based filtering, rather than asymmetric losses, is the common safety mechanism in depth. — [Inferring Distributions Over Depth from a Single Image, arXiv 1912.06268](https://arxiv.org/pdf/1912.06268)
- The pinball (quantile) loss's minimizer is the conditional quantile. It is used for pixelwise image-to-image regression bounds, and in Gaze360 for 10%/90% error quantiles. — [Image-to-Image Regression with Distribution-Free UQ, arXiv 2202.05265](https://arxiv.org/pdf/2202.05265); [Gaze360, arXiv 1910.10088](https://arxiv.org/pdf/1910.10088)

### Inferences
- [inference] A pinball loss in log depth with τ < 0.5 (for example 0.4) shifts predictions toward under-estimation everywhere. It would lower the near bias but also bias 2–10 m toward too near, which breaks the "don't hurt 2–10 m" constraint unless τ is made range-dependent (for example τ=0.4 only where GT < 2 m). That is effectively a signed version of our proximity weighting. Because the remap experiment suggests the error is per-image noise rather than a fixed offset, an asymmetric loss addresses the symptom, not the cause. Lower priority.
- [inference] A safer alternative: keep a symmetric loss and use the existing uncertainty or teacher-disagreement signal at inference for conservative clamping in the downstream app.

### Gaps
- No quantitative evidence found for asymmetric or quantile losses in MDE. Treat this as speculative.

---

## Q6. Distillation-specific remedies (feature / relational / distributional) for range fidelity

### Takeaway
Recent large-scale depth distillation into small students (ZipDepth 6.1M, Distill Any Depth) relies almost entirely on output-level pseudo-label losses in normalized inverse-depth space, not feature or relational distillation. The most relevant finding is that normalization choices around noisy pseudo-labels matter. I found no evidence that feature distillation specifically fixes range compression.

### Cited Findings
- Distill Any Depth (arXiv 2025): global depth normalization in distillation can amplify noise in the teacher's pseudo-labels. Their Cross-Context Distillation combines global and local (crop) normalization. Under shared-context distillation, normalization "may be unnecessary." They also report gains on DIODE and ETH3D over global-normalization baselines, and better accuracy with an assistant teacher (GenPercept) alongside DAv2-L. — [Distill Any Depth, arXiv 2502.19204](https://arxiv.org/abs/2502.19204)
- ZipDepth: 6.1M params, DAv2-L teacher, 14.1M pseudo-labelled images. Loss is median/MAD-normalized SSI-MAE plus a gradient loss. No feature or relational KD, and no near/far analysis. Accuracy grows with distillation data size, most on NYUv2 and ScanNet. — [ZipDepth, arXiv 2607.08771](https://www.alphaxiv.org/abs/2607.08771.md)
- Earlier lightweight KD (Boosting Light-Weight Depth Estimation via KD) trains a student at about 1% of SOTA parameters to mimic teacher predictions plus auxiliary unlabeled data (output-level). Ablation numbers were not obtainable from the abstract page. — [arXiv 2105.06143](https://arxiv.org/abs/2105.06143)
- A mobile depth study found that, with a suitable teacher, a plain pixel-wise regression loss gave higher accuracy when changing the distillation pipeline. — [Real-time Monocular Depth Estimation with Sparse Supervision on Mobile, arXiv 2105.12053](https://ar5iv.labs.arxiv.org/html/2105.12053) (from a search snippet; not fully verified)

### Inferences
- [inference] Two student-side levers fit our metric setting, where output-level KD is already in use: (1) supervise on teacher-label crops (local context) as well as full frames, since close-ups and crops expose the student to more near-dominant fields of view at the right metric scale (the Distill Any Depth cross-context idea, adapted to metric labels with K adjusted). (2) Distill UniDepthV2's predicted uncertainty to weight or trim pseudo-label pixels, so noisy near pixels do not push the student toward the mean. Neither is validated for metric near-range accuracy.
- [inference] Distilling the teacher's log-depth distribution (soft bins from teacher depth ± teacher uncertainty) into a training-only classification head combines Q3 (classification helps tails) with KD. Speculative.

### Gaps
- No paper found that measures feature or relational KD against range-specific depth error in compact students. Lite-Mono, FastDepth, DistDepth and Metric3D v2-small details were not fetched.

---

## Q7. Why compact students compress depth, and an evidence-ranked list of changes

### Takeaway
The best-supported explanation is regression toward frequent depths under a skewed (pixel- and image-level) depth distribution: the Balanced MSE derivation, NYUD2-DIR results, and Pintea et al. support it. Two things amplify it: a loss whose per-image scale term carries only 15% weight (SILog λ=0.85), and a log-space loss that does not emphasize near range as strongly as inverse depth (Depth Pro Table 10). Limited capacity and label noise are plausible but unmeasured contributors.

### Cited Findings
- MSE-type training learns the training-label prior, so rare labels are pulled toward frequent ones. On NYUD2 the regression baseline's Few-region RMSE is about 3.7x its Many-region RMSE (2.171 vs 0.578). — [Balanced MSE](https://ar5iv.labs.arxiv.org/html/2203.16427); [Pintea et al., ICCV 2023](https://ar5iv.labs.arxiv.org/html/2308.10603)
- A representation change alone (log → inverse) improves 0–1 m δ1 by 3.0 points and 1–2 m by 2.6 points, with ≥4 m changing ≤0.2 points. — [Depth Pro, Table 10](https://arxiv.org/html/2410.02073v2)
- Bin heads beat naive regression by 22% REL on NYU (in a large model). — [ZoeDepth, Table 5](https://ar5iv.labs.arxiv.org/html/2302.12288)
- Trimming the top 20% of per-image errors is used for real-world labels to handle label noise. — [Depth Pro](https://arxiv.org/html/2410.02073v2)

### Inferences
Ranked candidate changes for b20dws v2. Every item should be ablated with banded metrics (0–1, 1–2, 2–4, 4–10 m) and signed log bias, over 3 seeds, since NYUD2-DIR gains are reported to be within seed variance.

1. **Run the diagnostic first** [inference]: split the ARKitScenes compression into per-image-median slope vs within-image slope (Q1). This decides between scale or prior fixes (items 2–4) and structure or head fixes (items 5–6). Also measure the teacher's own 0–1 m signed bias on the same images.
2. **Add trimmed L1 on canonical inverse depth** alongside SILog (weight 0.5–1, top-20% trimming) [indirect, strongest evidence]: Depth Pro shows +3.0 / +2.6 δ1 at 0–1 / 1–2 m and ≤0.2 change at ≥4 m.
3. **Strengthen the per-image scale term** [inference, well motivated]: SILog λ 0.85 → 0.5–0.7, or an explicit |median log ratio| term. This targets "whole close-up image predicted too far." Watch 2–10 m δ1.
4. **Replace the 2x band gain with histogram-based balancing** [indirect]: sqrt-inverse-frequency of smoothed (LDS) log-depth histogram, capped at about 5x, plus image-level oversampling of scenes with median < 1.5 m. Balanced MSE gives −15% RMSE overall and −20% on Few, but costs the Many region (δ1 0.777 → 0.676 on NYUD2-DIR). The cap and the retained unweighted SILog are there to protect 2–10 m.
5. **Training-only log-spaced classification auxiliary head** (10–32 bins) [indirect]: zero inference cost. Pintea et al. report Few-region RMSE 2.171 → 2.077 on NYUD2-DIR, but losses on balanced data. Optionally use teacher-uncertainty soft labels.
6. **Full bin or attractor output head** [indirect, larger cost]: −22% REL vs a naive head in ZoeDepth, but unmeasured at 5M params or on mobile. Try only if item 1 shows within-image compression.
7. **Asymmetric or quantile loss** [speculative]: no MDE evidence, and it risks biasing 2–10 m. Last resort, and only range-gated.

Failure modes to watch: inverse-depth L1 over-weighting 0.2–0.4 m teacher noise (mitigate with trimming, or start the near clamp at 0.3 m for that term); balancing degrading the dense 2–4 m band; lower λ making cross-dataset scale mismatches (NYU / SUN / phone captures) bleed into structure. The intrinsics and canonical-focal conditioning should limit the last one.

### Gaps
- No direct study of depth compression (log-log slope) in compact distilled metric models was found. The "capacity / receptive-field" explanation is unmeasured here.
- No mobile-latency numbers for bin heads, and no distance-banded λ sweeps were found.
