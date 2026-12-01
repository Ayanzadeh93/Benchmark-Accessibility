# Data-, teacher- and augmentation-side methods for close-range (0-2 m) metric depth in a small distilled student

Scope: b20dws v2 (5.04M params, EfficientViT-B1+FPN, K-conditioned, canonical-focal log-depth in [0.2, 30] m) distilled from UniDepthV2-L on own-phone pseudo-labels (40%) + NYUv2 GT (40%) + SUN RGB-D GT (20%). Symptom: 0-2 m predicted too far (log bias +0.2 to +0.47 at 0-1 m), ARKit depth compressed (log-slope ~0.4). Constraint: no regression at 2-10 m zero-shot (IBims / DIODE / ETH3D). Literature window 2022-2026; older items flagged.

Research note: about 17 tool calls (searches plus full-text reads of the key papers). Items marked **[indirect]** are evidence from a related setting (e.g. classification, other depth tasks), not from near-range metric depth itself.

---

## Q1. Do large metric teachers show near-range ("too far") bias, and how does it propagate through pseudo-labels? Remedies?

### Takeaway
Yes, the evidence points that way, but it is fragmentary. A Nov-2026 benchmark of 11 metric-depth models finds that UniDepthV2 overestimates depth on average (log bias about +0.06 to +0.07). On near (~1 m) textureless scenes, 10 of 11 models "stably overestimate depth" (median log bias +0.44). That is the same sign and size as the student's 0-1 m bias, so part of the student's bias is likely inherited from the UniDepthV2-L pseudo-labels on the own-capture split. Most metric failures are global scale errors, not structure errors. So GT-anchored rescaling of pseudo-labels, confidence masking and robust (trimmed) distillation losses are the most direct remedies. I found no published per-range (0-1 / 1-2 m) error tables for UniDepthV2, Metric3D v2, Depth Pro or DA-V2-metric.

### Cited Findings
- "What the Averages Hide" evaluates 11 metric models (Metric3D-v2, DA3METRIC, Depth Pro, MoGe-2/3, MetricAnything, UniDepthV2, UniK3D, ...) on 4,406 images (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER). Conclusion: "Metric depth estimation is not solved in everyday scenes, and the remaining difficulty is mainly scale." 78.8% of metric failures (δ1<0.5) are pure scale failures (scale-aligned δ1 ≥ 0.9), and ideal scale correction removes 98.3% of failures. Preprint, not peer reviewed — [What the Averages Hide: Monocular Metric Depth Models Still Fail in Everyday Scenes, Mostly on Scale, arXiv 2611.20518 (2026)](https://arxiv.org/html/2611.20518)
- Same paper, mean log bias ln(1/s*), where positive means depth is overestimated (too far). **UniDepthV2: +0.064 without K, +0.074 with K.** Metric3D-v2: +0.107. Depth Pro: −0.162 without K, −0.137 with K (too near). DA3METRIC: −0.004. UniDepthV2 mean Rel/δ1 is 0.185/0.826 with K and 0.213/0.753 without. — [arXiv 2611.20518](https://arxiv.org/html/2611.20518)
- Same paper, TUM RGB-D diagnostic sequences (near ≈ 1.0 m median depth, far ≈ 2.0 m): on the near sequence with structure but no texture, "10 of the 11 models stably overestimate depth (median +0.44)". On printed-texture sequences, all 44 model-sequence cells underestimate (median −0.59 to −0.85). The sequence (surface, distance, trajectory) explains 84% of bias variance and the model only 7%. — [arXiv 2611.20518](https://arxiv.org/html/2611.20518)
- Same paper, HAMMER (tabletop, close range): DepthVLM's failure rate rises from 11% (median GT depth >1 m) to 77% (0.8-1 m), 90% (0.6-0.8 m) and 100% (<0.6 m). Its median scale factor falls from 0.84 to 0.42, i.e. strongly too far up close. UniDepthV2's failure rate on HAMMER is 53%, versus 24% for MoGe-2. Empty-table views without size cues account for 169/218 shared failures. Authors: metric scale "should not be trusted on views without size cues, such as an empty table or a blank wall". Adding real objects lowers HAMMER failure rates from 49% to 30%. — [arXiv 2611.20518](https://arxiv.org/html/2611.20518)
- Same paper: having close-range data in the teacher's training set does not guarantee near-range accuracy. UniDepthV2 and UniK3D include close-range data yet fail more on HAMMER (53% and 43%) than MoGe-2 (24%), which has no tabletop data. — [arXiv 2611.20518](https://arxiv.org/html/2611.20518)
- A construction-site benchmark (IROS 2026 workshop paper) reports, per search snippet, that close-range monocular error is mostly multiplicative scale error, and that an oracle per-view scale cuts close-range AbsRel to 0.029-0.061. I could not parse the PDF, so the numbers are unverified — [Benchmarking Metric Depth for Construction Perception (IROS 2026 workshop)](https://construction-robots.github.io/papers/iros2026_28.pdf)
- Range-binned errors on urban data (mostly >5 m, so only partly relevant): Depth Pro's median error rises from ~2.3 m (5-10 m) to ~5 m (25-30 m). UniDepth is better at short range and Metric3D better at long range. **[indirect: outdoor, far range]** — [MapAnything: Evaluating Monocular Metric Depth Models for 3D Urban Asset Localization, arXiv 2509.14839](https://arxiv.org/html/2509.14839v2)
- The UniDepthV2 paper reports no per-range results. It outputs a per-pixel uncertainty trained with an L1 loss against detached log-depth error. Zero-shot nAUSE is 0.54-0.65 and Spearman ρ ≈ 0.29, so ranking is "partly preserved but calibration degrades under domain shift". The paper does not test pseudo-label weighting. — [UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler, arXiv 2502.20110 (2025)](https://arxiv.org/html/2502.20110)
- Robust distillation loss in a tiny-student setting: DepthART distils DA-V2-L into a TinyViM+DPT student on a 1.7M-image "bias-resistant" subset. It uses MSE after per-image scale/shift alignment and **ignores the top 10% highest-error pixels per image**. It has no near-range or teacher-bias analysis. — [DepthART: Scaling Foundation Monocular Depth to Tiny Models, arXiv 2607.17099 (2026)](https://arxiv.org/html/2607.17099)
- Multi-teacher and context: Distill Any Depth v1 combined pseudo-labels from several teachers. v2 replaced this with an "assistant-guided" diffusion teacher (GenPercept + DA-V2 on the project page). Its cross-context (local crop vs global) distillation is the idea b20dws already uses. v2 notes that global normalization of teacher labels can amplify pseudo-label noise. The work is relative depth, so it is **[indirect]** for metric scale — [Distill Any Depth, arXiv 2502.19204](https://arxiv.org/abs/2502.19204v2); [project page](https://distill-any-depth-official.github.io)
- Test-time rescaling of a foundation model's output with a cheap sensor, used instead of fine-tuning because "fine-tuning may also degrade the generalizing capacity of the original model". This supports anchoring scale with external measurements **[indirect]** — [A Simple yet Effective Test-Time Adaptation for Zero-Shot Monocular Metric Depth Estimation, arXiv 2412.14103](https://arxiv.org/pdf/2412.14103)

### Inferences
- The +0.2 to +0.47 near-range student bias matches the teacher-side evidence in sign and size: +0.44 median on near textureless TUM, and UniDepthV2's +0.07 global bias. The 40% own-capture pseudo-labelled share is therefore a likely bias source. **Diagnostic to run first:** compute UniDepthV2-L's own log-bias per range bin (0-0.5, 0.5-1, 1-2, 2-4 m) on ARKitScenes-Faro and NYU GT. Then compare it to the student's bias in the same bins. If the teacher bias is ≥ 70% of the student's, the problem is mostly in the labels. If it is not, the problem is in student capacity or loss.
- Because the evidence says near-range errors are mostly scale, a cheap fix is **GT-anchored range-dependent rescaling of the pseudo-labels**. Fit a monotone correction g(log d_teacher), e.g. isotonic or piecewise-linear in log depth, on ARKit-Faro + NYU/SUN GT, with the requirement that g ≈ identity for d > 2 m. Apply it to the own-capture pseudo-labels before training. This differs from the post-hoc correction on the student output recorded in commit a5fe57e (reported negative): it changes the training targets, not the student's output. Effect not quantified anywhere in the literature.
- Down-weight or mask teacher pixels where (a) teacher uncertainty is high, (b) the image lacks size cues (blank walls, empty tables, very close crops), or (c) teacher depth is < 1 m. Then let NYU/SUN/ARKit GT carry that band. UniDepthV2's uncertainty is only weakly rank-correlated (ρ≈0.29), so use it as one weak signal, not as the only gate.
- Flip-averaging and multi-scale TTA of the teacher reduce variance but are unlikely to remove a systematic scale bias. A second teacher with opposite-sign bias could cancel it in a log-depth average: Depth Pro is −0.14 (too near), and DA3METRIC is near 0. This depends on dataset and is only suggestive.
- **Risk:** cross-context crop distillation (p=0.5, min scale 0.5) sends the teacher tightly cropped views with fewer size cues. Per arXiv 2611.20518, those are the views where metric scale is least reliable. Crop distillation may therefore be adding near-range too-far bias. Ablation: use crop-distill only on GT datasets, or restrict it to teacher pixels > 2 m.

### Gaps
- No published per-range (0-1, 1-2 m) error tables for UniDepth/UniDepthV2, Metric3D v2, Depth Pro or DA-V2-metric on NYU, iBims or ARKitScenes. The Appendix F per-dataset bias tables of arXiv 2611.20518 were truncated in my read.
- No paper found that quantifies how teacher bias propagates to a distilled metric student, or that evaluates ensemble or TTA of metric teachers for pseudo-labelling.
- The construction-benchmark numbers come from a snippet; the PDF could not be parsed.

---

## Q2. Augmentations that shift the training distribution toward near range while staying consistent with intrinsics

### Takeaway
Canonical-camera methods (Metric3D CSTM, ZeroDepth resolution jitter with K rescaling, UniDepth/V2 random resize with geometric-invariance loss, DAC's ERP + multi-resolution augmentation) make metric scale learnable across focal lengths, with large gains in ablations. However, a crop or zoom with a correct K update leaves metric depth unchanged, so it **does not add near-range content**. It only teaches "large apparent size + long focal = same depth". I found no study showing these augmentations specifically fix near-range bias. Shifting the depth distribution needs either near-range data or a geometrically approximate "move closer" augmentation.

### Cited Findings
- Metric3D v2 CSTM ablation (AbsRel, 90k-image mixed training): without CSTM NYU is 0.584 and KITTI 0.568 ("struggles to converge and fails to produce metric predictions"). CamConvs: NYU 0.333. CSTM_image: NYU 0.210 / KITTI 0.097. CSTM_label: NYU 0.212 / KITTI 0.081. The image and label variants are comparable. Canonical focal 1000 was slightly best among {250, 500, 1000, 1500, 2500}. Training is dataset-balanced per mini-batch. — [Metric3D v2, arXiv 2404.15506 (TPAMI 2024)](https://arxiv.org/html/2404.15506v3); [Metric3D v1, ICCV 2023, arXiv 2307.10984](https://arxiv.org/abs/2307.10984)
- Metric3D v2's random-proposal-normalization loss is motivated by whole-image normalization squeezing fine depth differences "particularly in close regions". It uses 32 patches covering 0.125-0.5 of the image. No near-range ablation was reported. — [arXiv 2404.15506](https://arxiv.org/html/2404.15506v3)
- UniDepthV2 training augmentation: random resize, crop and translation. The geometric invariance loss uses two views per image with rescale factor 2^U[-2,2] and translation U[-0.1, 0.1]. Aspect ratio is sampled from 2:1 to 1:2 and pixel count from 0.2-0.6 MP. There is no explicit FoV-augmentation ablation. Camera prompting raises δ1 from 49.3 to 54.5 in its conditioning ablation. — [UniDepthV2, arXiv 2502.20110](https://arxiv.org/html/2502.20110)
- ZeroDepth: resolution jitter with intrinsics rescaled accordingly, so that 3D structure and metric scale are preserved. Its geometric embeddings make the model resolution-invariant when K is scaled. One model covers KITTI/DDAD/nuScenes/NYUv2. — [Towards Zero-Shot Scale-Aware Monocular Depth Estimation, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Guizilini_Towards_Zero-Shot_Scale-Aware_Monocular_Depth_Estimation_ICCV_2023_paper.html)
- Depth Any Camera: an ERP canonical space with pitch-aware ERP conversion and **multi-resolution augmentation** for train/test resolution mismatch. Up to 50% δ1 improvement on fisheye/360 datasets versus prior metric foundation models. This targets FoV, not near range — **[indirect]** — [Depth Any Camera, CVPR 2025](https://cvpr.thecvf.com/virtual/2025/poster/32925); [arXiv 2501.02464](https://arxiv.org/html/2501.02464)
- DepthART camera-conditioned fine-tuning uses only mild rescale [0.9, 1.1] and crop 0.8-1.0, with no focal augmentation. — [arXiv 2607.17099](https://arxiv.org/html/2607.17099)

### Inferences
- **Geometry note (important for b20dws):** in canonical-focal space (d_c = d · f_c / f), zoom-crop by factor s with f' = s·f leaves metric depth d unchanged and only changes d_c by 1/s. The model already has a range of d_c values from crops. Zoom therefore does not teach "what 0.5 m looks like". The 0-2 m gap needs pixels whose true depth is 0-2 m.
- **"Pseudo-dolly" augmentation (approximate, untested in the literature):** downscale the image by s<1 with K unchanged and multiply depth by s. This mimics viewing the same scene from closer only for near-fronto-parallel, shallow scenes. For deep scenes the perspective is wrong. Apply it only to shallow crops (depth ratio max/min < ~2) and only on GT datasets. Expect gains in the 0.5-2 m band if the bias is a learned depth prior. Expect harm if the model relies on perspective cues. No published evidence either way; must be ablated.
- **Close-up crop sampling (consistent with K):** bias crop centres toward GT pixels with d < 1.5 m (NYU tables and desks, ARKit, SUN). A crop with K updated is exact. It shifts the per-image depth histogram toward near range while keeping scale cues local. This is the cleanest near-range augmentation and needs no new data.
- Keep the existing crop-distillation, but for teacher-labelled images restrict crop-distillation targets to the >2 m band, or drop min scale from 0.5 to ~0.7 (see the Q1 risk).

### Gaps
- No paper reports near-range (0-2 m) effects of CSTM, focal augmentation, or resolution jitter. All ablations are per dataset.
- No published evaluation of a "move-closer" depth-scaling augmentation for metric depth.

---

## Q3. Depth-distribution balancing: re-sampling, histogram balancing, near-range curriculum, hard-example mining

### Takeaway
The deep-imbalanced-regression literature has a depth benchmark (NYUD2-DIR) and shows that re-weighting by label density (LDS/FDS, Balanced MSE, ConR) cuts error in rare depth bins with little cost to frequent bins. This is the strongest direct evidence for depth-histogram balancing. Mainstream metric-depth foundation models balance by dataset, not by depth range. Hard-example handling in depth distillation is usually the opposite (drop the top-10% error pixels as noise). I found no near-range curriculum papers.

### Cited Findings
- Deep Imbalanced Regression introduced NYUD2-DIR, a depth benchmark with a long-tailed per-pixel depth distribution evaluated on many-, medium- and few-shot depth bins. It proposed Label Distribution Smoothing (LDS) and Feature Distribution Smoothing (FDS). ICML 2021, slightly before the 2022 window — [Delving into Deep Imbalanced Regression, arXiv 2102.09554](https://arxiv.org/pdf/2102.09554)
- Balanced MSE re-weights MSE by the training label distribution and evaluates on NYUD2-DIR. A secondary citation lists RMSE 1.251 (Balanced) against 1.338 (kernel baseline). I could not verify the original Table 2 values — [Balanced MSE for Imbalanced Visual Regression, CVPR 2022, arXiv 2203.16427](https://arxiv.org/abs/2203.16427); secondary numbers from [A step towards understanding why classification helps regression, arXiv 2308.10603](https://arxiv.org/pdf/2308.10603)
- ConR (contrastive regularizer) on NYUD2-DIR reports RMSE 1.265 overall and 1.667 on the few-shot region, beating LDS, FDS and Balanced MSE across all shots — [ConR: Contrastive Regularizer for Deep Imbalanced Regression, arXiv 2309.06651 (ICLR 2024)](https://arxiv.org/pdf/2309.06651)
- Metric3D v2 balances by dataset within each mini-batch (following DiverseDepth), not by depth range — [arXiv 2404.15506](https://arxiv.org/html/2404.15506v3)
- DepthART drops the 10% highest-error pixels per image in distillation (treated as noise rather than hard examples) — [arXiv 2607.17099](https://arxiv.org/html/2607.17099)

### Inferences
- **Per-pixel log-depth histogram reweighting (LDS-style):** weight w(d) ∝ (smoothed density of GT log-depth)^(-α), with α ∈ [0.3, 0.5], clipped, applied only to GT pixels (NYU/SUN/ARKit). Normalize so the mean weight per batch is 1, so 2-10 m pixels keep most of their weight. NYUD2-DIR evidence suggests this improves rare bins. Note that in NYU the rare bins may be the far ones, not 0-1 m, which needs checking.
- **Image-level re-sampling:** oversample frames whose median GT depth is < 1.5 m (ARKit upsampling frames, NYU close-ups) to a fixed share, e.g. 15-25% of a batch. This is easier to control than pixel weights and avoids applying the weights to teacher pixels.
- **Robust-loss interaction:** the trimmed (top-10%) loss used in DA-V2/DepthART-style distillation should not be applied to GT near-range pixels. Otherwise the near band, where errors are largest, gets trimmed away. Trim only teacher-labelled pixels.

### Gaps
- No exact NYUD2-DIR per-bin numbers retrieved, and no confirmation of which depth bins are "few-shot" in NYUD2-DIR.
- No paper on near-range curriculum or range-wise hard-example mining for metric monocular depth.

---

## Q4. Using ARKitScenes / Hypersim / NYU to help near range without hurting 2-10 m zero-shot (mixing, schedules, freezing, adapters, WiSE-FT, regularized FT)

### Takeaway
Evidence from depth and general fine-tuning agrees. Full fine-tuning on a narrow domain improves in-domain accuracy but damages zero-shot accuracy: DepthART reports NYU fine-tuning moving iBims δ1 down to 0.572. Freezing the encoder with small adapters, LoRA with a penalty anchoring weights to the prior, and weight-space interpolation with the base model (WiSE-FT) all keep OOD accuracy while gaining in-domain. This matches the earlier ARKit+Hypersim fine-tune result (IBims RMSE better, raw DIODE/ETH3D δ1 worse). The recommended recipe is a short near-band-focused fine-tune with a frozen or low-LR encoder, plus a distillation-to-base regularizer on >2 m pixels, then a WiSE-FT α-sweep chosen on a held-out 2-10 m validation set.

### Cited Findings
- DepthART, a tiny student distilled from DA-V2-L: full fine-tuning on NYUv2 improves in-domain affine RMSE (0.27→0.234) but worsens zero-shot iBims-1 RMSE (0.333→0.421) and raises per-image scale/shift variability. Unfrozen FT gives NYU δ1 0.928 but iBims δ1 only 0.572. **Frozen encoder + camera-prompt adapters + multi-query scale head** gives NYU δ1 0.924 and iBims δ1 0.713. Removing either module drops iBims δ1 to ~0.53-0.54. — [DepthART, arXiv 2607.17099 (2026)](https://arxiv.org/html/2607.17099)
- WeSTAR (AAAI 2026) adapts Depth-Anything-style models with LoRA plus a regularizer that penalizes LoRA updates, "anchoring the model to the strong pre-trained depth prior". It targets overfitting, catastrophic forgetting and noisy pseudo-labels — [Enhancing Generalization of Depth Estimation Foundation Model via Weakly-Supervised Adaptation with Regularization, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/37433); [arXiv 2511.14238](https://arxiv.org/html/2511.14238v1)
- WiSE-FT, θ = (1−α)θ0 + αθ1: relative to the zero-shot model, it improves accuracy under distribution shift by 1-9 pp, and by 2-23 pp on six further shifts. In-distribution gains are 0.8-3.3 pp over standard fine-tuning, with no extra training or inference cost. Classification only, **[indirect]** — [Robust fine-tuning of zero-shot models, CVPR 2022, arXiv 2109.01903](https://arxiv.org/pdf/2109.01903); [code](https://github.com/mlfoundations/wise-ft)
- One follow-up finds that combining WiSE-FT with other robust-FT methods "may not improve ID and OOD accuracy simultaneously" **[indirect]** — [Robust Fine-tuning of Zero-shot Models via Variance Reduction, arXiv 2411.06966](https://arxiv.org/pdf/2411.06966)
- WiSE-FT-LP (weight ensemble, then head-only fine-tuning) has been adapted beyond classification, to 3D point clouds **[indirect]** — [Robust Fine-tuning for Pre-trained 3D Point Cloud Models, arXiv 2404.16422](https://arxiv.org/pdf/2404.16422)
- Avoiding fine-tuning altogether: test-time rescaling with low-cost sensors is preferred because fine-tuning "may also degrade the generalizing capacity of the original model" — [arXiv 2412.14103](https://arxiv.org/pdf/2412.14103)

### Inferences
- **Recipe A (lowest risk):** start from v2 and freeze the EfficientViT encoder, or use 0.1× LR on it. Fine-tune the FPN/decoder (and the K-conditioning path) for a short schedule on a mix of the current mix (≥70%) plus ARKit-Faro + NYU close-up frames (≤30%). Apply the GT loss on all GT pixels, but up-weight 0-2 m. Add an L1 log-depth distillation term **to the frozen v2 model's own predictions** on pixels > 2 m (self-distillation / LwF-style), so the 2-10 m mapping is pinned. Report 0-2 m and 2-10 m separately on ARKit-holdout, IBims, DIODE and ETH3D.
- **Recipe B:** run Recipe A with a full fine-tune, then **WiSE-FT** between v2 and the fine-tuned weights, α ∈ {0.25, 0.5, 0.75}. Pick α on a held-out set (e.g. half of DIODE-indoor + ARKit-holdout) to avoid tuning on test. Both models share initialization, which is the condition under which WiSE-FT and model soups work. Average the 3 seeds' fine-tuned weights before interpolation (soup). Expected effect based on WiSE-FT: recovers most of the OOD loss while keeping part of the ID gain. Magnitude for depth is unknown.
- **Recipe C (adapter):** LoRA or small residual adapters on decoder blocks, with an L2 penalty on adapter weights (WeSTAR). At inference the adapter can be merged, so edge latency is unchanged.
- The earlier finding (ARKit+Hypersim: IBims RMSE −4%, DIODE/ETH3D δ1 down) is consistent with the DepthART forgetting pattern. Hypersim's synthetic scale distribution may also add scale bias. Prefer ARKit-Faro and real GT for the near-range fine-tune and keep Hypersim out of the metric loss, or use it only for scale-invariant or gradient losses.
- ARKit has ~2.5k Faro frames. Hold out whole scenes (not frames) for validation to avoid leakage across near-duplicate video frames.

### Gaps
- No depth-specific WiSE-FT / model-soup study found. All weight-interpolation evidence is from classification or point clouds.
- No published ablation on ARKitScenes + NYU mixing ratios for near-range metric accuracy.
- WeSTAR's quantitative results were not retrieved, only its method description.

---

## Q5. Self-supervised / geometry-consistency signals from existing video (ARKitScenes video + poses) for metric scale

### Takeaway
Multi-view photometric self-supervision with **metric** camera poses is an established way to fine-tune a pretrained depth net to metric scale without dense GT (SelfTune). ARKitScenes provides ARKit VIO poses, which are metric. This makes a near-range scale signal available on many more frames than the 2.5k Faro frames. It is noisier than GT and weak on textureless surfaces, which are exactly the near-range failure cases. Use it as a small auxiliary loss inside the Q4 regularized fine-tune, not as the main signal.

### Cited Findings
- SelfTune fine-tunes a pretrained monocular depth network with self-supervision, using metrically scaled poses from monocular SLAM with proprioceptive sensors (VIO) to resolve scale. Evaluated on EuRoC, OpenLORIS and ScanNet — [SelfTune: Metrically Scaled Monocular Depth Estimation through Self-Supervised Learning, arXiv 2203.05332 (2022)](https://arxiv.org/pdf/2203.05332)
- DistDepth (indoor) distils structure from an off-the-shelf expert (DPT) into a self-supervised branch, with metric scale learned from left-right stereo consistency. It is relevant as a "teacher structure + geometric scale" template, but it needs stereo, not posed monocular video — [Toward Practical Monocular Indoor Depth Estimation (DistDepth), CVPR 2022, arXiv 2112.02306](https://arxiv.org/pdf/2112.02306)
- "What the Averages Hide": when structure is intact, "a single known length can correct all depths". Near textureless surfaces carry no scale information in the image. This bounds what a photometric signal can add on blank near surfaces — [arXiv 2611.20518](https://arxiv.org/html/2611.20518)

### Inferences
- **Cheapest geometric signal (no photometric loss):** for ARKitScenes video, take the per-frame scale s* that best aligns the student's prediction with ARKit's low-res LiDAR depth (if present in the subset) or with sparse SfM points triangulated from VIO poses. Penalize only the global log-scale of the prediction, not its structure. This attacks the dominant failure mode (scale) with minimal risk to structure.
- **Multi-view consistency loss:** warp frame t into t±k using predicted depth and VIO relative pose, with an SSIM+L1 photometric loss and auto-masking. Apply it only to textured pixels (gradient threshold) and with a small weight (≤0.1 of the GT loss). Baselines must be large enough (> ~5 cm) for 0.5-2 m depths. Scene-level holdout as in Q4.
- Expected effect is unquantified. Likely helpful for global scale on near-range cluttered scenes; little help on blank tables or walls.

### Gaps
- No paper found that applies posed-video self-supervision specifically to near-range metric bias, or to a distilled lightweight student.
- I did not check whether the ARKitScenes upsampling subset on disk contains the per-frame poses and low-res LiDAR. The full ARKitScenes raw release does, but the local copy needs checking.

---

## Cross-question assumptions flagged
- **Assumption:** the ARKit log-slope ~0.4 reflects true depth compression. A narrow GT depth range plus per-pixel noise also attenuates the regression slope (errors-in-variables). Check it with range-binned bias rather than a single slope.
- **Assumption:** the student's near-range bias comes mainly from teacher labels. This is unverified until the teacher's per-range bias on ARKit/NYU is measured (Q1 diagnostic).
- The canonical depth clip at 0.2 m in log space could squash predictions near the lower bound if f/f_c is large. Worth checking that 0.2-0.5 m GT pixels are not clipped in canonical space.
