# Inference-time / test-time per-image scale and near-range correction for a small on-phone monocular metric depth model (2021–2026)

Scope note: the target system is a 5M-param, intrinsics-conditioned metric depth model on iPhone for BLV navigation. It reads near obstacles (0–2 m) as too far and has a per-image scale bias of about 24% too far on ARKitScenes. A global post-hoc remap did not transfer across datasets. Where a source is about a different model class (relative/affine-invariant models such as MiDaS or Depth Anything), a different platform (drones, cars) or a different sensor, the finding is marked **[indirect]**. Items seen only in search snippets and not opened are marked **[snippet-only, unverified]**.

## Q1. Sparse metric anchors on phones without LiDAR (VIO feature points, planes, gravity + camera height, known sizes): methods and quantitative gains

### Takeaway
Fitting depth per frame to sparse metric points from a VIO/SfM system is the best-supported phone-compatible way to fix per-image scale. It works with roughly 10–150 points, a robust (RANSAC) fit is essential, and per-image fitting clearly beats one fixed set of parameters for a whole dataset (NYUv2 AbsRel 0.142 → 0.039). The ground plane / camera height route is well established in driving but has little phone-specific quantitative evidence. I found no quantitative phone results for known object sizes.

### Cited Findings
**VI-Depth (Wofk, Ranftl, Müller, Koltun, ICRA 2023)**
- Pipeline: (1) a global least-squares scale + shift fit of monocular inverse depth to sparse metric VIO depth ("GA"), then (2) a learned per-pixel scale-map refinement ("SML"). It works with any monocular depth model. — [Monocular Visual-Inertial Depth Estimation, ICRA 2023, arXiv 2303.12134](https://arxiv.org/abs/2303.12134); [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2303.12134)
- VOID (real indoor handheld), 150 sparse points, DPT-Hybrid: GA only iMAE 75.74 / iRMSE 106.37 / iAbsRel 0.103 → GA+SML (trained on TartanAir+VOID) 38.56 / 66.23 / **0.051**. Zero-shot SML (TartanAir only) gives 0.062. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- TartanAir, DPT-Hybrid: GA iAbsRel 0.126 → GA+SML 0.093 (reported −30% iMAE, −17% iRMSE, −26% iAbsRel). For MiDaS v2.0, iAbsRel goes 0.299 → 0.156. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- Effect of point density (VOID, iMAE / iRMSE): GA+SML with DPT-BEiT-L gives 34.25 / 57.13 at 150 points, 28.92 / 49.85 at 500 and 22.87 / 40.56 at 1500. KBNet depth completion gives 66.84 / 128.29 at 150 and 21.16 / 49.72 at 1500. Alignment beats completion when points are sparse, and the gains shrink at high density. The small-model case (MiDaS-small) gives 53.86 / 84.82 at 150 points. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- Points from a real VIO system are fewer and distributed differently. With VINS-Mono capped at 150 (about 104 points per frame) iAbsRel goes from GA 0.104 to GA+SML 0.092. Capped at 50 (about 44 points), it goes 0.111 → 0.095. The SML gain is much smaller than with dataset-provided XIVO points (0.103 → 0.063), and the authors blame worse "scaffolding" from spread-out VINS points. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- Failure modes stated: global alignment fails with zero points. Scaffolding needs at least 3 non-collinear points, otherwise it falls back to identity. Fast motion, poor light or low texture can leave VIO with few or no points. The paper does **not** evaluate robustness to outlier or noisy points. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- Runtime with 150 points on Jetson AGX Orin: MiDaS-small 41.9 ms in total and 18.5 ms with TensorRT. Bottlenecks are scaffolding and GPU-to-CPU copies. **[indirect: not a phone]** — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)

**Marsal, Chapoutot, Xu, Filliat: "A Simple yet Effective Test-Time Adaptation for Zero-Shot Monocular Metric Depth Estimation" (arXiv 2412.14103, v3 Nov 2025)**
- Method: per image, sample the affine-invariant disparity at the projected 3D points, then fit α, β (D⁻¹ = αd + β) by linear regression inside RANSAC. The 3D points come from low-beam LiDAR or from SfM triangulation with metric IMU poses. No fine-tuning is needed, and the authors say two points suffice in theory. — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103); code [github.com/ENSTA-U2IS-AI/depth-rescaling](https://github.com/ENSTA-U2IS-AI/depth-rescaling)
- **Per-image versus fixed (global) parameters (Table IX).** NYUv2, fixed parameters: δ1 0.787 / AbsRel 0.142 / RMS 1.240. Per-image with 16-beam LiDAR: 0.976 / 0.039 / 0.454. KITTI, fixed: 0.908 / 0.106. Per-image with LiDAR-16: 0.966 / 0.060. Per-image with SfM (OmniGlue): 0.921 / 0.103. This directly supports the user's finding that a global remap does not hold up, while per-image fitting does. **[indirect: affine-invariant Depth Anything v1, not a metric model]** — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- **RANSAC is what makes it safe (Table X).** KITTI with SfM-SIFT points, plain least squares: δ1 **0.001**, AbsRel 0.926, a catastrophic failure. With RANSAC: δ1 0.893, AbsRel 0.103. With SfM-OmniGlue: 0.859 → 0.925 δ1. With clean LiDAR points RANSAC changes little (for example LiDAR-1-beam δ1 0.897 vs 0.891). — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Zero-shot indoor with 16-beam LiDAR: IBIMS-1 AbsRel 0.037 (δ1 0.979) and DIODE-indoor 0.084 (δ1 0.953). Zero-shot metric models in the same tables reach, for example, Metric3D v2 IBIMS AbsRel 0.185 and Metric3D v1 IBIMS 0.144. — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Robustness (Fig. 2): as LiDAR beams drop from 64 to 1, the rescaling stays near δ1 0.85–0.97 while learned completion methods (CompletionFormer, BP-Net) collapse to δ1 0.2–0.5. Under Gaussian noise of 5 cm to 1 m on sparse depth, rescaling AbsRel barely moves (about 0.047 → 0.06) while completion methods degrade to about 0.2. With 1–100 px of camera–sensor misalignment, rescaling degrades gracefully while completion collapses. — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Cost: rescaling adds little. Depth Anything plus rescaling runs at 120 ms versus 113 ms for the fine-tuned model on an RTX 3090, and RANSAC on the CPU can overlap with GPU inference of the next frame. — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)

**Yang, Tian, Goel, Tabib: "Zero-Shot Metric Depth Estimation via Monocular Visual-Inertial Rescaling for Autonomous Aerial Navigation" (arXiv 2509.08159, 2025)** **[indirect: drone, Jetson]**
- Depth Anything V2-small is rescaled per frame from sparse VINS 3D features. Mean AbsRel / δ1 weighted over 3 environments: linear (degree-1) fit 0.436 / 0.735, exponential 0.229 / 0.634, **monotonic spline 0.185 / 0.748**, monotonic smoothing spline 0.248 / 0.761. Degree-5 polynomial is 0.620. Higher-order fits are unstable: sewer AbsRel is 1.088 with degree 5 versus 0.151 with degree 1. — [arXiv 2509.08159](https://arxiv.org/html/2509.08159v1)
- Requires **at least 10 sparse features** per frame (chosen empirically) and skips frames with fewer. Predictions become unreliable **outside the depth range covered by the features**. Other failures: open scenes with sky or few features, foreground objects leaving the view, and frame-to-frame "chattering" of depth. Runs at 15 Hz on board with TensorRT, about 20 FPS. — [arXiv 2509.08159](https://arxiv.org/html/2509.08159v1)

**VIMD (Katragadda and Huang, arXiv 2509.19713, 2025)** **[snippet-only]**
- The authors state that per-frame least-squares global scale + offset alignment to sparse VIO depth is "insufficient" and propose iterative per-pixel scale refinement, evaluated zero-shot on the AR Table dataset. I did not extract its numbers. — [arXiv 2509.19713](https://arxiv.org/html/2509.19713v3)

**Xu et al. (arXiv 2202.01470)** **[snippet-only]**
- Recovers scale and shift by **locally weighted linear regression** from very sparse anchors, for scale consistency across consecutive frames. This is a local, not global, alignment option. — [arXiv 2202.01470](https://arxiv.org/abs/2202.01470v2)

**ARKit anchor sources (Apple docs)**
- `ARFrame.rawFeaturePoints` (an ARPointCloud) exposes ARKit's intermediate world-tracking feature points and requires `ARWorldTrackingConfiguration`. Developer-forum discussion notes that the number and arrangement of points is not guaranteed to be stable between frames or OS releases. — [Apple: ARFrame.rawFeaturePoints](https://developer.apple.com/documentation/arkit/arframe/rawfeaturepoints); [Apple Developer Forums thread 802240](https://developer.apple.com/forums/thread/802240)
- `ARFrame.sceneDepth` (ARDepthData) has a `confidenceMap` for filtering out low-accuracy depth. It is available only where `.sceneDepth` frame semantics are supported, which means LiDAR devices. — [Apple: ARFrame.sceneDepth](https://developer.apple.com/documentation/arkit/arframe/scenedepth); [Apple: ARDepthData.confidenceMap](https://developer.apple.com/documentation/arkit/ardepthdata/confidencemap)
- ARCore on Android computes depth from motion, combined with ToF if the phone has one. The full Depth API gives every pixel at lower accuracy. The Raw Depth API gives more accurate depth for a subset of pixels plus a per-pixel confidence image, which makes it a natural anchor source on non-LiDAR Android phones. — [ARCore Depth developer guide](https://developers.google.com/ar/develop/java/depth/developer-guide); [ARCore Raw Depth](https://developers.google.com/ar/develop/c/depth/raw-depth?hl=en)
- One single-scene evaluation found ARCore depth points against LiDAR had a mean absolute error of about 30 → 23 cm as the confidence threshold rose. **[snippet-only]** — [Monitoring social distancing with single image depth estimation, arXiv 2204.01693](https://arxiv.org/pdf/2204.01693)

**Ground plane + camera height (gravity from IMU)**
- Classical test-time scale recovery: detect the ground plane and compare its height with the known camera height. A stated weakness of older methods is colour-based ground segmentation, which fails under illumination or exposure changes. Wagstaff and Kelly instead add a camera-height loss during training. **[indirect: driving; 2020]** — [Self-Supervised Scale Recovery for Monocular Depth and Egomotion Estimation, arXiv 2009.03787](https://arxiv.org/abs/2009.03787)
- GroCo (ECCV 2024) adds ground-area constraints to self-supervised training for metric scale and cross-camera generalization. Gamma-from-Mono (arXiv 2512.04303) predicts a height-to-depth ratio and recovers metric depth in closed form from camera height alone. **[indirect: vehicular; numbers not extracted]** — [GroCo, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11763.pdf); [Gamma-from-Mono, arXiv 2512.04303](https://arxiv.org/html/2512.04303v1)
- Ground-plane + camera-height scale for monocular VO: [Ground Plane based Absolute Scale Estimation for Monocular Visual Odometry, arXiv 1903.00912](https://arxiv.org/pdf/1903.00912); [Accurate and Robust Scale Recovery for Monocular VO Based on Plane Geometry, arXiv 2101.05995](https://arxiv.org/pdf/2101.05995). **[indirect: vehicle/robot]**
- A handheld-phone pedestrian preprint fixes camera height above the floor, taking it from LiDAR, a known value, or people in view. It notes that a fixed floor plane fails on slopes and escalators. **[snippet-only, unverified 2026 preprint]** — [arXiv 2610.04736](https://arxiv.org/pdf/2610.04736)

### Inferences
- The user's model is already metric, so a **one-parameter scale fit in log space** (for example, median or RANSAC of log(anchor/pred)) is likely more stable with few anchors than the two-parameter affine fit in disparity used above. Fewer parameters means fewer anchors needed and no risk of shift-induced sign flips near range. Inference; no paper tested exactly this on a metric model.
- Because the reported error is a *per-image* scale bias (about 24% too far), even a global per-frame scale from ARKit feature points should remove most of it. The anchor evidence (Marsal Table IX, VI-Depth GA) shows per-image affine fitting alone reaching AbsRel 0.04–0.10 indoors.
- A near-range (0–2 m) specific bias needs anchors **in that range**. Yang et al. show corrections are unreliable outside the depth range the anchors span. Gate local or near-range corrections on there being anchors below about 2 m.
- Gravity + camera height (user's chest/hand height is roughly known, and phone pitch comes from the IMU) gives a cheap per-frame metric check from the floor region, and that region is exactly near range. Phone-specific quantitative evidence is missing (see Gaps).

### Gaps
- No paper found that rescales a *metric* (intrinsics-conditioned) small model with ARKit `rawFeaturePoints` and reports AbsRel by distance bin.
- No quantitative phone results for gravity + camera-height ground-plane scale, or for known-object-size scale (doors, people, signs).
- Typical per-frame counts and depth distribution of ARKit `rawFeaturePoints` indoors were not found in primary sources.

## Q2. LiDAR-equipped iPhones: fusing 256×192 LiDAR depth with monocular depth

### Takeaway
On LiDAR iPhones, raw ARKit depth is already accurate at near range (about 1 cm error at 1–3 m in a simple scene). Per-image RANSAC-aligned relative mono depth is 2–3× *worse* than raw LiDAR on ARKitScenes. Real gains over LiDAR come only from LiDAR-prompted networks (Prompt Depth Anything), which cut L1 by roughly 45%. For a LiDAR phone the safe design is to trust LiDAR where it is confident and use mono depth only for upsampling, filling holes, or far range.

### Cited Findings
- Prompt Depth Anything (Lin et al., CVPR 2025) feeds iPhone LiDAR as a metric prompt into Depth Anything. — [Prompting Depth Anything for 4K Resolution Accurate Metric Depth Estimation, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_Prompting_Depth_Anything_for_4K_Resolution_Accurate_Metric_Depth_Estimation_CVPR_2025_paper.html); [arXiv 2412.14015](https://arxiv.org/html/2412.14015v2)
- ARKitScenes at 768×1024 (L1 / RMSE in m):

  | Method | L1 | RMSE |
  |---|---|---|
  | Raw iPhone LiDAR | 0.0250 | 0.0423 |
  | Depth Anything v2 + per-image RANSAC alignment to LiDAR | 0.0616 | 0.1368 |
  | MSPF completion | 0.0149 | 0.0362 |
  | PromptDA ViT-L zero-shot (HyperSim only) | 0.0163 | 0.0371 |
  | PromptDA ViT-L | 0.0132 | 0.0315 |

  — [arXiv 2412.14015](https://arxiv.org/html/2412.14015v2)
- ScanNet++ zero-shot (AbsRel / δ0.5):

  | Method | AbsRel | δ0.5 |
  |---|---|---|
  | Raw LiDAR | 0.0241 | 0.9659 |
  | DAv2 + RANSAC alignment | 0.0402 | 0.9404 |
  | PromptDA zero-shot | 0.0224 | 0.9700 |
  | PromptDA (ScanNet++-trained) | 0.0175 | 0.9781 |

  — [arXiv 2412.14015](https://arxiv.org/html/2412.14015v2)
- Speed on an A100 at 768×1024: ViT-L 20.4 FPS, ViT-S 80 FPS. The paper has no near-range breakdown and says LiDAR is noisy for far objects. **[no phone latency reported]** — [arXiv 2412.14015](https://arxiv.org/html/2412.14015v2)
- PromptDepthAnything++ (v3 of the same arXiv entry) adds "pattern-agnostic prompting". I did not extract numbers. **[snippet-only]** — [arXiv 2412.14015v3](https://arxiv.org/html/2412.14015v3)
- Hamilton-Fletcher et al. (IEEE OJEMB 2024) tested an iPhone 13 Pro on a flat door in a corridor at 1/2/3 m, centre pixel, 30 readings each. Mean absolute error in cm:

  | Method | 1 m | 2 m | 3 m |
  |---|---|---|---|
  | LiDAR_back (raw LiDAR) | 1.36 | 0.87 | 0.81 |
  | ARKit_back (LiDAR + VIO sceneDepth, 256×192 at 60 FPS, 16.4 ms) | 1.37 | 0.48 | 1.40 |
  | CoreML monocular (FCRN-style ResNet-50, NYUv2-trained, 128×160, 12.5 ms) | 1.66 | 6.22 | 5.18 |

  Peripheral (left/right edge) errors are much larger. CoreML reached up to 65–83 cm at 2–3 m on one side, while ARKit_back was the most uniform (centre-to-periphery mean difference 9.8 cm). LiDAR error *increased* toward near range (1 m worse than 2–3 m). — [Accuracy and Usability of Smartphone-Based Distance Estimation Approaches for Visual Assistive Technology Development, IEEE OJEMB vol. 5, pp. 54–58, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939328); [PDF](https://rcastoragev2.blob.core.windows.net/f109700e6b3540bc795245b570e3de54/ojemb-chan-3358562.PMC10939328.pdf)
- Battery over 60 min: CoreML 25%, LiDAR_back 40%, ARKit_back 27%. CPU: CoreML 44%, ARKit_back 74%. Field of view: CoreML 52°, ARKit about 30–35°. — [same paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939328)

### Inferences
- On LiDAR iPhones, use LiDAR (or ARKit sceneDepth with confidenceMap = high) pixels as dense anchors for a per-image scale of the mono model. That alone fixes the global scale bias. Mono depth stays useful outside LiDAR's field of view, beyond its range (about 5 m), and at higher resolution.
- An important caution for "safety": the DAv2 + per-image alignment row shows that replacing good LiDAR depth with aligned mono depth makes things worse. A safe fusion should therefore default to the sensor value wherever the sensor is confident.
- The CoreML (mono) model had about 5–6 cm centre error at 2–3 m in an easy scene, but very large peripheral errors. Edge-of-frame obstacles are where mono models need anchors most.

### Gaps
- No on-iPhone latency for PromptDA-S. Its suitability for a 5M-param budget is unknown (ViT-S is about 25M params).
- No ARKitScenes 0–2 m binned error for LiDAR or PromptDA.

## Q3. Robust per-image scale estimation from few anchors, and guards so it never hurts

### Takeaway
The evidence supports a gated, robust, low-parameter fit: RANSAC or median in log space, at least about 10 inliers, anchors spanning the range you correct, and fallback to the uncorrected (or last good) scale otherwise. Without robustness, SfM-derived anchors can destroy accuracy (δ1 0.893 → 0.001). Higher-capacity curve fits (polynomials) are unstable with sparse points.

### Cited Findings
- Plain least squares on SfM anchors gives KITTI δ1 0.001 / AbsRel 0.926. With RANSAC it is 0.893 / 0.103. RANSAC is "beneficial most of the time, especially when 3D points are not provided by a LiDAR". — [Marsal et al., arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Two points are theoretically enough for the affine (α, β) fit. The method stays stable down to a 1-beam LiDAR (KITTI δ1 0.891) and under up to 1 m Gaussian noise on anchors. — [arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Minimum anchors used in practice: at least 10 VIO features per frame (frames with fewer are skipped) [Yang et al., arXiv 2509.08159](https://arxiv.org/html/2509.08159v1). VI-Depth runs at 44–188 points per frame; global alignment fails with no points and dense scaffolding needs at least 3 non-collinear points. — [ar5iv 2303.12134](https://ar5iv.labs.arxiv.org/html/2303.12134)
- Fit capacity versus stability (sparse VINS anchors): monotonic spline AbsRel 0.185, linear 0.436, degree-5 polynomial 0.620. One environment: degree 5 gives 1.088 versus 0.151 for degree 1. Corrections are unreliable outside the anchors' depth range. **[indirect: relative model, drone]** — [arXiv 2509.08159](https://arxiv.org/html/2509.08159v1)
- For dense LiDAR prompts, Prompt Depth Anything uses RANSAC alignment for its "Depth Anything + align" baselines. — [arXiv 2412.14015](https://arxiv.org/html/2412.14015v2)

### Inferences (proposed guard design; inference built from the evidence above, not tested as a whole in any paper)
1. Fit a single log-scale s = median or RANSAC-mean of log(z_anchor / z_pred) over anchors with z_pred in a valid range. Use a MAD-based inlier threshold of about ±15–20% in log space.
2. Apply the correction only if: at least about 10 inliers (from Yang), inlier ratio above about 0.5, anchors not all in one tiny image patch (spatial spread, cf. the VI-Depth non-collinearity requirement), and the VIO tracking state is "normal" (ARKit `trackingState`).
3. Clamp s to a plausible band, for example [0.6, 1.4], since the observed bias is about 24%. If clamped or not gated, fall back to the last accepted s, decayed toward 1.0. This makes the worst case equal to the uncorrected model.
4. Apply near-range (depth-dependent) corrections only within the depth span of the inliers (Yang's out-of-range finding). Outside that span apply only the global scale, or nothing.
5. Validate the guard offline the way the user's failed global remap should have been: report per-bin (0–1, 1–2, 2–5, 5–10 m) AbsRel on held-out datasets, and check that no bin regresses. Simulate anchors by sampling about 20–150 GT pixels with VIO-like noise, outliers and spatial clustering.

### Gaps
- No paper reports a formal "never worse" guarantee or a fallback-rate study for per-image rescaling. Safety evidence is empirical (RANSAC ablation, noise and density sweeps).
- No head-to-head of median-ratio versus RANSAC-affine versus log-space least squares on metric models with phone-VIO anchors.

## Q4. Temporal / video scale stabilisation and on-device test-time adaptation

### Takeaway
Per-frame rescaling causes scale "chattering". The common remedy is temporal regularization of the per-frame scale (filtering), or alignment to a temporally consistent video-depth backbone. Test-time *weight* adaptation (TTA) exists but carries documented risks (error accumulation, catastrophic forgetting) and compute cost. Adapting only the scale parameter at test time is the lower-risk option.

### Cited Findings
- Per-frame VIO rescaling produces frame-to-frame "chattering" of depth, which raises collision risk. **[indirect]** — [arXiv 2509.08159](https://arxiv.org/html/2509.08159v1)
- Depth Anything predictions are not guaranteed to be normalized consistently even across consecutive video frames, so α and β must be re-estimated for each image. — [Marsal et al., arXiv 2412.14103](https://arxiv.org/abs/2412.14103)
- Scale factors from self-supervised monocular systems drift over time, so a constant scale correction "is not usually appropriate". — [Wagstaff and Kelly, arXiv 2009.03787](https://arxiv.org/pdf/2009.03787)
- Locally weighted linear regression from very sparse anchors was proposed specifically for scale consistency across consecutive frames. **[snippet-only]** — [arXiv 2202.01470](https://arxiv.org/abs/2202.01470v2)
- ViPE aligns temporally smooth affine-invariant video depth to bundle-adjusted depth and notes it is hard to keep a consistent absolute scale across a whole video. **[snippet-only]** — [ViPE, arXiv 2508.10934](https://arxiv.org/pdf/2508.10934)
- HorizonNav fits per-frame scale + shift of Video Depth Anything to ORB-SLAM3 map points with temporal regularization so the scale doesn't jump, then a sparse residual correction at landmarks. **[snippet-only, unverified 2026 preprint]** — [arXiv 2610.13849](https://arxiv.org/pdf/2610.13849)
- Continual online test-time adaptation of video depth (ICRA 2023) warns that inaccurate pseudo-labels degrade the model and flags catastrophic forgetting from accumulated errors. **[snippet-only]** — [ICRA 2023 PDF](https://malefikus.github.io/data/ICRA2023.pdf)
- CoMoDA (WACV 2021) adapts a pretrained depth model online on test video using past experiences. — [CoMoDA, WACV 2021](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)

### Inferences
- A robust EMA (or 1-D Kalman filter) on log s, updated only on gated frames, with an innovation clamp, should remove chattering while keeping the fallback-to-1.0 property. Because ARKit gives a metric world frame, anchors persist across frames, so s can be estimated from many frames' points that are still in view. This is inference, not tested in a cited paper.
- On-device weight TTA for a 5M model on iPhone is not supported by phone evidence (Core ML runtime training is limited, and the cited TTA risks apply). Scale-only adaptation gets most of the benefit for the stated failure mode, a per-image global bias.

### Gaps
- No quantitative flicker or temporal-consistency metric for phone-scale stabilization was found.
- No published on-iPhone TTA of a depth network with latency numbers was found.

## Q5. What BLV assistive systems actually use for metric distance on phones, and close-range accuracy

### Takeaway
The best peer-reviewed BLV-oriented evaluation shows LiDAR and ARKit (LiDAR + VIO) give about 0.5–2.4 cm centre error at 1–3 m on an iPhone 13 Pro. An NYU-trained CoreML mono model gives 1.7–6.2 cm in the centre and up to about 80 cm at the periphery. Assistive apps and research systems for BLV users mostly rely on LiDAR/ARKit when available. Mono depth is used on non-LiDAR phones, but I found no reported close-range error for it in real BLV deployments.

### Cited Findings
- Hamilton-Fletcher et al. 2024: "LiDAR and augmented reality approaches were the most accurate, distance errors increased toward peripheries, and machine learning had advantages of usability and accessibility". At 1 m, ARKit_self (TrueDepth + VIO) was most accurate (0.9 ± 0.9 cm). At 2 m ARKit_back was best (0.5 ± 0.3 cm). At 3 m LiDAR_back was best (0.8 ± 0.8 cm). Mono CoreML was significantly worse at 2–3 m (about 5–6 cm). The paper also notes that iPhone apps such as LiDAR Sense, Super Lidar, Apple's Magnifier and SoundSight convey distance to BLV users. Caveat: a single simple, evenly lit corridor with a flat white door, so the errors are optimistic. — [IEEE OJEMB 2024, PMC10939328](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939328)
- Clew3D / route-narration work (ASSETS 2021) relies on LiDAR iOS devices (2020+) and ARKit surface detection for BLV wayfinding. **[snippet-only]** — [par.nsf.gov 10346705](https://par.nsf.gov/servlets/purl/10346705)
- An ARKit + 2D-detector iOS app for real-time 3D obstacle detection for blind users reports preliminary detection and system performance, not distance error. **[snippet-only]** — [doi 10.1007/978-3-031-05039-8_35](https://doi.org/10.1007/978-3-031-05039-8_35)
- Commercial LiDAR obstacle apps (for example "Obstacle Detector – For Blind", "White Cane – Obstacle Detector") claim centimetre accuracy. These are developer claims with no independent validation. — [AppleVis listing](https://applevis.com/apps/ios/navigation/obstacle-detector-blind); [App Store](https://apps.apple.com/app/id6461118479)
- Mono-depth BLV systems: "Real-Time Assistive Navigation for the Visually Impaired" (arXiv 2504.20976, 2025) and an AAAI 2025 symposium road-crossing app using MiDaS on device. No distance-error results were found in what I read. **[snippet-only]** — [arXiv 2504.20976](https://arxiv.org/html/2504.20976v2); [AAAI Summer Symposium preprint](https://summer-symposia-proceedings.aaai.org/preprints/pdfs/1381.pdf)

### Inferences
- For the user's paper, Hamilton-Fletcher's table is the natural close-range baseline: about 1 cm for LiDAR/ARKit versus about 2–6 cm (centre) for an NYU-trained mono model. A mono model with a 24% far bias at 1–2 m (about 24–48 cm) is far outside that envelope. That argues for per-image anchoring on any device with ARKit world tracking.
- On non-LiDAR iPhones and Android phones, ARKit `rawFeaturePoints` or ARCore Raw Depth plus the guarded per-image scale (Q3) is the most practical path. Its close-range accuracy in a BLV setting is unmeasured (gap).

### Gaps
- No ASSETS/CHI paper found that reports metric distance error of mono depth + VIO rescaling in real BLV use.
- Peer-reviewed accuracy for commercial LiDAR obstacle apps, and for ARCore depth at 0.5–2 m, was not found.
- The third-party OMNI-DC vs Marigold-DC comparison (arXiv 2608.04737) and Marigold-DC / OMNI-DC zero-shot completion numbers were not verified. These diffusion- and large-network completion methods (for example Marigold-DC about 6.5 s per image per that snippet) are in any case far too slow for on-phone use. — [Marigold-DC, arXiv 2412.13389](https://arxiv.org/abs/2412.13389); [OMNI-DC, arXiv 2411.19278](https://arxiv.org/html/2411.19278v2); [arXiv 2608.04737, snippet-only](https://arxiv.org/pdf/2608.04737)
