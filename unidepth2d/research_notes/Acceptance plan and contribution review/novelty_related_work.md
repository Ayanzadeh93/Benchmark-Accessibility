# Novelty and Related Work: Compact (~5M) Intrinsics-Conditioned Metric Depth Student Distilled from a Foundation Model (b20dws v2)

Scope note: research run 2026-11-29. Sources are web pages, arXiv and model cards fetched in this session. "Verified" means read on the cited page this session. Everything under "Inferences" is my reasoning, not a sourced fact. Unless marked otherwise, numbers are delta1 in % (or as fractions where the source uses fractions).

Context (from the brief, not researched): ours = 5.04M params, EfficientViT-B1 + FPN, distilled from UniDepthV2-L (353.8M), known-K FiLM/ray conditioning, metric output. Trained on NYU+SUN GT plus own pseudo-labelled indoor frames. Raw metric delta1, 3-seed mean: IBims-1 77.4, DIODE-indoor 39.0 (RMSE 1.69 m), ETH3D-indoor 59.6 (all zero-shot); NYU 86.5 and SUN 83.5 (in-domain). About 15 ms GPU at 640x480.

## Q1. Which 2024-2026 small (<=25-35M) METRIC depth models exist, and how do they compare?

### Takeaway
Three 2025-2026 works are direct competitors: DepthART (Jul 2026), LightlyTrain's distilled DA3-metric-tiny (6.2M), and YOLO26-depth (Ultralytics, 2026). DepthART and DA3-metric-tiny are tiny, intrinsics-conditioned metric students distilled from a foundation model, so "first intrinsics-conditioned tiny distilled metric student" is not a claim we can make. On the numbers each paper reports, b20dws v2 (5.04M) looks stronger on zero-shot indoor metric than DepthART-S/B/L. It is weaker than the 34M UniDepthV2-S. ZipDepth (6.1M) is relative-only.

### Cited Findings

**DepthART (closest competitor; arXiv 2607.17099, posted 19 Jul 2026, no venue listed)**
- Authors: Feng Xue, Wu Chen, ..., Nicu Sebe. Students are TinyViM encoder + DPT decoder: S 6.0M, B 11.4M, L 32.6M. Teacher: Depth Anything v2-Large (335.3M) — [DepthART arXiv](https://arxiv.org/html/2607.17099)
- Stage 1 distils relative (affine-invariant) depth from teacher pseudo-labels. It uses 11 unlabeled sources (BDD100K, Cityscapes, ImageNet21K, LSUN, Objects365, ...), reduced from a 44M corpus to a 1.7M pool by a "bias-resistant density sampler" (BRDS) — [DepthART](https://arxiv.org/html/2607.17099)
- Stage 2, "CamFT", freezes the encoder. It turns K=(fx,fy,cx,cy) into a Fourier-encoded per-pixel ray field, which is injected through cross-attention camera adapters at strides 4-32. A multi-query scale head then gives metric = d_max * (s ⊙ d_rel). Metric GT comes from a single dataset (NYUv2 or KITTI) — [DepthART](https://arxiv.org/html/2607.17099)
- The authors' own limitation: "CamFT assumes known camera intrinsics." They also report that full fine-tuning hurts zero-shot iBims-1 (affine RMSE 0.333 -> 0.421), which is why they freeze the encoder — [DepthART](https://arxiv.org/html/2607.17099)
- Table 2, NYU-trained metric, no re-scaling, delta1 / RMSE —  [DepthART](https://arxiv.org/html/2607.17099):

| Method | NYU (ID) | iBims-1 | SUN RGB-D | DIODE-Indoor |
|---|---|---|---|---|
| DepthART-S (6.0M) | 0.924 / 0.340 | 0.713 / 0.693 | 0.809 / 0.379 | 0.292 / 1.687 |
| DepthART-B (11.4M) | 0.942 / 0.307 | 0.732 / 0.672 | 0.831 / 0.342 | 0.287 / 2.018 |
| DepthART-L (32.6M) | 0.946 / 0.295 | 0.747 / 0.646 | 0.847 / 0.326 | 0.298 / 2.012 |
| Depth Anything v1-L | 0.984 / 0.206 | 0.639 / 0.965 | 0.647 / 0.585 | 0.291 / 2.504 |
| GuideDepth | 0.840 / 0.478 | 0.560 / 1.014 | 0.603 / 0.657 | 0.271 / 2.766 |
| DANet | 0.831 / 0.488 | 0.550 / 1.110 | 0.616 / 0.623 | 0.221 / 2.909 |
| FastDepth | 0.771 / 0.604 | 0.429 / 1.607 | 0.560 / 0.736 | 0.275 / 2.778 |

- DepthART evaluates at 448x448. It reports DepthART-S at 2.88 ms (224²) and 4.09 ms (448²) model-only on an RTX A6000 FP32, and 34 FPS at 448² on Jetson Orin NX. It does not test on phones. It explicitly excludes UniDepth and large Metric3D as baselines. It does not mention YOLO depth or assistive use — [DepthART](https://arxiv.org/html/2607.17099)
- DepthART Table 1 lists Metric3D v2 ViT-S at 37.5M params (affine-invariant evaluation only) — [DepthART](https://arxiv.org/html/2607.17099)

**LightlyTrain distilled Depth Anything 3 metric models (product docs, 2026)**
- `dinov3/dav3-metric-tiny`: DINOv3 ViT-T/16, 6.2M, metric, camera intrinsics "required", "distilled from the corresponding large model". `dav3-metric-tiny-plus` is 7.9M and `dinov2/dav3-metric-small` is 24.7M — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- Zero-shot NYUv2 (654 test images, Eigen crop, 0.1-10 m), raw delta1 / scale-shift-aligned delta1 / AbsRel / RMSE: metric-tiny 0.818 / 0.915 / 0.131 / 0.506; tiny-plus 0.846 / 0.923 / 0.123 / 0.457; metric-small 0.912 / 0.938 / 0.099 / 0.377; metric-large 0.950 / 0.948 / 0.078 / 0.339. Relative-tiny latency is 5.27 ms (576², T4 FP16 TensorRT) — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- The page gives no iBims, DIODE or ETH3D numbers, and no paper — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)

**YOLO26-depth (Ultralytics, 2026)**
- n/s/m/l/x = 6.3 / 13.2 / 23.3 / 27.7 / 57.0M params, run at 768 px. YOLO26n-depth is 2.7 ms on T4 TensorRT10 — [Ultralytics docs](https://docs.ultralytics.com/tasks/depth)
- The headline NYU delta1 0.882 (n) to 0.933 (x) uses "multi-scale and horizontal-flip TTA with log-least-squares alignment". Without TTA (single-scale, median alignment), delta1 is 0.783 (n) to 0.860 (x). So even the vendor's lower numbers are per-image scale-aligned, not raw metric — [Ultralytics docs](https://docs.ultralytics.com/tasks/depth)
- The model takes only the image; intrinsics are not an input. The head predicts log-depth with a baked-in 2-parameter calibration, plus a `calibrate()` scale-only refit on about 200 labelled images. It was trained on about 2.19M indoor+outdoor images, sources not listed — [Ultralytics docs](https://docs.ultralytics.com/tasks/depth); [Ultralytics blog](https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation)
- The depth task shipped in Ultralytics v8.4.104 — [Zenodo changelog](https://zenodo.org/records/15024565/latest)

**UniDepthV2-S (our teacher's small sibling; arXiv 2502.20110, the journal extension of CVPR 2024 UniDepth)**
- S/B/L = 34.18 / 114.4 / 353.8M params. Latency 23.0 / 35.1 / 65.4 ms on an A6000 at 0.5 MP, mixed precision — [UniDepthV2 arXiv](https://arxiv.org/html/2502.20110v2)
- Zero-shot UniDepthV2-S delta1: IBims-1 86.6, SUN-RGBD 90.8, ETH3D 64.6, TUM-RGBD 69.0, DDAD 83.3. The paper has no zero-shot DIODE or NYU numbers for S — [UniDepthV2](https://arxiv.org/html/2502.20110v2)
- It predicts its own camera (pinhole -> azimuth/elevation rays, sine-encoded, cross-attention to the decoder), but rays "can be injected from any camera model with known parameters" — [UniDepthV2](https://arxiv.org/html/2502.20110v2)

**Other large / medium metric models (reference points)**
- Depth Pro (Apple; ICLR 2025) gives metric depth "without relying on ... camera intrinsics". It is not lightweight — [Depth Pro arXiv](https://arxiv.org/pdf/2410.02073); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/bc8b2058fd96978a4146f18298cb2d39-Paper-Conference.pdf). Reported zero-shot delta1 (in the UniDepthV2 table): IBims 82.3, SUN 83.1, ETH3D 39.7 — [UniDepthV2](https://arxiv.org/html/2502.20110v2)
- Metric3D v2 (arXiv 2404.15506) has a canonical-camera-space transform and ViT-S/B/L/g variants. In the UniDepthV2 table it scores, with GT camera: IBims 68.4, SUN 81.2, ETH3D 90.0 — [Metric3D v2](https://arxiv.org/html/2404.15506v3); [UniDepthV2](https://arxiv.org/html/2502.20110v2)
- MoGe-2 (NeurIPS 2025) is a metric point-map model. Its ViT-S variant is 35M (ViT-B 104M, ViT-L 331M) — [MoGe GitHub](https://github.com/microsoft/moge); [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/336572db3e99930814d6b328d4220cb6-Abstract-Conference.html)
- Depth Anything V2 Small (24.8M) has metric checkpoints fine-tuned on Hypersim (indoor, max 20 m) and VKITTI, with no intrinsics input — [HF DA-V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/blob/main/README.md?code=true); [LightlyTrain docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- Depth Anything 3: DA3METRIC-LARGE is 0.35B. Sources disagree on DA3-small's size (Qualcomm AI Hub 24.7M vs an HF mirror's 0.08B). I found no official DA3 metric-small — [DA3 HF](https://huggingface.co/depth-anything/da3-small); [Qualcomm AI Hub](https://aihub.qualcomm.com/mobile/models/depth_anything_v3); [DA3METRIC-LARGE](https://huggingface.co/APaul1/DA3METRIC-LARGE)

**Small but RELATIVE-only (not direct metric competitors)**
- ZipDepth (Tosi, Bartolomei, Poggi, Mattoccia; arXiv 2607.08771, Jul 2026): 6.1M at inference. Distilled from DA-V2-Large pseudo-labels on about 14.1M images from 17 datasets. Outputs affine-invariant inverse depth with no intrinsics, and is evaluated with least-squares alignment — [ZipDepth](https://arxiv.org/html/2607.08771v1)
- ZipDepth aligned AbsRel / delta1: NYU 8.4 / 93.3, ETH3D 10.0 / 92.2, DIODE 22.6 / 73.9 (DA-V2-S: 6.1 / 96.2, 6.3 / 96.7, 21.4 / 75.9). It runs about 240 FPS on an iPhone 12 Neural Engine. Retrained baselines: Lite-Mono, GuideDepth, FastDepth, PyDNet, MiDaS-Small — [ZipDepth](https://arxiv.org/html/2607.08771v1)
- Distill Any Depth (He et al., arXiv 2502.19204, Feb/Apr 2025): cross-context (shared-context and local-global patch) distillation plus multi-teacher distillation (GenPercept + DA-V2). It targets relative depth — [Distill Any Depth arXiv](https://arxiv.org/abs/2502.19204); [project page](https://distill-any-depth-official.github.io)
- "The Midas Touch for Metric Depth" (arXiv 2605.11578) is NOT a tiny-student paper. It converts relative depth to metric using very sparse 3D points (depth completion), so it is not a competitor — [arXiv abs](https://arxiv.org/abs/2605.11578)

### Inferences
- **Head-to-head with DepthART on the numbers each paper reports (different protocols, so this is indicative only).** b20dws v2 (5.04M) vs DepthART-S (6.0M):
  - IBims 77.4 vs 71.3. b20dws v2 also beats DepthART-L (32.6M) at 74.7.
  - DIODE-indoor delta1 39.0 vs 29.2. RMSE 1.69 vs 1.687 is a tie.
  - NYU in-domain 86.5 vs 92.4, so DepthART is better in-domain.
  - SUN is in-domain for us (trained on SUN) but zero-shot for DepthART, so 83.5 vs 80.9 must not be presented as a win.
  - DepthART evaluates at 448², and its crop and max-depth settings may differ. A same-harness rerun is needed before any claim.
- **vs UniDepthV2-S (34.2M, about 6.8x larger).** We trail on IBims (77.4 vs 86.6) and ETH3D (59.6 vs 64.6), although our ETH3D number is the indoor subset, which may not match their ETH3D split. A defensible framing: "recovers about 89% of UniDepthV2-S IBims delta1 at 15% of its params".
- **vs YOLO26n-depth.** Our harness numbers (raw metric, no alignment) are far below Ultralytics' advertised 0.882. The gap matches the vendor docs: 0.882 needs TTA plus per-image log-least-squares alignment, and even 0.783 uses median alignment. Spelling this protocol difference out is a useful, verifiable point for the paper. YOLO26n beats us on DIODE (48.1 vs 39.0), so we cannot claim dominance across all benchmarks.
- **LightlyTrain dav3-metric-tiny (6.2M, K required, distilled)** is the most conceptually identical artefact: a tiny, intrinsics-conditioned, foundation-distilled metric student. Its raw zero-shot NYU delta1 is 0.818. Ours (86.5) is in-domain, so the two cannot be compared directly. It must be run in our harness on IBims, DIODE and ETH3D.

### Gaps
- No iBims, DIODE or ETH3D numbers for LightlyTrain dav3-metric-tiny, YOLO26-depth (vendor), DA-V2-Small-metric-Hypersim or Metric3D v2 ViT-S were found. These need to be run in our harness.
- DepthART-S metric numbers on ETH3D-indoor are not reported (only ETH3D-Outdoor after KITTI training).
- UniDepthV2-S zero-shot DIODE and NYU are not in the paper.
- I could not verify Depth Pro's parameter count, Lite-Mono's (CVPR 2023, self-supervised) size, or MiDaS v3.1 small-variant sizes on a primary source this session. From memory, Lite-Mono is about 3M and self-supervised (KITTI); treat this as unverified.
- Apple or Google on-device metric depth models: no public 2024-2026 paper with a small metric model was found in this run. Depth Pro is large.
- Venue for DepthART and ZipDepth is unknown (arXiv only as of the fetch). Either may appear at CVPR/3DV 2027.

## Q2. Prior work on (a) distilling depth foundation models into tiny students, (b) camera-intrinsics conditioning, (c) pseudo-labelling unlabeled (indoor) video/images

### Takeaway
All three ingredients are established. Foundation-to-tiny distillation with pseudo-labels on large unlabeled pools is now the standard recipe (ZipDepth, DepthART, LightlyTrain, Distill Any Depth, and Depth Anything itself). Intrinsics conditioning via rays or canonical cameras is standard in large models, and as of 2026 also in tiny models (DepthART CamFT, DA3-metric-tiny). The less-trodden parts: distilling from a camera-aware METRIC teacher (UniDepthV2) directly, rather than from a relative teacher plus a metric fine-tune; and in-domain assistive indoor pseudo-labels.

### Cited Findings
- **(a) Distillation into tiny students.**
  - ZipDepth distils DA-V2-L pseudo-labels (offline) on 14.1M images into a 6.1M student — [ZipDepth](https://arxiv.org/html/2607.08771v1)
  - DepthART distils DA-V2-L into 6-33M TinyViM students on a 1.7M sampled pool — [DepthART](https://arxiv.org/html/2607.17099)
  - LightlyTrain distils large DA3 into 6.2M / 7.9M / 24.7M students, both relative and metric — [LightlyTrain](https://docs.lightly.ai/train/stable/depth_estimation.html)
  - Distill Any Depth studies pseudo-label normalization and cross-context and multi-teacher distillation — [Distill Any Depth](https://arxiv.org/abs/2502.19204)
  - Older: MobileNet-v2 student mimicking a teacher's depth (2021) — [Boosting LightWeight Depth Estimation via KD](https://arxiv.org/pdf/2105.06143)
- **(b) Camera conditioning.**
  - DMD conditions on vertical FOV to resolve scale ambiguity from varying intrinsics — [DMD arXiv](https://arxiv.org/pdf/2312.13252)
  - Metric3D v2 uses a canonical camera space transform — [Metric3D v2](https://arxiv.org/html/2404.15506v3)
  - UniDepthV2 uses sine-encoded ray bundles via cross-attention, optionally supplied from known K — [UniDepthV2](https://arxiv.org/html/2502.20110v2)
  - DepthART CamFT uses Fourier ray-field adapters with a frozen encoder in a tiny model — [DepthART](https://arxiv.org/html/2607.17099)
  - LightlyTrain DA3-metric-tiny requires intrinsics — [LightlyTrain](https://docs.lightly.ai/train/stable/depth_estimation.html)
  - Depth Pro takes the opposite, intrinsics-free path — [Depth Pro](https://arxiv.org/pdf/2410.02073)
  - IntriAdapt (2026) uses intrinsics for test-time verification and adaptation of metric geometry — [IntriAdapt](https://arxiv.org/pdf/2610.24607)
  - A 2025 survey of monocular metric depth covers these families — [Survey on Monocular Metric Depth Estimation](https://arxiv.org/html/2501.11841v3)
- **(c) Pseudo-labelling unlabeled data.** DepthART's stage 1 is trained purely on teacher pseudo-depth over unlabeled web and driving sets. ZipDepth uses offline pseudo-labels on 17 datasets — [DepthART](https://arxiv.org/html/2607.17099); [ZipDepth](https://arxiv.org/html/2607.08771v1). Neither targets assistive or pedestrian-viewpoint indoor video.
- Older classics, brief mention only (not re-verified this session): CamConvs (CVPR 2019), ZeroDepth (ICCV 2023), Metric3D v1 (ICCV 2023) — [Metric3D v1](https://arxiv.org/pdf/2307.10984); UniDepth v1 (CVPR 2024), referenced as the base of UniDepthV2 — [UniDepthV2](https://arxiv.org/html/2502.20110v2)

### Inferences
- DepthART and LightlyTrain both start from a RELATIVE teacher (DA-V2 / DA3) and then learn metric scale: DepthART uses a scale head on one metric dataset, and LightlyTrain uses DA3-metric-large as the teacher for its metric-tiny (wording "corresponding large model"). We distil a camera-conditioned METRIC teacher (UniDepthV2-L) end to end, with K given to the student. That is a real but narrow difference. It needs an ablation, such as relative-teacher + scale head vs metric-teacher, to become a contribution.
- Our "own-data pseudo-labels are the main ablation win" result is the most distinctive empirical finding. Prior tiny-model works scale the unlabeled pool generically (1.7M-14M web images). We show that a small, in-domain, assistive-viewpoint pool matters more than recipe tweaks. This aligns with Distill Any Depth's and ZipDepth's message that data and pseudo-label quality dominate, which helps credibility but limits novelty.

### Gaps
- I did not find a 2024-2026 paper that pseudo-labels egocentric or pedestrian indoor video specifically for metric depth distillation. Absence in this search is not proof of absence. A targeted search (e.g. "egocentric", "Aria", "Ego4D depth pseudo-label") was not run.
- No source found that FiLM-conditions a tiny CNN or EfficientViT depth student on K. DepthART uses cross-attention adapters on TinyViM, and LightlyTrain's conditioning mechanism is undocumented.

## Q3. Which recipe elements are standard, which combination is defensible, and what will reviewers reject?

### Takeaway
On its own, each element (EfficientViT encoder, FPN decoder, foundation-teacher distillation, ray/K conditioning, NYU fine-tuning) is standard and would be called incremental. The defensible package combines four things:
1. A same-harness, raw-metric, multi-seed zero-shot benchmark of all small metric models, exposing alignment-inflated vendor numbers such as YOLO26's TTA plus log-LSQ.
2. A 5M student that beats DepthART-S/B/L zero-shot on IBims and DIODE-indoor, pending a same-harness rerun.
3. Evidence that in-domain assistive pseudo-labels are the main lever.
4. Phone-deployment evidence tied to the blind-navigation use case.

### Cited Findings
- Accepted or visible efficient-depth framings in 2026 make "tiny models lack zero-shot generalization" the problem statement, and support it with multi-benchmark zero-shot plus multi-hardware latency (ZipDepth: 5 benchmarks, 9 hardware platforms) — [ZipDepth](https://arxiv.org/html/2607.08771v1)
- DepthART frames "tiny foundation MDE" as an underexplored regime. Its contributions are a sampler (BRDS) and a camera-conditioned fine-tune (CamFT), with Jetson latency — [DepthART](https://arxiv.org/html/2607.17099)
- Vendor small-depth numbers are reported with alignment: YOLO26 uses TTA plus log-least-squares; LightlyTrain reports both raw and aligned delta1 — [Ultralytics docs](https://docs.ultralytics.com/tasks/depth); [LightlyTrain](https://docs.lightly.ai/train/stable/depth_estimation.html)
- Assistive-navigation systems for blind users in 2025 use off-the-shelf depth: MiDaS v2.1 in a smartphone road-crossing aid, and monocular depth plus an LLM in PathFinder. Real-user evaluation is limited — [AAAI-SS 2025 road-crossing](https://ojs.aaai.org/index.php/AAAI-SS/article/view/36057); [PathFinder arXiv 2504.20976](https://arxiv.org/html/2504.20976v2); [Embedded obstacle alert arXiv 2507.08165](https://arxiv.org/pdf/2507.08165)

### Inferences

**Standard elements (do not claim as novel):**
- distillation from a foundation teacher;
- pseudo-labels on unlabeled images;
- an efficient encoder (EfficientViT/TinyViT/TinyViM) with an FPN or DPT decoder;
- K/ray conditioning, including in tiny models (DepthART, DA3-metric-tiny);
- NYU/SUN supervised fine-tuning;
- scale-invariant log losses.

**Possibly defensible (each needs evidence):**
1. **Metric-teacher distillation with K given to the student, vs relative-teacher plus scale head.** Needs a controlled comparison, such as our student trained against UniDepthV2-L vs against DA-V2-L plus a DepthART-style scale head.
2. **Rigorous raw-metric, 3-seed zero-shot evaluation in one harness for all <=35M metric models:** DepthART-S if released, DA3-metric-tiny, YOLO26n/s, DA-V2-S-Hypersim, UniDepthV2-S, Metric3D v2-S, MoGe-2-S. Add seed variance and the alignment protocol (raw vs median vs LSQ). This is cheap and reviewers value it, especially showing YOLO26's 88.2 -> 78.3 -> about 53 raw collapse.
3. **The assistive-domain data finding.** A small, pedestrian-viewpoint pseudo-labelled set beats generic scale. It is strongest with a data-scaling curve and a breakdown by distance band (0.5-5 m obstacles).
4. **Application validation:** phone latency (CoreML/NNAPI), obstacle-distance error in the 1-3 m band, and ideally a small BLV-user or task-level study. This is what separates the work from DepthART and ZipDepth, which have no phone-plus-assistive evaluation (DepthART tests on Jetson only).

**Claims reviewers will likely reject as incremental or unsupported:**
- "First intrinsics-conditioned tiny metric depth" (contradicted by DepthART and LightlyTrain DA3-metric-tiny).
- "First distilled tiny depth" (contradicted by ZipDepth, DepthART and LightlyTrain).
- Comparing our in-domain SUN/NYU numbers to others' zero-shot numbers.
- Comparing raw-metric ours to vendor aligned numbers without stating the protocol.
- Architecture novelty claims for EfficientViT plus FPN plus FiLM.
- "Beats YOLO26" across the board (it does not on DIODE).
- Assistive claims with no user or task evaluation.

**Venue fit (inference):** WACV, ICRA/IROS, ICME, or an assistive-tech venue (ASSETS, or a CVPR/ICCV assistive workshop) are realistic for the system-plus-benchmark-plus-data framing. A main CVPR/ICCV paper would likely need the controlled metric-vs-relative-teacher study and a broader zero-shot sweep, including outdoor.

### Gaps
- Public code and weights availability for DepthART-S was not checked. If unreleased, we can only compare against its paper numbers.
- I did not verify acceptance outcomes for DepthART or ZipDepth (arXiv-only at fetch time).
- Exact phone latency for YOLO26-depth or DA3-metric-tiny was not found. Vendor numbers are T4 TensorRT only.
