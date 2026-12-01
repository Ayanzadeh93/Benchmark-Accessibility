# Latency / efficiency reporting protocols for efficient monocular depth and mobile assistive vision

Scope: how 2019-2026 efficient depth papers and assistive-vision papers report latency, what assistive navigation needs, what tools to use, and what reviewers criticise. Ends with a recommended protocol for our paper (5.04M EfficientViT-B1 metric depth student; 14.9 ms desktop GPU at 640x480, batch 1, model only; target iPhone 16 Pro, possibly Android).

Note on source status: arXiv IDs 2611.xxxxx are November 2026 preprints (not peer reviewed). Search-engine summaries were cross-checked against a primary fetch where marked "(fetched)".

---

## Q1. What do efficient depth papers report (device, precision, resolution, batch, runs, statistic, pre/post, params, FLOPs, memory, energy)?

### Takeaway
No common protocol exists. Most depth papers report a single desktop/server GPU or a Jetson number with params and FLOPs, often without warm-up count, run count, or statistic. Only industry model cards (Apple Core ML on Hugging Face, Qualcomm AI Hub) give phone NPU numbers, and even those omit resolution or the measurement method. The strongest academic protocol in the group is FastViT/MobileOne (Apple): iPhone via Core ML plus TensorRT GPU with 100 warm-up and median of 100 runs.

### Cited Findings

**Depth models**
- **Lite-Mono (CVPR 2023)** (fetched): timed on an NVIDIA TITAN Xp and a Jetson Xavier. "The input size is 640×192, and the batch size is 16" (Table 4 caption). Warm-up, run count and precision are not stated. Table 4: Lite-Mono 3.1M params, 5.1 GFLOPs, 4.5 ms (Xp) / 20.0 ms (Xavier); Lite-Mono-tiny 2.2M, 2.9G, 3.3 / 12.7 ms; Monodepth2 14.3M, 8.0G, 3.8 / 14.3 ms; MonoViT-tiny 10.3M, 23.7G, 13.5 / 47.4 ms. Batch 16 makes these per-image throughput rather than batch-1 latency. — [Lite-Mono arXiv HTML v2](https://arxiv.org/html/2211.13202v2)
- **FastDepth (ICRA 2019, older but the canonical embedded-depth baseline)**: 178 fps on the Jetson TX2 GPU and 27 fps on the CPU (5.6 ms / 37 ms, max-N mode). Max-Q mode gives 120 / 15 fps. Batch 1, FP32, active power under 10 W. Reporting the power mode and the power draw is a good practice to copy. — [FastDepth arXiv](https://arxiv.org/abs/1903.03273); [NVIDIA Jetson project page](https://developer.nvidia.com/embedded/community/jetson-projects/fastdepth)
- **Depth Anything V2 Small, Apple Core ML port** (fetched): 24.8M params; F32 99.2 MB, F16 49.8 MB. Small-F16 inference time: iPhone 12 Pro Max (iOS 18.0) 31.10 ms; iPhone 15 Pro Max (iOS 17.4) 33.90 ms; MacBook Pro M1 Max 32.80 ms; M3 Max 24.58 ms. All runs list the Neural Engine as dominant compute unit. The card does not state input resolution for latency (accuracy used 518x396), the tool, or the run count. — [apple/coreml-depth-anything-v2-small](https://huggingface.co/apple/coreml-depth-anything-v2-small)
- **Depth Anything V2 on Qualcomm AI Hub** (search snippets, not fetched): float 518x518 input, NPU, FP16. About 59.5 ms on Galaxy S24 (8 Gen 3, TFLite) and about 35.2 ms on Snapdragon 8 Elite Gen 5 QRD (QNN_DLC). AI Hub job pages give about 46.9 ms on Galaxy S25 (Oct 2025), 62.0 ms on S24 and 84.0 ms on S23 (Aug 2025). Earlier commits listed about 110 ms on S24, so numbers drift with runtime version. Peak memory is reported, for example 1-172 MB. — [qualcomm/Depth-Anything-V2](https://huggingface.co/qualcomm/Depth-Anything-V2); [AI Hub profile job example](https://aihub.qualcomm.com/jobs/jpr20wve5)
- **YOLO26-depth (Ultralytics)** (fetched): `imgsz=768`, `batch=1`, "pre/post-processing excluded", mean ± std over timed runs after warm-up. Two columns: CPU ONNX Runtime FP32 on a 32-core Xeon (Skylake), and TensorRT10 FP16 on a Tesla T4. YOLO26n-depth: δ1 0.882 and AbsRel 0.109 on NYU (with multi-scale and flip TTA plus log-least-squares alignment), CPU 272.0 ± 27.2 ms, T4 2.7 ± 0.1 ms, 6.3M params, 46.9 GFLOPs at 768x768. On T4 TRT FP16, Depth Anything V2 Small runs at 20.99 ms at 770 px and 13.62 ms at 644 px; YOLO26n-depth runs at 2.73 ms (768) and 2.29 ms (640). Ultralytics notes the comparison "covers latency only". No phone numbers are given. — [Ultralytics depth docs](https://docs.ultralytics.com/tasks/depth); [LearnOpenCV summary](https://learnopencv.com/yolo26-depth-estimation-metric-monocular-depth-and-what-you-can-build-with-it/)
- **Metric3D v2**: speed on an A100 40G using original PyTorch, with no TensorRT or ONNX. ViT inference uses bfloat16. ViT-Small with DPT decoder runs at 11.6 fps using 2.9 GB GPU memory; ViT-L at 9.5 fps; ViT-g at 5.0 fps. A community LiteRT port of ViT-S at 448x448 on a Pixel 8a reports about 44 ms model-only but about 335 ms for the full app pipeline. That gap is a concrete example of model-only versus end-to-end. — [Metric3D v2 arXiv](https://ar5iv.labs.arxiv.org/html/2404.15506); [Metric3D-v2-LiteRT model card](https://huggingface.co/mlboydaisuke/Metric3D-v2-LiteRT) (community, unverified)
- **Depth Pro (Apple, ICLR 2025)**: a 2.25-megapixel map (1536x1536) in about 0.3 s on a V100. Apple's own pages later shorten this to "a standard GPU". There is no phone number. — [Depth Pro arXiv](https://arxiv.org/html/2410.02073v1); [Apple ML Research](https://machinelearning.apple.com/research/depth-pro)

**Efficient backbones (protocol templates)**
- **EfficientViT (MIT, Cai et al., ICCV 2023), the family of our B1 backbone** (fetched): "We measure the mobile latency on Qualcomm Snapdragon 8Gen1 CPU with Tensorflow-Lite, batch size 1 and fp32". The Fig. 4 caption says Snapdragon 855 instead, so the paper is internally inconsistent. "We use TensorRT and fp16 to measure the latency on edge GPU and cloud GPU" (Jetson AGX Orin, A100). "The data transfer time is included in the reported latency/throughput results." Warm-up and run count are not reported. EfficientViT-B1 segmentation: Cityscapes 1024x2048, 4.8M params, 25G MACs, Jetson Nano 0.82 s, Orin 24.3 ms, A100 175 img/s. ADE20K (short side 512): 3.1G MACs, Nano 110 ms, Orin 4.0 ms, A100 1142 img/s. ReLU linear attention is reported 3.3-4.5x faster than softmax attention on mobile CPU at similar compute. — [EfficientViT arXiv v6](https://arxiv.org/html/2205.14756v6)
- **Name collision:** a different "EfficientViT" (Microsoft, cascaded group attention, CVPR 2023) exists. Cite Cai et al. explicitly. — [arXiv 2305.07027](https://arxiv.org/pdf/2305.07027)
- **Qualcomm AI Hub, EfficientViT-L2 classifier** (snippet): about 3.223 ms on the Snapdragon 8 Elite Gen 5 NPU in float. This shows the MIT EfficientViT family has an existing NPU deployment path. — [qualcomm/EfficientViT-l2-cls](https://huggingface.co/qualcomm/EfficientViT-l2-cls)
- **FastViT (Apple, ICCV 2023)** (fetched): mobile runs export with "Core ML Tools (v6.0)" to iOS 16 on an iPhone 12 Pro Max (the introduction says "iPhone 12 Pro"), with "batch size is set to 1". It follows the MobileOne protocol, and compute units are not stated. GPU runs use an RTX-2080Ti with TensorRT 8.0.1.6, 100 warm-up passes, and "the median latency estimate from 100 runs". Batch is 8 for classification and 2 for detection and segmentation. "Both mobile and GPU latency estimates can have a standard deviation of ±0.1ms." — [FastViT arXiv](https://arxiv.org/html/2303.14189)
- **MobileOne (Apple, CVPR 2023)**: some variants reach "an inference time under 1 ms on an iPhone12". The abstract gives no protocol details. — [MobileOne arXiv](https://arxiv.org/abs/2206.04040)

### Inferences
- The modal depth-paper report is params + FLOPs + one GPU latency (desktop, server or Jetson), with batch size sometimes >1 and no statistic stated. Copying that would put us at par with peers but would not satisfy an assistive-deployment claim.
- Our 14.9 ms desktop-GPU number is not directly comparable to YOLO26n-depth's 2.7 ms (T4, TensorRT FP16, 768 px) or Depth Anything V2's 31 ms (iPhone ANE, F16). Runtime and precision differ: we appear to use PyTorch eager, likely FP32. A fair comparison must run all models through the same runtime on the same device.
- FLOPs: YOLO26n-depth is 46.9 GFLOPs at 768x768. Our FLOPs at 640x480 must be computed with the same counter (Ultralytics/thop-style FLOPs are 2xMACs in some tools and MACs in others; EfficientViT reports MACs). State which.
- Industry model cards (Apple, Qualcomm) show that the measurement is cheap to produce on phones. Reviewers of an assistive paper can therefore reasonably expect a phone number.

### Gaps
- Depth Anything V2 paper itself: I did not verify whether it reports latency (the Apple and Qualcomm cards are the deployment numbers).
- MiDaS v3.1 small mobile numbers and Apple ML Research's own on-device depth (e.g., Portrait or Camera depth) were not found with citable latency.
- Metric3D v2 small mobile numbers come only from a community port.
- Resolution for the Apple Core ML DAv2 latency is not stated on the card.
- Energy and power per inference: only FastDepth (under 10 W on TX2) reports it among these. None of the phone cards report energy.

---

## Q2. Tools and known pitfalls (Core ML / ANE, TFLite, Qualcomm AI Hub, TensorRT, PyTorch)

### Takeaway
Use the Xcode Core ML Performance Report (load, prediction and per-op compute-unit placement on a connected device) plus an in-app timing harness for end-to-end numbers on iPhone. Use Qualcomm AI Hub or TFLite `benchmark_model` on Android, and TensorRT `trtexec` or CUDA-synchronised PyTorch timing on desktop and Jetson. The main Core ML risk is silent CPU or GPU fallback of attention, reshape and normalisation ops, plus FP16 overflow in attention-style ops.

### Cited Findings
- **Xcode Core ML Performance Report**: "generate model performance reports measured on connected devices without writing code", with a summary of load and prediction times and a per-operation breakdown of compute-unit usage. The WWDC22 session shows per-layer marks for where a layer ran, where it was supported but not chosen, and where it was unsupported. — [Apple Core ML page](https://developer.apple.com/machine-learning/core-ml); [WWDC22 session 10027](https://developer.apple.com/videos/play/wwdc2022-10027)
- **Known report issues**: developers report "There was an error creating the performance report" on iPhone when GPU or ANE is included, and times showing 0. Load time varies strongly with compute-unit choice because Core ML specialises the model at load. — [Forum 767412](https://developer.apple.com/forums/thread/767412); [Forum 766929](https://developer.apple.com/forums/thread/766929); [Forum 709211](https://developer.apple.com/forums/thread/709211)
- **Newer tooling**: Apple documents a Core AI "debug gauge" with Inference, Load and Specialization metrics. Check which tool your Xcode version ships. — [Apple docs: debug gauge](https://developer.apple.com/documentation/coreai/monitoring-model-performance-with-the-debug-gauge.md)
- **ANE guidance for vision transformers (Apple ML Research)** (fetched): "ANE supports a maximum of 5D tensors". Run window ops in NHWC, transpose once rather than per window, replace Linear with Conv2d 1x1 because "ANE runs convolution operations well", chunk large QKV tensors for L2 residency, and split softmax per head. Latency was measured via "Xcode Device Measurements" on iPhones. — [Apple: vision transformers on ANE](https://machinelearning.apple.com/research/vision-transformers)
- **ANE transformers (text)**: up to 10x faster and 14x less memory after ANE-specific rewrites (DistilBERT case study). Reference package `ane_transformers`. — [Apple: Neural Engine transformers](https://machinelearning.apple.com/research/neural-engine-transformers)
- **FastViT Core ML lessons** (fetched): reshapes are a large latency cost (ConvNeXt-B 89.1 ms → 8.4 ms after removing reshapes). BatchNorm is preferred over LayerNorm because it fuses. "HardSwish is not well supported by Core ML" (coremltools 6). Self-attention is expensive at high resolution. — [FastViT arXiv](https://arxiv.org/html/2303.14189)
- **Silent fallback**: a model can compile, load and give correct output entirely on CPU with no warning. Use `MLComputePlan` to get per-op device placement. One guide recommends `CPU_AND_NE` over `ALL` to avoid silent GPU fallback. These are practitioner sources, not Apple docs. — [Apple forum 856356](https://developer.apple.com/forums/thread/856356); [Blake Crosley Core ML guide](https://blakecrosley.com/blog/core-ml-on-device-inference)
- **FP16 overflow**: a forum report lists silent FP16 overflow or underflow in coremltools-converted models on ANE, naming attention-style logsumexp. — [Apple forum 831370](https://developer.apple.com/forums/thread/831370) (forum post, not verified)
- **TFLite / LiteRT `benchmark_model`**: `--warmup_runs` (default 1), `--num_runs` (default 50; raising it reduces variance), `--use_gpu=true`, `--use_nnapi=true`, `--gpu_precision_loss_allowed`, `--nnapi_allow_fp16`. Some Android P devices fail NNAPI for models in /data/local/tmp. — [TFLite benchmark README v2.16.1](https://github.com/tensorflow/tensorflow/blob/v2.16.1/tensorflow/lite/tools/benchmark/README.md); [LiteRT measurement docs](https://developers.google.com/edge/litert/performance/measurement)
- **Qualcomm AI Hub**: profile jobs report inference time, peak memory range and primary compute unit (NPU) per real device. Model pages show numbers drift across AI Hub and QAIRT releases (Depth Anything V2 on S24: about 110 ms in an older listing, about 59.5 ms in a newer one). — [qualcomm/Depth-Anything-V2](https://huggingface.co/qualcomm/Depth-Anything-V2)
- **MLPerf Mobile** (benchmark standard): single-stream tasks use a 60 s minimum duration, a minimum of 1024 samples for most models, and the 90th-percentile latency as the metric. General MLPerf Inference single-stream uses 600 s and p90 with early stopping. — [MLPerf Mobile rules](https://github.com/mlcommons/mobile_open/blob/main/rules/mobile_inference_rules.adoc); [MLPerf Mobile paper](https://arxiv.org/pdf/2012.02328); [MLPerf Inference rules](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc)

### Inferences
- **EfficientViT-B1-specific ANE risks (inferred; verify on our converted model)**:
  - ReLU linear attention involves matmuls plus a division by a summed normaliser. The normaliser is a candidate for FP16 overflow or underflow and for non-ANE placement. Check output parity FP32 vs FP16 on real images and inspect `MLComputePlan`.
  - Multi-head reshape and transpose patterns in the attention block are the op class FastViT and Apple flag as costly.
  - If our B1 uses Hardswish, check that coremltools (current version) maps it to ANE. FastViT flagged it as poorly supported in v6.
  - Linear layers expressed as matmul on (B, N, C) tokens may be better as 1x1 convs on NCHW. EfficientViT-B is already largely conv-based, which helps.
- The 640x480 input must be fixed-shape for ANE. Use a static shape in coremltools; flexible shapes often push work to GPU or CPU (practitioner knowledge, not verified in this search).
- For a fair competitor comparison on iPhone, convert YOLO26n-depth via Ultralytics' Core ML export and Depth Anything V2 Small via Apple's published `.mlpackage`, and run all three through the same harness.

### Gaps
- No primary source found documenting EfficientViT (MIT) → Core ML conversion problems specifically.
- Exact Xcode Performance Report statistic (median vs mean of how many runs) is not documented in the sources I found.
- Whether Ultralytics' depth task supports Core ML export directly was not verified.
- `trtexec` and `torch.utils.benchmark` docs were not fetched. Standard practice is CUDA sync, warm-up, and median or percentiles; FastViT's TensorRT protocol (100 warm-up, median of 100) is the citable template.

---

## Q3. What latency / frame rate do assistive navigation systems for blind users target or report? Thermal and battery over sustained use?

### Takeaway
No formal standard exists. Published targets are derived from walking speed and human reaction time and range from about 300 ms to 500 ms end-to-end. Nature Communications 2025 states E2E ≤ 320 ms from reaction-time literature; a Nov 2026 smartphone preprint adopts 0.5 s per frame from 1.4 m/s walking. Many deployed phone systems report 400-600 ms. Sustained-load studies show phones lose 15-41% of peak throughput, so a single cold or burst latency number overstates real use.

### Cited Findings
- **Gao et al., Nature Communications 2025** (wearable glasses + smartphone, cross-modal obstacle detection): "Based on human response time from psychology and cognitive science, the E2E delay for obstacle avoidance must be no more than 320 ms". Reports E2E delay under 320 ms, 100% collision avoidance indoors and outdoors, and about 11 h battery life. The glasses weigh about 400 g including an 80 g battery. The primary text was paywalled for fetch; these figures come from the abstract and a search snippet of the body. — [Nature Communications s41467-025-58085-x](https://www.nature.com/articles/s41467-025-58085-x); [IDEAS/RePEc record](https://ideas.repec.org/a/nat/natcom/v16y2025i1d10.1038_s41467-025-58085-x.html)
- **Smartphone obstacle detection preprint (arXiv 2611.00040, Nov 2026)** (fetched): "the real-time requirement is set by walking speed rather than video frame rate". At about 5 km/h (≈1.4 m/s) the user moves about 0.7 m per 0.5 s cycle, so "we therefore adopt 0.5 s per frame as the real-time budget". A bicycle at 15 km/h closes about 2.8 m per cycle, which motivates further reduction. The device is a Samsung Galaxy M32 (mid-range) running TFLite INT8 YOLOv8n with early exit, at 419.81-475.16 ms ("about 2.1–2.4 frames per second"). Only average per-image inference is reported: no percentiles, no E2E, no battery or thermal data. — [arXiv 2611.00040](https://arxiv.org/html/2611.00040)
- **Survey (arXiv 2611.00671, Nov 2026)** (fetched): states that "end-to-end latency exceeds a walking-pace reaction window is unsafe regardless of its benchmark accuracy" but gives no number. Reported figures include cloud detection at 570-650 ms round trip (about half a metre walked), TFLite DETR at 40 ms/frame, MobileNetV2-SSD on Raspberry Pi 4B at 85 ms/frame, a 2013 smartphone at 102 ms/frame, and a YOLOv8n pipeline at 21 FPS where ego-motion took 85.3% of pipeline time. It also cites Alarood et al.: "a high-precision model that lags by half a second is more dangerous than a slightly less precise one". — [arXiv 2611.00671](https://arxiv.org/html/2611.00671)
- **Smart cane (arXiv 2508.16698)**: end-to-end feedback latency from image capture to vibration is 150-200 ms on a Raspberry Pi. — [arXiv 2508.16698](https://arxiv.org/pdf/2508.16698) (from search summary, not fetched)
- **VisionAId (Android, arXiv 2607.02371)**: total per-frame latency stays below 600 ms on the reference device. — [arXiv 2607.02371](https://arxiv.org/pdf/2607.02371) (search summary, not fetched)
- **iPhone distance-estimation comparison (IEEE OJEMB 2024)**: iPhone 13 Pro, five approaches (Core ML RGB, IR grid, LiDAR, hybrid AR). Measures CPU usage and battery use over 1 hour. The Core ML approach had the lowest CPU, second-lowest battery and widest FoV, and outputs 128x160 metric depth at 24 FPS. — [PMC10939328](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939328); [DOAJ record](https://doaj.org/article/fd22848451de465eb3d618634439b8fd) (search summary)
- **Obstacle alerts reduce walking speed** of augmented white-cane users temporarily, so alert timing interacts with gait. — [AAU: The Cost of Knowing](https://vbn.aau.dk/files/497212137/The_Cost_of_Knowing_How_Obstacle_Alerts_Reduce_Walking_Speeds_of_Augmented_White_Cane_Users.pdf) (search summary)
- **Sustained load and thermal**:
  - LLM study on flagship phones (Mar 2026): peak throughput was not sustainable. Degradation was about 15% on a Galaxy S24 Ultra and 41.5% on an iPhone, and the authors argue the steady-state plateau is the real ceiling. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640)
  - Snapdragon 8 Gen 3: CPU frequency nearly halved by the 9th consecutive inference round. — [arXiv 2410.03613](https://arxiv.org/pdf/2410.03613)
  - Throttling raises DNN latency sharply; the authors propose model switching to avoid it. — [Play It Cool, arXiv 2206.10849](https://arxiv.org/pdf/2206.10849)
  - TFLite exposes `gpu_inference_for_sustained_speed`, which acknowledges a burst-vs-sustained distinction. — [TFLite benchmark README](https://github.com/tensorflow/tensorflow/blob/v2.16.1/tensorflow/lite/tools/benchmark/README.md)

### Inferences
- **A defensible budget derivation for the paper (inferred from the cited numbers)**:
  - At 1.4 m/s, a 320 ms E2E budget is about 0.45 m of travel, and 0.5 s is 0.7 m.
  - If depth runs at 10-15 FPS (67-100 ms/frame) plus about 33 ms camera frame time and audio/haptic dispatch, E2E is roughly 150-200 ms. That leaves margin inside the 320 ms bound for the rest of the pipeline (detection, tracking, TTS).
  - Recommended targets: depth model ≤ 30 ms p90 on iPhone ANE (leaving budget for other modules), E2E camera-to-alert ≤ 200 ms p90 (well under the 320 ms bound of Gao et al.), and ≥ 10 FPS sustained for 30 min. These are design targets we justify, not literature standards.
- The 100 ms and ≥10 FPS figures in the brief are not backed by a primary source found here. Cite 320 ms (Gao et al.) and the 0.5 s walking-speed derivation (2611.00040) instead, and present our own derivation.
- Thermal: because iPhones showed the largest sustained-load drop in the 2026 LLM study, a 20-30 min continuous run with latency-over-time and battery-%-drop is likely to be the most persuasive deployment evidence. ANE is generally more power-efficient than GPU, but that is not verified for our model.

### Gaps
- No primary human-factors source fetched for reaction time to auditory or haptic obstacle cues (Gao et al. cite psychology literature; the specific references were not retrieved).
- No ASSETS/CHI/TACCESS paper found that reports sustained (10-30 min) thermal behaviour for an on-phone depth model; this appears to be a genuine gap we can fill.
- The Gao et al. measured latency breakdown (sensor / transmission / inference / alert) was not retrievable (paywall).

---

## Q4. What do reviewers and methodologists criticise about latency claims?

### Takeaway
The recurring criticisms: reporting only favourable cost indicators (FLOPs or params as a proxy for speed), desktop GPU numbers presented as "real-time" for mobile users, not stating whether latency covers inference or the end-to-end pipeline, and non-comparable hardware or runtime across rows.

### Cited Findings
- **"The Efficiency Misnomer" (Dehghani et al., Google)**: efficiency can be misrepresented "by reporting only favorable cost indicators". FLOPs or params alone mislead, and throughput alone mixes in implementation, hardware and input-pipeline effects. Recommends reporting several indicators with context. — [arXiv 2110.12894](https://arxiv.org/pdf/2110.12894)
- **"The Framework Tax"**: at small batch sizes, framework overhead makes params and MACs poor predictors of latency. This is directly relevant to our batch-1 PyTorch number. — [arXiv 2302.06117](https://arxiv.org/pdf/2302.06117)
- **Assistive-navigation survey (2611.00671)**: "Published latencies are measured on heterogeneous hardware, several on desktop GPUs rather than mobile silicon", and "several sources do not state whether a latency figure covers inference alone or the end-to-end pipeline". It also flags an implausible 0.001 s claim as an undocumented measured quantity. — [arXiv 2611.00671](https://arxiv.org/html/2611.00671)
- **Example of the model-only vs pipeline gap**: Metric3D-v2 ViT-S LiteRT on Pixel 8a runs about 44 ms model-only versus about 335 ms for the full app pipeline (community port). — [HF model card](https://huggingface.co/mlboydaisuke/Metric3D-v2-LiteRT)
- **Example of the burst vs sustained gap**: 15-41.5% sustained throughput loss on flagship phones. — [arXiv 2603.23640](https://arxiv.org/html/2603.23640)
- **Within-paper inconsistency**: EfficientViT names two different Snapdragon devices for mobile latency. Such inconsistencies erode trust. — [EfficientViT arXiv v6](https://arxiv.org/html/2205.14756v6)
- **Ultralytics explicitly excludes pre and post-processing** and notes its depth latency comparison has no shared accuracy protocol. Reviewers comparing to YOLO26-depth will need us to match or explicitly contrast this. — [Ultralytics depth docs](https://docs.ultralytics.com/tasks/depth)

### Inferences
- Our current 14.9 ms (desktop GPU, model-only, prepared tensor) is exactly the pattern flagged above. For an assistive-app paper, reviewers will likely ask "on what phone, at what precision, end-to-end, and sustained?"
- Claiming a speed advantage over YOLO26n-depth from params alone (5.04M vs 6.36M) is risky. YOLO26n is highly optimised for TensorRT (2.7 ms on T4), so measured same-runtime numbers are required.

### Gaps
- No public OpenReview reviews found quoting latency criticisms for specific depth papers (not searched exhaustively).

---

## Q5. Recommended latency protocol for our paper (synthesis)

### Takeaway
Report a three-tier latency table: (A) model-only on desktop GPU and phone, (B) end-to-end on phone, and (C) sustained 30 min on phone. Run the same harness on our student, YOLO26n-depth and Depth Anything V2 Small. Use median plus p90 (MLPerf-style) with stated warm-up and runs, precision, resolution, compute unit and OS version. Add params, MACs (counter stated), model size and peak memory, and on-phone energy or battery drain.

### Cited Findings
- MLPerf Mobile uses p90 with ≥60 s and ≥1024 samples — [MLPerf Mobile rules](https://github.com/mlcommons/mobile_open/blob/main/rules/mobile_inference_rules.adoc)
- FastViT: 100 warm-up, median of 100, batch 1 on iPhone via Core ML, TensorRT on GPU — [FastViT](https://arxiv.org/html/2303.14189)
- Ultralytics: mean ± std, batch 1, pre/post excluded, ONNX CPU FP32 plus T4 TRT FP16 — [Ultralytics depth](https://docs.ultralytics.com/tasks/depth)
- EfficientViT: includes data-transfer time; TRT FP16 on Jetson Orin; TFLite FP32 on Snapdragon CPU — [EfficientViT](https://arxiv.org/html/2205.14756v6)
- Apple DAv2 card: device, OS version, compute unit, precision variant — [apple/coreml-depth-anything-v2-small](https://huggingface.co/apple/coreml-depth-anything-v2-small)
- Gao et al.: 320 ms E2E bound, battery life reported — [Nature Comms 2025](https://www.nature.com/articles/s41467-025-58085-x)

### Inferences (proposed protocol; all items below are our recommendations, not literature facts)

1. **Tier A: model-only, controlled.**
   - **Desktop GPU** (keep current setup but harden): PyTorch FP32 and FP16/AMP, plus TensorRT FP16 via `trtexec`, so it matches the Ultralytics T4 column. Run 100 warm-up then ≥1000 timed iterations with `torch.cuda.synchronize()`, batch 1, 640x480. Report median, p90, p99 and mean ± std, and state the GPU model, driver, CUDA, TRT and PyTorch versions. Add a 768x768 run so we line up with YOLO26n-depth's published setting.
   - **iPhone 16 Pro** (primary): coremltools → mlprogram with a static 640x480 shape. Report FP16, and INT8 weight or 8-bit palettised as an option. Compare `computeUnits` = `CPU_AND_NE` vs `ALL` (and `CPU_ONLY` as a floor). Report the Xcode Core ML Performance Report (load, prediction, per-op placement: % ops on ANE) and an in-app harness with 50 warm-up and ≥1000 predictions (≥60 s). Report median and p90, and state iOS and Xcode versions.
   - **Android** (secondary, if claimed): Qualcomm AI Hub profile on 1-2 Snapdragon devices (e.g., S24 / S25, NPU via QNN or TFLite) and/or TFLite `benchmark_model` with `--warmup_runs=50 --num_runs=1000` for GPU and NNAPI delegates. Report inference time, peak memory and compute unit, plus the AI Hub/QAIRT version (numbers drift).
   - **Optional edge**: Jetson Orin Nano with TensorRT FP16, stating the power mode (FastDepth practice).
2. **Tier B: end-to-end on iPhone.** Camera frame timestamp (AVCapture presentationTimeStamp) → resize/normalise (CVPixelBuffer → MLMultiArray or IOSurface) → inference → post-processing (metric depth to obstacle distance or hazard) → audio/haptic dispatch. Report per-stage median and p90 and an E2E p90, against a stated budget: E2E ≤ 200 ms p90 target, with the 320 ms bound of Gao et al. as the hard limit. Report achieved FPS with the camera at 30 fps.
3. **Tier C: sustained.**
   - Run 30 min continuous in the real app at a fixed screen brightness and ambient temperature, starting from 100% charge.
   - Log latency every frame, plotted as median per minute with p90 band.
   - Log `ProcessInfo.thermalState` transitions and battery % drop (or Xcode Energy Log / Instruments Power Profiler).
   - Report steady-state FPS at minutes 25-30 versus minute 1 (cf. the 15-41.5% sustained loss reported for phones).
4. **Same harness for all baselines**: our student; YOLO26n-depth (Ultralytics Core ML export, 640 and 768); Depth Anything V2 Small (Apple's published F16 `.mlpackage`, 518 px); optionally Lite-Mono. The teacher UniDepthV2-L (354M) gets desktop GPU only, to show the compression ratio.
5. **Static cost columns**: params; MACs at 640x480 and at 768x768, stating counter and MAC vs FLOP convention; `.mlpackage` size (FP16 / INT8); peak runtime memory (Instruments allocations / AI Hub peak memory).
6. **Accuracy at deployed precision**: report AbsRel and δ1 of the Core ML FP16 (and INT8) model versus PyTorch FP32 on our eval sets. This addresses FP16 overflow risk in linear attention and is a reviewer-proofing item.
7. **Wording**: never say "real-time on mobile" from the desktop number. Phrase as "X ms median / Y ms p90 on iPhone 16 Pro ANE (Core ML, FP16, 640x480, batch 1, iOS N), end-to-end Z ms p90".

### Gaps
- Whether our EfficientViT-B1 student maps fully to ANE is unknown until conversion. If attention ops fall back to CPU, Tier A iPhone numbers could be several times worse than op-count would suggest. Plan a fallback: rewrite attention matmuls as 1x1 convs and split heads, following Apple's guidance.
- iPhone 16 Pro (A18 Pro) published depth-model latency was not found. The nearest public reference is DAv2-Small F16 at about 31-34 ms on iPhone 12/15 Pro Max ANE.
