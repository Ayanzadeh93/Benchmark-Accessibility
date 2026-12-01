# Task-relevant evaluation of depth-based assistive navigation for BLV users

Scope note: these notes come from about 20 web searches and fetches (2026-11-29). Several primary papers were only reachable through abstracts or press coverage, and that is marked where it applies. Items I know from prior knowledge but did not re-check in this session go under Gaps, not Cited Findings.

## Q1. 2020–2026 depth and obstacle-awareness systems for BLV users, and how they were evaluated

### Takeaway
The strongest recent BLV evaluations judge the whole system by human outcomes, not by depth error. Typical outcomes are obstacle/environment contacts, completion time, percentage of preferred walking speed (PPWS), heading error, NASA-TLX and Likert usability. Almost none report per-distance-bin detection recall or near-range distance error. That leaves room for a depth paper that bridges pixel metrics and safety-relevant metrics.

### Cited Findings
- **Mobilio (Liu & Slade, *Nature Biomedical Engineering*, 2026).** A smartphone app combining AI, built-in sensors and personalized directional audio beeps. It was tested with 14 participants from the Carroll Center for the Blind [Harvard SEAS](https://seas.harvard.edu/news/smartphone-navigation-app-people-blindness-and-low-vision): 9 blind and 5 visually impaired. Human-in-the-loop tuning of audio rate, pitch range and directional scaling cut heading error by 19% compared with generic settings [Brighter Side summary](https://www.thebrighterside.news/post/smartphone-app-helps-blind-users-navigate-faster-and-avoid-obstacles/); [News-Medical](https://www.news-medical.net/news/20260824/Harvard-engineers-develop-smartphone-app-to-aid-navigation-for-people-with-blindness.aspx).
  - Indoor obstacle course: 41% fewer environment contacts than a cane alone, but about 17% longer completion time.
  - Outdoor route: 13% faster than Google Maps plus a cane, with about 72% fewer verbal corrections [Brighter Side](https://www.thebrighterside.news/post/smartphone-app-helps-blind-users-navigate-faster-and-avoid-obstacles/); [TechXplore](https://techxplore.com/news/2026-08-smartphone-app-vision-users-obstacles.html).
  - The app uses the camera, GPS, IMU and LiDAR when available (search summary of the TechXplore article). Figures come from press coverage. Check them against the article: [Nature BME DOI](https://www.nature.com/articles/s41551-026-01772-x).
- **PathFinder (Das et al., arXiv 2504.20976 v2, Oct 2025).** Monocular depth plus LLM free-path finding, fully offline on a phone [arXiv](https://arxiv.org/html/2504.20976v2). The depth model is not named.
  - Task metric: mean absolute error in degrees of the predicted "clock-hour" free direction, plus exact-match accuracy, on 300 NYU and 300 DIODE images with hand-annotated directions.
  - Results: indoor MAE 39.8°, 32% accuracy, 0.38 s per image; outdoor MAE 36.5°, 34.7% accuracy, 1.14 s.
  - User study: 15 BLV participants (7 indoor, 8 outdoor), Likert ratings and learning time only. No SUS, NASA-TLX or collision counts.
  - The authors say no dataset exists for telling navigable from non-navigable surfaces [arXiv v1](https://arxiv.org/html/2504.20976v1).
  - Internal inconsistency: the abstract says 73% learned the app in under a minute, while Table 6 gives 66.67% [arXiv](https://arxiv.org/html/2504.20976v2).
- **Electronic travel aid efficacy study (*Scientific Reports*, 2026).** Measured body collisions with obstacles, cane contacts and walking speed as a percentage of preferred pace, and found a significant difference in body collisions. NASA-TLX was scored 0–20 [Sci Rep](https://www.nature.com/articles/s41598-026-37578-9). The full text was paywalled to the fetcher, so device list and N were not confirmed.
- **GlanceAR (arXiv 2610.33142, 2026).** Within-subjects study, N=11, indoor and outdoor obstacle courses done while also using the phone. Compared LiDAR-only, mirror attachment and camera-only conditions. Participants were sighted users doing a secondary task, not BLV users [arXiv](https://arxiv.org/pdf/2610.33142).
- **Blindfolded-sighted protocols are common but criticized.**
  - A guide-dog-robot paper used 6 blindfolded sighted participants and measured completion time, collisions, perceived safety and NASA-TLX [arXiv 2603.20121](https://arxiv.org/pdf/2603.20121).
  - An AI smart cane study used 12 blindfolded participants (NASA-TLX mental demand 45/100). Its authors name blindfolded sighted participants as a limitation compared with experienced cane users [arXiv 2609.22277](https://arxiv.org/pdf/2609.22277).
- **Monocular depth alert system, arXiv 2507.08165.** An embedded real-time object alert system built on monocular depth estimation [arXiv](https://arxiv.org/pdf/2507.08165). Evaluation details were not retrieved.
- **iPhone LiDAR BLV apps are mostly evaluated by vendors and anecdote.**
  - "Obstacle Detector – For Blind" claims up to 5 m range with centimeter-level error. These are vendor claims [App Store](https://apps.apple.com/us/app/obstacle-detector-for-blind/id6461118479); [AppleVis](https://www.applevis.com/apps/ios/navigation/obstacle-detector-professional).
  - The open-source VisualAssist reduces each ARKit LiDAR frame to the nearest return in left, ahead and right zones, with speech and haptics [GitHub](https://github.com/yadava5/VisualAssist).
  - A blind AppleVis user called LiDAR distance cues hard to use as a reference, "more like a gimmick", and noted that early warnings about moving obstacles are not useful [AppleVis forum](https://applevis.com/forum/ios-ipados/use-lidar-sensor-iphone-pro-model).
- A 2026 survey of BLV navigation technology (white cane to edge AI) says LiDAR resolves solid-structure edges precisely but samples sparsely [arXiv 2611.00671](https://arxiv.org/pdf/2611.00671).

### Inferences
- Reviewers at ASSETS, CHI or TACCESS will expect at least one outcome from the Mobilio / *Sci Rep* family:
  - contacts or collisions per trial
  - PPWS or completion time
  - NASA-TLX
- A depth paper cannot borrow those outcomes without a user study. Proxy task metrics are the cheap bridge (see Q5):
  - per-distance-bin obstacle detection recall and false-alarm rate
  - nearest-obstacle distance error in three horizontal sectors (the VisualAssist / Obstacle Detector output format)
  - time-to-collision error
- The AppleVis comment suggests reporting near-range accuracy (0.5–3 m), not long range. It also suggests measuring warning latency, not just accuracy.

### Gaps
- I found no peer-reviewed paper (2020–2026) that reports obstacle-detection recall by distance bin, or false-alarm rate per minute, for a smartphone monocular depth model with BLV users. Either it does not exist or my search did not reach it; check the ACM DL directly.
- Prior knowledge only, not verified this session. Kayukawa et al. (BBeep, CHI 2019; IMWUT 2020 pedestrian-aware guidance), the Sound of Vision project, Clew (ARKit route retracing) and Apple's Door Detection feature are likely relevant comparators.
- I could not retrieve per-hazard-class results (stairs, drop-offs, glass, overhanging) from any 2020–2026 BLV system paper.

## Q2. BLV navigation datasets and which have metric depth ground truth from phones

### Takeaway
No BLV-specific dataset combines phone capture with metric LiDAR or laser depth ground truth. Each candidate covers part of that:
- **Phone-captured with metric GT:** ARKitScenes and ScanNet++ (iPad/iPhone LiDAR plus laser scans), but they are not navigation-oriented.
- **Pedestrian / BLV-oriented:** SideGuide (ZED stereo disparity), SANPO (ZED stereo, ML-estimated dense depth) and SurDis (depth maps of surface discontinuities), but none is phone-captured.

### Cited Findings
- **ARKitScenes (Apple, NeurIPS 2021 Datasets & Benchmarks).** Handheld iPad/iPhone LiDAR RGB-D, with ground truth from a stationary Faro Focus S70 laser scanner registered to the mobile frames. High-resolution GT depth for 2,257 scans across 841 venues [arXiv](https://arxiv.org/pdf/2111.08897); [GitHub](https://github.com/apple/ARKitScenes).
- **ScanNet++ (ICCV 2023).** iPhone 13 Pro RGB plus 256×192 LiDAR depth, registered to a laser scan. Frames whose mean difference from rendered laser depth exceeded 0.3 m were discarded [arXiv](https://arxiv.org/pdf/2308.11417).
- On ARKitScenes, the laser-scanner GT is missing 0% to about 40% of pixels across test scenarios, about 12.55% on average [Ganj et al., arXiv 2310.14437](https://arxiv.org/pdf/2310.14437).
- **SideGuide (Park et al., IROS 2020).** Built from interviews with visually impaired people [project page](https://ytaek-oh.github.io/sideguide); [ACM DL](https://dl.acm.org/doi/10.1109/IROS45743.2020.9340734).
  - 350K images with boxes, 100K with polygon masks.
  - 180K ZED stereo pairs with GT disparity.
- **SANPO (Google, WACV 2025).** 701 real sessions from a head-mounted ZED Mini and a chest-mounted ZED-2i; 617K stereo frame pairs, 112K dense panoptic masks [arXiv](https://arxiv.org/pdf/2309.12172); [Google blog](https://research.google/blog/sanpo-a-scene-understanding-accessibility-navigation-pathfinding-obstacle-avoidance-dataset/); [dataset page](https://google-research-datasets.github.io/sanpo_dataset).
  - Dense depth comes from CREStereo, sparse depth from the ZED SDK. Neither is LiDAR GT.
  - Also includes 1,961 synthetic sessions (Parallel Domain).
- **SurDis (NeurIPS 2022 Datasets & Benchmarks).** More than 17,000 depth-map sequences of urban surface discontinuities (curbs, drop-offs) for wearable BLV aids, recorded in Malaysia [NeurIPS PDF](https://papers.neurips.cc/paper_files/paper/2022/file/988120df77d6c767995febd7ff616517-Paper-Datasets_and_Benchmarks.pdf).
- **WOTR (*Displays*, 2023).** 13,928 images, 190K boxes, 15 obstacle classes and 5 road-judging classes (tactile paving, crossings). 2D boxes only, no depth [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0141938223001191); [GitHub](https://github.com/kxzr/WOTR).
- **GuideDog (arXiv 2503.12844).** 22K egocentric pedestrian image–description pairs from 46 countries, 2K human-verified. Depth labels come from a model, not a sensor. Includes GuideDogQA, an 818-sample depth-perception benchmark [alphaXiv](https://www.alphaxiv.org/abs/2503.12844).
- **NavAble (arXiv 2610.19330, 2026).** 452K synthetic frames with GT annotations of accessibility-critical objects (pedestrian signals, door buttons, handrails), on Hugging Face. Asset counts differ between versions (565 vs 500) [arXiv](https://arxiv.org/abs/2610.19330v1).
- **mmWalk (arXiv 2510.11520).** Synthetic, CARLA-based: 120 trajectories, about 62K frames, RGB, depth and segmentation, from walker, guide-dog and drone views [arXiv](https://arxiv.org/html/2510.11520v2).
  - 8 hazard corner cases: uneven ground, barriers, narrow paths, high obstacles, dead ends, among others.
  - Its comparison table marks VizWiz and EgoTextVQA as having no spatial or depth data, and SideGuide, SANPO and GuideDog as having spatial or depth data.
- **ROD-Dataset (arXiv 2611.00681, 2026).** Pedestrian-perspective benchmark of urban obstacle classes for YOLO detection [arXiv](https://arxiv.org/html/2611.00681).
- **SideSeeing (arXiv 2407.06464).** Multimodal dataset and tools for sidewalk assessment [arXiv](https://arxiv.org/html/2407.06464v1).

### Inferences
- The cheapest credible "phone depth with metric GT" evaluation is ARKitScenes, or the ScanNet++ iPhone split. Score the model against the laser GT, and score the device LiDAR against the same laser GT as a reference. That directly answers "is our 5M model close to the iPhone LiDAR the user would otherwise rely on?"
- For outdoor or sidewalk relevance, SideGuide stereo disparity and SANPO sparse ZED depth can serve as approximate GT for distance-bin obstacle tests. Report them as noisy, stereo-derived GT.
- SurDis is the only real dataset found that targets drop-offs and curbs, so it is the natural choice for a "hazard: surface discontinuity" table.

### Gaps
- Not checked this session (prior knowledge only):
  - VizWiz and ORBIT (BLV-captured phone imagery; no depth to my knowledge).
  - Ego4D (no dense metric depth).
  - Aria Digital Twin / Aria Everyday (egocentric, with GT depth).
- No dataset found with BLV-held phone capture plus LiDAR GT. That gap could be a contribution (Q5).

## Q3. Monocular vs iPhone LiDAR/ARKit depth, and known failure cases

### Takeaway
iPhone LiDAR is low-resolution (256×192 depth from a 24×24 emitter grid), works to about 5–6.4 m, and degrades in low light because Apple fuses it with RGB. Monocular models give dense depth but drift in metric scale. Direct head-to-head comparisons on glass, low light or motion blur were not found, which makes a small controlled capture valuable.

### Cited Findings
- iPhone 13 Pro LiDAR accuracy drops and uncertainty rises in poor illumination. The authors attribute this to Apple's internal fusion of RGB and depth into the dense map [MDPI Sensors 2023](https://www.mdpi.com/1424-8220/23/18/7832).
- Measured ARKit rear-depth range was about 0.26 m to 6.42 m, and the lower bound may be lower than measured [OpenCV.ai blog](https://www.opencv.ai/blog/depth-estimation). Another source puts the operational range at up to 5 m (search summary of the same results set; primary source not isolated).
- ARKit depth is 256×192, upsampled from a 24×24 LiDAR point grid. iPhone 14 Pro depth is noisier and lower resolution than dedicated depth cameras (search summary citing [arXiv 2309.13570](https://arxiv.org/pdf/2309.13570) and the [Prompt Depth Anything project](https://promptda.github.io/)).
- Prompt Depth Anything says monocular methods give high-resolution depth but struggle with consistent metric scale even after LiDAR alignment, and that low-cost LiDAR is low-resolution and noisy because of power limits. It uses iPhone LiDAR as a prompt to produce 4K metric depth [arXiv 2412.14015](https://arxiv.org/pdf/2412.14015); [project](https://promptda.github.io/).
- Ganj, Zhao, Su & Guo (arXiv 2310.14437) evaluated four state-of-the-art monocular metric models on ARKitScenes for mobile AR, and grouped the challenges as hardware, data and model [arXiv abs](https://arxiv.org/abs/2310.14437). The search summary names ZoeDepth, DistDepth and ZeroDepth scored with RMSE and AbsRel. I could not read the full PDF to confirm the list or numbers.
- Glass: conventional LiDAR is sparse and gives no depth on transparent surfaces [MonoGlass3D, arXiv 2509.05599](https://arxiv.org/pdf/2509.05599). Robot LiDAR misses transparent obstacles and has a near blind spot of about 1.5 m [TOPGN, arXiv 2408.05608](https://arxiv.org/pdf/2408.05608). That figure is robot LiDAR, not iPhone.

### Inferences
- A table of "ours vs iPhone LiDAR vs laser GT", stratified by condition (normal, low light, glass/mirror, motion, beyond 5 m), would be new and directly relevant to BLV users. iPhone LiDAR is the realistic competitor for owners of Pro models, and the monocular model's selling point is non-Pro phones.
- At more than 5–6 m, a monocular model can give estimates where LiDAR returns nothing. Report this as coverage (percentage of valid pixels or obstacles) as well as error.

### Gaps
- I found no published iPhone-LiDAR-on-glass error numbers and no published motion-blur comparisons. Both need to be measured.
- Booster (transparent/specular stereo benchmark) and similar glass datasets are known from prior knowledge only, not verified here.

## Q4. User-study protocols with BLV participants

### Takeaway
Typical protocols:
- **Tasks:** indoor obstacle course plus an outdoor route.
- **Comparisons:** within-subjects, against cane-only or cane plus map app.
- **Sample size:** about 6–15 participants; the best studies recruit through blindness rehabilitation centers.
- **Metrics:** contacts/collisions, cane contacts, completion time or PPWS, heading error, verbal corrections, NASA-TLX, Likert/SUS.
- **Feedback:** directional spatial audio (personalizable), vibrotactile sleeves or phone haptics, speech.

### Cited Findings
- **Mobilio protocol** [Harvard SEAS](https://seas.harvard.edu/news/smartphone-navigation-app-people-blindness-and-low-vision); [Brighter Side](https://www.thebrighterside.news/post/smartphone-app-helps-blind-users-navigate-faster-and-avoid-obstacles/).
  - N=14 (9 blind, 5 visually impaired), recruited via the Carroll Center for the Blind.
  - Personalization phase optimizing audio parameters on heading error.
  - Indoor obstacle course (contacts, time) against cane only.
  - Outdoor community path (time, verbal corrections) against Google Maps plus cane.
- **ETA efficacy (*Sci Rep* 2026).** Body collisions, cane contacts, percentage preferred walking speed, NASA-TLX on a 0–20 scale [Sci Rep](https://www.nature.com/articles/s41598-026-37578-9).
- **PathFinder.** N=15 BLV, aged 25–80, voice plus clock-mapped haptic feedback; Likert, learning time and preference ranking only [arXiv](https://arxiv.org/html/2504.20976v2).
- **Haptics.** A glasses-mounted 3D camera with a vibrotactile sleeve: single-motor patterns were localized 98.6% of the time, multi-motor patterns 70%. Every participant finished the task and improved across runs. The authors argue haptics leave hearing free for environmental sound [arXiv 2201.04453](https://arxiv.org/pdf/2201.04453).
- **Sonification design.** A comparative field study tested raw depth-image, obstacle and path sonification, with a usability questionnaire [Sensors 2020, PMC7309097](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7309097/). A 2024 study found that binary relative elevation mapping combined with azimuth sonification gave clearer direction cues, which bears on encoding overhanging obstacles [arXiv 2412.05486](https://arxiv.org/pdf/2412.05486).
- **Blindfolded participants.** Several 2026 systems used blindfolded sighted participants: N=6 for the guide-dog robot [arXiv 2603.20121](https://arxiv.org/pdf/2603.20121) and N=12 for the smart cane [arXiv 2609.22277](https://arxiv.org/pdf/2609.22277). The smart-cane authors call this a limitation compared with experienced cane users.

### Inferences
- A minimal, credible pilot:
  - 6–10 BLV participants recruited through a rehab center or O&M instructors.
  - Within-subjects design: cane only, cane plus our app, and cane plus LiDAR app (iPhone 16 Pro) if feasible.
  - Counterbalanced obstacle layouts that include low, waist-height and overhanging obstacles.
  - Measures: contacts, completion time / PPWS, NASA-TLX, SUS.
  - An O&M specialist acting as safety spotter.
- Positioning matters. Accessibility reviewers penalize blindfolded-only studies. If only sighted participants are feasible, present the study as a technical feasibility test and say so.

### Gaps
- I did not retrieve explicit ethics or IRB text, compensation norms, or "nothing about us without us" participatory-design guidance from a 2020–2026 paper in this session.
- SUS is common in this literature from prior knowledge, but none of the sources fetched here confirmed SUS use.

## Q5. Evaluations a small team could run in a few weeks

### Takeaway
Three offline benchmarks need no participants and reuse existing data or a single iPhone 16 Pro:
- (a) distance-bin and obstacle metrics on ARKitScenes / ScanNet++ against laser GT, with device LiDAR as the reference;
- (b) a small near-range hazard set captured with the iPhone 16 Pro;
- (c) a SurDis drop-off test.

A small BLV pilot can follow if time allows.

### Cited Findings (enablers)
- ARKitScenes provides phone LiDAR and laser GT for the same frames [arXiv](https://arxiv.org/pdf/2111.08897), so model vs LiDAR vs GT can be compared in one table. Laser GT is missing about 12.55% of pixels on average, so evaluate with masks [arXiv 2310.14437](https://arxiv.org/pdf/2310.14437).
- ScanNet++ iPhone frames already pass a 0.3 m consistency filter against the laser scan [arXiv](https://arxiv.org/pdf/2308.11417).
- ARKit depth covers about 0.26–6.42 m [OpenCV.ai](https://www.opencv.ai/blog/depth-estimation), which brackets the 0.5–5 m BLV-relevant band.
- The three-sector nearest-obstacle output already used by LiDAR BLV apps [VisualAssist](https://github.com/yadava5/VisualAssist) is an easy task proxy to score.
- SurDis provides depth sequences of surface discontinuities for drop-off and curb tests [NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/988120df77d6c767995febd7ff616517-Paper-Datasets_and_Benchmarks.pdf).

### Inferences (proposed metric catalogue; my design, grounded in the gaps above)
1. **Near-range distance-bin error.** AbsRel and absolute error in metres per bin (0.5–1, 1–2, 2–3, 3–5, over 5 m) on ARKitScenes / ScanNet++ laser GT, for ours, iPhone LiDAR and baselines (Depth Anything V2-Small metric, Depth Pro, UniDepthV2, Metric3Dv2-S). Effort: about 2–4 days.
2. **Sector nearest-obstacle error.** Split the image into left, centre and right corridor sectors below head height, take the minimum GT depth versus the minimum predicted depth, and report MAE plus the percentage of frames within ±0.25 m and ±0.5 m. This matches how BLV LiDAR apps speak to the user.
3. **Obstacle detection at alert thresholds.** For an alert threshold d* (1, 1.5, 2 m), score recall and precision of "obstacle within d*" per frame or sector, plus false alarms per minute on walking sequences. Missed near obstacles are the critical error, so report miss rate at the 1 m threshold separately.
4. **Time-to-collision proxy.** On sequential frames (ScanNet++ iPhone sequences with poses, or your own captures), compute TTC error from predicted depth over time, and warning lead time at walking speed (about 1.2 m/s, assumed).
5. **Hazard-class benchmark captured with the iPhone 16 Pro.** About 200–500 frames over roughly 1–2 weeks, in five strata:
   - glass doors and walls
   - downward stairs and drop-offs
   - overhanging obstacles at head height
   - low light
   - motion blur while walking

   Reference depth: LiDAR, plus a tape-measure or laser rangefinder for key points. Glass is a special case: LiDAR is unreliable there, so hand-measure the distance to the glass plane. Report ours versus LiDAR for each stratum.
6. **Efficiency on the actual phone.** Latency, FPS, energy and thermal behaviour over a 10–20 minute walk, compared with keeping LiDAR plus the ARKit session running (battery drain is a reported user complaint for LiDAR apps: [AppleVis](https://www.applevis.com/apps/ios/navigation/obstacle-detector-professional)).
7. **Optional pilot.** 6–10 BLV participants, or a clearly labelled sighted feasibility study. Indoor course, cane only vs cane plus app; contacts, PPWS, NASA-TLX, SUS. This needs an IRB, so plan 4–8 weeks or more including approval.

### Gaps
- The cost and effort estimates are my judgement, not sourced.
- The 1.2 m/s walking speed is an assumption; confirm it from the O&M literature.
- I did not verify that ScanNet++ releases iPhone poses suitable for TTC, or licence terms for derived benchmarks.
