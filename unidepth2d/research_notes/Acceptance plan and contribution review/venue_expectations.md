# Venue Expectations and Acceptance Levers for an Assistive-Tech Efficient Metric Depth Paper (as of 2026-11-29)

Scope note: the paper is a 5.04M-param metric monocular depth model (distilled from UniDepthV2-L, intrinsics-conditioned) for BLV obstacle/distance awareness on smartphones. Current evidence: multi-seed zero-shot benchmarks and ablations. Missing: BLV user study and on-phone latency. There is a small sighted-survey pilot. Dates marked UNVERIFIED are projections from earlier cycles, not published CFPs.

## 1. ASSETS 2027 (ACM SIGACCESS), plus CHI 2027, TACCESS, IMWUT

### Takeaway
ASSETS is the best-fitting accessibility venue. It formally accepts "primarily technical" papers, but it expects validation with representative (BLV) users "when possible", and its PDFs must be accessible. The 2027 CFP was not posted when this was checked. By analogy with 2026 (April 22), expect a technical-paper deadline in mid-to-late April 2027 (UNVERIFIED). The CHI 2027 paper deadline has already passed.

### Cited Findings
- **ASSETS 2026 timeline** (the template for 2027; all deadlines 11:59 PM AoE): submission April 22, 2026; initial reviews and rebuttal open June 3; rebuttal closes June 10; decisions June 24; camera-ready July 22, 2026. There is no separate abstract deadline and no revise-and-resubmit stage — [ASSETS 2026 Technical Papers](https://assets26.sigaccess.org/technical_papers.html)
- **ASSETS 2025** decisions went out June 18, 2025, which also implies an April deadline — [ASSETS 2025 Technical Papers](https://assets25.sigaccess.org/technical_papers.html)
- **ASSETS 2027 CFP:** none found. The newest posted cycle is 2026 — [ASSETS 2026 CFP](https://assets26.sigaccess.org/call_for_papers.html)
- **Length:** long papers mostly run 7,500–10,000 words, excluding references. Short papers run 4,000–5,000 words and are held to the same review standards as full papers, so they are not a place for works-in-progress — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html); [ASSETS 2025](https://assets25.sigaccess.org/technical_papers.html)
- **Contribution types:** papers should make "significant contributions to design, systems, tools, scientific understanding, methodology, or social issues". Because accessibility projects can build on prior formative work, the "key contributions of a single paper may be primarily technical." Technical contributions should still be validated with representative users "when possible" — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html)
- **The norm has softened over time:** the ASSETS 2019 CFP said technical papers without validation with representative users are unlikely to be accepted — [ASSETS 2019 Technical Papers](https://assets19.sigaccess.org/technical_papers.html) (wording taken from a search summary of that page)
- **Desk-rejection triggers:**
  - inaccessible PDFs ("Paper submissions that are not accessible will be desk-rejected")
  - off-topic or "non-competitive" papers
  - improper anonymization (the paper, supplements and video figures must all be anonymized)

  Source: [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html)
- **Ethics:** submissions must follow ACM's Publications Policy on Research Involving Human Participants and Subjects. Violations can lead to retraction. The CFP page does not explicitly require IRB approval — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html)
- **Acceptance rate:** ASSETS 2023 accepted 55 of 182 submissions (30%) — [search summary of ACM proceedings front matter](https://unpaywall.org/10.1145%2F3597638). ASSETS 2025 had 83 technical papers in its program, but the submission count was not found — [ASSETS 2025 updates](https://assets-conference.github.io/assets2025/updates.html); [AccessComputing](https://accesscomputing.uw.edu/newsletters/accesscomputing-news-december-2025/accesscomputings-impact-on-the-2025-assets-conference/)
- **Fallback tracks inside ASSETS 2026:**
  - posters and demos: deadline July 1, notification Aug 5, 2026
  - experience reports: deadline June 10, 2026
  - SRC: deadline June 24, 2026

  Source: [ASSETS 2026 Posters/Demos](https://assets26.sigaccess.org/posters_and_demos.html); [Experience Reports](https://assets26.sigaccess.org/experience_reports.html); [SRC](https://assets26.sigaccess.org/student_research_competition.html)
- **Simulated blindness:**
  - Silverman's studies found that blindfold simulation made sighted participants rate blind people as less capable — [NFB summary](https://nfb.org/node/7538); [APA summary](https://www.apa.org/education-career/k12/infusing-diversity/social-personality/research-summary-blindness-simulation-empathy)
  - A 2023 study found blindfolded users are not an adequate substitute for blind users in evaluation, because blind participants' orientation-and-mobility skills changed the outcomes — [Rauterberg et al. preprint, BIT 2023](https://rauterberg.employee.id.tue.nl/publications/BIT2023preprint.pdf)
  - Visually impaired adults say they should be involved in planning such activities — [Maher et al.](https://eprints.leedsbeckett.ac.uk/id/eprint/8953/1/StopFearingBlindnessPV-MAHER.pdf)
  - Tigwell's CHI '21 paper, "Nuanced perspectives toward disability simulations from digital designers, blind, low vision, and color blind people", is the canonical HCI citation, but its findings were not retrieved here — [cited in arXiv 2509.23434](https://arxiv.org/pdf/2509.23434)
- **CHI 2027:**
  - paper deadline Sept 10, 2026 (passed)
  - revise-and-resubmit deadline Dec 3, 2026
  - final notification Dec 17, 2026
  - conference May 10–14, 2027, Pittsburgh

  Source: [CHI 2027](https://chi2027.acm.org/)
- **Participant counts in comparable BLV smartphone-depth papers:**
  - NaviSense (iPhone LiDAR object finding) had a formative study and then an evaluation with 12 BLV participants — [arXiv 2509.18672](https://arxiv.org/pdf/2509.18672)
  - A CHI 2020 LBW on iPhone depth-sensor queue assistance tested with 6 blind users — [CHI'20 LBW preprint](https://wotipati.github.io/projects/CHI2020_LBW_Line/paper/CHI'20-LBW-Line_preprint.pdf)
  - The MobiQuitous 2021 iPhone-12-Pro-LiDAR corridor system left its user study to future work — [Corridor Walker preprint](https://wotipati.github.io/projects/other_papers/MobiQuitous2021_Corridor-Walker/MobiQuitous2021_Corridor-Walker_preprint.pdf)

### Inferences
- **A benchmark-only depth paper is weak at ASSETS.** The CFP allows "primarily technical" work, but reviewers will ask why BLV users were not involved. The realistic minimum is a formative study plus a small evaluation, as in NaviSense: about 6–12 BLV participants, ideally with co-design input.
- **The sighted Likert/hazard pilot should not be the main evidence at ASSETS.** Framed as sighted perception or blindfolded performance, it risks the "simulated blindness" criticism. It is at most a preliminary technical sanity check, and should be labelled clearly as such.
- **April 2027 is feasible only if IRB approval and BLV recruitment start roughly now** (Dec 2026 to Jan 2027).
- **The PDF accessibility work is a hard gate, not a nicety:** alt text, tagged PDF, reading order and table headers.
- **Alternatives:**
  - CHI 2027 is closed. CHI 2028 would likely have a September 2027 deadline (UNVERIFIED).
  - TACCESS is a journal with rolling submission (UNVERIFIED here; not fetched).
  - IMWUT historically has quarterly deadlines, around Feb 1, May 1, Aug 1 and Nov 1 (UNVERIFIED; not fetched). IMWUT would value on-device latency and power measurements plus a field study.

### Gaps
- No ASSETS 2027 CFP, dates or location were published or found.
- No official ASSETS reviewer rubric was found, and no 2024–2026 acceptance rates.
- TACCESS and IMWUT 2027 deadlines and criteria were not verified within the tool budget.
- The content of Tigwell's CHI '21 paper was not retrieved.

## 2. ICME 2027 (IEEE International Conference on Multimedia & Expo)

### Takeaway
The regular-paper deadline is **Dec 30, 2026**, about one month away. The limit is 6 pages including references, review is double-blind, and in-person presentation in Xiamen, China is mandatory. ICME is the fastest venue for a technical-only paper, but the timeline is extremely tight.

### Cited Findings
- **Key dates:**
  - regular and special-session paper deadline Dec 30, 2026
  - notification Mar 24, 2027
  - camera-ready and author registration May 10, 2027
  - conference July 13–17, 2027, Xiamen International Conference & Exhibition Center

  Source: [ICME 2027 CFP](https://2027.ieeeicme.org/authors/call-for-papers); [ICME 2027 home](https://2027.ieeeicme.org/)
- **Other proposal deadlines:** special sessions and workshops Nov 27, 2026; tutorials Dec 4; Grand Challenges Dec 18 — [ICME 2027 home](https://2027.ieeeicme.org/)
- **Rules:**
  - Papers are at most 6 pages "including all text, figures, and references". Demos are 2 pages.
  - Double-blind review ("Anonymous ICME Submission"). Optional anonymized supplementary ZIP of up to 20 MB, which reviewers are not required to read.
  - The rebuttal is 1 page, goes to Area Chairs, and may not add new experiments.
  - At least one author must present in person. A no-show can mean exclusion from IEEE Xplore.
  - The presenting author must register at a non-student rate.

  Source: [ICME 2027 Initial Author Instructions](https://2027.ieeeicme.org/authors/initial-author-instructions)
- **Topics:** the CFP lists "Multi-modal media computing, interaction and human-machine interaction" and AR/VR among its topics, but does not name accessibility explicitly. There is a Call for Demos — [ICME 2027 CFP](https://2027.ieeeicme.org/authors/call-for-papers)

### Inferences
- **ICME reviewers do not expect a BLV user study.** For an applied multimedia paper, the levers are:
  - strong quantitative comparisons
  - a clear efficiency story (params, FLOPs and ideally real phone latency)
  - a compelling application framing
- **The 6-page limit including references forces a tight ablation table.** Overflow goes to the supplementary ZIP.
- **Pick the primary subject area carefully.** Choose a vision/3D or human-machine interaction area, and check whether an accessibility- or edge-AI-themed special session appears (special-session proposals closed Nov 27, so the list should appear soon).
- **A 2-page ICME demo paper** could pair with an on-device app if one exists by the demo deadline (not checked).
- **Dual-submission conflict:** under ICME's no-overlap rule, the paper cannot be under review at ICME and at ASSETS or WACV at the same time. Notification on Mar 24, 2027 comes before an April ASSETS deadline, so a sequential plan is possible if the ICME paper is rejected. An ICME acceptance would, however, limit how much overlap an ASSETS paper can have.

### Gaps
- No official ICME acceptance rate was found for 2025 or 2026. The commonly cited figure of about 30% is not verified.
- The demo-track deadline was not retrieved.

## 3. WACV 2028 Applications Track

### Takeaway
WACV has three tracks, and the Applications track is judged on systems-level innovation, novelty of the domain and comparative assessment, not algorithmic novelty. That fits a deployment-oriented BLV depth paper well. WACV 2028 dates are not yet published. By analogy with 2027, expect Round 1 around late June 2027 and Round 2 around late August 2027 (UNVERIFIED). Round 1 outright acceptance is very low, around 6%; most papers are accepted after Round 2 revision.

### Cited Findings
- **WACV 2027 schedule** (the template for 2028): Round 1 enrollment closed June 19, 2026; Round 1 papers were due June 26, 2026; Round 1 decisions Aug 7, 2026; Round 2 papers due Aug 28, 2026; final decisions Oct 9, 2026. Papers enrolled for Round 1 are automatically enrolled for Round 2 — [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers) (via search summary; the direct fetch failed with connection refused)
- **Tracks and criteria:**
  - (A) Applications, (B) Algorithms, (C) Evaluations & Dataset
  - Applications papers are judged on "systems-level innovation, the novelty of the domain, and comparative assessment". Algorithms papers are judged on algorithmic novelty and quantified comparison.
  - Limit of 8 pages excluding references. Papers over length, not anonymized or not using the template are rejected without review.

  Source: [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers); [WACV 2027 Author Guidelines](https://wacv.thecvf.com/Conferences/2027/AuthorGuides); [WACV 2027 Reviewer Guidelines](https://wacv.thecvf.com/Conferences/2027/ReviewerGuidelines)
- **Acceptance statistics** (secondary sources):
  - WACV 2026 Round 1: 1,329 valid submissions; 85 accepted (6.4%), 507 rejected, 732 invited to Round 2 — [UNICT IPLab](https://iplab.dmi.unict.it/news/wacv-2026/); [KAIST AMI](https://ami.kaist.ac.kr/275fdae6-c854-80b1-8169-dff86cc4665e)
  - WACV 2025 Round 2: 1,809 valid submissions. Resubmissions: 440 accepted, 242 rejected (about 65% of resubmissions accepted). New Round 2 submissions: 303 accepted, 824 rejected (about 27%) — [KAIST AMI](https://ami.kaist.ac.kr/275fdae6-c854-80b1-8169-dff86cc4665e)
- WACV 2026 was held Mar 6–10, 2026 in Tucson, AZ — [WACV 2026 Dates](https://wacv.thecvf.com/Conferences/2026/Dates)

### Inferences
- **Submit in Round 1 even if the paper is not perfect.** Most good papers get "revise" in Round 1, and a revised resubmission was accepted about 65% of the time in 2025, versus about 27% for papers first submitted in Round 2. The revision window (about 3 weeks) is a chance to add phone latency or a small BLV pilot.
- **What Applications-track reviewers will expect:**
  - an end-to-end system
  - comparison against deployment alternatives (iPhone LiDAR/ARKit depth, Depth Anything / Metric3D small variants, UniDepth teacher)
  - real on-device numbers
- **Benchmarks alone fit the Algorithms track better**, and there 5M-param distillation novelty may be judged as incremental.

### Gaps
- WACV 2028 dates, location and the overall final acceptance rate were not published or found.
- No official per-track acceptance statistics were found.

## 4. Assistive CV workshops, 2026–2027

### Takeaway
There are two recurring assistive-CV workshop lines:
- **AVA at CVPR** (2023–2025): non-archival extended abstracts of up to 4 pages.
- **CV4A11y at ICCV 2025**: an archival 8-page full-paper track in ICCV workshop proceedings, plus 4-page abstracts.

Neither could be confirmed for CVPR 2026, CVPR 2027 or ECCV 2026. AVA is a low-cost visibility venue that does not block a later ASSETS or WACV submission. CV4A11y-style archival full papers would count as prior publication.

### Cited Findings
- **AVA:**
  - CVPR 2025 edition (prior editions at CVPR 2023 and 2024): extended abstracts of up to 4 pages in CVPR format, not anonymized, deadline 6/9/2025 by email.
  - Explicitly non-archival: accepted abstracts "will not be included in the printed proceedings". Previously published work is allowed.
  - Topics include wearable, smartphone-based and robotic assistance.
  - Organizers: Ohn-Bar, Gurari, Asakawa, Kacorri, Kitani, Mankoff.

  Source: [AVA workshop site](https://accessibility-cv.github.io/); [CVPR 2025 AVA](https://cvpr.thecvf.com/virtual/2025/workshop/32372)
- **CVPR 2026** listed "Vision for accessibility" as a workshop topic. Workshop proposals were due Nov 3, 2025, and the tentative workshop camera-ready was April 11, 2026. An AVA 2026 CFP was not found — [CVPR 2026 Call for Workshops](https://cvpr.thecvf.com/Conferences/2026/CallForWorkshops)
- **ICCV 2025 CV4A11y** ("Vision Foundation Models and Generative AI for Accessibility"):
  - Full papers of up to 8 pages, excluding references, published in ICCV workshop proceedings, plus extended abstracts of up to 4 pages. Submission via OpenReview.
  - Full-paper deadline June 30, 2025; camera-ready Aug 18. Workshop held Oct 20, 2025, Honolulu.
  - Topics include efficient foundation models for visual scene perception, and egocentric/wearable AI.
  - Organizers: Tian, Zhao, Froehlich, Li, Wu.

  Source: [CV4A11y ICCV 2025](https://cv4a11y.github.io/ICCV2025); [CVF proceedings](https://openaccess.thecvf.com/ICCV2025_workshops/CV4A11y); [Makeability Lab CFP](https://makeabilitylab.cs.washington.edu/news/cfp-iccv-workshop-on-genai-for-accessibility)

### Inferences
- **CV4A11y topics are a near-perfect match** ("efficient foundation models for visual scene perception"). If the series repeats at ICCV 2027 (likely full-paper deadline around June–July 2027, UNVERIFIED), it is a strong archival fallback.
- **The CVPR 2027 AVA workshop** (likely May–June 2027 abstract deadline, UNVERIFIED) is good for feedback and for meeting BLV-research groups, which helps with recruiting co-designers.

### Gaps
- No CVPR 2026 or CVPR 2027 AVA page was found.
- ECCV 2026 assistive workshop and ACVR status were not found within the tool budget.

## 5. Common rejection reasons for assistive-navigation CV papers

### Takeaway
No source was found that lists rejection reasons systematically. The CFP language and the evidence base point to these recurring weaknesses:
- no evaluation with representative BLV users (or blindfolded proxies used instead)
- inaccessible PDF (an automatic desk reject at ASSETS)
- no comparison against deployed depth sensors, and no real on-device metrics

### Cited Findings
- ASSETS asks for validation with representative users when possible. In 2019 it said technical work without such validation is unlikely to be accepted — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html); [ASSETS 2019](https://assets19.sigaccess.org/technical_papers.html)
- Inaccessible submissions are desk-rejected at ASSETS — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html)
- Blindfolded participants are not valid stand-ins for blind users — [BIT 2023 preprint](https://rauterberg.employee.id.tue.nl/publications/BIT2023preprint.pdf)
- WACV Applications papers are judged on "comparative assessment" and systems-level innovation — [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers)
- **Phone LiDAR and depth sensors are the established baseline** in this space:
  - LiDAR-based iPhone systems already exist in research: NaviSense, Corridor Walker, and a CHI 2020 LBW that used the iPhone 11 Pro's infrared depth sensor — [arXiv 2509.18672](https://arxiv.org/pdf/2509.18672); [Corridor Walker](https://wotipati.github.io/projects/other_papers/MobiQuitous2021_Corridor-Walker/MobiQuitous2021_Corridor-Walker_preprint.pdf); [CHI'20 LBW](https://wotipati.github.io/projects/CHI2020_LBW_Line/paper/CHI'20-LBW-Line_preprint.pdf)
  - Commercial apps such as White Cane and Obstacle Detector offer iPhone LiDAR distance alerts (marketing claims, not peer-reviewed) — [App Store](https://apps.apple.com/app/id6461118479); [AppleVis](https://www.applevis.com/apps/ios/navigation/obstacle-detector-professional)

### Inferences
Likely reviewer objections and the matching fixes:
- **"Why not just use iPhone LiDAR?"** Answer by showing:
  - reach on non-Pro and Android phones
  - range beyond LiDAR's roughly 5 m effective range (UNVERIFIED figure)
  - an empirical head-to-head on the same scenes
- **"Unclear user need / no formative input."** Cite BLV needs literature, or run a short formative interview study.
- **"Latency claimed, not measured on device."**
- **"Absolute-error metrics do not map to safety."** Add obstacle-level metrics: detection/miss rate within 1–3 m, warning lead time, and false-alarm rate.
- **"Requires intrinsics."** Show that the phone's own intrinsics (EXIF or ARKit/CameraX calibration) work in practice, and show robustness to intrinsics error.

### Gaps
- No reviewer-authored or chair-authored blog post on assistive-CV rejection patterns was found.
- These points are inferred from CFPs and prior systems.

## 6. Concrete additions that most improve odds (cross-venue)

### Takeaway
These are ranked by how much they help per unit of effort, and they are mostly inferred from the evidence above:
1. Real on-phone latency and energy numbers (all venues)
2. A head-to-head against iPhone LiDAR/ARKit depth on the same captured scenes (WACV, ASSETS, IMWUT)
3. A small IRB-approved BLV study, N≈6–12 (essential for ASSETS and CHI)
4. An open-source model, app and benchmark release (all venues)

### Cited Findings
- Comparable ASSETS/CHI-style BLV smartphone-depth systems were evaluated with 12 BLV participants after a formative study (NaviSense) or with 6 blind users (CHI LBW) — [arXiv 2509.18672](https://arxiv.org/pdf/2509.18672); [CHI'20 LBW](https://wotipati.github.io/projects/CHI2020_LBW_Line/paper/CHI'20-LBW-Line_preprint.pdf)
- BLV people want to be involved in designing activities that concern them — [Maher et al.](https://eprints.leedsbeckett.ac.uk/id/eprint/8953/1/StopFearingBlindnessPV-MAHER.pdf)
- ASSETS supplementary material and video figures are allowed but must be anonymized — [ASSETS 2026](https://assets26.sigaccess.org/technical_papers.html)
- ICME offers a 2-page Demo track — [ICME 2027 instructions](https://2027.ieeeicme.org/authors/initial-author-instructions)

### Inferences
- **Study design for ASSETS** (feasible in about 3–4 months):
  - **(a) Formative interviews** with about 5–8 BLV cane or guide-dog users: what distances and obstacles matter, and audio versus haptic output.
  - **(b) Lab obstacle course** with N≈8–12 BLV participants, within-subjects:
    - conditions: cane only; cane + app (our model); optionally cane + LiDAR-based app
    - measures: collisions, completion time, near-misses, NASA-TLX, SUS, and a semi-structured interview
  - **(c) Pay participants** and provide accessible consent materials.
  - **(d) Optionally, a BLV co-author or co-designer.**
  - Keep sighted or blindfolded data out of the user-experience claims.
- **Technical additions:**
  - A benchmark against iPhone LiDAR as "ground-truth-ish" plus a baseline, on 50–200 captured indoor and outdoor scenes.
  - Error stratified by distance bin (0–2 m and 2–5 m matter most for safety).
  - Robustness to intrinsics perturbation.
  - Latency on 2–3 phones (one mid-range Android) via CoreML / TFLite / NNAPI, reporting FPS, ms per frame, thermal throttling over 10 minutes, and battery draw.
- **Release:** weights, export scripts, a demo app and the evaluation harness. This is especially valued at WACV, and by ASSETS reviewers for reproducibility.
- **Suggested sequencing:**
  - (1) ICME 2027 (Dec 30, 2026) only if phone latency can be added within about 4 weeks. Otherwise skip it.
  - (2) In parallel, start the IRB and BLV study now.
  - (3) ASSETS 2027 (about April 2027, UNVERIFIED), with the BLV study, as the main target.
  - (4) WACV 2028 Round 1 (about late June 2027, UNVERIFIED), Applications track, as the alternative or fallback, which could be the technical-only version if the ICME and ASSETS paths both fail.
  - (5) The CVPR 2027 AVA non-archival abstract for visibility at any point.
  - Do not submit overlapping versions at the same time, because of ICME, WACV and ACM dual-submission rules.

### Gaps
- No empirical evidence was found that quantifies how much each addition raises acceptance probability. The ranking above is judgment based on CFP criteria and comparable papers.
