# DeepSeek — How to Solve the Problem

This file captures the full "how would you solve this" prompt and my solution
analysis, so the reasoning survives into the next session.

---

## The Question (verbatim prompt)

You are a senior robotics researcher and competition engineer.

You are being given a localization problem from the Eternal.ag GLoc Challenge.

Your task is NOT to implement the first obvious solution.

Your task is to deeply analyze the problem, identify every fundamental bottleneck, understand why existing approaches succeed or fail, and then DESIGN YOUR OWN solution that maximizes the official competition score under the actual hardware and deployment constraints.

You are free to use classical robotics, point-cloud processing, computer vision, retrieval, optimization, machine learning, multimodal fusion, synthetic data, or any combination of them.

Do not assume that a neural network is better.
Do not assume that ICP is better.
Do not assume that the provided baseline should be replaced.
Do not assume that our proposed ideas are correct.

Think from first principles.

### 1. PROBLEM DEFINITION

The robot wakes up somewhere inside a large warehouse.

It has:
- ONE LiDAR scan
- ONE forward-facing camera image
- Camera intrinsics
- LiDAR-camera calibration
- A previously constructed 3D map of the building

It has:
- NO GPS
- NO initial pose estimate
- NO odometry
- NO previously known localization
- NO manual intervention

The task is to estimate the robot's full 6-DoF pose in the prior map.

The system may output up to THREE candidate poses per scenario, with confidence weights.

The prior map is available to the system.

The development set has ground truth.

The hidden test set is larger and randomized.

The solution must generalize.

### 2. OFFICIAL EVALUATION

The official loss is:

```
L = 0.7 * min(e_translation / 2.0, 1)
  + 0.3 * min(e_rotation / 20 degrees, 1)
```

Overall:

```
Score = 100 * (1 - mean(L))
```

A prediction is considered close when:
- translation error <= 0.5 m
- rotation error <= 5 degrees

Translation therefore matters significantly more than rotation.

Do not optimize an arbitrary metric such as ICP RMSE, descriptor similarity, image similarity, or top-1 retrieval accuracy unless you demonstrate that improving it improves the official competition score.

The actual objective is the official localization loss.

### 3. OFFICIAL COMPUTATIONAL CONSTRAINTS

The solution must:
- run on CPU only
- run inside the provided Docker environment
- have NO internet access during scoring
- require NO manual input
- process every scenario automatically

Pretrained feature extractors are allowed up to 200 MB, provided they can run offline.

Synthetic LiDAR scans rendered from the prior map are explicitly allowed.

The solution is also evaluated on: runtime, memory consumption, scalability, code quality, robustness.

Computational efficiency is not merely a tie-breaker.

### 4. HARDWARE ASSUMPTION

For engineering purposes, assume the final system will run on a relatively weak consumer CPU approximately equivalent to:
- Intel Core i3 / i5 class CPU
- no dedicated GPU
- ordinary laptop/desktop RAM
- no cloud compute
- no internet
- no accelerator

Do NOT design a system that is only practical on RTX GPUs, Jetson AGX-class hardware, workstation CPUs, massive RAM, or multi-core server machines.

If a method requires substantial computation, quantify it.

The final architecture should be realistic for an i3/i5-class CPU.

### 5. EXISTING BASELINE — CRITICAL CONTEXT

The provided BL-BBS multi-slice correlative search baseline achieves approximately:

| metric | value |
|---|---|
| Score | 97.74 |
| Hit rate | 0.975 |
| Runtime | 2.65 sec/scenario |

Other provided baselines perform substantially worse:
- BL-GA: Score 27.96, Hit rate 0.125, Runtime 10.27 sec/scenario
- BL-Retrieval-GICP: Score 7.63, Hit rate 0.000, Runtime 23.27 sec/scenario
- Random reference-floor guess: Score 1.64

This means the problem is NOT simply "How do we get localization working?" — Localization already works extremely well.

The real research problem is: HOW DO WE IMPROVE UPON AN ALREADY 97.74-SCORE SYSTEM WITHOUT DESTROYING ITS SPEED, ROBUSTNESS, OR GENERALIZATION?

Treat BL-BBS as a very strong reference point. Do not automatically replace it.

### 6. FIRST PRINCIPLE: UNDERSTAND WHY BBS WORKS

Before designing an alternative system, investigate:
- Why does multi-slice correlative search achieve 97.74?
- What information in the LiDAR scan is making it successful?
- What spatial resolution does it effectively search?
- What ambiguities remain?
- What types of scenes does it fail on?
- Is the remaining error caused by: global ambiguity, discretization, insufficient vertical information, poor orientation resolution, map representation, partial observations, registration, repetitive geometry, sensor noise, occlusion, candidate ranking, coordinate transformation, search resolution, insufficient map coverage?

Do not improve the system blindly. Find the actual bottleneck.

### 7. CENTRAL ENVIRONMENTAL DIFFICULTY

The environment is intentionally repetitive. At rack height, many locations can look almost identical to LiDAR.

However, other information may differ: ceiling, signs, posters, floor markings, structural elements, upper geometry, visual appearance.

The challenge explicitly emphasizes the complementary nature of LiDAR and vision.

Therefore investigate: WHAT INFORMATION IS PRESENT IN THE CAMERA THAT IS NOT PRESENT IN THE LIDAR? And CAN THAT INFORMATION ACTUALLY BE EXPLOITED RELIABLY UNDER CPU-ONLY CONSTRAINTS?

Do not add vision merely because the problem statement mentions vision.

### 8. BOTTLENECK #1 — GLOBAL SEARCH

The robot has no initial pose. This is a GLOBAL localization problem.

Investigate: what dimensions actually need global search, what can be estimated from sensor physics, what can be discretized, eliminated, or refined locally, and whether the warehouse structure allows dimensionality reduction.

Ask: CAN WE REDUCE THE EFFECTIVE SEARCH SPACE BEFORE EXPENSIVE COMPUTATION?

### 9. BOTTLENECK #2 — REPETITIVE GEOMETRY

The major failure mode may be that multiple map locations produce nearly identical LiDAR observations.

Investigate: how many genuinely ambiguous locations exist, how far apart they are, whether they differ in height/ceiling/orientation, whether camera observations distinguish them.

Do not assume ambiguity is purely an ICP problem. Treat it as an INFORMATION problem.

### 10. BOTTLENECK #3 — LiDAR REPRESENTATION

A raw point cloud may contain more information than a cheap descriptor. But comparing raw point clouds globally is expensive.

Investigate: BEV, polar projections, height maps, occupancy grids, range images, vertical profiles, multi-height representations, local geometric signatures, learned embeddings, combinations.

Determine: WHICH INFORMATION IS MOST DISCRIMINATIVE PER BYTE AND PER CPU CYCLE?

### 11. BOTTLENECK #4 — DATABASE SIZE

Synthetic LiDAR rendering is allowed. However dense sampling of position × orientation × height could produce an enormous database.

Investigate map dimensions, required spatial/angular resolution, descriptor size, database size, preprocessing time, lookup time. Determine whether dense/hierarchical/compressed/coarse-to-fine/procedural storage is most appropriate.

### 12. BOTTLENECK #5 — RETRIEVAL VS REGISTRATION

There is a fundamental distinction between GLOBAL RETRIEVAL and LOCAL POSE REFINEMENT. A registration algorithm can produce a very good alignment to the WRONG repetitive location.

Investigate whether registration should happen before or after retrieval, how many candidates should be refined, what geometric metric, whether ICP is even necessary, how registration failure should be detected.

Do not let a low local registration residual automatically imply correct global localization.

### 13. BOTTLENECK #6 — 6-DoF

The task requires full 6-DoF. However, warehouse robots may have structural constraints.

Investigate whether the data allows us to infer that roll/pitch are constrained, height lies in a narrow range, yaw is more important.

Do not assume constraints unless supported by actual data. Determine which pose dimensions can safely be reduced.

### 14. BOTTLENECK #7 — CAMERA COMPUTATION

Vision can potentially solve LiDAR ambiguity. But CPU-only inference is expensive.

Investigate classical vision, line detection, vanishing points, image gradients, structural geometry, local descriptors, lightweight CNN embeddings, feature matching, map-to-image projection, synthetic rendering, hybrid approaches.

For every vision method ask: what information, how expensive, is it robust, does it improve the official score, is it worth its CPU cost.

### 15. BOTTLENECK #8 — LIDAR/CAMERA FUSION

Investigate fusion strategies: early fusion, candidate-level fusion, late score fusion, geometric consistency, camera-conditioned retrieval, cross-modal embeddings, map-to-camera rendering, probabilistic fusion.

Ask: AT WHAT STAGE SHOULD THE SECOND SENSOR BE INTRODUCED?

A particularly important question is whether the camera should process EVERY POSSIBLE MAP LOCATION or only A SMALL SET OF LiDAR CANDIDATES.

### 16. BOTTLENECK #9 — VISUAL MAP INFORMATION

The prior map is 3D. The camera observes RGB. Investigate how visual evidence can be obtained from the map (geometry, rendered views, projected LiDAR, synthetic images, geometric image predictions, visual landmarks, structural projections).

Do not assume RGB textures exist in the map if they do not. Do not invent unavailable information.

### 17. BOTTLENECK #10 — CANDIDATE MANAGEMENT

The system can output up to THREE candidate poses. Investigate when ambiguity should be preserved, how candidate confidence should be estimated, how diversity enforced, whether top-3 improves score.

Do not simply return top 3 numerical scores. Think probabilistically: WHAT DOES THE SYSTEM ACTUALLY BELIEVE ABOUT THE POSE?

### 18. BOTTLENECK #11 — CONFIDENCE CALIBRATION

Investigate whether confidence should be based on retrieval margin, candidate separation, multimodal agreement, registration residual, uncertainty estimation, empirical calibration.

Avoid overfitting confidence to the 40 development scenarios. Confidence should represent genuine uncertainty.

### 19. BOTTLENECK #12 — MAP SCALE

The system should scale to substantially larger maps. Investigate asymptotic complexity (offline, online, memory). Explain what happens if the map becomes 2x/10x/100x larger.

A method that compares against every possible pose may fail this requirement even if fast on the dev set.

### 20. BOTTLENECK #13 — MEMORY

Investigate raw point cloud storage, synthetic scan storage, descriptor storage, feature storage, image model size, indexes, caching. Prefer compact representations. Quantify memory usage.

### 21. BOTTLENECK #14 — PREPROCESSING

The challenge allows offline preprocessing. Ask WHAT CAN BE COMPUTED ONCE FROM THE MAP? Move expensive deterministic computation offline whenever possible.

### 22. BOTTLENECK #15 — DEVELOPMENT SET OVERFITTING

There are only 40 development scenarios. The hidden test set is larger and randomized. Scenario IDs shuffled. Ground truth unavailable on hidden data.

Avoid scenario lookup tables, memorized poses, scenario-specific heuristics, thresholds tuned to individual scenarios. Any learned component must generalize.

### 23. BOTTLENECK #16 — SENSOR CALIBRATION

Explicitly reason about map frame, robot frame, LiDAR frame, camera frame, extrinsic/intrinsic calibration, transform direction, handedness, rotation convention. Determine how calibration should be validated.

### 24. BOTTLENECK #17 — ROBUSTNESS

Investigate robustness to partial observations, occlusion, sparse points, noise, missing returns, lighting variation, appearance variation, repetitive geometry, small calibration errors, viewpoint differences, discretization, map imperfections.

### 25. BOTTLENECK #18 — RUNTIME

The baseline is approximately 2.65 sec/scenario on the competition environment. Assume i3/i5-class CPU. Establish a realistic runtime budget (milliseconds per stage). Prefer staying in the same regime unless a significant score improvement justifies cost.

### 26. IMPORTANT RESEARCH QUESTION: WHAT ACTUALLY CAUSES THE REMAINING 2.5% FAILURES?

This is the single most important question. Use the development ground truth to investigate, for every BL-BBS failure: predicted pose, true pose, distance apart, geometric similarity, whether correct location was among top-k, whether camera could distinguish, whether the problem was translation/rotation/registration/retrieval/ambiguity. Build an actual failure taxonomy.

### 27. DO NOT OPTIMIZE THE WRONG THING

Traps include: improving ICP residual but not localization, improving descriptor similarity but not pose accuracy, increasing top-k while exploding runtime, adding a CNN that barely helps, overfitting dev, making elegant-but-impractical systems, replacing 97.74 with a worse method, optimizing average runtime while allowing catastrophic worst-case.

Always return to: OFFICIAL SCORE + CPU RUNTIME + MEMORY + GENERALIZATION.

### 28. DESIGN SPACE

You are explicitly allowed to explore: classical geometry (correlative matching, scan matching, ICP, GICP, NDT, geometric descriptors, occupancy representations), search (hierarchical, coarse-to-fine, spatial indexing, approximate NN, branch-and-bound, candidate pruning), vision (classical CV, image descriptors, lightweight pretrained models, feature matching, structural analysis, vanishing points), multimodal (LiDAR+image retrieval, candidate reranking, geometric projection, cross-modal descriptors, probabilistic fusion), learning (lightweight learned descriptors, metric learning, candidate scoring, uncertainty estimation), synthetic data (rendered LiDAR, rendered map views, synthetic perturbations, offline augmentation).

You are NOT required to use all of these. Select only what survives empirical evaluation.

### 29. DESIGN PRINCIPLE: INFORMATION PER CPU CYCLE

For every proposed component calculate conceptually: information gained / computational cost. Prefer methods that provide substantial localization information cheaply.

### 30. DESIGN PRINCIPLE: HIERARCHICAL COMPUTATION

Avoid spending expensive computation on easy cases. Think CHEAP (eliminate impossible) → MODERATE (distinguish plausible) → EXPENSIVE (resolve ambiguity) → VERY EXPENSIVE (refine final few).

### 31. DESIGN PRINCIPLE: FAIL GRACEFULLY

If the system cannot confidently determine one location, preserve meaningful alternatives rather than hallucinating certainty. Up to three candidate poses are permitted.

### 32. DESIGN PRINCIPLE: USE THE MAP AS KNOWLEDGE

Ask what structural information can be extracted from the map: corridors, walls, racks, ceilings, vertical structures, distinctive regions, repeated motifs, spatial relationships. The map is the robot's world model.

### 33. REQUIRED RESEARCH PROCESS

PHASE 1 — Understand. PHASE 2 — Diagnose. PHASE 3 — Generate hypotheses. PHASE 4 — Theoretical filtering. PHASE 5 — Prototype. PHASE 6 — Ablation. PHASE 7 — Optimize. PHASE 8 — Generalization. PHASE 9 — Final system.

### 34. REQUIRED COMPARISON

For every serious candidate architecture provide: Architecture, Accuracy, Official Score, Hit Rate, Translation Error, Rotation Error, Runtime, Peak Memory, Complexity, Failure Modes.

Compare against BL-BBS: 97.74 score, 97.5% hit rate, 2.65 sec/scenario.

### 35. REQUIRED ABLATION STUDY

Determine: LiDAR only, camera only, LiDAR+camera, without registration, without visual reranking, without multi-scale search, without the learned component, fewer/more candidates, different database resolutions, different runtime budgets. The goal is to understand WHICH COMPONENT ACTUALLY MATTERS.

### 36. REQUIRED FINAL RESEARCH OUTPUT

Before implementing the final system, produce a proposed architecture with: problem diagnosis, dominant bottlenecks, why the baseline succeeds, why it fails, proposed solution, alternatives considered, why proposed is preferable, expected complexity/memory/runtime, generalization strategy, failure handling, experimental plan.

### 37. CRITICAL FREEDOM

You are NOT being instructed to use BBS, ICP, GICP, CNNs, image embeddings, synthetic images, BEV, polar histograms, top-k retrieval, or candidate reranking. These are possibilities, not requirements. If you discover a fundamentally better formulation, use it.

### 38. FINAL OBJECTIVE

Design the BEST PRACTICAL LOCALIZATION SYSTEM under: maximize official score, subject to CPU-only, i3/i5-class hardware, reasonable memory, offline execution, no manual intervention, scalability, robustness, hidden-test generalization.

The existing BL-BBS baseline scoring 97.74 should be treated as the minimum serious benchmark. The target is: "find the information bottleneck responsible for the remaining localization failures and exploit it as efficiently as possible."

Think deeply before choosing an architecture. You are the researcher. We want you to discover the solution, not merely implement the ideas suggested in this prompt.

---

## My Solution (final, after user's four constraints)

**Constraints given:** (1) Track A only; (2) cannot compromise on speed — maintain accuracy while REDUCING compute; (3) don't build yet, ponder; (4) a scalable version is wanted in the solution.

### 1. What the 2.65 s is actually spent on

Per scenario, `bl_bbs` does:

| stage | work | notes |
|---|---|---|
| Rasterize map → 5 bands | 8.8M pts × 5 = 45M ops | **recomputed every scenario** (breakthrough #1) |
| 5 map FFTs | 5 × O(676k·log) | **recomputed every scenario** |
| Yaw loop | **120 yaws × 5 bands × (query FFT + IFFT)** | the real cost, ~80% of runtime |
| ICP | 1 crop + `estimate_normals` on a 5 m crop | normals already baked into the map, wasted |

Two things leap out: (a) the map rasterization + FFT is loop-invariant and thrown away, and (b) the yaw loop is 600 FFT-pairs where most of the work is redundant. Both are cuttable with zero accuracy change.

### 2. Core insight: the alias offset (110 m) exceeds the LiDAR range (70 m)

The two bays in `000014` are 110.2 m apart; the LiDAR sees only 70 m. So the two candidate poses observe nearly disjoint 70-m-radius neighborhoods. The information that distinguishes them is absolutely present in the map — it's just not captured by a 0.25 m / 3° 2D BEV that unions heights and drops normals. This is not an information problem; it's a representation-resolution problem.

Corollary: the camera is not the primary disambiguator. The map is textureless, so camera→map matching is limited to structural edge agreement, and the two bays are structurally identical. (`bl_vpr_rerank` "ties" `bl_bbs` only because it was handed one hypothesis — zero dev evidence the camera helps.) The camera is a cheap tiebreaker of last resort, not a core signal.

### 3. The architecture (three orthogonal pieces)

**A. Free compute cut — maintain accuracy, reduce compute (~30–40%)**
- Hoist map rasterization + map FFT out of the per-scenario loop (removes ~110M redundant ops/scenario).
- Merge redundant bands (bands 2 & 3 are bit-identical; floor band demeans to exactly zero) → ~2.5 distinct bands → ~40% fewer FFTs, zero accuracy change (measure-and-confirm).
- Use the map's baked-in normals (PCD ships `normal_x/y/z`) instead of recomputing on a 5 m crop inside ICP.

**B. Algorithmic compute cut — the yaw loop is the target**
Replace brute-force 120 yaws with coarse-to-fine:
1. Coarse exhaustive stage: 1 m grid, ~12° yaw, ~30 yaws (~80× cheaper), still dense — not sampling.
2. Keep top-M distinct peaks (M ≈ 20, separated by >1 rack pitch).
3. Fine local refinement (0.25 m, 3°) only around each survivor, then ICP.

This is the principled distinction from `bl_ga`/`bl_retrieval_gicp`: those sample poses or summarize descriptors; a dense coarse grid + local refinement still covers the space. The one risk to validate: whether the ceiling's disambiguating structure survives 1 m / 12°.

**C. Scalable core — branch-and-bound over a multi-resolution pyramid**
FFT is O(area·log area); a 100× map is ~660× cost. Coarse-to-fine is O(area). The genuinely sub-linear, guarantee-preserving method is Cartographer-style branch-and-bound: precompute a multi-resolution pyramid of demeaned height-band occupancy grids offline; online BnB over (x,y,yaw) with admissible score-upper-bounds returns the same global optimum as exhaustive search while visiting ~1% of cells.

**D. Accuracy on top of the search — top-K + fine-3D disambiguation + hedging**
Important: both FFT and BnB return the global argmax, so both would also fail `000014`. The alias fix is orthogonal:
1. Extract top-K distinct peaks (K=3–5) instead of argmax — free.
2. Disambiguate with a fine, 3D, discriminative score: normal-aware GICP and/or fine-resolution ceiling-only re-match (0.05 m) at those K poses only — O(K), map-size independent.
3. Hedge. If top-2 remain near-tied, emit both with margin-derived weights. A 50/50 hedge turns `000014`'s loss 0.70 → 0.35 (+0.87 score) without solving the alias.

### 4. Complexity / runtime / memory

| stage | time | memory |
|---|---|---|
| Offline (pyramid + grids) | O(A · levels · bands), once | O(A) grid bytes (~20 MB) + raw map |
| Online global search (BnB) | ~sub-linear in A (worst O(A)) | O(pyramid) |
| Top-K extraction | free | — |
| Disambiguation | O(K) | O(scan) |
| Output | O(K) | — |

Raw map 216 MB float64 → 108 MB float32 or downsampled. Single-worker RSS ≈ 1.1 GB → lower with grid cache. Runtime target ~0.5–1.0 s/scenario.

### 5. Measurements that decide everything (before any build)

1. `000014` top-K recall: rank/margin of the true pose in the correlation surface (decides if top-K alone fixes the alias).
2. Coarse-resolution recall: does 1 m/12° keep the true pose in top-M across all 40?
3. Fine-3D disambiguation: does normal-aware GICP / fine-ceiling separate the two bays?
4. Camera marginal value: does edge agreement differ between the bays at all?
5. Near-tie prevalence: how often is top-2 margin < 5% (calibrates the hedge trigger)?

### 6. Recommended final shape

> Offline: multi-resolution demeaned height-band occupancy pyramid (bands merged, normals indexed). Online: coarse-to-fine exhaustive (FFT at small scale, BnB when maps grow) → top-K distinct peaks → fine-3D (normal-aware GICP + fine ceiling) disambiguation → margin-based hedge. Camera only as a cheap top-K tiebreaker, cuttable.

### Earlier diagnosis (key numbers)

- Loss decomposition: total loss 0.904 over 40 scenarios; `000014` = 0.70 of it; the other 39 average ~0.0052 each (~1.5 cm). **77% of remaining loss is one alias miss.**
- The GT is pure SE(2) + z=1.0 m (verified in `scenarios/dev/gt/A.txt`) — the baseline's SE(2) assumption is validated by data, not guessed.
- Map: 8,803,272 points, 161.24 × 98.42 × 12.25 m, ships WITH normals.
- `bl_bbs` dips to 90.99 on tier T2 → alias risk is real beyond `000014`.
