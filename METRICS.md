# Shared Metrics Reference

Everyone reports numbers using these definitions. If your result doesn't fit a
row below, ask before inventing a new metric — inconsistent definitions make
results incomparable.

## 1. Official final-system metrics (non-negotiable)

| Metric | Definition |
|---|---|
| Official score | `100 × (1 - mean(loss))` |
| Mean loss | Official bounded translation/rotation loss |
| SR@fine | Translation ≤ 0.5 m and rotation ≤ 5° |
| SR@coarse | Translation ≤ 2 m and rotation ≤ 10° |
| Score with submitted weights | Score using real hypothesis confidence weights (no fake oracle gains) |
| Time/scenario | Full online runtime |
| Peak RSS | Max memory of the full process group |

Report row: `Method | Score | Mean loss | SR@fine | SR@coarse | sec/scenario | peak RSS | workers`

## 2. Retrieval-stage metrics (Members 4, 5)

Retrieval only needs to keep the true region reachable by local BBS — not find
the exact pose.

```
Region Recall@K = fraction of scenarios where ground-truth XY lies within
                   the local-BBS search radius of at least one of the top-K
                   retrieved regions
```

Use the **actual local BBS search radius** (e.g. ±5 m), not an arbitrary number.

| Metric | Definition |
|---|---|
| Region Recall@1/3/5/10/25 | Does one retrieved region contain truth? |
| Yaw-mode Recall@K | Does a retrieved region have a yaw mode inside the local yaw window? |
| Fine-pose Oracle@K | After local BBS + ICP on all candidates, does *any* hit 0.5 m / 5°? |
| Best candidate loss | Min official loss among generated candidates (weights ignored) |
| Retrieval query time | Descriptor + NN search only, online |
| Index build time / RAM | Offline cost, reported separately |

**Fine-pose Oracle@K is the metric that matters.** Recall alone isn't enough.

## 3. BBS multi-hypothesis metrics (Member 3)

| Metric | Definition |
|---|---|
| Top-1 fine hit | Existing BBS result |
| Oracle@3/10/20 | Any NMS-separated candidate fine-correct after ICP? |
| Candidate diversity | Mean pairwise XY and yaw separation of surviving hypotheses |
| Duplicate rate | Fraction of candidates removed as near-duplicates |
| Ambiguous-scenario count | Top-2 modes close in score but far apart physically |
| Final weighted score | Official score using your chosen candidate weights |

A candidate set only counts if Oracle > top-1 fine hit rate.

## 4. Camera-reranker metrics (Member 3, phase 2)

Evaluate only on scenarios where BBS gives multiple distinct candidates.

| Metric | Definition |
|---|---|
| Oracle candidate available | Correct candidate exists pre-rerank |
| Top-1 selection accuracy | Camera picks the correct candidate |
| Rank improvement | Correct candidate's rank before vs. after |
| Rescue count | BBS top-1 wrong, camera fixes it |
| Reranker overhead | Extra sec/scenario |
| Final weighted-loss change | Does camera move the official score? |

Honest headline number: *"Of N scenarios where a fine-correct candidate
existed but wasn't ranked first, camera picked it in M."*

## 5. Profiling metrics (Member 2)

```
Stage                                 seconds   % of total
Map load / worker init
Map rasterization
Map FFT precomputation
Scan loading
Per-yaw point rotation
Per-yaw scan rasterization
Per-yaw query FFT/IFFT/correlation
Peak extraction / NMS
Local map crop
ICP refinement
Submission / other overhead
```

Run each config 3x, report **median**. Sweep: `workers = 1, 2, 4`; cold start
vs warm; one scenario vs full dev set. Record **process-group** memory, not
just the parent Python process.

## 6. Decision gates

**Retrieval → main pipeline only if:**
- Region Recall@25 = 40/40 on dev
- Yaw-mode Recall@25 ≈ perfect
- Fine-pose Oracle@25 ≥ global BBS fine hit rate
- (retrieval + M×local-BBS time) < global BBS time

Otherwise: stays a report ablation, not the submission path.

**Multi-hypothesis BBS worth continuing only if:**
- Oracle@K > BBS top-1 fine hit
- candidates are genuinely spatially/yaw separated

**Camera reranking worth continuing only if:**
- it improves rank/selection when a correct candidate exists
- final weighted score improves or rescues failures

**Optimization worth merging only if:**
- preserves BBS score / fine hit rate
- measurably improves runtime, RAM, or scalability

## 7. Per-scenario CSV schema

Every run writes one row per scenario using this exact header (see
`metrics_writer.py` for the helper that does this for you):

```
scenario_id,gt_x,gt_y,gt_yaw,
final_translation_error,final_rotation_error,final_loss,
fine_success,coarse_success,
region_recall_at_1,region_recall_at_3,region_recall_at_10,region_recall_at_25,
yaw_recall_at_10,
fine_oracle_at_3,fine_oracle_at_10,fine_oracle_at_25,
num_regions,num_yaw_modes,num_refined_hypotheses,
retrieval_sec,local_bbs_sec,icp_sec,camera_sec,total_sec,
peak_rss_mb,
method,git_commit,workers,notes
```

`method`, `git_commit`, `workers`, `notes` are appended to the original spec
so Member 6 can filter/aggregate without a separate join.
