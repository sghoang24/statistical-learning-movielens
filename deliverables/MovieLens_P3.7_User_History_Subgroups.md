# MovieLens 25M P3.7 User-History Subgroups (2018–2019 Final Test)

**Status** — **Exploratory description**, ready for teammate review. No interval or significance test was computed for any subgroup. These results do not change the frozen comparator (MF), the hybrid weight (0.2), the 0.01 margin or the P3.8 interval. No model was fitted or scored.

## Group definitions

- **Grouping variable:** each user's number of ratings **before 1 January 2017 UTC**, across all movies. Only this count defines the groups.
- **2017 ratings are not counted,** although the final-test models were trained on them. A group therefore describes earlier history, not all the history available when recommendations were made.
- **Cutoffs:** 5, 10 and 20, with 1+ being the full cohort. They are the sensitivity cutoffs prespecified in Phase 1 (P1.2, P1.5 and the project plan). **They are not recorded in the frozen P3.3 draft,** the P3.3 memo or the final-test run record.
- **"At least" groups (1+, 5+, 10+, 20+) are nested and overlap.** Every 20+ user is also in 10+, 5+ and 1+. Their results are not independent, and their user counts must not be added.
- **"Below" groups are nested too:** below 5 is inside below 10, which is inside below 20. Each is the complement of the matching "at least" group.
- **Disjoint bands (1–4, 5–9, 10–19, 20+)** are an additional view. Each of the 4,535 users is in exactly one.
- **Cohort:** the same 4,535 evaluated users as P3.9, each with at least one rating before 2017 and at least one eligible positive in 2018–2019. Their pre-2017 counts range from 1 to 14,790, with a median of 295.

**Sample sizes are very unequal.** 4,349 users (95.90%) have at least 20 ratings. Only 186 have fewer than 20, and the 1–4 and 5–9 bands have **28 users each**.

All values are means over the users in the group. Differences are **paired, hybrid − MF**: calculated for each user and then averaged. Recall@10 uses the same lists and positives as NDCG@10.

## Nested groups (overlapping)

| Group | Users | Share | NDCG@10 hybrid | NDCG@10 MF | NDCG difference | Recall@10 hybrid | Recall@10 MF | Recall difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1+ (full cohort) | 4,535 | 100.00% | 0.108048 | 0.105121 | +0.002926 | 0.045301 | 0.042667 | +0.002635 |
| 5+ | 4,507 | 99.38% | 0.107816 | 0.104896 | +0.002920 | 0.045332 | 0.042714 | +0.002619 |
| 10+ | 4,479 | 98.77% | 0.107510 | 0.104556 | +0.002955 | 0.045294 | 0.042651 | +0.002643 |
| 20+ | 4,349 | 95.90% | 0.105648 | 0.102448 | +0.003200 | 0.045042 | 0.042280 | +0.002762 |

## Users below each cutoff (nested complements)

| Group | Users | Share | NDCG@10 hybrid | NDCG@10 MF | NDCG difference | Recall@10 hybrid | Recall@10 MF | Recall difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Below 5 (1–4) | 28 | 0.62% | 0.145380 | 0.141485 | +0.003895 | 0.040291 | 0.035092 | +0.005199 |
| Below 10 (1–9) | 56 | 1.23% | 0.151038 | 0.150376 | +0.000663 | 0.045883 | 0.043919 | +0.001964 |
| Below 20 (1–19) | 186 | 4.10% | 0.164160 | 0.167640 | −0.003480 | 0.051357 | 0.051702 | −0.000345 |

## Disjoint bands (additional descriptive view)

| Band | Users | Share | NDCG@10 hybrid | NDCG@10 MF | NDCG difference | Recall@10 hybrid | Recall@10 MF | Recall difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 28 | 0.62% | 0.145380 | 0.141485 | +0.003895 | 0.040291 | 0.035092 | +0.005199 |
| 5–9 | 28 | 0.62% | 0.156696 | 0.159266 | −0.002570 | 0.051475 | 0.052746 | −0.001271 |
| 10–19 | 130 | 2.87% | 0.169813 | 0.175077 | −0.005264 | 0.053715 | 0.055055 | −0.001340 |
| 20+ | 4,349 | 95.90% | 0.105648 | 0.102448 | +0.003200 | 0.045042 | 0.042280 | +0.002762 |

**Users by direction of the NDCG@10 difference**

| Band | Hybrid higher | Hybrid lower | Equal |
|---|---:|---:|---:|
| 1–4 | 8 | 7 | 13 |
| 5–9 | 5 | 7 | 16 |
| 10–19 | 25 | 29 | 76 |
| 20+ | 923 | 796 | 2,630 |

## Description

- **Nested groups:** the hybrid's mean is above MF's on both NDCG@10 and Recall@10 in all four. They are close to the full cohort because they contain at least 95.90% of it.
- **Bands:** the mean difference is positive for 20+ and 1–4, and negative for 5–9 and 10–19, on both measures.
- **Small bands:** their direction rests on few users with any NDCG@10 difference: 15 of 28 in 1–4, 12 of 28 in 5–9 and 54 of 130 in 10–19.
- **Levels:** both models have higher mean NDCG@10 in each band below 20 than in 20+. This analysis did not examine why. NDCG@10 levels across groups are not a like-for-like measure of model quality, since the groups can differ in their positives and candidates.

**How to read this.** These patterns are exploratory. No uncertainty was estimated, and several overlapping groups and two measures were looked at. **The changes in sign are not evidence that the hybrid helps or harms users with a given amount of history,** and the pattern across bands is not a demonstrated trend. They are not a basis for history-dependent weights, a different comparator or any other change. Testing such an effect would need a separately specified analysis on data not used to suggest it.

## Limitations

- Three of the four bands have 130 users or fewer, and two have only 28.
- All users have at least one rating before 2017; users with no earlier history are not covered.
- The groups reflect pre-2017 activity only, not 2017 activity, rating behaviour in the test period or other user characteristics.
- Offline observed-positive measures only, for one cohort and period.
- Only NDCG@10 and Recall@10 are reported. P1.5 also describes aggregating the saved lists over these subsets; subgroup coverage and less-popular exposure were not calculated here.

## Checks

- **Inputs:** all 12 saved final-test hashes match. `run_record.json` has no saved hash of its own, so the script requires the SHA-256 recorded in the P3.9 and P3.8 results.
- **Accounting:** counts and scores are joined by `userId`. All 4,535 users appear once, and they are the same set as in `test_positives.csv`. The bands total 4,535, each "at least" group plus its "below" group totals 4,535, and the user-weighted band means rebuild every full-cohort mean within 1e-12.
- **Full cohort versus P3.9:** NDCG@10, Recall@10 and both paired differences match `summary_metrics.csv`; the largest gap is 1.7 × 10⁻¹⁸. The NDCG difference is the P3.8 observed mean, +0.002926.
- **Synthetic check:** users at 4/5, 9/10 and 19/20 fall on the correct side under shuffled row order; incomplete or duplicated joins and groups that do not add up are rejected.
- **Repeatability:** a rerun produced byte-identical outputs, and earlier outputs and documents were unchanged. A separate recount matched every group size and paired difference.
- **Not rechecked:** the saved pre-2017 rating counts were not recalculated from rating history.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_history_subgroups      # synthetic check
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_history_subgroups    # table and checks
```

- `outputs/phase3_history_subgroups.csv` — one row per group, with its view, count limits, sample size, means, paired differences and direction counts.
- `outputs/phase3_history_subgroups_checks.json` — full-cohort reproduction gaps, threshold source, input hashes and library versions.

Inputs come only from `outputs/final_test/`.
