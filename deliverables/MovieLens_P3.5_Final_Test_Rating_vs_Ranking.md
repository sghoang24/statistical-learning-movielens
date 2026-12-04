# MovieLens 25M P3.5 Rating Error and Ranking — 2018–2019 Final Test

**Status** — Descriptive diagnostic on the completed P3.9 run, ready for teammate review. It does not change the frozen comparator (MF), the hybrid weight (0.2), the 0.01 margin or the P3.8 interval. The integrated conclusion is left to P3.10. No prediction was regenerated and no model was loaded. The 2017 analysis (`MovieLens_P3.5_Rating_vs_Ranking.md`) is separate and unchanged.

## Cohort and method

- **Users:** the 4,535 evaluated test users.
- **Rating pairs:** the 261,708 saved observed 2018–2019 ratings by those users on catalogue movies not rated before 2018. All rating values are included; 106,137 are 3 or below.
- **Same pairs for every method:** each row of `rating_pairs.csv.gz` is one distinct user–movie pair with a finite prediction in [0.5, 5] for all four rating methods. RMSE and MAE are therefore calculated on exactly the same set.
- **Predictions:** as saved by P3.9: clipped once to [0.5, 5], with the hybrid's raw scores blended first.
- **Item-CF includes the fallback.** Item-CF itself scored 95,243 of the pairs (36.39%); the bias fallback filled 166,465 (63.61%).
- **NDCG@10:** saved means over the 4,535 users. It ranks every eligible catalogue movie, not only the rated pairs.
- **Tuned bias** is the λ = 320/320 baseline, not the λ = 10/10 fallback.

## Results

Rank 1 is best (lowest error or highest NDCG@10), **among the four rating methods**.

| Method | RMSE (rank) | MAE (rank) | NDCG@10 (rank) |
|---|---:|---:|---:|
| Hybrid (w = 0.2) | 0.799564 (1) | 0.588781 (1) | 0.108048 (1) |
| Matrix factorization | 0.801074 (2) | 0.590487 (2) | 0.105121 (2) |
| Item-CF | 0.883740 (4) | 0.652012 (4) | 0.059850 (3) |
| Tuned bias | 0.873896 (3) | 0.650122 (3) | 0.059683 (4) |
| Popularity | Not applicable | Not applicable | 0.083881 |

Popularity produces rating counts, not star predictions, so it has no RMSE or MAE. Among all five methods it would be third on NDCG@10, above Item-CF and tuned bias.

## Where the orderings agree and differ

| Order, best first | |
|---|---|
| RMSE | Hybrid, MF, tuned bias, Item-CF |
| MAE | Hybrid, MF, tuned bias, Item-CF |
| NDCG@10 | Hybrid, MF, **Item-CF, tuned bias** |

- **Agreement:** RMSE and MAE give the same order. Each agrees with NDCG@10 on **5 of the 6** model pairs. All three put the hybrid first and MF second, and both ahead of Item-CF and tuned bias.
- **The one disagreement is Item-CF versus tuned bias.** Tuned bias has the lower error, by 0.009844 RMSE and 0.001890 MAE. Item-CF has the higher NDCG@10, by only 0.000167.
- **Hybrid versus MF:** the hybrid's RMSE is 0.001510 lower, its MAE 0.001706 lower, and its NDCG@10 0.002926 higher.

## What this does and does not show

- **Different questions:** RMSE and MAE measure rating accuracy on movies the user went on to rate. NDCG@10 measures whether observed ratings above 3 appear near the top of a ranking over all eligible movies. Agreement in order on this cohort does not mean one measure can stand in for the other.
- **Size of gaps:** ranks hide size. The Item-CF versus tuned bias NDCG@10 gap is very small, and **no uncertainty was estimated for it**, so the reversal should not be treated as an established difference.
- **No significance claim for errors:** no interval was calculated for any RMSE or MAE difference. The P3.8 interval applies only to the hybrid − MF NDCG@10 difference; this analysis neither changes nor extends it.

## Limitations

- Ratings are observed selectively: users chose what to rate.
- The evaluated users each have at least one eligible rating above 3. Users whose test ratings are all 3 or below are not in the rating pairs.
- Pairs are weighted equally in RMSE and MAE, so users with many ratings count more. NDCG@10 weights users equally.
- One cohort and period: returning users who rated before 2017, evaluated on 2018–2019.
- Item-CF's figures reflect its combined rule with the fallback.
- These results must not be used to retune or reselect a model.

## Checks

- **Inputs:** all 12 saved final-test hashes match. `run_record.json` has no saved hash of its own, so the script requires the SHA-256 recorded in the P3.9 and P3.8 results (`e6949ca2…769b`).
- **Pair set:** 261,708 distinct pairs, matching the run record; their users are exactly the cohort. No prediction is missing for any method.
- **Recalculation:** RMSE and MAE were recalculated with formulas written in the script. The largest difference from `rating_metrics.csv` is 0 for RMSE and 1.1 × 10⁻¹⁶ for MAE, within the 1e-12 tolerance.
- **NDCG@10:** each saved mean in `summary_metrics.csv` agrees with the mean of its per-user values within 1e-12. NDCG@10 was not recalculated from the lists here; the P3.9 results document records that cross-check.
- **Repeatability:** a rerun produced byte-identical outputs. Earlier files were unchanged.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_final_test_diagnostics
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_final_test_rating_vs_ranking
```

- `outputs/phase3_final_test_rating_vs_ranking.csv` — the comparison table.
- `outputs/phase3_final_test_rating_vs_ranking_checks.json` — pairwise orderings, check results, input hashes and library versions.

This analysis needs only the files in `outputs/final_test/`.
