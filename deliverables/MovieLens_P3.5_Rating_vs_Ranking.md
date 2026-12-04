# MovieLens 25M P3.5 Rating Error and Ranking Performance (2017 Validation)

**Status** — Descriptive analysis, ready for teammate review. It does not retune the hybrid weight or change any P3.3 approval status. No model was refit or rescored, and no 2018–2019 outcomes were used.

## Method

- **Rating pairs:** the exact Phase 2 set of 275,061 observed 2017 ratings by the 4,778 validation users on catalogue movies, including ratings of 3 or below. All pairs lie on the cached P3.1 grid: none has a user or movie outside it, and there are no duplicates. No restricted pair set was needed.
- **Predictions:** from the cached Item-CF and MF grids. Missing component scores are already filled with the λ = 10/10 bias fallback. The raw scores are blended and then clipped once to [0.5, 5] (`src.recommenders.hybrid.rating_predictions`). The weight is 1 for Item-CF, 0 for MF and 0.2 for the hybrid.
- **Item-CF coverage of these pairs:** Item-CF produced its own score for 89,765 pairs (32.63%). The other 185,296 are fallback values.
- **Ranking:** mean NDCG@10 over the 4,778 users, read from the saved Phase 2 and P3.2 results and not recalculated.

## Results

| Model | RMSE (rank) | MAE (rank) | Saved NDCG@10 (rank) |
|---|---:|---:|---:|
| Hybrid (w = 0.2) | 0.798089 (1) | 0.589292 (1) | 0.098614 (1) |
| Matrix factorization | 0.799053 (2) | 0.590185 (2) | 0.095484 (2) |
| Item-CF | 0.879636 (3) | 0.649669 (3) | 0.059745 (3) |

Rank 1 is best: lowest error or highest NDCG@10.

## Interpretation

- **The three orderings agree:** hybrid, then MF, then Item-CF, on RMSE, MAE and NDCG@10.
- **The size of the gaps differs between measures.** Against MF:
  - the hybrid lowers RMSE by 0.000964 (0.12%) and MAE by 0.000894 (0.15%), while its NDCG@10 is 0.003131 higher (3.3%);
  - Item-CF has about 10.1% higher RMSE and MAE, while its NDCG@10 is 37.4% lower.
- **Agreement here is not a general rule.** In the saved Phase 2 results, the λ = 320 bias baseline has a lower RMSE than Item-CF (0.8769 vs 0.8796) but a lower NDCG@10 (0.0525 vs 0.0597). Its MAE is worse than Item-CF's (0.6596 vs 0.6497).
- **The two kinds of measure answer different questions.** RMSE and MAE score only movies the user went on to rate in 2017. NDCG@10 ranks every eligible catalogue movie and credits observed ratings above 3 that reach the top 10.
- **Limits:**
  - "Item-CF" here includes the fallback, which supplies about two thirds of its rating predictions.
  - No uncertainty was estimated, so the very small hybrid–MF error gaps should not be read as established differences.
  - The hybrid weight was chosen by NDCG@10 on this same cohort. The results describe 2017 validation only.

## Endpoint check against Phase 2

| Endpoint | RMSE, grid − saved | MAE, grid − saved |
|---|---:|---:|
| w = 1 (Item-CF) | 0 | 0 |
| w = 0 (MF) | −5.2 × 10⁻¹¹ | −5.0 × 10⁻¹¹ |

The allowed absolute difference is 10⁻⁶. The grid stores `score_candidates` output, while the Phase 2 MF `predict()` computes the factor product row by row in single precision, so tiny rounding differences are expected. Phase 2 saved no per-pair predictions, so this check compares the totals only. `src.checks.check_hybrid` compares individual predictions on synthetic data.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_rating_vs_ranking     # synthetic check
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_rating_vs_ranking   # needs the local grid cache
```

- `outputs/phase3_rating_vs_ranking.csv` — the comparison table with ranks.

The pair set comes from Phase 2's own `load_rating_pairs`, run on ratings before 2018. `ratings.csv` is read in chunks, and rows from 2018 onward are dropped as each chunk is read. The script stops if the pair set differs from Phase 2's recorded count or falls outside the grid, if the cache is incompatible or is not the one used by P3.2, or if an endpoint check fails.
