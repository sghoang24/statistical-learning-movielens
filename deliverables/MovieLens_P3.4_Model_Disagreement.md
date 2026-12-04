# MovieLens 25M P3.4 Model Disagreement (2017 Validation)

**Status** — Descriptive analysis, ready for teammate review. It does not retune the hybrid weight, revise the practical margin or change any P3.3 approval status. No model was refit or rescored, and no 2018–2019 outcomes were used.

## Method

- **Users:** the 4,778 validation users.
- **Top-10 overlap:** the number of movies two saved top-10 lists share (0–10). MF and Item-CF lists come from Phase 2; the hybrid list (Item-CF weight 0.2) comes from P3.2.
- **Rank agreement:** for each user, the Spearman correlation between the MF and Item-CF component scores in the P3.1 grid cache. It is **not sampled**: it uses every eligible candidate (the 17,965-movie catalogue minus movies the user rated before 2017), 83,598,738 user–movie pairs in all. Each user has 8,383 to 17,964 candidates (median 17,678). Tied scores get average ranks. The measure would be undefined for a constant score vector; no user had one. Users are weighted equally in the summary.
- **Item-CF scores are the scores as ranked:** where Item-CF has no score of its own, the λ = 10/10 bias fallback fills it.

## Results

| Top-10 comparison | Mean shared movies | Median | 25th–75th percentile |
|---|---:|---:|---:|
| MF vs Item-CF | 0.863 | 0 | 0–1 |
| MF vs hybrid | 7.655 | 8 | 7–9 |
| Item-CF vs hybrid | 1.660 | 1 | 1–2 |

**Distribution: number of users by shared movies**

| Comparison | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MF vs Item-CF | 2,465 | 1,315 | 545 | 237 | 121 | 61 | 20 | 14 | 0 | 0 | 0 |
| MF vs hybrid | 0 | 0 | 2 | 21 | 68 | 223 | 529 | 1,168 | 1,390 | 1,120 | 257 |
| Item-CF vs hybrid | 1,146 | 1,370 | 1,076 | 661 | 302 | 143 | 57 | 22 | 1 | 0 | 0 |

| Rank agreement, MF vs Item-CF (all eligible candidates) | Mean | Median | 25th–75th percentile | Range |
|---|---:|---:|---:|---:|
| Per-user Spearman ρ | 0.932 | 0.946 | 0.921–0.962 | 0.220–0.991 |

## Interpretation

- **The standalone lists differ sharply.** MF and Item-CF share no top-10 movie for 2,465 users (51.6%), and at most one for 3,780 (79.1%).
- **The hybrid stays close to MF.** It keeps at least 7 of MF's 10 movies for 3,935 users (82.4%), and its list is identical as a set for 257 (5.4%). It shares much less with Item-CF.
- **High rank agreement does not mean the two models agree.** Only 3.24% of the compared pairs have a direct Item-CF score; the other 96.76% are fallback values. The ρ of 0.93 therefore largely compares MF with the bias fallback across the whole catalogue. It should not be read as agreement between MF and Item-CF's own predictions, which this analysis does not measure separately.
- **The two measures look at different things.** Spearman ρ weights the whole candidate ranking, while overlap looks only at the top 10. In the P3.1 check, 94.2% of Item-CF's top-10 slots were directly scored, far above the 3.24% share across all candidates. This is consistent with high overall agreement alongside very different top-10 lists.
- **Limits.** Overlap compares which movies appear, not their order, and neither measure says which list is more relevant. These results describe the 2017 validation cohort only.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_disagreement     # synthetic check
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_disagreement   # needs the local grid cache
```

- `outputs/phase3_disagreement_results.csv` — summary table with overlap distributions.
- `outputs/phase3_disagreement_per_user.csv` — per-user overlaps, ρ, eligible-candidate count and direct Item-CF candidate count.

Rated-movie exclusions need pre-2017 history. The script reads `ratings.csv` in chunks and drops rows from 2017 onward as each chunk is read. It stops unless that history, the cohort, the scoring code and the cache contents match the cache record, the cache is the one used by the P3.2 selection, and the mean MF–hybrid overlap equals the saved 7.654667224780243.
