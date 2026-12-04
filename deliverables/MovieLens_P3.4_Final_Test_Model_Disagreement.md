# MovieLens 25M P3.4 Model Disagreement — 2018–2019 Final Test

**Status** — Descriptive diagnostic on the completed P3.9 run, ready for teammate review. It does not change the frozen comparator (MF), the hybrid weight (0.2), the 0.01 margin or the P3.8 interval. The integrated conclusion is left to P3.10. No model was fitted or scored. The 2017 analysis (`MovieLens_P3.4_Model_Disagreement.md`) is separate and unchanged.

## Cohort and method

- **Users:** the same 4,535 evaluated test users for every comparison.
- **Top-10 overlap:** the number of movies two saved top-10 lists share (0–10), ignoring order. The hybrid is 0.2 × Item-CF + 0.8 × MF.
- **Rank agreement:** for each user, the Spearman correlation between the MF and Item-CF **scores as ranked**, taken from the saved component grids. It covers **every eligible candidate, with no sampling:** the 17,965-movie catalogue minus movies the user rated before 2018. That is 79,109,603 user–movie pairs; each user has 7,410 to 17,964 candidates (median 17,632). Tied scores get average ranks. The measure was defined for every user. Users are weighted equally in the summary.

## Read this before the rank agreement

**In 96.49% of eligible pairs, the "Item-CF" score is not an Item-CF score.** It is the λ = 10/10 bias fallback, used when the user has rated none of a movie's three retained neighbours.

| Item-CF direct scores | Value |
|---|---:|
| Eligible pairs scored directly by Item-CF | 2,774,257 of 79,109,603 (**3.51%**) |
| Eligible pairs filled by the fallback | 76,335,346 (**96.49%**) |
| Per-user direct share: mean / median | 3.58% / 3.18% |
| Per-user direct share: 25th–75th percentile | 1.77%–5.01% |
| Per-user direct share: range | 0%–38.02% (1 user has no direct candidate) |

**The Spearman statistic therefore mostly compares MF with the bias fallback.** It must not be read as agreement between two independently scored models. A high value does not show that MF and Item-CF agree. The two components are also trained on the same ratings. Agreement on the directly scored pairs alone was not calculated.

## Results

### Top-10 overlap

| Comparison | Mean shared movies | Median | 25th–75th percentile | Range |
|---|---:|---:|---:|---:|
| MF vs Item-CF | 0.724 | 0 | 0–1 | 0–7 |
| MF vs hybrid | 7.510 | 8 | 7–8 | 1–10 |
| Item-CF vs hybrid | 1.562 | 1 | 1–2 | 0–7 |

**Distribution: number of users by shared movies**

| Comparison | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MF vs Item-CF | 2,541 | 1,187 | 484 | 214 | 70 | 30 | 8 | 1 | 0 | 0 | 0 |
| MF vs hybrid | 0 | 1 | 7 | 27 | 83 | 266 | 559 | 1,108 | 1,360 | 929 | 195 |
| Item-CF vs hybrid | 1,105 | 1,383 | 1,057 | 573 | 270 | 107 | 28 | 12 | 0 | 0 | 0 |

### Candidate-score rank agreement, MF vs Item-CF as ranked

| Per-user Spearman ρ | Mean | Median | 25th percentile | 75th percentile | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| All eligible candidates | 0.930283 | 0.943825 | 0.917798 | 0.959725 | 0.216280 | 0.989833 |

### Direct Item-CF share of top-10 slots

| List | Directly scored slots | Share of 45,350 |
|---|---:|---:|
| Item-CF | 43,308 | 95.50% |
| Hybrid | 24,327 | 53.64% |
| MF | 20,320 | 44.81% |

For MF, this only describes whether Item-CF had its own score for the movies MF chose.

## What the diagnostics show

- **Standalone lists:** MF and Item-CF share no movie for 2,541 users (56.0%), and at most one for 3,728 (82.2%).
- **Hybrid:** it shares at least 7 of its 10 movies with MF for 3,592 users (79.2%) and has exactly the same set for 195 (4.3%). It shares much less with Item-CF.
- **Why high ρ and low overlap can coexist:** ρ weighs the whole candidate ranking, where fallback values make up 96.49% of the Item-CF side. Overlap looks only at the top 10, where 95.50% of Item-CF's slots are directly scored. This fits the pattern but is not a tested explanation.

## Limitations

- Overlap ignores order, and neither measure says which list is more relevant.
- No uncertainty was estimated for these statistics.
- One cohort and period: returning users (rated before 2017) with at least one eligible 2018–2019 positive.
- ρ depends on the fallback rule; a different rule would change it.
- These are diagnostics only and are not a basis for changing any setting.

## Checks

- **Inputs:** all 12 saved final-test hashes match. `run_record.json` has no saved hash of its own, so the script requires the SHA-256 recorded in the P3.9 and P3.8 results (`e6949ca2…769b`). The grid cache and the Item-CF artifact match the content hashes in the run record, with the arrays re-hashed.
- **Rated-movie mask:** taken from the training rating matrix in the saved pre-2018 Item-CF artifact; `ratings.csv` was not opened. It reproduces the saved eligible-candidate count and pre-2018 rating count for **all 4,535 users**.
- **Lists:** each saved list has 10 distinct catalogue movies per user, none rated before 2018.
- **Counts:** the grid fallback counts match `fallback_counts.json` exactly, and the direct top-10 slot counts match `summary_metrics.csv`.
- **Repeatability:** a rerun produced byte-identical outputs. Earlier files under `outputs/`, `deliverables/` and `artifacts/` were unchanged.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_final_test_diagnostics    # new synthetic checks
.\.venv\Scripts\python.exe -m src.checks.check_disagreement              # overlap and tied-rank Spearman checks
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_final_test_disagreement # needs the local final-test artifacts
```

- `outputs/phase3_final_test_disagreement_results.csv` — summary and overlap distributions.
- `outputs/phase3_final_test_disagreement_per_user.csv` — per-user overlaps, ρ, eligible and directly scored candidates.
- `outputs/phase3_final_test_disagreement_checks.json` — direct-share figures, input hashes and library versions.

The script needs the Git-ignored files under `artifacts/final_test/final_test/` (the component grid cache and the Item-CF model). Without them, this analysis cannot be reproduced from the committed outputs alone.
