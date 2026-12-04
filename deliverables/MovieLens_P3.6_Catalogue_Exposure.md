# MovieLens 25M P3.6 Catalogue Exposure (2018–2019 Final Test)

**Status** — Descriptive analysis of the saved P3.9 recommendation lists, ready for teammate review. No model was fitted or scored, and no frozen setting was changed. Whether any improvement is meaningful is left to P3.10.

Exposure describes **what the lists contain**. A higher share of less-popular movies does not show that those recommendations are relevant, liked or useful.

## Definitions and denominators

| Item | Value |
|---|---|
| Evaluated users | 4,535 (the P3.9 test cohort) |
| Catalogue (coverage denominator) | 17,965 movies, fixed from pre-2017 data |
| Popular head | First 3,593 movies (ceil of 17,965 / 5), ordered by pre-2017 rating count descending, then movie ID ascending |
| Less-popular group | The other 14,372 movies |
| Returned slots (exposure denominator) | 45,350 for each method (4,535 users × 10) |
| **Coverage** | Distinct movies across all users' lists ÷ 17,965 |
| **Less-popular share** | Slots filled by less-popular movies ÷ 45,350. A movie shown to 100 users counts as 100 slots. |

**Threshold.** The movie at rank 3,593 has 865 pre-2017 ratings and the next has 864. Three movies have 865 ratings (ranks 3,591–3,593), and **all three are in the popular head**. The cut does not split a tie, so the movie-ID rule sets their order but does not change which movies are in either group. The groups are the same in both phases and are not recomputed from later ratings.

## Results

| Method | Distinct movies | Coverage | Returned slots | Less-popular slots | Less-popular share | Distinct less-popular movies |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 1,514 | 8.4275% | 45,350 | 13,443 | 29.6428% | 202 |
| Matrix factorization (MF) | 1,264 | 7.0359% | 45,350 | 11,673 | 25.7398% | 82 |
| Item-CF | 4,684 | 26.0729% | 45,350 | 8,601 | 18.9658% | 1,912 |
| Popularity | 304 | 1.6922% | 45,350 | 1 | 0.0022% | 1 |
| Bias baseline | 158 | 0.8795% | 45,350 | 4,174 | 9.2040% | 6 |

### Hybrid minus MF (the frozen comparator)

Both use the same 4,535 users, 45,350 slots and 17,965-movie denominator.

| Measure | MF | Hybrid | Difference | Relative to MF |
|---|---:|---:|---:|---:|
| Distinct movies | 1,264 | 1,514 | +250 | +19.78% |
| Coverage | 7.0359% | 8.4275% | +1.3916 points | +19.78% |
| Less-popular slots | 11,673 | 13,443 | +1,770 | +15.16% |
| Less-popular share | 25.7398% | 29.6428% | +3.9030 points | +15.16% |
| Distinct less-popular movies | 82 | 202 | +120 | — |

Differences are calculated from unrounded values. These are net differences between two sets of lists. For example, "+250 movies" does not mean the hybrid shows every movie MF shows plus 250 more.

## What the lists show

- **Hybrid and MF:** the hybrid's lists contain more distinct movies than MF's and give more slots to less-popular ones.
- **Two measures can disagree.** Coverage counts distinct titles, while the less-popular share counts slots. Item-CF reaches the most movies, including 1,912 less-popular ones, but gives them a smaller share of slots than MF or the hybrid.
- **Concentration:** the bias baseline puts 9.20% of its slots into only 6 distinct less-popular movies.
- **Popularity** gives 1 of 45,350 slots to a less-popular movie. Its lists skip each user's already-rated movies, which is why they can reach beyond the first few titles.
- **Limits:** these figures do not measure relevance, novelty to a user, or the effect on real users or on movies' audiences. They describe one cohort of users who had rated movies before 2017. The one-fifth threshold is the specified definition; other thresholds were not examined.

## Checks

The script recalculates every value with its own formulas (it does not use `src.evaluation.metrics` or the ranking pipeline).

- **Against `outputs/final_test/summary_metrics.csv`:** evaluated users, distinct movies and returned slots match exactly. Coverage and less-popular share match within 1e-12. **No mismatches.** Less-popular slot counts and distinct less-popular movies are not stored in that file.
- **Lists:** for every method, the users match the cohort; each list has at most 10 movies with no repeated movie or rank; every movie is in the catalogue. All methods return 45,350 slots.
- **Inputs:** the seven final-test files used (other than `run_record.json`) and the catalogue match SHA-256 values stored in `run_record.json`. The run record itself has no saved hash.
- **Repeatability:** a second run produced a byte-identical summary file.
- **Not rechecked:** whether any listed movie had been rated by that user before 2018, which needs the rating history.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_exposure
```

- **Output:** `outputs/phase3_exposure_summary.csv`, with one row per method and a hybrid − MF row. Shared quantities are blank in the difference row.
- **Inputs:** from `outputs/final_test/`: `run_record.json`, `summary_metrics.csv`, `per_user_metrics.csv` (user list) and the five `top10_*.csv` files. Also `data/processed/eligible_movies.csv` for the pre-2017 rating counts. That file is not committed; `python -m src.data.prepare_datasets` regenerates it, and the script stops unless its hash matches the final run's catalogue.
