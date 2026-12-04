# MovieLens 25M P3.8 Paired Bootstrap (2018–2019 Final Test)

**Status** — The prespecified interval has been computed from the saved P3.9 results; ready for teammate review. This document reports the interval and its comparisons with zero and the margin. **The overall trade-off conclusion is left to P3.10.** No model was fitted or scored, and no frozen choice was changed.

## Result

| Quantity | Value |
|---|---|
| Evaluated users | 4,535 |
| Mean NDCG@10: hybrid (w = 0.2) / MF (frozen comparator) | 0.108048 / 0.105121 |
| **Observed mean difference**, hybrid − MF | **+0.002926** (`0.0029262482596579143`) |
| **Two-sided 95% percentile interval** | **[+0.001142, +0.004697]** (`0.001141557738812953`, `0.004696630452338078`) |
| Practical margin δ (frozen) | 0.01 |

## Strict comparisons

| Comparison | Lower bound (0.001142) | Upper bound (0.004697) |
|---|---|---|
| Greater than 0 | **Yes** | Yes |
| Less than 0 | No | **No** |
| Greater than δ = 0.01 | **No** | No |
| Less than δ = 0.01 | Yes | **Yes** |

- **Zero:** the whole interval is above zero, so it does not contain zero.
- **Margin:** the whole interval is below δ = 0.01, so it does not contain δ. The upper bound is 0.005303 short of the margin.

**Prespecified P1.6 table.** Of its four interval rows, only the condition "upper bound is below δ" is met. P1.6's wording for it is: *"The interval rules out a gain as large as δ at the stated confidence level. If the lower bound exceeds zero, the gain is positive but below the target."* The lower bound does exceed zero here. This applies to mean observed-positive NDCG@10 only. It does not weigh coverage, exposure, rating error or runtime, which P1.6 asks to be assessed alongside it (P3.10).

## Method

The method was fixed before the final test, in the frozen configuration saved in `run_record.json`. The script stops if the saved method, comparator or margin differ.

1. Take each evaluated user's saved NDCG@10 for the hybrid and for MF, match them by `userId`, and compute d_u = NDCG_hybrid,u − NDCG_MF,u.
2. Draw 10,000 resamples. Each draws 4,535 users with replacement, and each drawn user contributes their own d_u, so the two scores stay paired.
3. Compute the mean d in each resample, using `numpy.random.default_rng(42)`.
4. Take the 2.5th and 97.5th percentiles of the 10,000 means, using NumPy's default linear interpolation.

**Implementation details** not set out in the frozen text were fixed in the code before any interval was computed: users are sorted by `userId`, and each resample makes one `rng.integers(0, n, size=n)` call. The method, seed and settings were not changed after the interval was seen, and no other seed or variant was run on the final-test data. (The synthetic check uses made-up data only.)

## Checks

- **Inputs:** all 12 output hashes in `run_record.json` match, and `--verify` passes after the analysis. `run_record.json` has no saved hash of its own; its SHA-256 (`e6949ca2…769b`) equals the value recorded in the P3.9 results document.
- **Pairing:** 4,535 unique users, the same set as in `test_positives.csv`. The recomputed d_u agree with the saved `ndcg_diff_hybrid_minus_mf` column within 1e-12.
- **Mean:** the mean of d_u is 0.0029262482596579143, and the difference between the two means in `summary_metrics.csv` is 0.0029262482596579126. They differ by 1.7 × 10⁻¹⁸, which is floating-point rounding.
- **Repeatability:** a second run produced a byte-identical results file.
- **Synthetic check:** covers matching by user ID under shuffled rows; rejection of missing, duplicate or empty scores; pairing against a separate reimplementation; identical results for the same seed and different results for another; percentile values against a hand calculation; and strict handling of bounds exactly on a threshold.

## Limitations

- **What varies:** only the sample of evaluated users is resampled. The fitted models, their training data, the settings, the hybrid weight and the recommendation lists stay fixed. The interval does not include uncertainty from refitting, from choosing settings on 2017 validation, or from other random seeds.
- **One cohort and period:** the 4,535 returning users (at least one rating before 2017 and at least one eligible positive in 2018–2019). The P3.9 record shows that 86.73% of distinct positive pairs in the window were removed by the history requirement. The interval does not describe other users or later periods.
- **Independence assumption:** users are treated as independent draws. They share movies and fitted models, which the user bootstrap does not model.
- **Approximation:** the percentile bootstrap is approximate. With 10,000 resamples and one seed, the bounds carry some simulation noise, which was not measured.
- **Spread across users:** d_u is zero for 2,735 users (60.31%), positive for 961 and negative for 839. The interval is for the **mean** difference. It does not say that a given user benefits.
- **Scope:** only the primary hybrid − MF NDCG@10 difference has an interval. Recall@10, coverage, exposure, RMSE/MAE and runtime have none, and no other model pairs were tested.
- **Offline measure:** NDCG@10 credits observed ratings above 3. An unrated recommendation earns no credit. It does not measure satisfaction or how users would respond to the lists.
- **Approval status:** as recorded in P3.9, the configuration confirmation was verbal. No written A/B/C signatures are recorded, and the P1.9 and P2.9 reviews are not recorded as complete.

## Files and reproduction

```powershell
.\.venv\Scripts\python.exe -m src.checks.check_bootstrap     # synthetic check
.\.venv\Scripts\python.exe -m src.diagnostics.analyze_bootstrap   # writes the results file
```

- **Results:** `outputs/phase3_bootstrap_results.json`. It holds the method, estimate, interval, comparisons, input hashes, library versions and a SHA-256 of the 10,000 bootstrap means (`cc15a27e…808d`). The means themselves are not saved; the script regenerates them.
- **Inputs (read only):** all files in `outputs/final_test/` are hash-checked. The calculation uses `per_user_metrics.csv`, `summary_metrics.csv`, `test_positives.csv`, `run_record.json` and `RUN_STATUS.json`.
- **Libraries used:** Python 3.13.2, NumPy 2.5.4, pandas 3.1.1. Exact reproduction assumes NumPy's random stream is unchanged.
