# MovieLens 25M P3.9 Final Held-Out Test Results (2018–2019)

**Status** — The final-test run is complete. These results are descriptive. The paired bootstrap (P3.8), exposure analysis (P3.6) and conclusions (P3.10) have not been done. This document makes no claim of statistical significance and no decision on whether the improvement is practically meaningful.

All figures come from the saved files in `outputs/final_test/`. Values are rounded for display; the files hold full precision. Differences are calculated from the unrounded values.

## 1. Run and verification

| Item | Value |
|---|---|
| Run status | `complete` |
| Started / completed (UTC) | 28 November 2026, 17:16:59 / 17:31:36 (14 min 37 s) |
| Fitting mode | Fresh fit; no model artifacts reused |
| Libraries | Python 3.13.2, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1 (no recorded difference from validation) |

`python -m src.experiments.run_final_test --verify outputs/final_test` reported **"complete; 12 files match their hashes"**: it confirmed all 12 output hashes saved in `run_record.json`. That list does not include `run_record.json` itself or `RUN_STATUS.json`, so `--verify` does not hash-check those two. Their SHA-256 values when this document was written were:

- `run_record.json`: `e6949ca2b32cb2d0ce239c4be7352d97d5dd793ecb7d21f00546d83a249d769b`
- `RUN_STATUS.json`: `64ae194304fd1943c3082201507b0be7735a9e722b536938aa73ca673a9bb24b`

The run record also reports that w = 0 reproduced the MF score grid and top-10 lists, and w = 1 reproduced Item-CF's.

## 2. Confirmation, approvals and review status

The run record states:

> The project lead confirmed the Phase 3 configuration before test scoring.

- **This was a verbal confirmation** of the frozen Phase 3 setup, with authorization of the final-test run. The runner did not verify it.
- **No written A, B or C signatures are recorded.** It must not be read as written approval by the three members.
- **P1.9 review is not recorded as completed.**
- **P2.9 review is not recorded as completed,** including the second-member reproduction.
- The frozen draft is unchanged, and its status still reads `draft_pending_all_member_approval`.
- The tuned bias baseline and final-test RMSE/MAE are recorded as **pre-test additions not in the frozen draft**. The run record's confirmation text does not specifically mention either one.
- **Both were explicitly requested before the test run,** while the final-test runner was being prepared. They were not added after seeing test results. This comes from the development request, not from the saved run files. The request is a separate fact from the verbal confirmation and does not show what that confirmation covered.

## 3. Cohort, training and evaluation rules

### Refit

All three hybrid components and the two reference models were fitted on **ratings before 1 January 2018 UTC**, including 2017: 22,488,700 rows. The pre-2017 part (20,798,765 rows) matches the recorded validation training fingerprint. According to the run record, models were ready before test outcomes were first loaded.

### Held-out cohort

| Item | Value |
|---|---|
| Outcome window | 1 January 2018 (inclusive) to 1 January 2020 (exclusive), UTC |
| Ratings in the window | 2,511,395 |
| User eligibility | At least one rating before 2017 (142,184 users) |
| Catalogue | Fixed pre-2017 catalogue of 17,965 movies |
| Eligible positive | Rating above 3 on a catalogue movie not rated by that user before 2018 |
| **Evaluated users** (at least one eligible positive) | **4,535** |
| **Eligible positive pairs** | **155,571** |
| Positives per evaluated user | median 14, mean 34.30, range 1–1,341 |
| Eligible candidates per user | median 17,632, range 7,410–17,964 |
| Ratings per evaluated user before 2017 / before 2018 | median 295 / 340 |

**How the positives were filtered.** The window had 1,678,095 distinct positive pairs:

- 1,455,356 (86.73%) were removed by the user-history requirement;
- a further 67,168 were removed by the catalogue requirement;
- none were removed as previously rated.

The results therefore describe returning pre-2017 users, not all users active in 2018–2019.

**Exclusions and ranking.** Movies rated before 2018 were excluded from each user's candidates. Scores were ranked without clipping, exact ties went to the lower movie ID, and all five methods returned 10 movies to every user (45,350 slots each).

## 4. Frozen configurations

| Method | Role | Configuration |
|---|---|---|
| Hybrid | Primary | 0.2 × Item-CF + 0.8 × MF on raw component scores |
| Matrix factorization (MF) | **Frozen comparator** and component | 24 factors, regularization 30, bias λ 10/10, at most 20 iterations, tolerance 1e-4, seed 0 |
| Item-CF | Component reference | top_k 3, minimum similarity 0 |
| Bias baseline | Reference (pre-test addition) | λ_user = λ_movie = 320, at most 20 passes, tolerance 1e-6, seed 0 |
| Popularity | Reference, not the comparator | Rating counts recomputed on pre-2018 ratings |
| *Fallback (not a ranked method)* | Fills missing component scores | Bias model with λ 10/10, at most 20 passes, tolerance 1e-6, seed 0 |

- **MF's [1, 5] clip** is only a training stopping monitor. It is not applied to predictions or ranking.
- **Frozen decision values:** practical margin 0.01 absolute mean NDCG@10. For P3.8: paired user bootstrap with 10,000 resamples, seed 42 and a two-sided 95% percentile interval.
- **Frozen draft SHA-256** (LF line endings): `3c5f4fdc56b1ee7ac5cee70e9c911cf607f3cfd8be7fc1a484c3aaa611e0860a`.

## 5. Ranking results

Means are over the 4,535 evaluated users. Rows are ordered by NDCG@10.

| Method | NDCG@10 | Recall@10 | Coverage (movies) | Coverage (% of catalogue) | Less-popular exposure |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.108048 | 0.045301 | 1,514 | 8.43% | 29.64% |
| Matrix factorization | 0.105121 | 0.042667 | 1,264 | 7.04% | 25.74% |
| Popularity | 0.083881 | 0.029038 | 304 | 1.69% | 0.0022% |
| Item-CF | 0.059850 | 0.025453 | 4,684 | 26.07% | 18.97% |
| Bias baseline | 0.059683 | 0.022172 | 158 | 0.88% | 9.20% |

Less-popular exposure is the share of returned slots outside the fixed top 3,593 movies by pre-2017 rating count (14,372 movies are less popular). Popularity's 0.0022% is 1 slot of 45,350.

| Method | Users with at least one hit in the top 10 | Total top-10 hits |
|---|---:|---:|
| Hybrid | 1,904 (41.98%) | 4,181 |
| Matrix factorization | 1,840 (40.57%) | 4,052 |
| Popularity | 1,522 (33.56%) | 3,237 |
| Item-CF | 1,417 (31.25%) | 2,468 |
| Bias baseline | 1,252 (27.61%) | 2,199 |

## 6. Hybrid versus the frozen MF comparator

| Measure | MF | Hybrid | Hybrid − MF | Relative to MF |
|---|---:|---:|---:|---:|
| **NDCG@10** (primary) | 0.105121 | 0.108048 | **+0.002926** | +2.78% |
| Recall@10 | 0.042667 | 0.045301 | +0.002635 | +6.18% |
| Coverage (movies) | 1,264 | 1,514 | +250 | +19.78% |
| Coverage (% of catalogue) | 7.04% | 8.43% | +1.39 points | +19.78% |
| Less-popular exposure | 25.74% | 29.64% | +3.90 points | +15.16% |
| RMSE (lower is better) | 0.801074 | 0.799564 | −0.001510 | −0.19% |
| MAE (lower is better) | 0.590487 | 0.588781 | −0.001706 | −0.29% |

| Per-user and list comparison | Count |
|---|---:|
| Users with higher / lower / equal NDCG@10 under the hybrid | 961 / 839 / 2,735 |
| Total top-10 hits, MF → hybrid | 4,052 → 4,181 (+129) |
| Users with more / fewer top-10 hits | 547 / 438 |
| Total top-3 hits, MF → hybrid | 1,535 → 1,573 (+38) |
| Users with more / fewer top-3 hits | 269 / 229 |
| Mean movies shared by the two top-10 lists | 7.51 of 10 |
| Users with the same 10 movies in both lists (order ignored) | 195 |

The mean of the saved per-user differences equals the difference between the two means.

### Numerical comparison with the frozen margin

The observed mean NDCG@10 difference, **+0.002926**, is numerically **below the 0.01 margin**: it is 29.26% of the margin, 0.007074 short. This compares a point estimate with a threshold. P1.6 decides using the paired bootstrap interval, which has not been calculated. **No conclusion about statistical significance or meaningful improvement is made here;** that is for P3.8 and P3.10.

## 7. Rating-prediction error

RMSE and MAE use **261,708 observed ratings** by the 4,535 evaluated users, on catalogue movies not rated before 2018. All rating values are included; 106,137 pairs are rated 3 or below. From the 2,511,395 window ratings, 2,132,052 were removed as not belonging to an evaluated user and 117,635 as outside the catalogue; no duplicates or previously rated pairs were found. Predictions were clipped once to [0.5, 5]; the hybrid's raw scores were blended before clipping.

| Method | RMSE | MAE |
|---|---:|---:|
| Hybrid | 0.799564 | 0.588781 |
| Matrix factorization | 0.801074 | 0.590487 |
| Bias baseline | 0.873896 | 0.650122 |
| Item-CF | 0.883740 | 0.652012 |
| Popularity | Not applicable | Not applicable |

Popularity produces rating counts, not star predictions, so it is outside the rating-metric scope. Users whose test ratings are all 3 or below are not among the evaluated users, so their ratings are not in these error figures.

## 8. Fallback use

Item-CF has no score for a candidate when the user has rated none of that movie's retained neighbours. The λ = 10/10 bias fallback fills those scores before blending.

| Measure | Item-CF | MF |
|---|---:|---:|
| Fallback-filled cells, full grid (4,535 × 17,965 = 81,471,275) | 77,055,156 (94.58%) | 0 |
| Fallback-filled eligible user–movie pairs (of 79,109,603) | 76,335,346 (96.49%) | 0 |
| Rating pairs filled by fallback (of 261,708) | 166,465 (63.61%) | not recorded separately |

| Share of returned top-10 slots with a direct Item-CF score | Slots | Share |
|---|---:|---:|
| Item-CF | 43,308 | 95.50% |
| Hybrid | 24,327 | 53.64% |
| MF | 20,320 | 44.81% |

For MF, this column only describes whether Item-CF had its own score for the movies MF chose. MF's recommendations do not use Item-CF.

The fallback supplies most of the "Item-CF" component across the candidate grid and the rating pairs. Results for Item-CF, and the Item-CF part of the hybrid, reflect that combined scoring rule. Most of Item-CF's own top-10 slots are directly scored.

## 9. Measured runtime

Measured on 20 logical CPUs with 15.7 GB of memory. "Fit through top-10 generation" is **not the time for the whole command**: it leaves out data loading, cohort building, hashing, artifact saving, metrics and the other work listed under *Excluded* below. The whole run took 14 min 37 s (section 1). `runtime.json` stores these totals under keys ending in `end_to_end_seconds`.

| Model | Fit (s) | Fit through top-10 generation (s) |
|---|---:|---:|
| **Configured hybrid** (fallback, Item-CF and MF) | 803.54 combined | **810.92** |
| MF alone | 458.20 | 462.92 |
| MF alone, if also charged the fallback | — | 469.43 |
| Item-CF alone, including the fallback | 338.95 + 6.40 | 351.94 |
| Bias baseline | 5.05 | 9.46 |
| Popularity reference (total) | — | 3.74 |

From fit through top-10 generation, the hybrid took **348.01 s longer than MF alone** (1.75 times MF's time).

- **Hybrid breakdown:** fitting the fallback took 6.40 s, Item-CF 338.95 s and MF 458.20 s. Component scoring took 1.98 s, filling and assembly 0.62 s, blending 0.46 s and top-10 ranking 4.33 s.
- **MF alone** is not charged the fallback in the 462.92 s figure because no MF score was missing.
- **How totals were built:** they add stage timings measured one after another in a single process. They are not separate isolated runs, and they come from one run.
- **Excluded:** shared work (loading history 2.49 s, loading outcomes 2.07 s, building the cohort 2.91 s), artifact saving, hashing, metrics, rating predictions and endpoint checks.
- **Validation sweep:** the amortized cost is not included, and no figure for it is saved in `outputs/final_test/`.

## 10. Descriptive summary

- **Ranking:** on this holdout, the hybrid had the highest observed NDCG@10 and Recall@10, followed by MF. Popularity ranked third on both. Item-CF and the bias baseline had nearly equal NDCG@10 (a difference of 0.000167), with Item-CF higher on Recall@10.
- **Hybrid versus MF:** the hybrid was higher on NDCG@10 and Recall@10, covered 250 more movies and gave more slots to less-popular movies. It had slightly lower RMSE and MAE and took longer from fit through top-10 generation. Per-user results moved both ways, and most users' NDCG@10 was unchanged.
- **Coverage:** Item-CF covered the most movies, with lower observed relevance than the hybrid, MF and popularity. Coverage counts distinct recommendations; it does not measure relevance.
- **Rating error:** the hybrid was lowest on RMSE and MAE, followed by MF. The bias baseline came before Item-CF on both, the reverse of their NDCG@10 order.

MF remains the frozen comparator, and the weight, settings and margin are unchanged. These results must not be used to retune or reselect.

**Limits.** These are offline results on observed ratings: an unrated recommendation earns no credit, and this does not show that the user would dislike it. They do not measure how users would respond to the lists.

## 11. Provenance and record notes

- **Code state:** the run started from commit `eb38cd9dcdb23271202549984f5d0aa847ea9c2e` **with uncommitted changes**. `src/artifacts/model_artifacts.py` and `.vscode/settings.json` were modified, and files including `src/experiments/run_final_test.py` were untracked. The run record keeps an LF-normalized SHA-256 for every `src/*.py` file. A later commit would not by itself show a clean-checkout run.
- **Data identity:** raw ratings SHA-256 `9c855257…e385`, pre-2018 history `98aecaf5…f661`, cohort users `d019ad05…f09a`, catalogue IDs `6305a786…b954c`, component grid cache `146bea79…f9f2`. Full values are in `run_record.json`, along with the model-artifact hashes. The models and grid cache are local, Git-ignored files.
- **Text copied from the frozen draft:** the saved final-test plan still says the test positives file and runner are "not yet implemented". It lists the paired difference **and interval** in the report, but the interval is not in these files. Its refit list names only Item-CF, MF and the fallback; the bias baseline is recorded separately as an addition.
- **Isolation timestamps:** "models ready" and "test outcomes first loaded" show the same second (17:30:39 UTC). The order comes from the code; timestamps at one-second resolution cannot show it by themselves.
- **Files listed as untracked:** two approval or authorization JSON files appear in the record's list of untracked files. The list describes the working tree only. The record's confirmation is the verbal one in section 2, and these file names are not evidence of any sign-off.

## 12. Source files

All in `outputs/final_test/`: `RUN_STATUS.json`, `run_record.json`, `summary_metrics.csv`, `per_user_metrics.csv`, `rating_metrics.csv`, `rating_pairs.csv.gz`, `fallback_counts.json`, `runtime.json`, `test_positives.csv`, and `top10_hybrid.csv`, `top10_matrix_factorization.csv`, `top10_item_cf.csv`, `top10_popularity.csv` and `top10_bias.csv`.

**Cross-check.** A separate read-only script recalculated the following from these files, with no mismatches:

- per-user and mean NDCG@10 and Recall@10, from the top-10 lists and test positives;
- coverage counts and list validity;
- RMSE and MAE, from the saved pair predictions;
- the positive-pair and rating-pair filter totals;
- the per-user paired differences;
- the fit-through-top-10-generation runtime totals for the hybrid, MF, Item-CF and the bias baseline.

It also confirmed that the rating pairs rated above 3 are exactly the test positives.

**Not independently recalculable from these files:** less-popular exposure (needs the catalogue's popularity counts), direct Item-CF slot counts and grid fallback counts (need the score grids), and previously-rated exclusions (need rating history). These are reported as saved.

Figures such as hit totals, per-user win/loss counts, list overlap, percentages and relative differences are derived from the saved files.
