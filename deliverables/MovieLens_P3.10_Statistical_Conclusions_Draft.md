# MovieLens 25M P3.10 Statistical Conclusions and Trade-off — Draft

**Review status: ready for team review. Not approved.** The team has not reviewed this memo, and no member's approval is recorded or implied. No model was fitted or scored and no new inferential analysis was run to write it. Frozen choices and earlier records are unchanged.

## 1. Conclusion in brief

On the 2018–2019 holdout, the hybrid (0.2 Item-CF + 0.8 MF) improved mean observed-positive NDCG@10 over the frozen MF comparator by **+0.002926**. The 95% interval is **entirely above zero and entirely below the 0.01 practical margin**. Under the prespecified rule, the gain is **positive but below the target: it is not a practically meaningful relevance improvement.** The secondary differences and the extra cost are assessed separately below and do not change that decision.

## 2. Primary result and prespecified decision

| Item | Value |
|---|---|
| Evaluated users / eligible test positives | 4,535 / 155,571 |
| Mean NDCG@10: hybrid / MF | 0.108048 / 0.105121 |
| Observed mean paired difference, hybrid − MF | `0.0029262482596579143` |
| Paired 95% percentile interval | [`0.001141557738812953`, `0.004696630452338078`] (+0.001142 to +0.004697) |
| Practical margin δ (frozen) | 0.01 |
| Lower bound > 0 | Yes |
| Upper bound < δ | Yes |
| Interval contains 0 / contains δ | No / No |

**Applying the P1.6 table.** The condition met is *"Upper bound is below δ"*: the interval rules out a gain as large as δ at the stated confidence level, and because the lower bound exceeds zero, the gain is positive but below the target.

**What this supports:** under this procedure (10,000 paired user resamples, seed 42, two-sided 95% percentile interval), the data support a positive mean NDCG@10 gain, and rule out a mean gain reaching 0.01 at that confidence level.

**What it does not support:** it is conditional on the fitted models, settings, lists and this cohort (section 6). It does not show that each user benefits: the difference was positive for 961 users, negative for 839 and zero for 2,735. It says nothing about intervals for any other measure.

**Reference results** (no intervals; the comparator was not reselected):

| Method | NDCG@10 |
|---|---:|
| Hybrid | 0.108048 |
| MF (comparator) | 0.105121 |
| Popularity (reference) | 0.083881 |
| Item-CF | 0.059850 |
| Tuned bias baseline | 0.059683 |

**The research question.** *Relevance:* combining the two components did not meet the prespecified bar for a meaningful improvement over MF. *Coverage:* the hybrid's lists covered more of the catalogue than MF's (below). Item-CF alone covered far more still, at much lower NDCG@10.

## 3. Evidence for the broader trade-off

All differences are hybrid − MF. **Only NDCG@10 has an interval and a decision threshold.**

| Measure | MF | Hybrid | Difference | Establishes | Does not establish |
|---|---:|---:|---:|---|---|
| Recall@10 | 0.042667 | 0.045301 | +0.002635 | A higher observed mean share of users' positives retrieved | Whether the difference exceeds sampling variation or matters in practice |
| Catalogue coverage (of 17,965) | 1,264 (7.04%) | 1,514 (8.43%) | **+250 movies** | The hybrid's lists contain more distinct titles | That the extra titles are relevant, new to users or beneficial |
| Less-popular exposure (45,350 slots each) | 25.7398% | 29.6428% | **+3.9030 points** | More slots go to movies outside the top 3,593 by pre-2017 count (82 → 202 distinct ones) | Relevance or satisfaction for those slots, or any effect on audiences |
| RMSE (261,708 pairs; lower is better) | 0.801074 | 0.799564 | −0.001510 | Slightly lower observed error on rated movies | Better ranking, or an established difference |
| MAE (same pairs) | 0.590487 | 0.588781 | −0.001706 | As above | As above |
| Fit through top-10 generation | 462.92 s | **810.92 s** | +348.01 s (1.75×) | A higher measured cost in this run | Whole-command time, serving latency, memory cost, or run-to-run variation |

- **Hits (descriptive):** total top-10 hits rose from 4,052 to 4,181 (+129). 547 users gained at least one hit and 438 lost at least one.
- **Cost detail:** the hybrid needs both components and the fallback; fitting Item-CF alone took 338.95 s. The timing sums stages from one run on one machine (20 logical CPUs, 15.7 GB) and leaves out loading, cohort building, hashing, artifact saving and metrics. Peak memory per model was not measured.
- **Validation sweep, reported separately (P1.6):** 61.9 s for all eleven weights from cached 2017 score grids, without refitting models or recomputing component score grids. It is not part of the hybrid's runtime.

### Trade-off assessment (proposed, for team discussion)

- **Direction:** the observed secondary differences favour the hybrid on recall, coverage, less-popular exposure and rating error. Runtime favours MF.
- **Weight:** the prespecified relevance bar was not met. None of the secondary measures had a threshold or interval, and the secondary measures do not make the hybrid satisfy the prespecified meaningful relevance criterion. The team can still judge the coverage and cost trade-off separately.
- **Proposed position:** this evidence does not justify the added complexity **on relevance grounds**. A case for the hybrid would have to rest on its wider coverage and greater less-popular exposure being worth a second component and 1.75 times the measured time. The study set no target for how much those gains are worth and did not measure whether the added recommendations are useful. That is a value judgment for the team, not a statistical finding.
- MF remains the frozen comparator. This assessment does not select a new model or weight.

## 4. Descriptive diagnostics

These help describe the lists. They are not further tests of the conclusion.

- **What "Item-CF" means here.** For **96.49%** of eligible user–movie pairs, the Item-CF component is the λ = 10/10 bias fallback, not an Item-CF score. Across most candidates, the hybrid therefore blends MF with a bias model. In the hybrid's top 10, 53.64% of slots have a direct Item-CF score. **The study cannot attribute the gain to Item-CF's similarity signal** rather than to the combined scoring rule.
- **P3.4, disagreement:** MF and the hybrid share 7.510 of 10 movies on average; MF and Item-CF share 0.724. The mean candidate-score rank correlation of 0.930 is **dominated by fallback values** and is not agreement between MF and Item-CF's own predictions.
- **P3.5, rating error and ranking:** RMSE and MAE each order 5 of the 6 model pairs as NDCG@10 does. The exception is Item-CF versus tuned bias, whose NDCG@10 gap is 0.000167 with no uncertainty estimate. Item-CF's rating predictions are 63.61% fallback.
- **P3.7, history groups (exploratory):** the NDCG@10 difference was +0.003895 (1–4 ratings, 28 users), −0.002570 (5–9, 28), −0.005264 (10–19, 130) and +0.003200 (20+, 4,349). **No subgroup effect is inferred.** The small groups are very uneven in size, no uncertainty was estimated, and the nested 5+, 10+ and 20+ groups overlap. No history-dependent weighting follows from this.

## 5. Departures from the formal process

These should be disclosed with any use of the result.

| Requirement | Recorded state |
|---|---|
| P1.9 approval before final testing (P3.3 decision 8; plan) | Review **not recorded as completed** |
| P2.9 review and second-member reproduction | **Not recorded as completed**, including the reproduction |
| Written approval by all three members of the configuration and changes to it; all-member confirmation before final-test execution | **No written A/B/C signatures.** The run record reports a **verbal** confirmation by the project lead before scoring, unverified by the runner. The runner's approval-file gate had been removed. |
| Frozen P3.3 draft | Kept unchanged; its status still reads pending all-member approval |
| P1.6 amendment A1 (blend raw scores, then clip rating predictions) | Still shown as pending in P1.6; it is the rule that was run |
| Pre-test additions: tuned bias baseline and test RMSE/MAE | Not in the frozen draft. Both were requested before the run. The recorded confirmation does not specifically mention them. |
| P1.6 margin review before testing | δ = 0.01 was fixed in the pinned draft before scoring. The memo shows hit and coverage evidence and provisional runtimes, but its **keep/revise choice and reason are blank**. It does not record rank changes for positives retrieved by both methods, or validation runtimes measured for a configured hybrid under matching conditions. |

These gaps concern review and authorization. They are not evidence that the numbers are wrong, and the saved checks do not replace the missing reviews.

## 6. Limitations

- **Returning users only.** The cohort has at least one rating before 2017 and at least one eligible positive in 2018–2019. The history requirement removed 86.73% of distinct positive pairs in the window. Results do not describe new users.
- **Offline observed positives.** Users chose what to rate. An unrated recommendation earns no credit, which does not mean the user would dislike it. Nothing here measures satisfaction or behaviour online.
- **Conditional uncertainty.** The bootstrap resamples users only. Models, training data, settings, weight and lists are held fixed. It excludes uncertainty from refitting, seeds and 2017 model and weight selection; treats users as independent although they share movies and models; is approximate; and its bounds carry unmeasured simulation noise. One period and one cohort were evaluated.
- **Rating-error cohort.** Only evaluated users' ratings are included, so users whose test ratings are all 3 or below are absent.
- **Model search.** Several Phase 2 choices sit at grid edges (Item-CF top_k = 3, bias λ = 320, MF 24 factors). Conclusions apply to the frozen settings, not to the best possible version of each method.
- **Code provenance.** The final run started from commit `eb38cd9` **with uncommitted changes**, including an untracked runner and a modified artifact module; it was not a clean checkout. Source hashes were saved. At drafting, all recorded source files match except `src/checks/check_phase2_metrics.py`, whose diagnostic message was edited after the run; it is a Phase 2 check script. The 2017 endpoint check and weight sweep also ran on uncommitted code, with a snapshot committed afterwards. The P3.4–P3.10 records and the final outputs were not yet committed.

## 7. Sources and checks

| Topic | Document (in `deliverables/`) | Saved output (in `outputs/`) |
|---|---|---|
| Final results, runtime, provenance | `MovieLens_P3.9_Final_Test_Results.md` | `final_test/` |
| Interval | `MovieLens_P3.8_Paired_Bootstrap.md` | `phase3_bootstrap_results.json` |
| Exposure | `MovieLens_P3.6_Catalogue_Exposure.md` | `phase3_exposure_summary.csv` |
| Diagnostics | `MovieLens_P3.4_Final_Test_Model_Disagreement.md`, `MovieLens_P3.5_Final_Test_Rating_vs_Ranking.md`, `MovieLens_P3.7_User_History_Subgroups.md` | `phase3_final_test_*`, `phase3_history_subgroups*` |
| Decision rule and process | `MovieLens_P1.6_Meaningful_Improvement.md`, `MovieLens_P3.3_Frozen_Experiment_Draft.md`, `StatisticalLearningPlanning.md` | `phase3_provisional_selection.json` (sweep time) |

**Checks made before drafting:** `--verify` confirmed the 12 saved final-test output hashes (it does not hash-check `run_record.json` or `RUN_STATUS.json`). A read-only script took the main P3.4–P3.9 figures from the saved outputs and found each in its source document, with no mismatches. It also confirmed that the estimate, interval and margin agree across the files, and compared current source hashes with the run record.

Earlier documents are left as written. Where they say P3.8 or P3.10 is not yet done, that reflects their date.

## 8. For team review

1. Does the wording of the primary decision in sections 1 and 2 match the team's reading of P1.6?
2. Does the team accept, change or reject the proposed trade-off position in section 3? Record the reason without changing the margin or settings.
3. How will the departures in section 5 be resolved or disclosed in the report? Completing a review now would not make it a pre-test approval.
4. Are the limitations, especially the fallback-heavy Item-CF component and the returning-user cohort, stated strongly enough for P4?
