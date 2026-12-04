# Open technical decisions

| Item | State and decision needed |
| --- | --- |
| Independent full reproduction | Have another member run the full workflow on the pinned dataset and record environment, hashes, and metric differences. The published holdout was generated with uncommitted changes. |
| Registered experiment and team review | Confirm the original acquisition date and document the known timeline for protocol review, prior verbal confirmation, P1.9/P2.9, and the implementation additions listed in the original run record. Keep dates factual. |
| Dataset redistribution | Check the permitted submission channel and whether the checked-in pair-level data may be included. `outputs/final_test/rating_pairs.csv.gz` contains source IDs and observed stars. `test_positives.csv` contains source ID pairs. The fresh workflow can regenerate both, so the team can decide how to package them and preserve the archive's integrity. |
| Fallback attribution | The archived holdout fills 96.49% of eligible Item-CF scores with bias fallback. Attributing the gain to Item-CF similarity would need a control such as MF blended with bias. That comparison would be exploratory and needs its own evaluation plan. |
| Sensitivity and errors | Decide whether to add a descriptive per-user failure example or further sensitivity analyses for model seeds, alternative periods, eligibility thresholds, and small history groups. The historical paired bootstrap covers users conditional on the fitted configuration. The holdout stays frozen for the result already reported. |
| AI-use history | Confirm earlier tool names, dates, and the specific files or analyses that included material AI assistance. The 2026-12-04 Codex session and representative prompts are documented. |
