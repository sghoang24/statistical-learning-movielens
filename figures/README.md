# Final figures

Run `python -m analysis.reproduce --archive` to generate the holdout comparison and bootstrap figures. The full reproduction also generates the rating distributions and hybrid validation sweep. Each command prints its output directory.

Use the PDF figures from the selected run in Overleaf. `python -m src.diagnostics.export_figures --help` shows how to export directly into this folder.

## Notebook figures

`python -m analysis.extract_notebook_figures` copies the PNGs embedded in `notebook/MovieLens_Final.ipynb` into this folder. Nothing is re-executed, so the files are exactly what the archived notebook displays; run the notebook first if its outputs are stale.

| File | Notebook section | Content |
| --- | --- | --- |
| `01_temporal_split.png` | 1. Data and temporal splits | Rating counts in the pre-2017 / 2017 / 2018–2019 windows |
| `02_cohort_size.png` | 2. Catalogue and evaluation cohort | Evaluated users and eligible positive pairs per phase |
| `03_validation_weight_sweep.png` | 3.1 Fit and evaluate on 2017 validation | NDCG@10 and coverage against the Item-CF weight |
| `04_test_ranking_exposure.png` | 4. Final test | NDCG@10, Recall@10, coverage and less-popular exposure |
| `05_test_rating_error.png` | 4. Final test | RMSE and MAE on the shared rating pairs |
| `06_test_bootstrap.png` | 5. Primary result | Mean NDCG@10 difference and its 95% interval |
| `07_test_history_subgroups.png` | 6. Trade-offs and diagnostics | NDCG@10 difference by pre-2017 history band |
