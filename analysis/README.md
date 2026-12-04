# Analysis and reproducibility

Run commands from the repository root. Use the environment and dependencies in the root README. The published run records Python 3.13.2 and records the libraries used.

## Verify and export the published results

```text
python -m analysis.reproduce --archive
```

This reads the checked-in holdout, verifies the hashes, recomputes the paired bootstrap, history subgroups and rating-vs-ranking diagnostics, then exports the comparison and interval figures. It requires no raw ratings or model cache. The command prints a new directory under `artifacts/reproduction/`.

## Rebuild the frozen analysis

```text
python -m analysis.get_data
python -m analysis.reproduce --confirm-final-test
```

Add `--zip-file PATH` to the first command to use a GroupLens download you already have. It extracts only `ratings.csv` and verifies the SHA-256 before installing the file. Downloading through the script records the actual acquisition date for that copy.

The reproduction command regenerates the processed data and checks its manifest, benchmarks the stored validation-selected settings, checks the hybrid endpoints, repeats the 2017 weight sweep, and checks that it selects the frozen weight. It then fits on pre-2018 history, evaluates the frozen 2018–2019 holdout, generates the diagnostics, audits the raw ratings, and exports figures. The raw audit includes descriptive holdout statistics and runs after holdout scoring. Results and caches live in the printed run directory, including:

| Path inside the run directory | Contents |
| --- | --- |
| `validation/` | Standalone validation tables, hybrid endpoint checks and weight sweep (including PNG) |
| `final_test/` | Holdout tables, lists, verification hashes and provenance |
| `diagnostics/` | Bootstrap, coverage/exposure, history subgroups, rating-vs-ranking and model disagreement |
| `data_audit.json` | Aggregate quality counts, rating and history distributions and sparsity |
| `figures/` | PDF figures for the holdout and EDA |

Allow several GB for extracted data, model artifacts and score grids, plus the time needed to refit. The command uses the committed validation tuning results that define the published experiment. To replay the historical search, use the Phase 2 commands in the root README in a separate checkout, since those commands replace the tuning files. Keep the frozen configuration for the reproduced holdout.

To rerun a single diagnostic, pass `--run-dir PATH --output-dir PATH` to its module. The exposure diagnostic takes the matching processed catalogue, optionally specified with `--catalogue`. The disagreement diagnostic needs that run's cached grids and Item-CF artifact. Use `--artifact-dir PATH` to point it to a relocated directory containing `models/` and `grids/`.

[Dataset documentation](data.md) · [Open technical decisions](open-items.md)
