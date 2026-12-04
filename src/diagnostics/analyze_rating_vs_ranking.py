"""P3.5 rating-prediction error versus ranking performance on 2017 validation.

Item-CF, MF and the selected hybrid (w = 0.2) are compared on the exact Phase 2
rating pairs, using the cached P3.1 component grids. No model is fitted, loaded
or scored. Predictions come from ``src.recommenders.hybrid.rating_predictions``: blend the
raw, fallback-filled scores, then clip once to [0.5, 5]. NDCG@10 values are
read from the saved Phase 2 summary and P3.2 sweep table.

Pairs: Phase 2's own ``load_rating_pairs`` is run on ratings before 2018.
``ratings.csv`` is read in chunks and rows from 2018 onward are dropped as each
chunk is read. The script stops if any pair is outside the cached grid.

Endpoint check: w = 0 (MF) and w = 1 (Item-CF) RMSE/MAE must match the saved
Phase 2 values within ``TOLERANCE``. Phase 2 saved no per-pair predictions, so
the comparison is on the aggregates. The small allowance is for float rounding:
the grid stores ``score_candidates`` output, whereas Phase 2 ``predict()``
computes MF with a row-wise einsum (not a matrix product) and Item-CF on the
sub-grid of rated users and movies.

Descriptive only. Run from the project root:
    python -m src.diagnostics.analyze_rating_vs_ranking
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommenders import hybrid
from src.evaluation.metrics import mae, rmse
from src.data.ratings import DEFAULT_RATINGS_PATH, RATING_DTYPES
from src.data.splits import TEST_START, VALIDATION_START

OUTPUTS = Path("outputs")
PHASE2_SUMMARY = OUTPUTS / "phase2_validation_summary.csv"
PHASE2_ENVIRONMENT = OUTPUTS / "phase2_validation_environment.json"
SWEEP_TABLE = OUTPUTS / "phase3_weight_sweep.csv"
SELECTION_FILE = OUTPUTS / "phase3_provisional_selection.json"
RESULTS_FILE = OUTPUTS / "phase3_rating_vs_ranking.csv"
SELECTED_W = 0.2
TOLERANCE = 1e-6  # absolute, on aggregate RMSE and MAE
MODELS = (("Item-CF", 1.0), ("Matrix factorization", 0.0), ("Hybrid (w=0.2)", SELECTED_W))
PHASE2_NAMES = {"Item-CF": "item_cf", "Matrix factorization": "matrix_factorization"}


def load_ratings_before_2018(path: Path = DEFAULT_RATINGS_PATH, chunksize: int = 2_000_000) -> pd.DataFrame:
    chunks = pd.read_csv(path, usecols=list(RATING_DTYPES), dtype=RATING_DTYPES, chunksize=chunksize)
    return pd.concat([c.loc[c["timestamp"] < TEST_START] for c in chunks], ignore_index=True)


def phase2_rating_pairs(cohort, ratings_before_2018: pd.DataFrame) -> pd.DataFrame:
    """Run the Phase 2 pair definition itself on rows that exclude 2018 onward."""
    from src.experiments import run_phase2_validation as phase2

    original = phase2.load_ratings
    phase2.load_ratings = lambda: ratings_before_2018
    try:
        return phase2.load_rating_pairs(cohort)
    finally:
        phase2.load_ratings = original


def pair_coverage(pairs: pd.DataFrame, users: np.ndarray, movie_ids: np.ndarray) -> dict:
    return {
        "pairs": int(len(pairs)),
        "users_outside_grid": int((~pairs["userId"].isin(users)).sum()),
        "movies_outside_grid": int((~pairs["movieId"].isin(movie_ids)).sum()),
        "duplicate_pairs": int(pairs.duplicated(["userId", "movieId"]).sum()),
    }


def error_table(components: hybrid.ComponentScores, pairs: pd.DataFrame) -> pd.DataFrame:
    """RMSE/MAE for each model on one identical, ordered set of observed pairs."""
    actual = pairs["rating"].to_numpy(dtype=np.float64)
    rows = []
    for name, w in MODELS:
        predicted = hybrid.rating_predictions(components, w, pairs)
        rows.append({"model": name, "item_cf_weight": w, "pairs": len(pairs),
                     "rmse": rmse(actual, predicted), "mae": mae(actual, predicted)})
    return pd.DataFrame(rows)


def main() -> None:
    from src.artifacts import grid_cache
    from src.experiments.run_phase2_validation import build_cohort

    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    if selection["selected_w"] != SELECTED_W:
        raise ValueError(f"Selection record has w={selection['selected_w']}, expected {SELECTED_W}.")

    ratings = load_ratings_before_2018()
    history = ratings.loc[ratings["timestamp"] < VALIDATION_START,
                          ["userId", "movieId", "rating"]].reset_index(drop=True)
    cohort = build_cohort(history)
    components = grid_cache.load_existing_component_grids(history, cohort)
    del history
    cache_sha = grid_cache.read_grid_metadata(grid_cache.grid_path()).get("content_sha256")
    if cache_sha != selection["grid_cache"]["content_sha256"]:
        raise ValueError("Grid cache differs from the one used by the P3.2 selection.")

    pairs = phase2_rating_pairs(cohort, ratings)
    del ratings
    coverage = pair_coverage(pairs, components.users, components.movie_ids)
    recorded = json.loads(PHASE2_ENVIRONMENT.read_text(encoding="utf-8"))["rating_pairs"]
    print(f"Phase 2 rating pairs: {coverage} (Phase 2 recorded {recorded:,})")
    if coverage["pairs"] != recorded or any(v for k, v in coverage.items() if k != "pairs"):
        raise ValueError("Phase 2 pair set mismatch; investigate before choosing a restricted set.")

    table = error_table(components, pairs)

    saved = pd.read_csv(PHASE2_SUMMARY).set_index("model")
    for name, phase2_name in PHASE2_NAMES.items():
        row = table.set_index("model").loc[name]
        for metric in ("rmse", "mae"):
            difference = row[metric] - saved.loc[phase2_name, metric]
            print(f"endpoint {name:21} {metric.upper():4} grid {row[metric]:.12f} "
                  f"saved {saved.loc[phase2_name, metric]:.12f} diff {difference:+.2e}")
            if abs(difference) > TOLERANCE:
                raise ValueError(f"{name} {metric} differs from Phase 2 by more than {TOLERANCE}.")

    sweep = pd.read_csv(SWEEP_TABLE)
    ndcg = {}
    for name, w in MODELS:
        ndcg[name] = float(sweep.loc[np.isclose(sweep["w"], w), "mean_ndcg_at_10"].item())
        if name in PHASE2_NAMES and ndcg[name] != saved.loc[PHASE2_NAMES[name], "mean_ndcg_at_10"]:
            raise ValueError(f"Saved Phase 2 and sweep NDCG@10 disagree for {name}.")
    table["ndcg_at_10_saved"] = table["model"].map(ndcg)
    table["rmse_rank"] = table["rmse"].rank(method="min").astype(int)
    table["mae_rank"] = table["mae"].rank(method="min").astype(int)
    table["ndcg_rank"] = table["ndcg_at_10_saved"].rank(method="min", ascending=False).astype(int)
    table.to_csv(RESULTS_FILE, index=False)

    # Context for interpretation: how many rating pairs Item-CF scored itself.
    rows = pd.Index(components.users).get_indexer(pairs["userId"])
    cols = pd.Index(components.movie_ids).get_indexer(pairs["movieId"])
    direct = int(components.item_cf_direct[rows, cols].sum())
    print(table.to_string(index=False))
    print(f"Rating pairs scored directly by Item-CF: {direct:,} of {len(pairs):,} "
          f"({direct / len(pairs):.2%}); fallback-filled {len(pairs) - direct:,}")
    print(f"Saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
