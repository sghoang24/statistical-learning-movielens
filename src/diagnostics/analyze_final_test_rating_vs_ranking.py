"""P3.5 rating error versus ranking on the 2018-2019 final test (descriptive).

Uses only the saved P3.9 files: per-pair observed ratings and clipped
predictions (rating_pairs.csv.gz), rating_metrics.csv, summary_metrics.csv,
per_user_metrics.csv and the run record. No prediction is regenerated and no
model is loaded. RMSE and MAE are recomputed with formulas written here.

Outputs (2017 files are not touched):
- outputs/phase3_final_test_rating_vs_ranking.csv
- outputs/phase3_final_test_rating_vs_ranking_checks.json
Run from the project root: python -m src.diagnostics.analyze_final_test_rating_vs_ranking
"""

import argparse
import json
import platform
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.diagnostics.final_test_inputs import (
    EXPECTED_USERS,
    add_analysis_paths,
    require,
    verify_final_test,
)

RATING_METHODS = ("hybrid", "matrix_factorization", "item_cf", "bias")
EXPECTED_PAIRS = 261_708
TOLERANCE = 1e-12
TABLE = Path("outputs/phase3_final_test_rating_vs_ranking.csv")
CHECKS = Path("outputs/phase3_final_test_rating_vs_ranking_checks.json")


def rating_errors(pairs: pd.DataFrame, methods=RATING_METHODS) -> pd.DataFrame:
    """RMSE and MAE per method on one identical set of observed pairs.

    Every method must have a finite prediction in [0.5, 5] for every row, so
    all methods are scored on exactly the same user-movie pairs.
    """
    require(not pairs.duplicated(["userId", "movieId"]).any(), "duplicate user-movie pair")
    require(np.isfinite(pairs["rating"]).all(), "missing observed rating")
    actual = pairs["rating"].to_numpy(np.float64)
    rows = []
    for method in methods:
        predicted = pairs[f"prediction_{method}"].to_numpy(np.float64)
        require(np.isfinite(predicted).all(), f"{method}: missing prediction for some pair")
        require(predicted.min() >= 0.5 and predicted.max() <= 5.0,
                f"{method}: prediction outside [0.5, 5]")
        error = actual - predicted
        rows.append({"method": method, "pairs": len(pairs),
                     "rmse": float(np.sqrt(np.mean(error * error))),
                     "mae": float(np.mean(np.abs(error)))})
    return pd.DataFrame(rows)


def check_against_saved(errors: pd.DataFrame, saved: pd.DataFrame) -> dict:
    """Largest absolute RMSE/MAE gaps from rating_metrics.csv; raise on mismatch."""
    saved = saved.set_index("method")
    gaps = {"rmse": 0.0, "mae": 0.0}
    for _, row in errors.iterrows():
        require(row["pairs"] == saved.loc[row["method"], "pairs"],
                f"{row['method']}: pair count differs from rating_metrics.csv")
        for metric in gaps:
            gap = abs(row[metric] - saved.loc[row["method"], metric])
            require(gap <= TOLERANCE, f"{row['method']}: {metric} differs by {gap:.3g}")
            gaps[metric] = max(gaps[metric], float(gap))
    return gaps


def pairwise_order(table: pd.DataFrame) -> pd.DataFrame:
    """For each model pair: which is better on NDCG@10 (higher), RMSE and MAE (lower)."""
    values = table.set_index("method")
    rows = []
    for a, b in combinations(values.index, 2):
        def better(metric, higher):
            x, y = values.loc[a, metric], values.loc[b, metric]
            if x == y:
                return "tie"
            return a if (x > y) == higher else b

        ndcg = better("ndcg_at_10", True)
        rmse_winner, mae_winner = better("rmse", False), better("mae", False)
        rows.append({"first": a, "second": b, "better_ndcg": ndcg, "better_rmse": rmse_winner,
                     "better_mae": mae_winner, "rmse_agrees_with_ndcg": rmse_winner == ndcg,
                     "mae_agrees_with_ndcg": mae_winner == ndcg})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_analysis_paths(parser)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / TABLE.name
    checks_path = args.output_dir / CHECKS.name
    record, hashes = verify_final_test(args.run_dir)
    print(f"ok  final-test status complete; {len(record['output_sha256'])} saved output hashes verified")
    pairs = pd.read_csv(args.run_dir / "rating_pairs.csv.gz")
    recorded = record["rating_evaluation"]
    require(len(pairs) == EXPECTED_PAIRS == recorded["counts"]["rating_pairs"], "pair count")
    users = pd.read_csv(args.run_dir / "per_user_metrics.csv")
    require(len(users) == EXPECTED_USERS, "cohort size")
    require(set(pairs["userId"]) == set(users["userId"]), "rating-pair users differ from cohort")
    require(int((pairs["rating"] <= 3).sum()) == recorded["counts"]["rating_pairs_at_or_below_3"],
            "count of ratings at or below 3")
    prediction_columns = sorted(c for c in pairs.columns if c.startswith("prediction_"))
    require(prediction_columns == sorted(f"prediction_{m}" for m in RATING_METHODS),
            "unexpected prediction columns")

    errors = rating_errors(pairs)
    saved = pd.read_csv(args.run_dir / "rating_metrics.csv")
    require(set(saved.loc[saved["rmse"].notna(), "method"]) == set(RATING_METHODS),
            "methods with saved rating metrics differ")
    popularity = saved.set_index("method").loc["popularity"]
    require(pd.isna(popularity["rmse"]) and pd.isna(popularity["mae"]),
            "popularity should have no rating metrics")
    gaps = check_against_saved(errors, saved)
    print(f"ok  four methods on the same {len(pairs):,} pairs; max |recomputed - saved| "
          f"RMSE {gaps['rmse']:.1e}, MAE {gaps['mae']:.1e}")

    summary = pd.read_csv(args.run_dir / "summary_metrics.csv").set_index("method")
    for method in (*RATING_METHODS, "popularity"):
        require(abs(users[f"ndcg_at_10_{method}"].mean()
                    - summary.loc[method, "mean_ndcg_at_10"]) <= TOLERANCE,
                f"{method}: saved NDCG@10 summary disagrees with per-user values")

    table = errors.copy()
    table["ndcg_at_10"] = [float(summary.loc[m, "mean_ndcg_at_10"]) for m in table["method"]]
    table["rmse_rank"] = table["rmse"].rank(method="min").astype(int)
    table["mae_rank"] = table["mae"].rank(method="min").astype(int)
    table["ndcg_rank"] = table["ndcg_at_10"].rank(method="min", ascending=False).astype(int)
    order = pairwise_order(table)
    popularity_row = {"method": "popularity", "ndcg_at_10":
                      float(summary.loc["popularity", "mean_ndcg_at_10"])}
    out = pd.concat([table, pd.DataFrame([popularity_row])], ignore_index=True)
    for column in ("pairs", "rmse_rank", "mae_rank", "ndcg_rank"):
        out[column] = out[column].astype("Int64")
    out.to_csv(table_path, index=False, lineterminator="\n")

    rows_direct = int(pairs["item_cf_scored_directly"].sum())
    require(rows_direct == recorded["item_cf_pairs_scored_directly"], "direct-pair count")
    ndcg = dict(zip(table["method"], table["ndcg_at_10"]))
    checks = {
        "task": "P3.5 final-test rating error versus ranking (descriptive)",
        "evaluated_users": len(users),
        "rating_pairs": len(pairs),
        "rating_pairs_at_or_below_3": int((pairs["rating"] <= 3).sum()),
        "item_cf_pairs_scored_directly": rows_direct,
        "item_cf_pairs_fallback_filled": len(pairs) - rows_direct,
        "max_abs_difference_from_rating_metrics": gaps,
        "ranks_are_among_the_four_rating_methods": True,
        "popularity_ndcg_rank_among_five": int(
            1 + sum(v > popularity_row["ndcg_at_10"] for v in ndcg.values())),
        "pairwise_order": order.to_dict(orient="records"),
        "pairs_where_rmse_agrees_with_ndcg": int(order["rmse_agrees_with_ndcg"].sum()),
        "pairs_where_mae_agrees_with_ndcg": int(order["mae_agrees_with_ndcg"].sum()),
        "model_pairs_compared": len(order),
        "input_sha256": hashes,
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__},
    }
    checks_path.write_bytes((json.dumps(checks, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    print(out.to_string(index=False))
    print(order.to_string(index=False))
    print(f"Item-CF rating pairs scored directly: {rows_direct:,}; fallback-filled "
          f"{len(pairs) - rows_direct:,}")
    print(f"Saved {table_path} and {checks_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
