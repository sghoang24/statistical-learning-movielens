"""P3.7 user-history subgroups on the saved 2018-2019 final test (exploratory).

Groups use only each user's number of ratings before 2017 (all movies), saved
by P3.9. Thresholds 5, 10 and 20 are the Phase 1 sensitivity cutoffs (P1.2,
P1.5; 1+ is the full cohort). The "at least" groups are nested and overlap;
"below" groups are their complements; the disjoint bands partition the cohort.

For each group: users, mean NDCG@10 and Recall@10 of the saved hybrid and MF
scores, and the mean paired hybrid - MF differences. No interval or test is
computed. No model is fitted or scored; outputs/final_test/ is only read.

Outputs:
- outputs/phase3_history_subgroups.csv
- outputs/phase3_history_subgroups_checks.json
Run from the project root: python -m src.diagnostics.analyze_history_subgroups
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.diagnostics.final_test_inputs import (
    EXPECTED_USERS,
    add_analysis_paths,
    require,
    verify_final_test,
)

TABLE = Path("outputs/phase3_history_subgroups.csv")
CHECKS = Path("outputs/phase3_history_subgroups_checks.json")
COUNT = "pre_2017_rating_count"
TOLERANCE = 1e-12
# (view, label, lowest count, highest count or None)
GROUPS = (
    ("nested_at_least", "1+ (full cohort)", 1, None),
    ("nested_at_least", "5+", 5, None),
    ("nested_at_least", "10+", 10, None),
    ("nested_at_least", "20+", 20, None),
    ("below_threshold", "below 5 (1-4)", 1, 4),
    ("below_threshold", "below 10 (1-9)", 1, 9),
    ("below_threshold", "below 20 (1-19)", 1, 19),
    ("disjoint_band", "1-4", 1, 4),
    ("disjoint_band", "5-9", 5, 9),
    ("disjoint_band", "10-19", 10, 19),
    ("disjoint_band", "20+", 20, None),
)
MEASURES = {"ndcg": ("ndcg_at_10_hybrid", "ndcg_at_10_matrix_factorization"),
            "recall": ("recall_at_10_hybrid", "recall_at_10_matrix_factorization")}


def join_by_user(history: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per user, matched on userId; both inputs must hold the same users once."""
    for name, frame in (("history", history), ("scores", scores)):
        require(not frame["userId"].duplicated().any(), f"{name}: duplicate userId")
        require(not frame.isna().any().any(), f"{name}: missing value")
    require(set(history["userId"]) == set(scores["userId"]), "history and score users differ")
    joined = history.merge(scores, on="userId", validate="one_to_one")
    require((joined[COUNT] >= 1).all(), "a user has no rating before 2017")
    return joined.sort_values("userId").reset_index(drop=True)


def members(joined: pd.DataFrame, low: int, high) -> pd.DataFrame:
    keep = joined[COUNT] >= low
    if high is not None:
        keep &= joined[COUNT] <= high
    return joined.loc[keep]


def subgroup_table(joined: pd.DataFrame, groups=GROUPS) -> pd.DataFrame:
    rows = []
    for view, label, low, high in groups:
        part = members(joined, low, high)
        counts = part[COUNT]
        row = {"view": view, "group": label, "min_pre_2017_ratings": low,
               "max_pre_2017_ratings": high, "users": len(part),
               "share_of_cohort": len(part) / len(joined),
               "observed_min_count": counts.min() if len(part) else None,
               "median_count": counts.median() if len(part) else None,
               "observed_max_count": counts.max() if len(part) else None}
        for measure, (hybrid, mf) in MEASURES.items():
            difference = part[hybrid] - part[mf]
            row[f"mean_{measure}_hybrid"] = part[hybrid].mean()
            row[f"mean_{measure}_mf"] = part[mf].mean()
            row[f"mean_paired_{measure}_difference"] = difference.mean()
        difference = part[MEASURES["ndcg"][0]] - part[MEASURES["ndcg"][1]]
        row["users_ndcg_higher_hybrid"] = int((difference > 0).sum())
        row["users_ndcg_lower_hybrid"] = int((difference < 0).sum())
        row["users_ndcg_equal"] = int((difference == 0).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("max_pre_2017_ratings", "observed_min_count", "observed_max_count"):
        table[column] = table[column].astype("Int64")
    return table


def check_partitions(table: pd.DataFrame, n_users: int) -> None:
    """Bands account for everyone once; each 'at least' + 'below' pair is the cohort."""
    by = table.set_index(["view", "group"])
    full = by.loc[("nested_at_least", "1+ (full cohort)")]
    require(full["users"] == n_users, "full cohort size")
    bands = table[table["view"] == "disjoint_band"]
    require(bands["users"].sum() == n_users, "disjoint bands do not account for every user")
    for threshold in (5, 10, 20):
        above = by.loc[("nested_at_least", f"{threshold}+")]
        below = by.loc[("below_threshold", f"below {threshold} (1-{threshold - 1})")]
        require(above["users"] + below["users"] == n_users, f"{threshold}: groups do not add up")
    for column in [c for c in table.columns if c.startswith("mean_")]:
        filled = bands[bands["users"] > 0]
        rebuilt = float((filled[column] * filled["users"]).sum() / n_users)
        require(abs(rebuilt - full[column]) <= TOLERANCE,
                f"user-weighted bands do not rebuild the full-cohort {column}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_analysis_paths(parser)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / TABLE.name
    checks_path = args.output_dir / CHECKS.name
    record, hashes = verify_final_test(args.run_dir)
    print(f"ok  final-test status complete; {len(record['output_sha256'])} saved output hashes verified")
    per_user = pd.read_csv(args.run_dir / "per_user_metrics.csv")
    score_columns = [c for pair in MEASURES.values() for c in pair]
    joined = join_by_user(per_user[["userId", COUNT]], per_user[["userId", *score_columns]])
    positives = pd.read_csv(args.run_dir / "test_positives.csv")
    require(len(joined) == EXPECTED_USERS == record["data_identity"]["cohort"]["n_users"],
            "evaluated-user count")
    require(set(joined["userId"]) == set(positives["userId"]), "users differ from test cohort")
    print(f"ok  joined by userId: all {len(joined):,} evaluated users accounted for once")

    table = subgroup_table(joined)
    check_partitions(table, EXPECTED_USERS)
    print("ok  bands and above/below pairs add up to the cohort; weighted band means rebuild "
          "the full-cohort means")

    summary = pd.read_csv(args.run_dir / "summary_metrics.csv").set_index("method")
    full = table.iloc[0]
    gaps = {}
    for column, saved in (
        ("mean_ndcg_hybrid", summary.loc["hybrid", "mean_ndcg_at_10"]),
        ("mean_ndcg_mf", summary.loc["matrix_factorization", "mean_ndcg_at_10"]),
        ("mean_recall_hybrid", summary.loc["hybrid", "mean_recall_at_10"]),
        ("mean_recall_mf", summary.loc["matrix_factorization", "mean_recall_at_10"]),
        ("mean_paired_ndcg_difference", summary.loc["hybrid", "mean_ndcg_at_10"]
         - summary.loc["matrix_factorization", "mean_ndcg_at_10"]),
        ("mean_paired_recall_difference", summary.loc["hybrid", "mean_recall_at_10"]
         - summary.loc["matrix_factorization", "mean_recall_at_10"]),
    ):
        gaps[column] = float(full[column] - saved)
        require(abs(gaps[column]) <= TOLERANCE, f"full cohort {column} does not reproduce P3.9")
    largest = max(abs(v) for v in gaps.values())
    print(f"ok  full cohort reproduces P3.9 summary (largest |difference| {largest:.1e})")

    table.to_csv(table_path, index=False, lineterminator="\n")
    checks = {
        "task": "P3.7 exploratory user-history subgroups (final test)",
        "grouping_variable": "number of the user's ratings before 2017-01-01 UTC, all movies",
        "threshold_source": "P1.2 and P1.5 sensitivity cutoffs (5, 10, 20; 1+ is the full "
                            "cohort). Not recorded in the frozen P3.3 draft or run record.",
        "evaluated_users": len(joined),
        "pre_2017_count": {"min": int(joined[COUNT].min()),
                           "median": float(joined[COUNT].median()),
                           "max": int(joined[COUNT].max())},
        "full_cohort_minus_p39_summary": gaps,
        "intervals_or_tests_computed": False,
        "input_sha256": hashes,
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__},
    }
    checks_path.write_bytes((json.dumps(checks, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    shown = ["view", "group", "users", "mean_ndcg_hybrid", "mean_ndcg_mf",
             "mean_paired_ndcg_difference", "mean_recall_hybrid", "mean_recall_mf",
             "mean_paired_recall_difference", "users_ndcg_higher_hybrid",
             "users_ndcg_lower_hybrid", "users_ndcg_equal"]
    print(table[shown].to_string(index=False))
    print(f"Saved {table_path} and {checks_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
