"""P3.6 catalogue exposure of the saved P3.9 final-test recommendation lists.

Recalculates, with its own formulas (no ``src.metrics`` or pipeline code), for
the five ranked methods: distinct recommended movies, coverage of the fixed
catalogue, returned slots and the share of slots outside the most-rated movies
by pre-2017 rating count; then compares them with the saved
``summary_metrics.csv``. No model is fitted or scored; final-test outputs are
only read.

Definitions (P1.5)
- Coverage = distinct movies across all evaluated users' lists / 17,965.
- Popular head = the first ceil(17,965 / 5) = 3,593 catalogue movies ordered by
  pre-2017 rating count descending, then movieId ascending.
- Less-popular exposure = returned slots outside the head / all returned slots.
  A movie shown to 100 users contributes 100 slots.

Inputs: outputs/final_test/ (run_record.json, summary_metrics.csv,
per_user_metrics.csv, top10_<method>.csv) and data/processed/eligible_movies.csv.
Each is checked against a SHA-256 in run_record.json (run_record.json itself has
no saved hash).

Output: outputs/phase3_exposure_summary.csv. Exit code 1 on any mismatch.
Run from the project root: python -m src.analyze_exposure
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FINAL_TEST = Path("outputs/final_test")
CATALOGUE = Path("data/processed/eligible_movies.csv")
OUTPUT = Path("outputs/phase3_exposure_summary.csv")
METHODS = ("hybrid", "matrix_factorization", "item_cf", "popularity", "bias")
CATALOGUE_SIZE = 17_965
HEAD_SIZE = 3_593
LIST_LENGTH = 10
TOLERANCE = 1e-12  # on fractions; counts must match exactly


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"STOP: {message}")


def popular_head(catalogue: pd.DataFrame, size: int = HEAD_SIZE):
    """Head movie IDs and a description of the boundary."""
    movie = catalogue["movieId"].to_numpy()
    count = catalogue["pre_2017_rating_count"].to_numpy()
    order = np.lexsort((movie, -count))  # count descending, then movieId ascending
    last_in, first_out = int(count[order[size - 1]]), int(count[order[size]])
    boundary = {
        "last_included_count": last_in,
        "first_excluded_count": first_out,
        "movies_with_last_included_count": int((count == last_in).sum()),
        # The movieId rule changes membership only if equal counts straddle the cut.
        "tie_split_by_cut": last_in == first_out,
    }
    return set(movie[order[:size]].tolist()), boundary


def exposure(top10: pd.DataFrame, catalogue_ids: set, head: set, users: set, name: str) -> dict:
    require(set(top10["userId"]) == users, f"{name}: list users differ from the cohort")
    require(not top10.duplicated(["userId", "movieId"]).any(), f"{name}: repeated movie in a list")
    require(not top10.duplicated(["userId", "rank"]).any(), f"{name}: repeated rank in a list")
    require(top10.groupby("userId").size().max() <= LIST_LENGTH, f"{name}: list longer than 10")
    require(set(top10["movieId"]) <= catalogue_ids, f"{name}: movie outside the catalogue")
    slots = len(top10)
    outside = int((~top10["movieId"].isin(head)).sum())
    distinct = int(top10["movieId"].nunique())
    return {
        "evaluated_users": len(users),
        "distinct_movies": distinct,
        "catalogue_size": CATALOGUE_SIZE,
        "coverage_fraction": distinct / CATALOGUE_SIZE,
        "returned_slots": slots,
        "less_popular_slots": outside,
        "less_popular_share": outside / slots,
        "distinct_less_popular_movies": int(top10.loc[~top10["movieId"].isin(head),
                                                      "movieId"].nunique()),
    }


def main() -> int:
    record = json.loads((FINAL_TEST / "run_record.json").read_text(encoding="utf-8"))
    names = ["summary_metrics.csv", "per_user_metrics.csv",
             *[f"top10_{m}.csv" for m in METHODS]]
    for name in names:
        require(sha256(FINAL_TEST / name) == record["output_sha256"][name],
                f"{name} does not match its hash in run_record.json")
    require(sha256(CATALOGUE) == record["data_identity"]["catalogue_file_sha256"],
            "eligible_movies.csv is not the catalogue recorded for the final run")
    print(f"ok  {len(names)} final-test files and the catalogue match the run record hashes")

    catalogue = pd.read_csv(CATALOGUE)
    require(len(catalogue) == CATALOGUE_SIZE and catalogue["movieId"].is_unique,
            "unexpected catalogue size or duplicate movie IDs")
    require((CATALOGUE_SIZE + 4) // 5 == HEAD_SIZE, "head size is not ceil(N/5)")
    head, boundary = popular_head(catalogue)
    users = set(pd.read_csv(FINAL_TEST / "per_user_metrics.csv")["userId"])
    require(len(users) == record["data_identity"]["cohort"]["n_users"], "evaluated-user count")
    print(f"ok  catalogue {CATALOGUE_SIZE:,}; head {len(head):,}; less popular "
          f"{CATALOGUE_SIZE - len(head):,}; evaluated users {len(users):,}")
    print(f"    boundary: {boundary}")

    saved = pd.read_csv(FINAL_TEST / "summary_metrics.csv").set_index("method")
    require(set(saved.index) == set(METHODS), "summary methods differ")
    rows, mismatches = [], []
    for method in METHODS:
        result = exposure(pd.read_csv(FINAL_TEST / f"top10_{method}.csv"),
                          set(catalogue["movieId"]), head, users, method)
        row = saved.loc[method]
        for mine, theirs, limit in (
            ("evaluated_users", "users", 0),
            ("distinct_movies", "coverage_movies", 0),
            ("returned_slots", "returned_slots", 0),
            ("coverage_fraction", "coverage_fraction", TOLERANCE),
            ("less_popular_share", "less_popular_exposure", TOLERANCE),
        ):
            if abs(result[mine] - row[theirs]) > limit:
                mismatches.append(f"{method}: {mine} {result[mine]!r} vs saved {row[theirs]!r}")
        rows.append({"row": method, **result})

    table = pd.DataFrame(rows).set_index("row")
    hybrid, mf = table.loc["hybrid"], table.loc["matrix_factorization"]
    difference = {"row": "hybrid_minus_matrix_factorization"}
    for column in table.columns:
        difference[column] = hybrid[column] - mf[column]
    for column in ("evaluated_users", "catalogue_size", "returned_slots"):
        require(difference[column] == 0, f"hybrid and MF differ in {column}")
    out = pd.concat([table.reset_index(), pd.DataFrame([difference])], ignore_index=True)
    integer_columns = [c for c in table.columns if c not in
                       ("coverage_fraction", "less_popular_share")]
    out[integer_columns] = out[integer_columns].astype("Int64")
    out["popular_head_size"] = pd.array([HEAD_SIZE] * len(out), dtype="Int64")
    # Shared quantities have no meaningful difference: leave them blank in that row.
    shared = ["evaluated_users", "catalogue_size", "returned_slots", "popular_head_size"]
    out.loc[out["row"] == difference["row"], shared] = pd.NA
    out.to_csv(OUTPUT, index=False, lineterminator="\n")

    print(out.drop(columns=["catalogue_size", "popular_head_size"]).to_string(index=False))
    if mismatches:
        print(f"FAIL: {len(mismatches)} mismatch(es) with summary_metrics.csv")
        for line in mismatches:
            print(f"  - {line}")
        return 1
    print("PASS: users, distinct movies and slots match summary_metrics.csv exactly; "
          f"coverage and less-popular share match within {TOLERANCE:g}")
    print(f"Saved {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
