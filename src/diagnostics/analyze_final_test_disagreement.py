"""P3.4 model disagreement on the 2018-2019 final test (descriptive).

Same definitions as the 2017 analysis (src/diagnostics/analyze_disagreement.py), reused
here: top-10 overlap between the saved MF, Item-CF and w = 0.2 hybrid lists,
and per-user Spearman correlation between the MF and fallback-filled Item-CF
scores over all eligible candidates (average ranks for ties; no sampling).

Inputs: outputs/final_test/ (hash-checked), the saved component grid cache and,
for the pre-2018 rated-movie mask only, the saved pre-2018 Item-CF artifact.
No model is fitted, built or scored and ratings.csv is not opened.

Outputs (2017 files are not touched):
- outputs/phase3_final_test_disagreement_results.csv
- outputs/phase3_final_test_disagreement_per_user.csv
- outputs/phase3_final_test_disagreement_checks.json
Run from the project root: python -m src.diagnostics.analyze_final_test_disagreement
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.diagnostics.analyze_disagreement import (
    PAIRS,
    check_not_rated,
    overlap_counts,
    results_table,
    spearman_eligible,
    top10_sets,
)
from src.diagnostics.final_test_inputs import (
    ARTIFACTS,
    EXPECTED_USERS,
    FINAL_TEST,
    add_analysis_paths,
    load_grids,
    load_rated_structure,
    require,
    seen_mask,
    verify_final_test,
)

LIST_FILES = {"mf": "top10_matrix_factorization.csv", "item_cf": "top10_item_cf.csv",
              "hybrid": "top10_hybrid.csv"}
RESULTS = Path("outputs/phase3_final_test_disagreement_results.csv")
PER_USER = Path("outputs/phase3_final_test_disagreement_per_user.csv")
CHECKS = Path("outputs/phase3_final_test_disagreement_checks.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_analysis_paths(parser)
    parser.add_argument("--artifact-dir", type=Path,
                        help="directory containing the run's models/ and grids/")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / RESULTS.name
    per_user_path = args.output_dir / PER_USER.name
    checks_path = args.output_dir / CHECKS.name
    record, hashes = verify_final_test(args.run_dir)
    print(f"ok  final-test status complete; {len(record['output_sha256'])} saved output hashes verified")
    require(record["frozen_configuration"]["item_cf_weight"] == 0.2, "hybrid weight is not 0.2")
    per_user_saved = pd.read_csv(args.run_dir / "per_user_metrics.csv").sort_values("userId")
    users = per_user_saved["userId"].to_numpy()
    require(len(users) == EXPECTED_USERS, "unexpected cohort size")

    item_cf_path = Path(record["model_artifacts"]["item_cf"]["path"])
    grid_path = Path(record["component_grid_cache"]["path"])
    artifact_dir = args.artifact_dir
    if artifact_dir is None and args.run_dir.resolve() == FINAL_TEST.resolve():
        artifact_dir = ARTIFACTS
    if artifact_dir is not None:
        item_cf_path = artifact_dir / "models" / item_cf_path.name
        grid_path = artifact_dir / "grids" / grid_path.name
    structure = load_rated_structure(
        item_cf_path, record["model_artifacts"]["item_cf"]["content_sha256"],
        record["data_identity"]["pre_2018_training_history"])
    grids = load_grids(grid_path, record)
    require(np.array_equal(grids["users"], users), "grid user order differs from the cohort")
    movie_ids = grids["movie_ids"]
    seen, rated_total = seen_mask(*structure, users, movie_ids)
    del structure
    n_eligible = (~seen).sum(axis=1)
    require(np.array_equal(n_eligible, per_user_saved["eligible_candidates"].to_numpy()),
            "rated mask does not reproduce the saved eligible-candidate counts")
    require(np.array_equal(rated_total, per_user_saved["pre_2018_rating_count"].to_numpy()),
            "rated mask does not reproduce the saved pre-2018 rating counts")
    print("ok  pre-2018 rated mask reproduces every user's eligible-candidate and rating counts")

    sets = {}
    for name, file_name in LIST_FILES.items():
        sets[name] = top10_sets(pd.read_csv(args.run_dir / file_name), users, name)
        check_not_rated(sets[name], movie_ids, seen, name)
    print("ok  all three saved list sets: 10 distinct catalogue movies, none rated before 2018")

    direct = grids["item_cf_direct"]
    direct_eligible = (direct & ~seen).sum(axis=1)
    fallback = json.loads((args.run_dir / "fallback_counts.json").read_text(encoding="utf-8"))
    require(int((~direct).sum()) == fallback["item_cf_filled_cells"], "filled-cell count differs")
    require(int(n_eligible.sum()) == fallback["eligible_candidate_pairs"], "eligible pairs differ")
    require(int((~direct & ~seen).sum()) == fallback["item_cf_filled_eligible_pairs"],
            "filled eligible pairs differ")
    require(grids["fallback_counts"]["mf"] == 0, "MF scores were fallback-filled")
    print("ok  direct/fallback counts reproduce fallback_counts.json exactly")

    summary = pd.read_csv(args.run_dir / "summary_metrics.csv").set_index("method")
    top_slots = {}
    column_of = pd.Series(np.arange(len(movie_ids)), index=movie_ids)
    for name, method in (("mf", "matrix_factorization"), ("item_cf", "item_cf"),
                         ("hybrid", "hybrid")):
        count = sum(int(direct[row, column_of.reindex(list(movies)).to_numpy()].sum())
                    for row, movies in enumerate(sets[name]))
        require(count == summary.loc[method, "direct_item_cf_slots"],
                f"{name}: direct top-10 slot count differs from summary_metrics.csv")
        top_slots[name] = {"direct_slots": count, "slots": 10 * len(users)}

    overlaps = {f"{a}_vs_{b}": overlap_counts(sets[a], sets[b]) for a, b in PAIRS}
    rho, eligible_again = spearman_eligible(grids["mf"], grids["item_cf"], seen)
    require(np.array_equal(eligible_again, n_eligible), "eligible counts changed")

    per_user = pd.DataFrame({
        "userId": users, **{f"overlap_{k}": v for k, v in overlaps.items()},
        "spearman_mf_item_cf": rho, "eligible_candidates": n_eligible,
        "item_cf_direct_candidates": direct_eligible,
        "item_cf_direct_share": direct_eligible / n_eligible,
    })
    table = results_table(overlaps, rho)
    table.to_csv(results_path, index=False, lineterminator="\n")
    per_user.to_csv(per_user_path, index=False, lineterminator="\n")

    share = per_user["item_cf_direct_share"]
    total_direct, total_eligible = int(direct_eligible.sum()), int(n_eligible.sum())
    checks = {
        "task": "P3.4 final-test model disagreement (descriptive)",
        "evaluated_users": len(users),
        "catalogue_movies": len(movie_ids),
        "eligible_candidate_pairs": total_eligible,
        "eligible_per_user": {"min": int(n_eligible.min()), "median": float(np.median(n_eligible)),
                              "max": int(n_eligible.max())},
        "spearman": {"sampled": False, "ties": "average ranks",
                     "users_undefined": int(np.isnan(rho).sum())},
        "item_cf_direct_eligible_pairs": total_direct,
        "item_cf_direct_share_of_eligible_pairs": total_direct / total_eligible,
        "item_cf_fallback_share_of_eligible_pairs": 1 - total_direct / total_eligible,
        "per_user_direct_share": {
            "mean": float(share.mean()), "median": float(share.median()),
            "p25": float(share.quantile(0.25)), "p75": float(share.quantile(0.75)),
            "min": float(share.min()), "max": float(share.max()),
            "users_with_no_direct_candidate": int((direct_eligible == 0).sum())},
        "direct_top10_slots": top_slots,
        "users_with_identical_mf_hybrid_sets": int((overlaps["mf_vs_hybrid"] == 10).sum()),
        "grid_cache_content_sha256": record["component_grid_cache"]["content_sha256"],
        "item_cf_artifact_content_sha256":
            record["model_artifacts"]["item_cf"]["content_sha256"],
        "input_sha256": hashes,
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__},
    }
    checks_path.write_bytes((json.dumps(checks, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    print(table.dropna(axis=1, how="all").to_string(index=False))
    for key in ("eligible_candidate_pairs", "eligible_per_user", "item_cf_direct_eligible_pairs",
                "item_cf_direct_share_of_eligible_pairs", "per_user_direct_share",
                "direct_top10_slots", "users_with_identical_mf_hybrid_sets", "spearman"):
        print(f"{key}: {checks[key]}")
    print(f"Saved {results_path}, {per_user_path} and {checks_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
