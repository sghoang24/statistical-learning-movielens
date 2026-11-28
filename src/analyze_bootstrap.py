"""P3.8 paired user-level bootstrap on the saved P3.9 final-test results.

Prespecified in the frozen configuration (read from the run record and checked
here): statistic = mean over evaluated users of
d_u = NDCG@10_hybrid,u - NDCG@10_MF,u; 10,000 resamples of n users with
replacement; numpy.random.default_rng(42); two-sided 95% percentile interval
(2.5th and 97.5th percentiles, NumPy's default linear interpolation).

Implementation order, fixed before any interval was computed: users are sorted
by userId; one generator is used; each resample draws its n user indices with
one call ``rng.integers(0, n, size=n)``; each index brings that user's paired
difference d_u.

Bounds are compared with 0 and the frozen margin using strict inequalities.
This script makes no overall trade-off conclusion (P3.10). It fits and scores
no model and only reads outputs/final_test/.

Output: outputs/phase3_bootstrap_results.json (no timestamps, so a rerun with
the same inputs and libraries reproduces it byte for byte).
Run from the project root: python -m src.analyze_bootstrap
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FINAL_TEST = Path("outputs/final_test")
OUTPUT = Path("outputs/phase3_bootstrap_results.json")
EXPECTED_USERS = 4_535
RESAMPLES = 10_000
SEED = 42
PERCENTILES = (2.5, 97.5)
MARGIN = 0.01
TOLERANCE = 1e-12
HYBRID, MF = "ndcg_at_10_hybrid", "ndcg_at_10_matrix_factorization"
FROZEN_UNCERTAINTY = {
    "interval": "two-sided 95% percentile (2.5th and 97.5th percentiles)",
    "method": "paired user-level bootstrap on the final-test cohort",
    "proposed_implementation": "numpy.random.default_rng(42); resample user indices; "
                               "numpy.percentile default (linear) interpolation",
    "resample_size": "number of evaluated test users, with replacement",
    "resamples": RESAMPLES,
    "seed": SEED,
    "statistic": "mean of d_u = NDCG@10_hybrid(u) - NDCG@10_MF(u)",
}


def paired_differences(hybrid: pd.DataFrame, comparator: pd.DataFrame) -> pd.Series:
    """d_u = hybrid - comparator, matched by userId, ordered by ascending userId.

    Each frame has columns ``userId`` and ``ndcg``; both must hold exactly the
    same users, once each.
    """
    for name, frame in (("hybrid", hybrid), ("comparator", comparator)):
        if frame["userId"].duplicated().any():
            raise ValueError(f"{name}: duplicate userId")
        if not np.isfinite(frame["ndcg"]).all():
            raise ValueError(f"{name}: non-finite NDCG")
    if set(hybrid["userId"]) != set(comparator["userId"]):
        raise ValueError("Hybrid and comparator users differ.")
    joined = hybrid.merge(comparator, on="userId", suffixes=("_hybrid", "_comparator"),
                          validate="one_to_one").sort_values("userId")
    return pd.Series((joined["ndcg_hybrid"] - joined["ndcg_comparator"]).to_numpy(float),
                     index=joined["userId"].to_numpy(), name="d")


def bootstrap_means(d: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    """Means of ``resamples`` samples of len(d) paired differences, with replacement."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(resamples)
    for b in range(resamples):
        means[b] = d[rng.integers(0, n, size=n)].mean()
    return means


def percentile_interval(means: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(means, PERCENTILES)  # default: linear interpolation
    return float(lower), float(upper)


def compare_bounds(lower: float, upper: float, margin: float = MARGIN) -> dict:
    """Strict comparisons of both bounds with zero and the practical margin."""
    return {
        "lower_gt_zero": lower > 0,
        "lower_lt_zero": lower < 0,
        "upper_gt_zero": upper > 0,
        "upper_lt_zero": upper < 0,
        "lower_gt_margin": lower > margin,
        "lower_lt_margin": lower < margin,
        "upper_gt_margin": upper > margin,
        "upper_lt_margin": upper < margin,
        "interval_strictly_contains_zero": lower < 0 < upper,
        "interval_strictly_contains_margin": lower < margin < upper,
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"STOP: {message}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    record_path = FINAL_TEST / "run_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    status = json.loads((FINAL_TEST / "RUN_STATUS.json").read_text(encoding="utf-8"))
    require(status["status"] == "complete", "final-test run is not complete")
    for name, expected in record["output_sha256"].items():
        require(sha256(FINAL_TEST / name) == expected, f"{name} differs from its saved hash")
    print(f"ok  {len(record['output_sha256'])} final-test files match their saved hashes")

    frozen = record["frozen_configuration"]
    require(frozen["uncertainty"] == FROZEN_UNCERTAINTY, "saved bootstrap method differs")
    require(frozen["practical_margin"] == MARGIN, "saved practical margin differs")
    require(frozen["comparator"] == "matrix_factorization", "saved comparator is not MF")

    users = pd.read_csv(FINAL_TEST / "per_user_metrics.csv")
    series = [users[["userId", column]].rename(columns={column: "ndcg"}) for column in (HYBRID, MF)]
    d = paired_differences(*series)
    require(len(d) == EXPECTED_USERS == record["data_identity"]["cohort"]["n_users"],
            "unexpected number of evaluated users")
    positives = pd.read_csv(FINAL_TEST / "test_positives.csv")
    require(set(d.index) == set(positives["userId"]), "users differ from the test cohort")
    stored = users.set_index("userId")["ndcg_diff_hybrid_minus_mf"].reindex(d.index)
    require(np.abs(stored.to_numpy() - d.to_numpy()).max() <= TOLERANCE,
            "saved paired-difference column disagrees")

    summary = pd.read_csv(FINAL_TEST / "summary_metrics.csv").set_index("method")
    saved_difference = float(summary.loc["hybrid", "mean_ndcg_at_10"]
                             - summary.loc["matrix_factorization", "mean_ndcg_at_10"])
    observed = float(d.to_numpy().mean())
    require(abs(observed - saved_difference) <= TOLERANCE,
            f"mean d_u {observed!r} != summary difference {saved_difference!r}")
    print(f"ok  paired {len(d):,} users; mean d_u {observed!r} vs summary "
          f"{saved_difference!r} (difference {observed - saved_difference:.1e})")

    means = bootstrap_means(d.to_numpy())
    lower, upper = percentile_interval(means)
    comparisons = compare_bounds(lower, upper)
    result = {
        "task": "P3.8 paired user-level bootstrap on the P3.9 final test",
        "method": {**FROZEN_UNCERTAINTY,
                   "user_order": "ascending userId",
                   "draws": "one rng.integers(0, n, size=n) call per resample",
                   "percentiles": list(PERCENTILES)},
        "evaluated_users": len(d),
        "mean_ndcg_at_10": {
            "hybrid": float(summary.loc["hybrid", "mean_ndcg_at_10"]),
            "matrix_factorization": float(summary.loc["matrix_factorization", "mean_ndcg_at_10"]),
        },
        "observed_mean_difference": observed,
        "summary_file_difference": saved_difference,
        "observed_minus_summary": observed - saved_difference,
        "interval_95_percentile": {"lower": lower, "upper": upper},
        "practical_margin": MARGIN,
        "strict_comparisons": comparisons,
        "user_differences": {"positive": int((d > 0).sum()), "negative": int((d < 0).sum()),
                             "zero": int((d == 0).sum())},
        "bootstrap_means_sha256": hashlib.sha256(means.astype("<f8").tobytes()).hexdigest(),
        "input_sha256": {**record["output_sha256"], "run_record.json": sha256(record_path),
                         "RUN_STATUS.json": sha256(FINAL_TEST / "RUN_STATUS.json")},
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__},
        "scope_note": "Interval and threshold comparisons only. The overall trade-off "
                      "conclusion is left to P3.10.",
    }
    OUTPUT.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    print(f"observed mean difference: {observed!r}")
    print(f"95% percentile interval:  [{lower!r}, {upper!r}]")
    for key, value in comparisons.items():
        print(f"  {key}: {value}")
    print(f"Saved {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
