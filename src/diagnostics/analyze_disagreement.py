"""P3.4 descriptive MF / Item-CF / hybrid disagreement on 2017 validation.

No model is fitted, loaded or scored, and nothing is re-ranked into new lists.
Inputs: the saved 2017 cohort files, the P3.1 component-grid cache, the saved
MF and Item-CF (Phase 2) and selected-hybrid (P3.2, w = 0.2) top-10 lists, and
the P3.2 selection record. Pre-2017 ratings are needed for the rated-movie
exclusions and the cache's history check; ``ratings.csv`` is read in chunks and
rows from 2017 onward are dropped as each chunk is read.

Measures (per user, then summarised over users)
- Top-10 overlap: number of movies shared by two saved lists (0-10).
- Candidate-score rank agreement: Spearman rank correlation between the MF and
  the fallback-filled Item-CF component scores over *all* of the user's eligible
  candidates (catalogue minus movies rated before 2017). No sampling. Tied
  scores get average ranks; rho is the Pearson correlation of the two rank
  vectors. It is undefined (excluded and counted) if either vector is constant.

Descriptive only: it does not retune the weight or revise the practical margin.
Run from the project root: python -m src.diagnostics.analyze_disagreement
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.data.ratings import DEFAULT_RATINGS_PATH, RATING_DTYPES
from src.data.splits import VALIDATION_START

OUTPUTS = Path("outputs")
TOP10_FILES = {
    "mf": OUTPUTS / "phase2_validation_matrix_factorization_top10.csv",
    "item_cf": OUTPUTS / "phase2_validation_item_cf_top10.csv",
    "hybrid": OUTPUTS / "phase3_selected_hybrid_top10.csv",
}
SELECTION_FILE = OUTPUTS / "phase3_provisional_selection.json"
RESULTS_FILE = OUTPUTS / "phase3_disagreement_results.csv"
PER_USER_FILE = OUTPUTS / "phase3_disagreement_per_user.csv"
PAIRS = (("mf", "item_cf"), ("mf", "hybrid"), ("item_cf", "hybrid"))
EXPECTED_MF_HYBRID_MEAN = 7.654667224780243
SELECTED_W = 0.2


def load_pre_2017_history(path: Path = DEFAULT_RATINGS_PATH, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Pre-2017 userId/movieId/rating rows in file order; later rows are never kept."""
    chunks = pd.read_csv(path, usecols=list(RATING_DTYPES), dtype=RATING_DTYPES, chunksize=chunksize)
    return pd.concat(
        [c.loc[c["timestamp"] < VALIDATION_START, ["userId", "movieId", "rating"]] for c in chunks],
        ignore_index=True,
    )


def top10_sets(frame: pd.DataFrame, users: np.ndarray, name: str) -> list[set[int]]:
    """One set of 10 movie IDs per user, in ``users`` order, matched by userId."""
    grouped = frame.groupby("userId")["movieId"].agg(list)
    if set(grouped.index) != set(users.tolist()):
        raise ValueError(f"{name}: top-10 users differ from the cohort.")
    lists = grouped.reindex(users).tolist()
    if any(len(m) != 10 or len(set(m)) != 10 for m in lists):
        raise ValueError(f"{name}: every user needs 10 distinct movies.")
    return [set(m) for m in lists]


def check_not_rated(sets: list[set[int]], movie_ids: np.ndarray, seen: np.ndarray, name: str) -> None:
    column = {int(m): i for i, m in enumerate(movie_ids)}
    for row, movies in enumerate(sets):
        if any(m not in column or seen[row, column[m]] for m in movies):
            raise ValueError(f"{name}: a list has a rated or non-catalogue movie.")


def overlap_counts(a: list[set[int]], b: list[set[int]]) -> np.ndarray:
    return np.array([len(x & y) for x, y in zip(a, b, strict=True)], dtype=int)


def spearman_eligible(first: np.ndarray, second: np.ndarray, seen: np.ndarray):
    """Per-user Spearman rho over unseen candidates (average ranks for ties).

    Returns (rho with NaN where undefined, eligible-candidate counts).
    """
    if not (first.shape == second.shape == seen.shape):
        raise ValueError("Score grids and the rated mask must share one shape.")
    rho = np.full(len(first), np.nan)
    n_eligible = (~seen).sum(axis=1)
    for row in range(len(first)):
        keep = ~seen[row]
        a, b = first[row, keep], second[row, keep]
        if a.size < 2 or a.min() == a.max() or b.min() == b.max():
            continue
        rho[row] = np.corrcoef(rankdata(a, method="average"), rankdata(b, method="average"))[0, 1]
    return rho, n_eligible


def results_table(overlaps: dict[str, np.ndarray], rho: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, values in overlaps.items():
        row = {"measure": "top10_overlap_movies", "comparison": name, "users": len(values),
               "mean": values.mean(), "median": np.median(values),
               "p25": np.percentile(values, 25), "p75": np.percentile(values, 75),
               "min": values.min(), "max": values.max()}
        counts = np.bincount(values, minlength=11)
        row.update({f"users_overlap_{k}": int(counts[k]) for k in range(11)})
        rows.append(row)
    valid = rho[np.isfinite(rho)]
    rows.append({"measure": "spearman_all_eligible_candidates", "comparison": "mf_vs_item_cf",
                 "users": len(valid), "mean": valid.mean(), "median": np.median(valid),
                 "p25": np.percentile(valid, 25), "p75": np.percentile(valid, 75),
                 "min": valid.min(), "max": valid.max()})
    table = pd.DataFrame(rows)
    count_columns = [f"users_overlap_{k}" for k in range(11)]
    table[count_columns] = table[count_columns].astype("Int64")
    return table


def main() -> None:
    from src.artifacts import grid_cache
    from src.experiments.run_phase2_validation import build_cohort

    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    if selection["selected_w"] != SELECTED_W:
        raise ValueError(f"Selection record has w={selection['selected_w']}, expected {SELECTED_W}.")

    history = load_pre_2017_history()
    print(f"Pre-2017 history rows: {len(history):,}")
    cohort = build_cohort(history)
    # Verifies history fingerprint, cohort IDs, code and content hashes.
    components = grid_cache.load_existing_component_grids(history, cohort)
    del history
    cache_sha = grid_cache.read_grid_metadata(grid_cache.grid_path()).get("content_sha256")
    if cache_sha != selection["grid_cache"]["content_sha256"]:
        raise ValueError("Grid cache differs from the one used by the P3.2 selection.")

    users, seen = cohort.users, cohort.seen_mask()
    sets = {}
    for name, path in TOP10_FILES.items():
        sets[name] = top10_sets(pd.read_csv(path), users, name)
        check_not_rated(sets[name], cohort.movie_ids, seen, name)
    overlaps = {f"{a}_vs_{b}": overlap_counts(sets[a], sets[b]) for a, b in PAIRS}

    reproduced = float(overlaps["mf_vs_hybrid"].mean())
    recorded = selection["comparison_with_mf_comparator"]["mean_shared_top10_movies"]
    for expected in (EXPECTED_MF_HYBRID_MEAN, recorded):
        if abs(reproduced - expected) > 1e-12:
            raise ValueError(f"MF-hybrid mean overlap {reproduced!r} != saved {expected!r}.")
    print(f"MF-hybrid mean overlap reproduces P3.2: {reproduced!r}")

    rho, n_eligible = spearman_eligible(components.mf, components.item_cf, seen)
    direct = (components.item_cf_direct & ~seen).sum(axis=1)

    per_user = pd.DataFrame({"userId": users, **{f"overlap_{k}": v for k, v in overlaps.items()},
                             "spearman_mf_item_cf": rho, "eligible_candidates": n_eligible,
                             "item_cf_direct_candidates": direct})
    table = results_table(overlaps, rho)
    table.to_csv(RESULTS_FILE, index=False)
    per_user.to_csv(PER_USER_FILE, index=False)

    print(table.dropna(axis=1, how="all").to_string(index=False))
    print(f"Users with undefined rho: {int(np.isnan(rho).sum())}")
    print(f"Eligible candidates per user: min {n_eligible.min():,}, median "
          f"{int(np.median(n_eligible)):,}, max {n_eligible.max():,}; "
          f"total pairs {int(n_eligible.sum()):,}")
    print(f"Eligible candidate pairs with a direct Item-CF score: {direct.sum() / n_eligible.sum():.4%}")
    print(f"Saved {RESULTS_FILE} and {PER_USER_FILE}")


if __name__ == "__main__":
    main()
