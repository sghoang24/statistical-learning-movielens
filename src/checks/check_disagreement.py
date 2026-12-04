"""Focused synthetic check for src/diagnostics/analyze_disagreement.py (no MovieLens data).

Run from the project root with ``python -m src.checks.check_disagreement``.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.diagnostics.analyze_disagreement import (
    check_not_rated,
    overlap_counts,
    spearman_eligible,
    top10_sets,
)
from src.evaluation.pipeline import EvaluationCohort


def main() -> None:
    # Gapped original IDs; user and movie positions differ from the IDs.
    users = [9001, 17, 505]
    movies = np.arange(1, 16) * 111
    catalogue = pd.DataFrame({"movieId": movies, "pre_2017_rating_count": np.arange(15, 0, -1)})
    cohort = EvaluationCohort(catalogue, pd.DataFrame({"userId": users, "movieId": movies[-1]}))
    rated = {17: [111, 222], 505: [333], 9001: [1665, 1554, 1443]}
    cohort.set_history(pd.DataFrame(
        [(u, int(m), 4.0) for u, ms in rated.items() for m in ms],
        columns=["userId", "movieId", "rating"]))
    seen = cohort.seen_mask()
    assert list(cohort.users) == [17, 505, 9001]
    for row, user in enumerate(cohort.users):
        assert set(cohort.movie_ids[seen[row]]) == set(rated[user])

    # Overlap: lists matched by userId even when file rows are shuffled.
    def frame(lists):
        rows = [(u, r + 1, m) for u, ms in lists.items() for r, m in enumerate(ms)]
        out = pd.DataFrame(rows, columns=["userId", "rank", "movieId"])
        return out.sample(frac=1, random_state=1)

    eligible = {u: [int(m) for m in movies if m not in rated[u]] for u in users}
    first = {u: eligible[u][:10] for u in users}
    second = {
        17: eligible[17][:10][::-1],                      # same movies, new order -> 10
        505: eligible[505][:7] + eligible[505][10:13],    # 7 shared
        9001: eligible[9001][2:12],                       # 8 shared
    }
    a = top10_sets(frame(first), cohort.users, "a")
    b = top10_sets(frame(second), cohort.users, "b")
    assert overlap_counts(a, b).tolist() == [10, 7, 8]
    check_not_rated(a, cohort.movie_ids, seen, "a")
    bad = [set(s) for s in a]
    bad[0] = (bad[0] - {max(bad[0])}) | {111}             # user 17 rated movie 111
    for broken, call in (
        ("rated movie", lambda: check_not_rated(bad, cohort.movie_ids, seen, "bad")),
        ("missing user", lambda: top10_sets(frame({u: first[u] for u in users[:2]}), cohort.users, "m")),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{broken} not rejected")
    print("ID alignment and overlap pass")

    # Spearman: ties, per-user eligibility, and rated cells having no influence.
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, seen.shape).astype(float)      # many ties
    y = rng.integers(0, 4, seen.shape).astype(float)
    rho, n = spearman_eligible(x, y, seen)
    for row, user in enumerate(cohort.users):
        keep = [i for i, m in enumerate(movies) if m not in rated[user]]
        assert n[row] == len(keep)
        assert np.isclose(rho[row], spearmanr(x[row, keep], y[row, keep]).statistic, atol=1e-12, rtol=0)
    x2, y2 = x.copy(), y.copy()
    x2[seen], y2[seen] = 1e9, -1e9                        # extreme values on rated cells
    assert np.array_equal(spearman_eligible(x2, y2, seen)[0], rho)
    constant = x.copy()
    constant[1] = 3.0
    assert np.isnan(spearman_eligible(constant, y, seen)[0][1])
    print("rated-movie exclusion and tied-rank agreement pass")
    print("P3.4 disagreement check passed")


if __name__ == "__main__":
    main()
