"""Focused synthetic check for P3.5: pair alignment and clip-after-blend.

Run from the project root with ``python -m src.checks.check_rating_vs_ranking``.
"""

import numpy as np
import pandas as pd

from src.diagnostics.analyze_rating_vs_ranking import SELECTED_W, error_table, pair_coverage
from src.recommenders.hybrid import ComponentScores, rating_predictions


def main() -> None:
    users = np.array([17, 505, 9001])             # gapped original IDs
    movies = np.array([111, 222, 333, 444])
    item_cf = np.arange(12, dtype=float).reshape(3, 4) * 0.3 + 0.7
    mf = item_cf[::-1, ::-1].copy()
    item_cf[0, 0], mf[0, 0] = 7.0, 3.0            # clip order matters here
    item_cf[2, 3], mf[2, 3] = -4.0, 1.0
    comp = ComponentScores(users, movies, item_cf, mf, {})

    # Pairs deliberately out of grid order.
    cells = [(2, 3), (0, 0), (1, 2), (2, 0), (0, 3), (1, 1)]
    pairs = pd.DataFrame({"userId": users[[r for r, _ in cells]],
                          "movieId": movies[[c for _, c in cells]],
                          "rating": [1.0, 4.0, 3.5, 2.0, 5.0, 0.5]})
    expected = {}
    for w in (0.0, SELECTED_W, 1.0):
        expected[w] = np.array([min(max(w * item_cf[r, c] + (1 - w) * mf[r, c], 0.5), 5.0)
                                for r, c in cells])
        assert np.allclose(rating_predictions(comp, w, pairs), expected[w], atol=1e-12, rtol=0), w

    table = error_table(comp, pairs).set_index("item_cf_weight")
    actual = pairs["rating"].to_numpy()
    for w, predicted in expected.items():
        assert np.isclose(table.loc[w, "rmse"], np.sqrt(np.mean((actual - predicted) ** 2)))
        assert np.isclose(table.loc[w, "mae"], np.mean(np.abs(actual - predicted)))
    assert table["pairs"].eq(len(pairs)).all()
    shuffled = error_table(comp, pairs.sample(frac=1, random_state=3)).set_index("item_cf_weight")
    assert np.allclose(shuffled[["rmse", "mae"]], table[["rmse", "mae"]])
    print("pair alignment pass")

    # raw 7 and 3 at w=0.2 -> 3.8; clipping first would give 0.2*5 + 0.8*3 = 3.4.
    assert np.isclose(rating_predictions(comp, SELECTED_W, pairs)[1], 3.8)
    # raw -4 and 1 -> blend 0.0 -> 0.5; clipping first would give 0.9.
    assert rating_predictions(comp, SELECTED_W, pairs)[0] == 0.5
    print("clip-after-blend pass")

    outside = pd.DataFrame({"userId": [17, 18, 17], "movieId": [111, 111, 999], "rating": [1.0] * 3})
    got = pair_coverage(outside, users, movies)
    assert (got["users_outside_grid"], got["movies_outside_grid"], got["duplicate_pairs"]) == (1, 1, 0)
    try:
        rating_predictions(comp, SELECTED_W, outside)
    except ValueError:
        pass
    else:
        raise AssertionError("pairs outside the grid must be rejected")
    print("out-of-grid detection pass")
    print("P3.5 rating-vs-ranking check passed")


if __name__ == "__main__":
    main()
