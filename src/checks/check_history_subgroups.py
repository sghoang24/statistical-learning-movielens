"""Synthetic check for src/diagnostics/analyze_history_subgroups.py (P3.7). No MovieLens data.

Run from the project root with ``python -m src.checks.check_history_subgroups``.
"""

import numpy as np
import pandas as pd

from src.diagnostics.analyze_history_subgroups import (
    COUNT,
    check_partitions,
    join_by_user,
    subgroup_table,
)
from src.diagnostics.final_test_inputs import InputError


def expect(fn, label):
    try:
        fn()
    except InputError:
        return
    raise AssertionError(f"{label} not rejected")


def main() -> None:
    # Counts sit exactly on and next to every threshold; IDs are gapped.
    counts = {901: 1, 17: 4, 505: 5, 64: 9, 8: 10, 333: 19, 77: 20, 4000: 500}
    users = list(counts)
    history = pd.DataFrame({"userId": users, COUNT: [counts[u] for u in users]})
    base = {u: i / 20 for i, u in enumerate(users)}
    scores = pd.DataFrame({
        "userId": users,
        "ndcg_at_10_hybrid": [base[u] + counts[u] / 10_000 for u in users],
        "ndcg_at_10_matrix_factorization": [base[u] for u in users],
        "recall_at_10_hybrid": [base[u] / 2 for u in users],
        "recall_at_10_matrix_factorization": [base[u] / 4 for u in users],
    })
    joined = join_by_user(history.sample(frac=1, random_state=1),
                          scores.sample(frac=1, random_state=2))
    assert dict(zip(joined.userId, joined[COUNT])) == counts
    table = subgroup_table(joined)
    by = table.set_index(["view", "group"])
    expected = {
        ("nested_at_least", "1+ (full cohort)"): set(users),
        ("nested_at_least", "5+"): {505, 64, 8, 333, 77, 4000},
        ("nested_at_least", "10+"): {8, 333, 77, 4000},
        ("nested_at_least", "20+"): {77, 4000},
        ("below_threshold", "below 5 (1-4)"): {901, 17},
        ("below_threshold", "below 10 (1-9)"): {901, 17, 505, 64},
        ("below_threshold", "below 20 (1-19)"): {901, 17, 505, 64, 8, 333},
        ("disjoint_band", "1-4"): {901, 17},
        ("disjoint_band", "5-9"): {505, 64},
        ("disjoint_band", "10-19"): {8, 333},
        ("disjoint_band", "20+"): {77, 4000},
    }
    for key, group in expected.items():
        row = by.loc[key]
        assert row["users"] == len(group), (key, row["users"])
        hybrid = np.mean([base[u] + counts[u] / 10_000 for u in group])
        assert np.isclose(row["mean_ndcg_hybrid"], hybrid, rtol=0, atol=1e-15), key
        assert np.isclose(row["mean_ndcg_mf"], np.mean([base[u] for u in group])), key
        assert np.isclose(row["mean_paired_ndcg_difference"],
                          np.mean([counts[u] / 10_000 for u in group]), rtol=0, atol=1e-15), key
        assert np.isclose(row["mean_paired_recall_difference"],
                          np.mean([base[u] / 4 for u in group])), key
        assert row["observed_min_count"] == min(counts[u] for u in group)
        assert row["observed_max_count"] == max(counts[u] for u in group)
    print("ok  userId join under shuffled rows; 4/5, 9/10 and 19/20 fall on the right side")

    check_partitions(table, len(users))
    broken = table.copy()
    broken.loc[broken["group"] == "5-9", "users"] += 1
    expect(lambda: check_partitions(broken, len(users)), "bands not adding up")
    shifted = table.copy()
    shifted.loc[(shifted["view"] == "disjoint_band") & (shifted["group"] == "1-4"),
                "mean_ndcg_hybrid"] += 1e-6
    expect(lambda: check_partitions(shifted, len(users)), "weighted means not rebuilding")
    expect(lambda: join_by_user(history.iloc[:-1], scores), "missing user")
    expect(lambda: join_by_user(pd.concat([history, history.iloc[:1]]), scores), "duplicate user")
    expect(lambda: join_by_user(history.assign(**{COUNT: 0}), scores), "no pre-2017 rating")
    empty = subgroup_table(joined[joined[COUNT] >= 20].reset_index(drop=True))
    assert empty.set_index(["view", "group"]).loc[("disjoint_band", "1-4"), "users"] == 0
    print("ok  partition and full-mean checks; bad joins rejected; empty groups handled")
    print("P3.7 subgroup check passed")


if __name__ == "__main__":
    main()
