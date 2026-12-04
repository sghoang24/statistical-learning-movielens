"""Synthetic check for src/diagnostics/analyze_bootstrap.py (P3.8). No MovieLens data.

Run from the project root with ``python -m src.checks.check_bootstrap``.
"""

import numpy as np
import pandas as pd

from src.diagnostics.analyze_bootstrap import (
    bootstrap_means,
    compare_bounds,
    paired_differences,
    percentile_interval,
)


def frame(ids, values, shuffle_seed):
    out = pd.DataFrame({"userId": ids, "ndcg": values})
    return out.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)


def expect_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label} not rejected")


def main() -> None:
    # Gapped IDs, each frame in its own row order.
    ids = np.array([9001, 7, 505, 42, 88])
    mf = np.array([0.10, 0.40, 0.00, 0.25, 0.90])
    gain = np.array([0.05, -0.10, 0.00, 0.20, 0.01])
    d = paired_differences(frame(ids, mf + gain, 1), frame(ids, mf, 2))
    assert list(d.index) == sorted(ids)
    expected = dict(zip(ids, gain))
    assert np.allclose(d.to_numpy(), [expected[u] for u in sorted(ids)], rtol=0, atol=1e-15)
    again = paired_differences(frame(ids, mf + gain, 3), frame(ids, mf, 4))
    assert np.array_equal(d.to_numpy(), again.to_numpy())
    expect_error(lambda: paired_differences(frame(ids[:4], mf[:4], 1), frame(ids, mf, 2)),
                 "missing user")
    expect_error(lambda: paired_differences(frame([7, 7, 505, 42, 88], mf, 1), frame(ids, mf, 2)),
                 "duplicate user")
    expect_error(lambda: paired_differences(frame(ids, [np.nan, *mf[1:]], 1), frame(ids, mf, 2)),
                 "missing NDCG")
    print("ok  userId alignment: independent of row order; missing, duplicate and NaN rejected")

    # Pairing: arms vary widely but every user gains exactly 0.003.
    rng = np.random.default_rng(1)
    users = np.arange(100, 400)
    base = rng.random(len(users))
    constant = paired_differences(frame(users, base + 0.003, 5), frame(users, base, 6))
    means = bootstrap_means(constant.to_numpy(), resamples=500)
    assert np.allclose(means, 0.003, rtol=0, atol=1e-12), "pairs were broken"
    # Independent reimplementation: one index draw takes both arms of the same user.
    hybrid = base + rng.normal(0, 0.05, len(users))
    paired = paired_differences(frame(users, hybrid, 7), frame(users, base, 8)).to_numpy()
    reference_rng = np.random.default_rng(42)
    reference = []
    for _ in range(200):
        index = reference_rng.integers(0, len(users), size=len(users))
        reference.append(hybrid[index].mean() - base[index].mean())
    got = bootstrap_means(paired, resamples=200, seed=42)
    assert np.allclose(got, reference, rtol=0, atol=1e-12)
    unpaired_rng = np.random.default_rng(42)
    unpaired = [hybrid[unpaired_rng.integers(0, 300, 300)].mean()
                - base[unpaired_rng.integers(0, 300, 300)].mean() for _ in range(200)]
    assert np.std(unpaired) > 2 * np.std(got), "pairing should reduce the spread here"
    print("ok  pairing: each draw keeps a user's two scores together")

    first = bootstrap_means(paired, resamples=300, seed=42)
    assert np.array_equal(first, bootstrap_means(paired, resamples=300, seed=42))
    assert not np.array_equal(first, bootstrap_means(paired, resamples=300, seed=43))
    assert len(first) == 300
    print("ok  deterministic resampling: same seed identical, different seed differs")

    # Linear-interpolation percentiles worked by hand.
    values = np.random.default_rng(9).permutation(np.arange(1.0, 12.0))  # 1..11
    lower, upper = percentile_interval(values)
    assert np.isclose(lower, 1.25) and np.isclose(upper, 10.75), (lower, upper)

    def manual(sample, q):
        ordered = np.sort(sample)
        position = (len(ordered) - 1) * q
        low = int(np.floor(position))
        return ordered[low] + (position - low) * (ordered[min(low + 1, len(ordered) - 1)]
                                                  - ordered[low])

    lower, upper = percentile_interval(first)
    assert np.isclose(lower, manual(first, 0.025), rtol=0, atol=1e-15)
    assert np.isclose(upper, manual(first, 0.975), rtol=0, atol=1e-15)
    print("ok  2.5th / 97.5th percentile interval matches a hand calculation")

    # Strict inequalities: a bound exactly on a threshold is neither above nor below it.
    on = compare_bounds(0.0, 0.01, margin=0.01)
    assert not any(on[k] for k in ("lower_gt_zero", "lower_lt_zero", "upper_gt_margin",
                                   "upper_lt_margin", "interval_strictly_contains_zero",
                                   "interval_strictly_contains_margin"))
    clears = compare_bounds(0.011, 0.02, margin=0.01)
    assert clears["lower_gt_margin"] and not clears["interval_strictly_contains_margin"]
    below = compare_bounds(-0.002, 0.004, margin=0.01)
    assert (below["upper_lt_margin"] and below["interval_strictly_contains_zero"]
            and not below["lower_gt_zero"])
    print("ok  threshold comparisons are strict")
    print("P3.8 bootstrap check passed")


if __name__ == "__main__":
    main()
