"""Focused synthetic checks for the final-test P3.4 and P3.5 diagnostics.

Run from the project root with ``python -m src.checks.check_final_test_diagnostics``.
No MovieLens data, final-test files or real artifacts are used. Overlap,
tied-rank Spearman and rated-cell independence are covered by
``src.checks.check_disagreement``; this covers what is new here.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import grid_cache
from src.artifacts import model_artifacts as ma
from src.diagnostics.analyze_final_test_rating_vs_ranking import (
    check_against_saved,
    pairwise_order,
    rating_errors,
)
from src.diagnostics.final_test_inputs import InputError, load_grids, load_rated_structure, seen_mask
from src.recommenders.item_cf import ItemCFModel
from src.data.splits import TEST_START


def expect(fn, label, contains):
    try:
        fn()
    except InputError as error:
        assert contains in str(error), (label, str(error))
    else:
        raise AssertionError(f"{label}: expected InputError")


def check_rated_mask(root: Path) -> None:
    # Gapped IDs; the training matrix has a movie outside the catalogue (5).
    rated = {9001: [5, 700, 30], 17: [30], 505: [700, 4000], 64: [30, 4000]}
    history = pd.DataFrame([(u, m, 4.0 if m % 2 else 2.5) for u, ms in rated.items() for m in ms],
                           columns=["userId", "movieId", "rating"])
    model = ItemCFModel(top_k=3).fit(history)
    fingerprint = ma.history_fingerprint(history)
    path = root / "item_cf.npz"
    ma.save_model(model, path, ma.expected_metadata("item_cf", model, TEST_START, fingerprint))
    content = ma.read_metadata(path)["content_sha256"]
    structure = load_rated_structure(path, content, fingerprint)
    cohort = np.array([505, 9001])                       # subset, not training order
    catalogue = np.array([30, 111, 700, 4000])           # 111 never rated
    mask, totals = seen_mask(*structure, cohort, catalogue)
    for row, user in enumerate(cohort):
        assert set(catalogue[mask[row]]) == set(rated[user]) - {5}, user
        assert totals[row] == len(rated[user])
    expect(lambda: seen_mask(*structure, np.array([12345]), catalogue), "unknown user", "missing")
    expect(lambda: load_rated_structure(path, "0" * 64, fingerprint), "wrong artifact",
           "not the one")
    expect(lambda: load_rated_structure(path, content, {"rows": 1, "sha256": "x"}),
           "wrong history", "different history")
    with np.load(path, allow_pickle=False) as archive:
        payload = {k: archive[k] for k in archive.files}
    payload["binary_/indices"] = payload["binary_/indices"][::-1].copy()
    np.savez(path, **payload)
    expect(lambda: load_rated_structure(path, content, fingerprint), "altered artifact",
           "content hash")
    print("ok  rated mask by original IDs from the saved matrix; wrong or altered artifact refused")


def check_grid_loader(root: Path) -> None:
    users, movies = np.array([7, 90]), np.array([10, 20, 30])
    arrays = {"users": users, "movie_ids": movies,
              "item_cf": np.arange(6.0).reshape(2, 3), "mf": np.arange(6.0, 12).reshape(2, 3),
              "item_cf_direct": np.eye(2, 3, dtype=bool)}
    counts = {"item_cf": 4, "mf": 0}
    content = grid_cache._content_sha256(arrays, counts)
    meta = {"content_sha256": content, "fallback_counts": counts,
            "training_cutoff_utc": TEST_START, "model_artifact_sha256": {"item_cf": "a"}}
    record = {"component_grid_cache": {"content_sha256": content},
              "data_identity": {"cohort": grid_cache.cohort_identity(users, movies)},
              "model_artifacts": {"item_cf": {"content_sha256": "a"}}}
    path = root / "grid.npz"

    def write(values):
        np.savez(path, **values, **{grid_cache.METADATA_KEY: np.asarray(json.dumps(meta))})

    write(arrays)
    assert np.array_equal(load_grids(path, record)["mf"], arrays["mf"])
    write({**arrays, "mf": arrays["mf"] + 1e-9})
    expect(lambda: load_grids(path, record), "altered grid", "content hash")
    write(arrays)
    expect(lambda: load_grids(path, {**record, "model_artifacts":
                                     {"item_cf": {"content_sha256": "b"}}}),
           "other artifact", "different item_cf")
    expect(lambda: load_grids(path, {**record, "data_identity": {"cohort": {}}}),
           "other cohort", "cohort")
    print("ok  grid cache accepted only when content, cohort and artifacts match the run record")


def check_rating_comparison() -> None:
    pairs = pd.DataFrame({"userId": [1, 1, 2], "movieId": [10, 20, 10], "rating": [4.0, 1.0, 5.0],
                          "prediction_a": [3.0, 2.0, 5.0], "prediction_b": [4.0, 1.0, 3.0]})
    errors = rating_errors(pairs, ("a", "b")).set_index("method")
    assert np.isclose(errors.loc["a", "rmse"], np.sqrt(2 / 3))
    assert np.isclose(errors.loc["a", "mae"], 2 / 3)
    assert np.isclose(errors.loc["b", "rmse"], np.sqrt(4 / 3))
    assert np.isclose(errors.loc["b", "mae"], 2 / 3)
    assert (errors["pairs"] == 3).all()
    shuffled = rating_errors(pairs.sample(frac=1, random_state=2), ("a", "b")).set_index("method")
    assert np.allclose(shuffled[["rmse", "mae"]], errors[["rmse", "mae"]])
    missing = pairs.copy()
    missing.loc[1, "prediction_b"] = np.nan
    expect(lambda: rating_errors(missing, ("a", "b")), "unequal pair sets", "missing prediction")
    expect(lambda: rating_errors(pd.concat([pairs, pairs.iloc[:1]]), ("a", "b")),
           "duplicate pair", "duplicate")
    expect(lambda: rating_errors(pairs.assign(prediction_a=5.5), ("a", "b")), "unclipped",
           "outside")
    table = errors.reset_index()
    check_against_saved(table, table.copy())
    for change in ({"rmse": table["rmse"] + 1e-9}, {"pairs": table["pairs"] + 1}):
        expect(lambda: check_against_saved(table, table.assign(**change)), "saved mismatch",
               "differs")
    print("ok  same-pair RMSE/MAE; missing, duplicate, unclipped and saved mismatches rejected")

    order = pairwise_order(pd.DataFrame({
        "method": ["x", "y", "z"], "ndcg_at_10": [0.3, 0.2, 0.1],
        "rmse": [0.7, 0.9, 0.8], "mae": [0.5, 0.5, 0.6]})).set_index(["first", "second"])
    assert order.loc[("x", "y"), "rmse_agrees_with_ndcg"]
    assert not order.loc[("y", "z"), "rmse_agrees_with_ndcg"]
    assert order.loc[("x", "y"), "better_mae"] == "tie"
    assert not order.loc[("x", "y"), "mae_agrees_with_ndcg"]
    assert order["rmse_agrees_with_ndcg"].sum() == 2
    print("ok  pairwise order: lower error and higher NDCG are 'better'; ties reported")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        check_rated_mask(Path(tmp))
        check_grid_loader(Path(tmp))
    check_rating_comparison()
    print("final-test diagnostic checks passed")


if __name__ == "__main__":
    main()
