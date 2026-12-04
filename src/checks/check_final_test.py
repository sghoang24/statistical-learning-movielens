"""Focused synthetic checks for the P3.9 runner (src/experiments/run_final_test.py).

Run from the project root with ``python -m src.checks.check_final_test``. Uses a small
synthetic ratings file in a temporary directory with the real frozen settings.
It never reads MovieLens data and never writes to ``outputs/`` or
``artifacts/``.
"""

import contextlib
import dataclasses
import importlib.util
import inspect
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import grid_cache
from src.artifacts import model_artifacts as ma
from src.experiments import run_final_test as ft
from src.recommenders.bias import BiasModel
from src.recommenders.hybrid import ComponentScores
from src.data.catalogue import build_catalogue, pre_2017_movie_counts
from src.recommenders.item_cf import ItemCFModel
from src.recommenders.matrix_factorization import MatrixFactorizationModel
from src.data.splits import TEST_END, TEST_START, VALIDATION_START

DAY = 86_400
METHODS = tuple(ft.METHOD_ROLES)
DETERMINISTIC = ["per_user_metrics.csv", "summary_metrics.csv", "test_positives.csv",
                 "fallback_counts.json", "rating_metrics.csv", "rating_pairs.csv.gz", *[f"top10_{m}.csv" for m in METHODS]]
# Planted users and movies (original IDs).
BOUNDARY_USER, ONLY_2017_USER, TEST_ONLY_USER, NO_POSITIVE_USER = 7001, 7002, 7003, 7004
SPARSE_MOVIE = 9001     # 9 pre-2017 ratings plus many later: not in the catalogue
RARE_MOVIE, EDGE_LAST, EDGE_FIRST, EDGE_END = 800, 801, 802, 803


def synthetic_ratings(variant: int = 0) -> pd.DataFrame:
    """Pre-2018 rows are identical for every variant; 2018+ rows depend on it."""
    rng = np.random.default_rng(4)
    movies = np.arange(10, 510, 10)                        # 50 ordinary movies
    catalogue_like = np.append(movies, [EDGE_LAST, EDGE_FIRST, EDGE_END])
    rows = []
    users = np.arange(1000, 1060)
    for u in users:
        chosen = rng.choice(movies, 22, replace=False)
        for m in chosen[:16]:
            rows.append((u, m, rng.integers(1, 11) / 2, VALIDATION_START - rng.integers(1, 10**7)))
        for m in chosen[16:]:
            rows.append((u, m, rng.integers(1, 11) / 2, VALIDATION_START + rng.integers(0, 10**7)))
    for m in (EDGE_LAST, EDGE_FIRST, EDGE_END):            # 12 pre-2017 ratings each
        for u in users[:12]:
            rows.append((u, m, 4.0, VALIDATION_START - 100))
    for u in users[:9]:
        rows.append((u, SPARSE_MOVIE, 5.0, VALIDATION_START - 50))
    for u in users[10:40]:
        rows.append((u, SPARSE_MOVIE, 5.0, VALIDATION_START + 50))
    # Eligibility boundary: one rating one second before 2017 vs exactly at 2017.
    rows.append((BOUNDARY_USER, 10, 4.0, VALIDATION_START - 1))
    rows.append((ONLY_2017_USER, 10, 4.0, VALIDATION_START))
    rows.append((NO_POSITIVE_USER, 20, 4.0, VALIDATION_START - 1))
    # Exclusion boundary: last second of 2017 is history.
    rows.append((BOUNDARY_USER, EDGE_LAST, 5.0, TEST_START - 1))

    # ---- Test period (2018 onward) -------------------------------------
    test_rng = np.random.default_rng(100 + variant)
    for u in users:
        for m in test_rng.choice(catalogue_like, 8, replace=False):
            seen = any(r[0] == u and r[1] == m for r in rows)
            if not seen:
                rows.append((u, m, test_rng.integers(1, 11) / 2,
                             TEST_START + test_rng.integers(0, TEST_END - TEST_START)))
        rows.append((u, SPARSE_MOVIE if u not in users[:40] else 99_000 + u, 5.0, TEST_START + 5))
    rows.append((BOUNDARY_USER, EDGE_FIRST, 5.0, TEST_START))          # first test second
    rows.append((BOUNDARY_USER, 30, 5.0, TEST_END - 1))                # last test second
    rows.append((BOUNDARY_USER, EDGE_END, 5.0, TEST_END))              # excluded: at end
    rows.append((BOUNDARY_USER, EDGE_LAST, 5.0, TEST_START + 9))      # rated in 2017: not positive
    rows.append((BOUNDARY_USER, 40, 3.0, TEST_START + 9))              # exactly 3: not positive
    rows.append((ONLY_2017_USER, 50, 5.0, TEST_START + 9))             # not eligible
    rows.append((TEST_ONLY_USER, 50, 5.0, TEST_START + 9))             # not eligible
    rows.append((NO_POSITIVE_USER, 50, 2.0, TEST_START + 9))           # no positive
    rows.append((BOUNDARY_USER, RARE_MOVIE, 5.0, TEST_START + 9))      # not in catalogue
    if variant:
        rows.append((55_555, 424_242, 5.0, TEST_START + 77))           # new IDs in test only
    frame = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    return frame.astype({"userId": "int32", "movieId": "int32", "rating": "float32",
                         "timestamp": "int64"})


def prepare(root: Path, name: str, variant: int) -> dict:
    folder = root / name
    folder.mkdir()
    ratings = synthetic_ratings(variant)
    ratings.to_csv(folder / "ratings.csv", index=False)
    stored = pd.read_csv(folder / "ratings.csv", dtype={"userId": "int32", "movieId": "int32",
                                                        "rating": "float32"})
    pre_2017 = stored[stored.timestamp < VALIDATION_START]
    catalogue = build_catalogue(pre_2017_movie_counts(stored))
    catalogue.to_csv(folder / "eligible_movies.csv", index=False)
    saved = pd.read_csv(folder / "eligible_movies.csv")
    expected = ft.Expectations(
        raw_ratings_sha256=ft._file_sha256(folder / "ratings.csv"),
        pre_2017_history=ma.history_fingerprint(pre_2017[["userId", "movieId", "rating"]]),
        pre_2018_rows=int((stored.timestamp < TEST_START).sum()),
        catalogue_file_sha256=ft._file_sha256(folder / "eligible_movies.csv"),
        catalogue_ids_sha256=grid_cache._array_sha256(saved["movieId"].to_numpy()),
    )
    return {"ratings": stored, "catalogue": saved, "expected": expected,
            "ratings_path": folder / "ratings.csv",
            "catalogue_path": folder / "eligible_movies.csv"}


def run(data, root: Path, name="final_test", **overrides) -> Path:
    arguments = dict(ratings_path=data["ratings_path"], catalogue_path=data["catalogue_path"],
                     expected=data["expected"], outputs_root=root / "outputs",
                     artifact_root=root / "artifacts", output_name=name)
    arguments.update(overrides)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return ft.run(**arguments)


def expect(fn, label, contains, error_type=ft.FinalTestError):
    try:
        fn()
    except error_type as error:
        assert contains in str(error), (label, str(error))
    else:
        raise AssertionError(f"{label}: expected {error_type.__name__}")


@contextlib.contextmanager
def instrumented(events: list, fit_frames: list):
    """Record fit calls, history loads and every outcome access in order."""
    classes = (BiasModel, ItemCFModel, MatrixFactorizationModel, ft.PopularityModel)
    originals = {cls: cls.fit for cls in classes}
    history_loader, outcome_loader = ft.load_history, ft.load_test_outcomes

    def wrap(cls):
        def fit(self, frame):
            events.append(f"fit:{cls.__name__}")
            fit_frames.append(frame.copy())
            return originals[cls](self, frame)
        return fit

    def history(path, *a, **k):
        events.append("load_history")
        frame = history_loader(path, *a, **k)
        assert (frame.timestamp < TEST_START).all()
        return frame

    def outcomes(path, *a, **k):
        events.append("load_outcomes")
        return outcome_loader(path, *a, **k)

    for cls in classes:
        cls.fit = wrap(cls)
    ft.load_history, ft.load_test_outcomes = history, outcomes
    try:
        yield
    finally:
        for cls, fit in originals.items():
            cls.fit = fit
        ft.load_history, ft.load_test_outcomes = history_loader, outcome_loader


def lists_of(folder: Path, method: str) -> dict:
    frame = pd.read_csv(folder / f"top10_{method}.csv").sort_values(["userId", "rank"])
    return frame.groupby("userId")["movieId"].agg(list).to_dict()


def check_temporal_candidates_alignment(data, final: Path, root: Path) -> None:
    ratings, catalogue = data["ratings"], data["catalogue"]
    ids = set(catalogue.movieId)
    assert SPARSE_MOVIE not in ids and RARE_MOVIE not in ids
    assert {EDGE_LAST, EDGE_FIRST, EDGE_END} <= ids

    positives = pd.read_csv(final / "test_positives.csv")
    pairs = set(zip(positives.userId, positives.movieId))
    cohort = set(positives.userId)
    assert BOUNDARY_USER in cohort
    assert not cohort & {ONLY_2017_USER, TEST_ONLY_USER, NO_POSITIVE_USER, 55_555}
    assert (BOUNDARY_USER, EDGE_FIRST) in pairs and (BOUNDARY_USER, 30) in pairs
    for banned in (EDGE_END, 40, RARE_MOVIE, EDGE_LAST):
        assert (BOUNDARY_USER, banned) not in pairs, banned
    # Independent re-derivation of positives.
    old = ratings[ratings.timestamp < VALIDATION_START]
    before = ratings[ratings.timestamp < TEST_START]
    rated = set(zip(before.userId, before.movieId))
    window = ratings[(ratings.timestamp >= TEST_START) & (ratings.timestamp < TEST_END)
                     & (ratings.rating > 3) & ratings.userId.isin(old.userId)
                     & ratings.movieId.isin(ids)]
    assert pairs == {(u, m) for u, m in zip(window.userId, window.movieId) if (u, m) not in rated}
    print("ok  temporal boundaries: eligibility, positives and window edges")

    per_user = pd.read_csv(final / "per_user_metrics.csv")
    assert list(per_user.userId) == sorted(cohort)
    for method in METHODS:
        lists = lists_of(final, method)
        assert set(lists) == cohort
        for user, ranked in lists.items():
            own = set(before.movieId[before.userId == user])
            assert not own & set(ranked), (method, user, "recommended a movie rated before 2018")
            assert set(ranked) <= ids and len(set(ranked)) == len(ranked) == 10
        for _, row in per_user.iterrows():
            relevant = {m for u, m in pairs if u == row.userId}
            hits = [1 / np.log2(r + 2) for r, m in enumerate(lists[row.userId]) if m in relevant]
            ideal = sum(1 / np.log2(r + 2) for r in range(min(10, len(relevant))))
            assert np.isclose(row[f"ndcg_at_10_{method}"], sum(hits) / ideal), (method, row.userId)
    assert EDGE_LAST not in lists_of(final, "hybrid")[BOUNDARY_USER]
    # 2017 ratings count as history for exclusions.
    assert per_user.set_index("userId").loc[BOUNDARY_USER, "pre_2018_rating_count"] == 2
    assert per_user.set_index("userId").loc[BOUNDARY_USER, "pre_2017_rating_count"] == 1
    assert np.allclose(per_user.ndcg_diff_hybrid_minus_mf,
                       per_user.ndcg_at_10_hybrid - per_user.ndcg_at_10_matrix_factorization)
    print("ok  candidate exclusions (including 2017 ratings), per-user NDCG and pairing")


def check_alignment_fallback_endpoints(data, final: Path, root: Path) -> None:
    record = json.loads((final / "run_record.json").read_text())
    model_dir = root / "artifacts" / "final_test" / "models"
    before = data["ratings"][data["ratings"].timestamp < TEST_START]
    history = before[["userId", "movieId", "rating"]].reset_index(drop=True)
    fingerprint = ma.history_fingerprint(history)
    assert record["data_identity"]["pre_2018_training_history"] == fingerprint
    specs = ft.frozen_specs(ft.load_frozen_config())
    models = {}
    for role, (cls, params) in specs.items():
        expected = ma.expected_metadata(role, cls(**params), TEST_START, fingerprint)
        models[role] = ma.load_model(ma.artifact_path(role, TEST_START, model_dir), expected, cls)
    with np.load(record["component_grid_cache"]["path"], allow_pickle=False) as cache:
        users, movies = cache["users"], cache["movie_ids"]
        item_cf, mf, direct = cache["item_cf"], cache["mf"], cache["item_cf_direct"]
    raw = models["item_cf"].score_candidates(users, movies)
    fallback = models["fallback"].score_candidates(users, movies)
    assert np.array_equal(direct, np.isfinite(raw)) and (~direct).any()
    assert np.array_equal(item_cf[~direct], fallback[~direct])
    assert np.array_equal(item_cf[direct], raw[direct])
    assert np.array_equal(mf, models["matrix_factorization"].score_candidates(users, movies))
    assert record["fallback_counts"]["item_cf_filled_cells"] == int((~direct).sum())
    assert record["fallback_counts"]["mf_filled_cells"] == 0
    print("ok  fallback filling and counts; grids use pre-2018 artifacts")

    # ID alignment: rebuild every list from single-ID scores, sorted by (-score, movieId).
    for method, w in (("hybrid", 0.2), ("matrix_factorization", 0.0), ("item_cf", 1.0)):
        lists = lists_of(final, method)
        for user in users[::7]:
            own = set(before.movieId[before.userId == user])
            one = np.array([user])
            cf = models["item_cf"].score_candidates(one, movies)[0].astype(float)
            fb = models["fallback"].score_candidates(one, movies)[0]
            cf = np.where(np.isfinite(cf), cf, fb)
            fm = models["matrix_factorization"].score_candidates(one, movies)[0]
            score = w * cf + (1 - w) * fm
            ranked = sorted((-score[i], int(m)) for i, m in enumerate(movies) if m not in own)
            assert [m for _, m in ranked[:10]] == lists[user], (method, user)
    assert all(all(v.values()) for v in record["endpoint_checks"].values())
    assert record["frozen_configuration"]["item_cf_weight"] == 0.2
    # Short-list helper: rated movies never pad a list.
    assert ft.eligible_top10([[1, 2, 3, 4]], np.array([2])) == [[1, 2]]
    print("ok  ID alignment and unclipped (-score, movieId) ranking; w=0/w=1 endpoints")


def check_isolation(base, other, root: Path, final: Path, events, frames) -> None:
    first_outcome = events.index("load_outcomes")
    assert events.count("load_outcomes") == 1 and events.count("load_history") == 1
    fits = [i for i, e in enumerate(events) if e.startswith("fit:")]
    # fallback, bias baseline, Item-CF, MF and popularity.
    assert len(fits) == 5 and max(fits) < first_outcome, events
    assert events.count("fit:BiasModel") == 2
    pre_2018 = int((base["ratings"].timestamp < TEST_START).sum())
    for frame in frames:
        assert list(frame.columns) == ["userId", "movieId", "rating"] and len(frame) == pre_2018
    record = json.loads((final / "run_record.json").read_text())
    assert record["isolation"]["models_ready_utc"] <= record["isolation"]["test_outcomes_first_loaded_utc"]
    print("ok  all fits receive only pre-2018 rows and finish before outcomes are first loaded")

    # Changing every test-period rating must not change anything on the training side.
    changed = run(other, root, "final_test_changed")
    altered = json.loads((changed / "run_record.json").read_text())
    for key in ("pre_2017_history", "pre_2018_training_history", "eligible_users_pre_2017"):
        assert record["data_identity"][key] == altered["data_identity"][key], key
    for role in ft.FIT_ORDER:
        assert (record["model_artifacts"][role]["content_sha256"]
                == altered["model_artifacts"][role]["content_sha256"]), role
    assert record["frozen_configuration"] == altered["frozen_configuration"]
    assert pd.read_csv(base["catalogue_path"]).equals(pd.read_csv(other["catalogue_path"]))
    assert not pd.read_csv(final / "test_positives.csv").equals(
        pd.read_csv(changed / "test_positives.csv"))
    for method in METHODS:
        a, b = lists_of(final, method), lists_of(changed, method)
        common = set(a) & set(b)
        assert len(common) > 20 and all(a[u] == b[u] for u in common), method
    print("ok  altered test outcomes leave artifacts, catalogue, settings and lists unchanged")

    # If outcomes cannot be read, models are already fitted and the run is unusable.
    def unavailable(path):
        raise RuntimeError("outcomes unavailable")

    original = ft.load_test_outcomes
    ft.load_test_outcomes = unavailable
    try:
        expect(lambda: run(base, root, "final_test_blocked"), "blocked outcomes",
               "outcomes unavailable", RuntimeError)
    finally:
        ft.load_test_outcomes = original
    partial = root / "outputs" / "final_test_blocked.incomplete"
    status = json.loads((partial / ft.STATUS).read_text())
    assert status["status"] == "failed" and (partial / ft.MARKER).exists()
    assert not (root / "outputs" / "final_test_blocked").exists()
    assert not list(partial.glob("*.csv"))
    assert len(list((root / "artifacts" / "final_test_blocked" / "models").glob("*.npz"))) == 4
    expect(lambda: ft.verify_run(partial), "verify incomplete", "incomplete")
    expect(lambda: run(base, root, "final_test_blocked"), "rerun over incomplete", "unfinished")
    print("ok  failed run is marked incomplete, fails verification and is not overwritten")


def check_reproducibility_and_guards(base, root: Path, final: Path) -> None:
    again = run(base, root, "final_test_repro")
    for name in DETERMINISTIC:
        assert (final / name).read_bytes() == (again / name).read_bytes(), name
    for folder in (final, again):
        ft.verify_run(folder)
        assert not (folder / ft.MARKER).exists()
    print("ok  independent rerun reproduces all result files byte for byte")

    runtime = json.loads((final / "runtime.json").read_text())
    assert runtime["mode"] == "fresh_fit"
    scoring = {k: v for k, v in runtime["scoring_seconds"].items() if not k.startswith("bias")}
    total = (sum(runtime["fit_seconds"][r] for r in ft.COMPONENT_ROLES) + sum(scoring.values())
             + runtime["ranking_seconds"]["blend_hybrid"] + runtime["ranking_seconds"]["top10_hybrid"])
    assert np.isclose(runtime["configured_hybrid_end_to_end_seconds"], total)
    reused = run(base, root, "final_test_reuse",
                 reuse_models_from=root / "artifacts" / "final_test" / "models")
    runtime = json.loads((reused / "runtime.json").read_text())
    assert runtime["mode"] == "artifact_reuse" and "fit_seconds" not in runtime
    assert runtime["configured_hybrid_end_to_end_seconds"] is None
    assert "artifact_reuse_seconds" in runtime
    assert "bias_baseline_end_to_end_seconds" not in runtime
    for name in DETERMINISTIC:
        assert (final / name).read_bytes() == (reused / name).read_bytes(), name
    print("ok  hybrid runtime charges all three fits; artifact-reuse timing labelled separately")

    snapshot = {p.name: p.read_bytes() for p in final.iterdir()}
    expect(lambda: run(base, root, "final_test"), "overwrite", "never overwritten")
    assert snapshot == {p.name: p.read_bytes() for p in final.iterdir()}
    for bad in ("phase3_final", "..", "final_test/x", "final_test.incomplete"):
        expect(lambda: run(base, root, bad), f"output name {bad}", "Output name")
    tampered = root / "tampered"
    shutil.copytree(final, tampered / "final_test")
    with open(tampered / "final_test" / "summary_metrics.csv", "a") as stream:
        stream.write("edited\n")
    expect(lambda: ft.verify_run(tampered / "final_test"), "edited result", "changed")

    draft = root / "draft.json"
    data = json.loads(ft.FROZEN_DRAFT.read_text(encoding="utf-8"))
    data["decisions"]["hybrid_item_cf_weight"]["proposal"] = 0.3
    draft.write_text(json.dumps(data), encoding="utf-8")
    expect(lambda: ft.load_frozen_config(draft), "edited weight", "has changed")
    for field, value, text in (
        ("raw_ratings_sha256", "0" * 64, "ratings.csv"),
        ("pre_2018_rows", 1, "expected"),
        ("pre_2017_history", {"rows": 1, "sha256": "x"}, "fingerprint"),
        ("catalogue_file_sha256", "0" * 64, "catalogue"),
    ):
        wrong = dataclasses.replace(base["expected"], **{field: value})
        name = f"final_test_bad_{field}"
        expect(lambda: run(base, root, name, expected=wrong), field, text)
        assert not (root / "outputs" / name).exists()
    expect(lambda: run(base, root, "final_test_noreuse",
                       reuse_models_from=root / "artifacts" / "nowhere"),
           "missing reuse artifacts", "No model artifact", FileNotFoundError)
    print("ok  no overwrite; edited results, frozen draft or inputs rejected")


def check_bias_baseline(data, final: Path, root: Path) -> None:
    record = json.loads((final / "run_record.json").read_text())
    artifacts = record["model_artifacts"]
    assert artifacts["bias_baseline"]["content_sha256"] != artifacts["fallback"]["content_sha256"]
    added = record["pre_test_additions_not_in_frozen_draft"]
    assert (added["bias_baseline_settings"]["lambda_user"],
            added["bias_baseline_settings"]["lambda_movie"]) == (320.0, 320.0)
    assert record["frozen_configuration"]["component_settings"]["fallback"]["lambda_user"] == 10.0
    assert record["frozen_draft"]["sha256_lf"] == ft.FROZEN_DRAFT_SHA256

    before = data["ratings"][data["ratings"].timestamp < TEST_START]
    history = before[["userId", "movieId", "rating"]].reset_index(drop=True)
    movies = data["catalogue"].movieId.to_numpy()
    lists = lists_of(final, "bias")
    for lam, should_match in ((320.0, True), (10.0, False)):
        model = BiasModel(lambda_user=lam, lambda_movie=lam, max_passes=20).fit(history)
        same = []
        for user, ranked in lists.items():
            own = set(before.movieId[before.userId == user])
            score = model.score_candidates(np.array([user]), movies)[0]
            order = sorted((-score[i], int(m)) for i, m in enumerate(movies) if m not in own)
            same.append([m for _, m in order[:10]] == ranked)
        assert all(same) == should_match, lam
    summary = pd.read_csv(final / "summary_metrics.csv").set_index("method")
    assert list(summary.index) == list(METHODS) and "bias" in summary.index
    assert pd.isna(summary.loc["bias", "direct_item_cf_slots"])
    print("ok  bias baseline (lambda 320) fitted on pre-2018 data, ranked and kept distinct "
          "from the lambda=10 fallback")

    # Ranking stays unclipped: lifting every bias score above 5 must not change its lists.
    original = BiasModel.score_candidates

    def lifted(self, users, movie_ids):
        scores = original(self, users, movie_ids)
        return scores + 10.0 if self.lambda_user == 320.0 else scores

    BiasModel.score_candidates = lifted
    try:
        shifted = run(data, root, "final_test_lifted")
    finally:
        BiasModel.score_candidates = original
    assert lists_of(shifted, "bias") == lists
    assert (shifted / "rating_metrics.csv").read_bytes() == (final / "rating_metrics.csv").read_bytes()
    print("ok  bias ranking uses unclipped scores")


def check_rating_pairs_and_metrics(data, final: Path, root: Path) -> None:
    ratings, ids = data["ratings"], set(data["catalogue"].movieId)
    saved = pd.read_csv(final / "rating_pairs.csv.gz")
    cohort = set(pd.read_csv(final / "test_positives.csv").userId)
    before = ratings[ratings.timestamp < TEST_START]
    rated = set(zip(before.userId, before.movieId))
    window = ratings[(ratings.timestamp >= TEST_START) & (ratings.timestamp < TEST_END)
                     & ratings.userId.isin(cohort) & ratings.movieId.isin(ids)]
    expected = {(u, m): r for u, m, r in zip(window.userId, window.movieId, window.rating)
                if (u, m) not in rated}
    got = {(u, m): r for u, m, r in zip(saved.userId, saved.movieId, saved.rating)}
    assert got == expected and len(saved) == len(expected)
    assert (saved.rating <= 3).any() and got[(BOUNDARY_USER, 40)] == 3.0
    for banned in ((BOUNDARY_USER, EDGE_LAST), (BOUNDARY_USER, EDGE_END),
                   (BOUNDARY_USER, RARE_MOVIE)):
        assert banned not in got, banned
    assert not set(saved.userId) & {NO_POSITIVE_USER, ONLY_2017_USER, TEST_ONLY_USER}
    record = json.loads((final / "run_record.json").read_text())["rating_evaluation"]
    counts = record["counts"]
    assert counts["rating_pairs"] == len(saved) and counts["removed_rated_before_2018"] == 1
    assert counts["window_ratings"] == (
        counts["removed_not_evaluated_user"] + counts["removed_outside_catalogue"]
        + counts["removed_duplicate_pairs"] + counts["removed_rated_before_2018"]
        + counts["rating_pairs"])
    print("ok  rating pair set: all rating values, evaluated users, catalogue, unrated before "
          "2018, window edges")

    table = pd.read_csv(final / "rating_metrics.csv").set_index("method")
    actual = saved.rating.to_numpy(float)
    history = before[["userId", "movieId", "rating"]].reset_index(drop=True)
    models = {
        "bias": BiasModel(lambda_user=320.0, lambda_movie=320.0, max_passes=20),
        "fallback": BiasModel(lambda_user=10.0, lambda_movie=10.0, max_passes=20),
        "item_cf": ItemCFModel(top_k=3, min_similarity=0.0),
        "matrix_factorization": MatrixFactorizationModel(n_factors=24, regularization=30.0),
    }
    for model in models.values():
        model.fit(history)

    def raw(name):  # standalone predict(): clipped, NaN where unsupported
        out = models[name].predict(saved)
        return np.where(np.isfinite(out), out, models["fallback"].predict(saved))

    for name in ("bias", "item_cf", "matrix_factorization"):
        assert np.allclose(saved[f"prediction_{name}"], raw(name), rtol=0, atol=1e-5), name
    for name in ft.RATING_METHODS:
        prediction = saved[f"prediction_{name}"].to_numpy()
        assert prediction.min() >= 0.5 and prediction.max() <= 5.0, name
        assert table.loc[name, "pairs"] == len(saved)
        assert np.isclose(table.loc[name, "rmse"], np.sqrt(np.mean((actual - prediction) ** 2)),
                          rtol=0, atol=1e-12)
        assert np.isclose(table.loc[name, "mae"], np.mean(np.abs(actual - prediction)),
                          rtol=0, atol=1e-12)
    assert pd.isna(table.loc["popularity", "rmse"]) and pd.isna(table.loc["popularity", "mae"])
    assert "outside the rating-metric scope" in table.loc["popularity", "note"]
    print("ok  RMSE/MAE recomputed from saved pairs; predictions match standalone models; "
          "popularity marked out of scope")


def check_rating_clipping_unit() -> None:
    users, movies = np.array([5, 9]), np.array([70, 80, 90])
    item_cf = np.array([[7.0, -4.0, 2.0], [3.0, 3.0, np.pi]])
    mf = np.array([[3.0, 1.0, 9.0], [3.0, 3.0, 3.0]])
    components = ComponentScores(users, movies, item_cf, mf, {},
                                 np.ones_like(item_cf, dtype=bool))

    class Stub:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=float)

        def predict(self, pairs):
            return self.values.copy()

    pairs = pd.DataFrame({"userId": [5, 5, 5], "movieId": [70, 80, 90], "rating": [4.0, 1.0, 5.0]})
    per_pair, _ = ft.evaluate_ratings(components, Stub([9.0, -2.0, np.nan]),
                                      Stub([0.0, 0.0, 7.0]), pairs, 0.2)
    # Hybrid blends raw then clips: 0.2*7+0.8*3 = 3.8 (clip-first would be 3.4);
    # 0.2*-4+0.8*1 = 0.0 -> 0.5; 0.2*2+0.8*9 = 7.6 -> 5.
    assert np.allclose(per_pair.prediction_hybrid, [3.8, 0.5, 5.0])
    assert np.allclose(per_pair.prediction_item_cf, [5.0, 0.5, 2.0])
    assert np.allclose(per_pair.prediction_matrix_factorization, [3.0, 1.0, 5.0])
    # Bias: model values and the fallback-filled value are all clipped.
    assert np.allclose(per_pair.prediction_bias, [5.0, 0.5, 5.0])
    assert components.item_cf[0, 0] == 7.0 and components.mf[0, 2] == 9.0  # grids untouched
    print("ok  clip once to [0.5, 5], after blending; fallback-filled values clipped")


_OPENED: list | None = None


def _record_opens(event, args):
    if _OPENED is not None and event == "open" and isinstance(args[0], (str, bytes, Path)):
        _OPENED.append(str(args[0]))


sys.addaudithook(_record_opens)


def check_runs_without_approval_files(base, root: Path, final: Path) -> None:
    global _OPENED
    _OPENED = []
    try:
        folder = run(base, root, "final_test_no_gate")
        opened = [Path(p).name.lower() for p in _OPENED]
    finally:
        _OPENED = None
    assert "ratings.csv" in opened, "the file-open record is not working"
    assert not [n for n in opened if "approval" in n or "authoriz" in n]
    ft.verify_run(folder)
    assert not (folder / "authorization.json").exists()
    assert importlib.util.find_spec("src.experiments.final_test_approvals") is None
    assert "approvals_path" not in inspect.signature(ft.run).parameters

    record = json.loads((folder / "run_record.json").read_text())
    assert "authorization" not in record and "outstanding_protocol_exceptions" not in record
    confirmation = record["configuration_confirmation"]
    assert confirmation["statement"] == (
        "The project lead confirmed the Phase 3 configuration before test scoring.")
    assert confirmation["form"].startswith("verbal") and not confirmation["verified_by_runner"]
    assert confirmation["written_signatures_a_b_c"] == "none recorded"
    for gate in ("p1_9_review", "p2_9_review"):
        assert confirmation[gate].startswith("not recorded as completed")
    for name in DETERMINISTIC:
        assert (folder / name).read_bytes() == (final / name).read_bytes(), name
    print("ok  runs without opening any approval file; record states the verbal confirmation "
          "and claims no signatures or completed reviews")


def check_frozen_settings_enforced(base, root: Path) -> None:
    original_loader = ft.load_frozen_config
    originals = (ft.load_history, ft.load_test_outcomes, ft.fit_or_reuse)

    def forbidden(*args, **kwargs):
        raise AssertionError("data or fitting reached with changed settings")

    def refused(label, text):
        expect(lambda: run(base, root, "final_test_frozen"), label, text)
        assert not list((root / "outputs").glob("final_test_frozen*")), label
        assert not (root / "artifacts" / "final_test_frozen").exists(), label

    changes = {
        "weight": (("hybrid_item_cf_weight", "proposal"), 0.3),
        "comparator": (("comparator", "proposal"), "item_cf"),
        "MF factors": (("component_settings", "proposal", "matrix_factorization", "n_factors"), 32),
        "Item-CF top_k": (("component_settings", "proposal", "item_cf", "top_k"), 6),
        "fallback lambda": (("component_settings", "proposal", "fallback", "lambda_user"), 20.0),
        "margin": (("practical_margin", "proposal"), 0.003),
        "scoring window": (("final_test_plan", "proposal", "scoring_window_utc"),
                           [TEST_START, TEST_END + DAY]),
    }
    ft.load_history = ft.load_test_outcomes = ft.fit_or_reuse = forbidden
    try:
        for label, (keys, value) in changes.items():
            data = json.loads(ft.FROZEN_DRAFT.read_text(encoding="utf-8"))
            node = data["decisions"]
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
            edited = root / "edited_draft.json"
            edited.write_text(json.dumps(data, indent=2), encoding="utf-8")
            ft.load_frozen_config = lambda path=edited: original_loader(path)
            refused(label, "has changed")
        ft.load_frozen_config = original_loader

        # The project's own selection drifting from the frozen settings.
        specs = ma.component_specs

        def drifted(selection=None):
            current = specs(selection)
            cls, params = current["item_cf"]
            current["item_cf"] = (cls, {**params, "top_k": 6})
            return current

        ma.component_specs = drifted
        try:
            refused("project selection drift", "disagree")
        finally:
            ma.component_specs = specs

        pinned = dict(ft.PINNED_SOURCES)
        ft.PINNED_SOURCES["recommenders/hybrid.py"] = "0" * 64
        try:
            refused("changed scoring source", "frozen snapshot")
        finally:
            ft.PINNED_SOURCES.update(pinned)

        bias_sha = ft.BIAS_SELECTION_SHA256
        ft.BIAS_SELECTION_SHA256 = "0" * 64
        try:
            refused("changed bias selection", "changed since")
        finally:
            ft.BIAS_SELECTION_SHA256 = bias_sha
    finally:
        ft.load_frozen_config = original_loader
        ft.load_history, ft.load_test_outcomes, ft.fit_or_reuse = originals
    print(f"ok  {len(changes)} edited frozen settings, selection drift, changed scoring code and "
          "changed bias selection refused before any data, fit or output")


def check_confirm_flag(root: Path) -> None:
    # ft.run is replaced, so even a broken flag check cannot start a real evaluation.
    calls = []
    saved = (ft.run, ft.DEFAULT_RATINGS_PATH, ft.OUTPUTS_ROOT, ft.ARTIFACT_ROOT)
    ft.run = lambda **kwargs: calls.append(kwargs)
    ft.DEFAULT_RATINGS_PATH = root / "no_ratings.csv"
    ft.OUTPUTS_ROOT, ft.ARTIFACT_ROOT = root / "cli_outputs", root / "cli_artifacts"

    def cli(arguments):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                return ft.main(arguments)
            except SystemExit as error:
                return f"exit {error.code}"

    try:
        for arguments in ([], ["--output-name", "final_test_repro"],
                          ["--reuse-models-from", str(root)]):
            assert cli(arguments) == "exit 2", arguments
        for removed in (["--approvals", "x.json"], ["--check-approvals"]):
            assert cli(["--confirm-final-test", *removed]) == "exit 2", removed
        assert not calls
        assert cli(["--confirm-final-test"]) == 0
        assert len(calls) == 1 and calls[0]["output_name"] == "final_test"
        assert "approvals_path" not in calls[0]
    finally:
        ft.run, ft.DEFAULT_RATINGS_PATH, ft.OUTPUTS_ROOT, ft.ARTIFACT_ROOT = saved
    print("ok  --confirm-final-test required and sufficient; removed approval options rejected")


def check_verify_messages(root: Path, final: Path) -> None:
    def verify(target):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = ft.main(["--verify", str(target)])  # an exception here fails the check
        assert "Traceback" not in out.getvalue()
        return code, out.getvalue()

    code, text = verify(root / "outputs" / "final_test_never_run")
    assert code == 1 and "No completed run" in text and "does not exist" in text
    code, text = verify(root / "outputs" / "final_test_blocked")
    assert code == 1 and "No completed run" in text and "unfinished run" in text
    code, text = verify(root / "outputs" / "final_test_blocked.incomplete")
    assert code == 1 and "No completed run" in text
    code, text = verify(final)
    assert code == 0 and "complete" in text
    print("ok  --verify reports 'No completed run' without a traceback")


def check_provenance(final: Path) -> None:
    class Result:
        def __init__(self, stdout):
            self.stdout = stdout

    original = ma.subprocess.run
    commands = []
    try:
        for status, dirty, untracked in (
            ("?? src/new_file.py\n", True, ["src/new_file.py"]),
            (" M src/a.py\n", True, []),
            ("", False, []),
        ):
            def fake(command, *a, status=status, **k):
                commands.append(command)
                return Result("abc\n" if "rev-parse" in command else status)

            ma.subprocess.run = fake
            state = ma.git_worktree_state()
            assert state["git_uncommitted_changes"] is dirty, status
            assert state["git_untracked_files"] == untracked
    finally:
        ma.subprocess.run = original
    assert any("--untracked-files=all" in c for c in commands)
    code = json.loads((final / "run_record.json").read_text())["code"]
    assert {"git_uncommitted_changes", "git_untracked_files", "source_sha256_lf"} <= set(code)
    assert "experiments/run_final_test.py" in code["source_sha256_lf"]
    assert not any(Path(name).name == "final_test_approvals.py"
                   for name in code["source_sha256_lf"])
    print("ok  dirty-tree flag includes untracked files; source hashes recorded")


def main() -> None:
    real_outputs = ft.OUTPUTS_ROOT / "final_test"
    existed = real_outputs.exists()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, other = prepare(root, "data_a", 0), prepare(root, "data_b", 1)
        events, frames = [], []
        with instrumented(events, frames):
            final = run(base, root)
        check_temporal_candidates_alignment(base, final, root)
        check_alignment_fallback_endpoints(base, final, root)
        check_isolation(base, other, root, final, events, frames)
        check_reproducibility_and_guards(base, root, final)
        check_bias_baseline(base, final, root)
        check_rating_pairs_and_metrics(base, final, root)
        check_rating_clipping_unit()
        check_runs_without_approval_files(base, root, final)
        check_frozen_settings_enforced(base, root)
        check_confirm_flag(root)
        check_verify_messages(root, final)
        check_provenance(final)
    assert real_outputs.exists() == existed
    print("P3.9 final-test runner checks passed")


if __name__ == "__main__":
    main()
