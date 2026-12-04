"""P3.9 final held-out evaluation on 2018-2019 with the frozen P3.3 configuration.

Order of operations (the order is the leakage control):
 1. Verify the frozen configuration, scoring source code and input identities.
 2. Load ratings strictly before 2018-01-01 UTC only. Rebuild the fixed
    catalogue and pre-2017 eligible users from the pre-2017 part.
 3. Fit and save Item-CF, MF, the fallback, the tuned bias baseline
    (lambda 320/320, distinct from the lambda 10/10 fallback) and the
    popularity reference.
    No 2018-2019 row has been retained or passed to anything at this point.
 4. Only then load the 2018-2019 outcomes, used for two things: the evaluated
    cohort/positives (labels) as P1.2/P1.5 define them, and the metrics.
 5. Score each component once on the cohort x catalogue grid, fill with the
    fallback, rank MF, Item-CF, the w=0.2 hybrid, the bias baseline and
    popularity (unclipped), excluding movies rated before 2018; ties go to the
    lower movieId.
 6. RMSE/MAE on the observed 2018-2019 ratings (all values) by the evaluated
    users on catalogue movies not rated before 2018, as in Phase 2. Raw,
    fallback-filled predictions (blended first for the hybrid) are clipped once
    to [0.5, 5]. Popularity has no star predictions and is outside this scope.

The bias baseline and test RMSE/MAE were added before any test scoring and are
not in the frozen draft.

Nothing is selected or tuned here: every setting comes from the pinned frozen
draft. The paired bootstrap (P3.8), exposure analysis (P3.6) and conclusions
(P3.10) are separate; this runner only saves their inputs.

Completion: files are written to ``<output>.incomplete/`` with an
INCOMPLETE_DO_NOT_USE.txt marker; the directory is renamed to ``<output>/``
and RUN_STATUS.json set to "complete" only after every step succeeds. An
existing output or incomplete directory is never overwritten, and only new
directories directly under ``outputs/`` are written.

``ratings.csv`` is read in chunks; rows outside the requested time window are
dropped as each chunk is read (the file's bytes are also hashed for identity).

Full evaluation (run by a person, from the project root):
    python -m src.experiments.run_final_test --confirm-final-test
Check a finished run:
    python -m src.experiments.run_final_test --verify outputs/final_test
"""

import argparse
import hashlib
import json
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from src.artifacts import grid_cache
from src.recommenders import hybrid
from src.artifacts import model_artifacts as ma
from src.recommenders.bias import BiasModel
from src.data.catalogue import build_catalogue, pre_2017_movie_counts
from src.recommenders.item_cf import ItemCFModel
from src.recommenders.matrix_factorization import MatrixFactorizationModel
from src.evaluation.metrics import mae, rmse
from src.evaluation.pipeline import EvaluationCohort, recommendations_frame, score_grid
from src.recommenders.popularity import PopularityModel
from src.data.ratings import DEFAULT_RATINGS_PATH, RATING_DTYPES
from src.experiments.run_hybrid_endpoints import _write_json_atomically, direct_slot_share
from src.experiments.run_phase2_validation import rating_predictions as standalone_rating_predictions
from src.data.splits import TEST_END, TEST_START, VALIDATION_START
from src.data.validation import build_validation_positives

ROOT = Path(__file__).resolve().parents[2]
FROZEN_DRAFT = ROOT / "deliverables" / "phase3_frozen_experiment_draft.json"
REFERENCE_MANIFEST = ROOT / "deliverables" / "reference_dataset_manifest.json"
CATALOGUE_PATH = ROOT / "data" / "processed" / "eligible_movies.csv"
OUTPUTS_ROOT = ROOT / "outputs"
BIAS_SELECTION = ROOT / "outputs" / "phase2_selected_config_extended.json"
BIAS_VALIDATION_RECORD = ROOT / "outputs" / "phase2_validation_environment.json"
BIAS_SELECTION_SHA256 = "3896f30bc3d3a5ab8da6b63094f518c898486f59b6d60131f74d1bce1b1184a6"
ARTIFACT_ROOT = ROOT / "artifacts" / "final_test"
DEFAULT_OUTPUT_NAME = "final_test"

# SHA-256 (LF line endings). The draft holds the frozen choices; the modules
# define fitting, filling, ranking and metrics. Scoring hashes are checked against
# commit 6df249b after translating the regrouped imports to their historical paths.
FROZEN_DRAFT_SHA256 = "3c5f4fdc56b1ee7ac5cee70e9c911cf607f3cfd8be7fc1a484c3aaa611e0860a"
PINNED_SOURCES = {
    "recommenders/bias.py": "bf175c0934199f0e9082b7e94820764fbc7f3f7fa650ab6027f50cf755447a37",
    "recommenders/item_cf.py": "56d2767bf629ad0069026ee6e8caef45bc801fba7beec7c0456979eac09de630",
    "recommenders/matrix_factorization.py": "7a27d678ed46036e1daa74c9cf63bac73d353617b8eadcf38d47d5399490f14e",
    "recommenders/models.py": "7eea4f6d36c9d5514521e99c407ccfe7582340184b0c0ef0ee9a9dc5dee4c458",
    "recommenders/hybrid.py": "90cc44dc6b33f719dcccab8e4c949fa264dacd579e1eb21db438b41e90325944",
    "evaluation/pipeline.py": "5cda49488cb82a8086e02dc5a8a9cab412a263c99d2ad4705bce85273e206767",
    "recommenders/popularity.py": "67ea9a7003f820bb2805e431f5ce971b16a1a1e99adec692382a91cd0d4659c3",
    "evaluation/metrics.py": "154cd5b1db954ab7dd7739db3823c96a8b1a1b65d22ce0337175fb7be9026d81",
}
MODEL_CLASSES = {
    "fallback": BiasModel,
    "item_cf": ItemCFModel,
    "matrix_factorization": MatrixFactorizationModel,
}
COMPONENT_ROLES = ("fallback", "item_cf", "matrix_factorization")  # what the hybrid needs
BIAS_ROLE = "bias_baseline"
FIT_ORDER = (*COMPONENT_ROLES, BIAS_ROLE)
DIRECT_SHARE_METHODS = ("hybrid", "matrix_factorization", "item_cf")
RATING_METHODS = ("hybrid", "matrix_factorization", "item_cf", "bias")
POPULARITY_RATING_NOTE = ("outside the rating-metric scope: popularity produces ranking counts, "
                          "not star-rating predictions (P1.5, P2.1)")
# Added before any test scoring; not part of the frozen P3.3 draft.
PRE_TEST_ADDITIONS = ("tuned_bias_baseline_lambda_320", "final_test_rmse_mae")
# Written into every run record. It reports a verbal confirmation; the runner
# does not verify it, and it must not be read as written sign-off or review.
CONFIGURATION_CONFIRMATION = {
    "statement": "The project lead confirmed the Phase 3 configuration before test scoring.",
    "form": "verbal confirmation of the frozen Phase 3 setup and authorization of the "
            "final-test run, as reported when the approval-file gate was removed",
    "verified_by_runner": False,
    "written_signatures_a_b_c": "none recorded",
    "p1_9_review": "not recorded as completed",
    "p2_9_review": "not recorded as completed (including the second-member reproduction)",
    "frozen_draft_status_note": "The frozen draft is unchanged and its status fields still "
                                "read 'pending'.",
}
METHOD_ROLES = {
    "hybrid": "primary: frozen hybrid",
    "matrix_factorization": "primary: frozen comparator",
    "item_cf": "component reference",
    "bias": "tuned bias baseline, lambda 320/320 (reference; not the fallback)",
    "popularity": "popularity reference (not the comparator)",
}
MARKER = "INCOMPLETE_DO_NOT_USE.txt"
STATUS = "RUN_STATUS.json"


class FinalTestError(RuntimeError):
    """The final evaluation cannot proceed or a completed run fails verification."""


@dataclass(frozen=True)
class Expectations:
    """Input identities that must match before anything is fitted."""

    raw_ratings_sha256: str
    pre_2017_history: dict
    pre_2018_rows: int
    catalogue_file_sha256: str
    catalogue_ids_sha256: str


# --------------------------------------------------------------------------- #
# Frozen configuration and identities
# --------------------------------------------------------------------------- #


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_config(path: Path = FROZEN_DRAFT) -> dict:
    """Read the pinned draft and return the frozen choices used for testing."""
    actual = _lf_sha256(path)
    if actual != FROZEN_DRAFT_SHA256:
        raise FinalTestError(
            f"Frozen draft {path} has changed (SHA-256 {actual}). The final test uses only "
            "the recorded frozen choices."
        )
    draft = json.loads(Path(path).read_text(encoding="utf-8"))
    decisions = draft["decisions"]
    plan = decisions["final_test_plan"]["proposal"]
    rules = decisions["scoring_and_ranking_rules"]["proposal"]
    config = {
        "item_cf_weight": decisions["hybrid_item_cf_weight"]["proposal"],
        "comparator": decisions["comparator"]["proposal"],
        "component_settings": decisions["component_settings"]["proposal"],
        "scoring_and_ranking_rules": rules,
        "practical_margin": decisions["practical_margin"]["proposal"],
        "uncertainty": decisions["uncertainty"]["proposal"],
        "final_test_plan": plan,
    }
    problems = []
    if config["item_cf_weight"] != 0.2:
        problems.append("Item-CF weight is not 0.2")
    if config["comparator"] != "matrix_factorization":
        problems.append("comparator is not matrix factorization")
    if rules["rating_metrics_clip"] != [0.5, 5.0]:
        problems.append("rating clip is not [0.5, 5]")
    if plan["recommendation_date_utc"] != TEST_START:
        problems.append("recommendation date differs from src.data.splits.TEST_START")
    if plan["scoring_window_utc"] != [TEST_START, TEST_END]:
        problems.append("scoring window differs from src.data.splits")
    if problems:
        raise FinalTestError("Frozen configuration conflicts with the code: " + "; ".join(problems))
    config["draft_file_status"] = draft["status"]
    config["draft_identities"] = draft["identities"]
    config["draft_libraries"] = draft["code_provenance"]["libraries"]
    return config


def frozen_specs(config: dict) -> dict:
    """Model constructors from the frozen settings, cross-checked with the project."""
    settings = config["component_settings"]
    specs = {role: (MODEL_CLASSES[role], dict(settings[role])) for role in COMPONENT_ROLES}
    project = ma.component_specs()
    for role, (cls, params) in specs.items():
        frozen = ma.model_settings(cls(**params))
        current_cls, current_params = project[role]
        if frozen != settings[role] or ma.model_settings(current_cls(**current_params)) != frozen:
            raise FinalTestError(
                f"{role}: frozen settings, model defaults and project selection disagree."
            )
    return specs


def bias_baseline_spec(selection_path: Path = BIAS_SELECTION) -> tuple[type, dict]:
    """The bias baseline already selected on 2017 validation; nothing is tuned here."""
    if _lf_sha256(selection_path) != BIAS_SELECTION_SHA256:
        raise FinalTestError(f"{selection_path} changed since the bias baseline was selected.")
    params = dict(json.loads(Path(selection_path).read_text(encoding="utf-8"))["bias"])
    if params != {"lambda_user": 320.0, "lambda_movie": 320.0}:
        raise FinalTestError(f"Selected bias baseline is {params}, expected lambda 320/320.")
    benchmarked = json.loads(BIAS_VALIDATION_RECORD.read_text(encoding="utf-8"))
    benchmarked = {k: v for k, v in benchmarked["model_settings"]["bias"].items() if k != "name"}
    if ma.model_settings(BiasModel(**params)) != benchmarked:
        raise FinalTestError("Bias baseline settings differ from the 2017 validation run record.")
    return BiasModel, params


def verify_sources() -> dict:
    source_dir = ROOT / "src"
    mismatched = [
        name for name, expected in PINNED_SOURCES.items()
        if ma._source_sha256(source_dir / name) != expected
    ]
    if mismatched:
        raise FinalTestError(f"Scoring source files differ from the frozen snapshot: {mismatched}")
    return {
        path.relative_to(source_dir).as_posix(): _lf_sha256(path)
        for path in sorted(source_dir.rglob("*.py"))
    }


def real_expectations(config: dict) -> Expectations:
    reference = json.loads(REFERENCE_MANIFEST.read_text(encoding="utf-8"))
    identities = config["draft_identities"]
    if reference["source"]["sha256"] != identities["raw_ratings_sha256"]:
        raise FinalTestError("Reference manifest and frozen draft name different raw ratings.")
    return Expectations(
        raw_ratings_sha256=identities["raw_ratings_sha256"],
        pre_2017_history=identities["training_history"],
        pre_2018_rows=config["final_test_plan"]["refit_history_rows_expected"],
        catalogue_file_sha256=reference["outputs"]["eligible_movies.csv"]["sha256"],
        catalogue_ids_sha256=identities["cohort"]["movie_ids_sha256"],
    )


# --------------------------------------------------------------------------- #
# Data: history and outcomes are loaded by separate functions
# --------------------------------------------------------------------------- #


def _load_window(path: Path, start: int | None, end: int, chunksize: int) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, usecols=list(RATING_DTYPES), dtype=RATING_DTYPES,
                             chunksize=chunksize):
        keep = chunk["timestamp"] < end
        if start is not None:
            keep &= chunk["timestamp"] >= start
        parts.append(chunk.loc[keep])
    return pd.concat(parts, ignore_index=True)


def load_history(path: Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Ratings strictly before 2018-01-01 UTC, in file order."""
    return _load_window(path, None, TEST_START, chunksize)


def load_test_outcomes(path: Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Ratings from 2018-01-01 (inclusive) to 2020-01-01 UTC (exclusive)."""
    return _load_window(path, TEST_START, TEST_END, chunksize)


def checked_catalogue(history: pd.DataFrame, catalogue_path: Path,
                      expected: Expectations) -> pd.DataFrame:
    """The saved fixed catalogue, verified against a rebuild from pre-2017 ratings."""
    if _file_sha256(catalogue_path) != expected.catalogue_file_sha256:
        raise FinalTestError(f"{catalogue_path} does not match the reference catalogue hash.")
    catalogue = pd.read_csv(catalogue_path)
    rebuilt = build_catalogue(pre_2017_movie_counts(history))
    if not (
        np.array_equal(catalogue["movieId"].to_numpy(), rebuilt["movieId"].to_numpy())
        and np.array_equal(catalogue["pre_2017_rating_count"].to_numpy(),
                           rebuilt["pre_2017_rating_count"].to_numpy())
    ):
        raise FinalTestError("Catalogue differs from the rebuild from pre-2017 ratings.")
    if grid_cache._array_sha256(catalogue["movieId"].to_numpy()) != expected.catalogue_ids_sha256:
        raise FinalTestError("Catalogue movie IDs differ from the frozen identity.")
    return catalogue


def build_test_positives(history: pd.DataFrame, outcomes: pd.DataFrame,
                         catalogue: pd.DataFrame, eligible_users: np.ndarray):
    """P1.2/P1.5 positives for the final test.

    Eligible users have at least one pre-2017 rating (frozen). Their full
    pre-2018 history supplies the previously-rated exclusion, so the Phase 1
    helper is given exactly that history.
    """
    if not (history["timestamp"] < TEST_START).all():
        raise FinalTestError("History contains ratings on or after 2018-01-01.")
    if not ((outcomes["timestamp"] >= TEST_START) & (outcomes["timestamp"] < TEST_END)).all():
        raise FinalTestError("Outcomes fall outside the 2018-2019 window.")
    train = history.loc[history["userId"].isin(eligible_users), ["userId", "movieId"]]
    return build_validation_positives(
        train, outcomes, catalogue, min_user_ratings=1, positive_threshold=3.0
    )


def build_rating_pairs(history: pd.DataFrame, outcomes: pd.DataFrame,
                       catalogue: pd.DataFrame, users: np.ndarray):
    """Observed test ratings used for RMSE/MAE (the Phase 2 definition on 2018-2019).

    All rating values by the evaluated ranking users on catalogue movies, one
    row per user-movie pair, excluding movies that user rated before 2018.
    """
    columns = ["userId", "movieId", "rating"]
    by_users = outcomes.loc[outcomes["userId"].isin(users), columns]
    in_catalogue = by_users.loc[by_users["movieId"].isin(catalogue["movieId"])]
    distinct = in_catalogue.drop_duplicates(["userId", "movieId"])
    seen = history.loc[history["userId"].isin(users), ["userId", "movieId"]].drop_duplicates()
    checked = distinct.merge(seen, on=["userId", "movieId"], how="left", indicator=True)
    pairs = (checked.loc[checked["_merge"] == "left_only", columns]
             .sort_values(["userId", "movieId"]).reset_index(drop=True))
    counts = {
        "window_ratings": int(len(outcomes)),
        "removed_not_evaluated_user": int(len(outcomes) - len(by_users)),
        "removed_outside_catalogue": int(len(by_users) - len(in_catalogue)),
        "removed_duplicate_pairs": int(len(in_catalogue) - len(distinct)),
        "removed_rated_before_2018": int(len(distinct) - len(pairs)),
        "rating_pairs": int(len(pairs)),
        "rating_pairs_at_or_below_3": int((pairs["rating"] <= 3).sum()),
        "users_with_rating_pairs": int(pairs["userId"].nunique()),
    }
    return pairs, counts


def evaluate_ratings(components: hybrid.ComponentScores, bias_model, fallback,
                     pairs: pd.DataFrame, item_cf_weight: float):
    """Per-pair predictions and RMSE/MAE on one identical set of pairs."""
    if len(pairs) == 0:
        raise FinalTestError("No rating pairs to evaluate.")
    predictions = {
        # Blend raw fallback-filled grid scores, then clip once.
        "hybrid": hybrid.rating_predictions(components, item_cf_weight, pairs),
        "matrix_factorization": hybrid.rating_predictions(components, 0.0, pairs),
        "item_cf": hybrid.rating_predictions(components, 1.0, pairs),
        # predict(), fallback for non-finite values, then clip (Phase 2 path).
        "bias": standalone_rating_predictions(bias_model, fallback, pairs),
    }
    per_pair = pairs[["userId", "movieId", "rating"]].copy()
    actual = per_pair["rating"].to_numpy(dtype=np.float64)
    rows = []
    for name in RATING_METHODS:
        per_pair[f"prediction_{name}"] = predictions[name]
        rows.append({"method": name, "pairs": len(pairs), "rmse": rmse(actual, predictions[name]),
                     "mae": mae(actual, predictions[name]), "note": ""})
    rows.append({"method": "popularity", "pairs": 0, "rmse": np.nan, "mae": np.nan,
                 "note": POPULARITY_RATING_NOTE})
    rows_index = pd.Index(components.users).get_indexer(pairs["userId"])
    cols_index = pd.Index(components.movie_ids).get_indexer(pairs["movieId"])
    per_pair["item_cf_scored_directly"] = components.item_cf_direct[rows_index, cols_index]
    return per_pair, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Fitting, scoring and ranking
# --------------------------------------------------------------------------- #


class TimedScorer:
    """Times ``score_candidates`` without changing what it returns."""

    def __init__(self, model):
        self.model, self.seconds, self.calls = model, 0.0, 0

    def score_candidates(self, user_ids, movie_ids):
        start = perf_counter()
        scores = self.model.score_candidates(user_ids, movie_ids)
        self.seconds += perf_counter() - start
        self.calls += 1
        return scores


def fit_or_reuse(specs: dict, history: pd.DataFrame, fingerprint: dict, model_dir: Path,
                 reuse_from: Path | None):
    """Fresh fits (default) saved as pre-2018 artifacts, or explicit reuse."""
    models, seconds, identities = {}, {}, {}
    for role in FIT_ORDER:
        cls, params = specs[role]
        template = cls(**params)
        expected = ma.expected_metadata(role, template, TEST_START, fingerprint)
        if reuse_from is None:
            print(f"Fitting {role} on pre-2018 ratings ...", flush=True)
            start = perf_counter()
            models[role] = template.fit(history)
            seconds[role] = perf_counter() - start
            path = ma.artifact_path(role, TEST_START, model_dir)
            ma.save_model(models[role], path, expected)
        else:
            path = ma.artifact_path(role, TEST_START, reuse_from)
            start = perf_counter()
            models[role] = ma.load_model(path, expected, cls)  # never silently refits
            seconds[role] = perf_counter() - start
        record = ma.read_metadata(path)
        identities[role] = {"path": path.as_posix(), "content_sha256": record["content_sha256"],
                            "fitted_utc": record["info"]["created_utc"]}
    return models, seconds, identities


def eligible_top10(ranked: list[list[int]], n_eligible: np.ndarray) -> list[list[int]]:
    """Drop rated movies that fill a list when a user has fewer than 10 candidates."""
    return [lst[: min(len(lst), int(n))] for lst, n in zip(ranked, n_eligible, strict=True)]


def check_lists(name: str, lists, cohort: EvaluationCohort, seen: np.ndarray) -> None:
    column = pd.Series(np.arange(len(cohort.movie_ids)), index=cohort.movie_ids)
    for row, lst in enumerate(lists):
        positions = column.reindex(lst).to_numpy()
        if (len(set(lst)) != len(lst) or pd.isna(positions).any()
                or seen[row, positions.astype(int)].any()):
            raise FinalTestError(f"{name}: invalid list for user {cohort.users[row]}.")


def endpoint_checks(components, cohort, lists: dict, n_eligible) -> dict:
    """w=0 must be MF and w=1 must be Item-CF, grid and top-10."""
    checks = {}
    for w, role, grid in ((0.0, "matrix_factorization", components.mf),
                          (1.0, "item_cf", components.item_cf)):
        grid_equal = bool(np.array_equal(hybrid.blend(components, w), grid))
        ranked = eligible_top10(hybrid.rank(components, cohort, w), n_eligible)
        checks[f"w={w:g}_equals_{role}"] = {"grid_equal": grid_equal,
                                            "lists_equal": ranked == lists[role]}
    if not all(all(v.values()) for v in checks.values()):
        raise FinalTestError(f"Endpoint check failed: {checks}")
    return checks


def memory_estimate_gb(n_users: int, n_movies: int) -> float:
    """Rough peak: two cached float64 grids plus two blend temporaries, plus 2 GB."""
    return n_users * n_movies * 8 * 4 / 1024**3 + 2.0


def runtime_report(fit_seconds, score_seconds, stages, mf_missing: int, reused: bool) -> dict:
    fb_needed_by_mf = mf_missing > 0
    scoring = {
        "item_cf_score_candidates": score_seconds["item_cf"],
        "mf_score_candidates": score_seconds["matrix_factorization"],
        "fallback_score_candidates": score_seconds["fallback"],
        "fill_and_assembly": stages["fill_and_assembly"],
    }
    scoring["bias_baseline_score_candidates"] = score_seconds[BIAS_ROLE]
    ranking = {k: stages[k] for k in ("blend_hybrid", "top10_hybrid", "top10_mf", "top10_item_cf",
                                      "top10_bias")}
    components_fit = sum(fit_seconds[role] for role in COMPONENT_ROLES)
    bias_scoring = scoring["bias_baseline_score_candidates"] + stages["top10_bias"]
    hybrid_scoring = (sum(v for k, v in scoring.items() if k != "bias_baseline_score_candidates")
                      + stages["blend_hybrid"] + stages["top10_hybrid"])
    mf_scoring = scoring["mf_score_candidates"] + stages["top10_mf"] + (
        scoring["fallback_score_candidates"] if fb_needed_by_mf else 0.0)
    item_cf_scoring = (scoring["item_cf_score_candidates"] + scoring["fallback_score_candidates"]
                       + scoring["fill_and_assembly"] + stages["top10_item_cf"])
    report = {
        "mode": "artifact_reuse" if reused else "fresh_fit",
        ("model_load_seconds" if reused else "fit_seconds"): fit_seconds,
        "scoring_seconds": scoring,
        "ranking_seconds": ranking,
        "shared_seconds_excluded_from_model_totals": {
            k: stages[k] for k in ("load_history", "load_test_outcomes", "build_cohort")},
        "popularity_reference_seconds": stages["popularity"],
        "method": "Sum of stage timings measured sequentially in one process. The hybrid is "
                  "charged its three components (not the bias baseline), filling, blending and "
                  "its top-10 ranking. Rating-metric prediction time is excluded. MF "
                  "alone is charged the fallback only if it needed it (MF missing scores: "
                  f"{mf_missing}). Artifact saving, hashing, metrics and endpoint checks are "
                  "excluded.",
        "amortized_validation_sweep_note": "The P3.2 cache-based sweep cost is recorded "
                                           "separately in the frozen draft; it is not included.",
    }
    if reused:
        # Loading is not fitting: never report this as an end-to-end runtime.
        report["configured_hybrid_end_to_end_seconds"] = None
        report["artifact_reuse_seconds"] = {
            "hybrid_load_score_rank": components_fit + hybrid_scoring,
            "bias_baseline_load_score_rank": fit_seconds[BIAS_ROLE] + bias_scoring,
            "mf_load_score_rank": fit_seconds["matrix_factorization"] + mf_scoring
            + (fit_seconds["fallback"] if fb_needed_by_mf else 0.0),
        }
    else:
        report["configured_hybrid_end_to_end_seconds"] = components_fit + hybrid_scoring
        report["bias_baseline_end_to_end_seconds"] = fit_seconds[BIAS_ROLE] + bias_scoring
        report["mf_alone_end_to_end_seconds"] = fit_seconds["matrix_factorization"] + mf_scoring + (
            fit_seconds["fallback"] if fb_needed_by_mf else 0.0)
        report["mf_alone_plus_fallback_cost_seconds"] = (
            fit_seconds["matrix_factorization"] + fit_seconds["fallback"]
            + scoring["mf_score_candidates"] + scoring["fallback_score_candidates"]
            + stages["top10_mf"])
        report["item_cf_alone_end_to_end_seconds"] = (
            fit_seconds["item_cf"] + fit_seconds["fallback"] + item_cf_scoring)
    return report


# --------------------------------------------------------------------------- #
# Run directory handling
# --------------------------------------------------------------------------- #


class RunDirectory:
    """``<name>.incomplete/`` until success, then renamed to ``<name>/``."""

    def __init__(self, outputs_root: Path, name: str):
        if not name.startswith("final_test") or Path(name).name != name or "." in name:
            raise FinalTestError("Output name must be a plain directory name starting with "
                                 "'final_test'.")
        self.final = Path(outputs_root) / name
        self.path = Path(outputs_root) / f"{name}.incomplete"
        if self.final.exists():
            raise FinalTestError(
                f"{self.final} already exists; final-test results are never overwritten. For a "
                "reproducibility rerun use --output-name final_test_repro.")
        if self.path.exists():
            raise FinalTestError(
                f"{self.path} is left from an unfinished run. Inspect it, then move or delete "
                "it yourself before running again.")
        self.state = {"status": "running", "stage": "starting",
                      "started_utc": _now(), "completed_utc": None}

    def create(self) -> None:
        self.path.mkdir(parents=True)
        (self.path / MARKER).write_text(
            "This final-test run has not completed. Do not use any file in this folder.\n",
            encoding="utf-8")
        self._write_status(self.path)

    def _write_status(self, directory: Path) -> None:
        _write_json_atomically(directory / STATUS, self.state)

    def stage(self, name: str) -> None:
        self.state["stage"] = name
        self._write_status(self.path)
        print(f"[stage] {name}", flush=True)

    def fail(self, error: BaseException) -> None:
        self.state.update(status="failed", error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc(), completed_utc=None)
        self._write_status(self.path)

    def complete(self) -> Path:
        self.path.rename(self.final)
        self.state.update(status="complete", stage="complete", completed_utc=_now())
        self._write_status(self.final)
        (self.final / MARKER).unlink()
        return self.final


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def verify_run(directory: Path) -> dict:
    """A run is usable only if complete, unmarked and its files match their hashes."""
    directory = Path(directory)
    if not directory.is_dir():
        unfinished = directory.with_name(f"{directory.name}.incomplete")
        raise FinalTestError(
            f"No completed run: {directory} does not exist."
            + (f" An unfinished run is in {unfinished}; do not use its files."
               if unfinished.is_dir() else ""))
    status_path, record_path = directory / STATUS, directory / "run_record.json"
    if (directory / MARKER).exists() or directory.name.endswith(".incomplete"):
        raise FinalTestError(f"No completed run: {directory} is marked incomplete.")
    if not status_path.is_file() or not record_path.is_file():
        raise FinalTestError(f"No completed run: {directory} has no status or run record.")
    if json.loads(status_path.read_text(encoding="utf-8"))["status"] != "complete":
        raise FinalTestError(f"No completed run: {directory} did not complete.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    bad = [name for name, sha in record["output_sha256"].items()
           if not (directory / name).is_file() or _file_sha256(directory / name) != sha]
    if bad:
        raise FinalTestError(f"{directory}: files missing or changed: {bad}")
    return record


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def run(
    *,
    ratings_path: Path,
    catalogue_path: Path,
    expected: Expectations,
    outputs_root: Path,
    artifact_root: Path,
    output_name: str = DEFAULT_OUTPUT_NAME,
    reuse_models_from: Path | None = None,
) -> Path:
    run_dir = RunDirectory(outputs_root, output_name)
    config = load_frozen_config()
    specs = frozen_specs(config)
    specs[BIAS_ROLE] = bias_baseline_spec()
    source_hashes = verify_sources()
    git_state = ma.git_worktree_state()  # before this run creates any file
    artifact_dir = Path(artifact_root) / output_name
    model_dir, grid_dir = artifact_dir / "models", artifact_dir / "grids"
    if model_dir.resolve() == ma.ARTIFACT_DIR.resolve():
        raise FinalTestError("Final-test artifacts must be separate from validation artifacts.")

    print("Hashing ratings.csv for identity ...", flush=True)
    raw_sha = _file_sha256(ratings_path)
    if raw_sha != expected.raw_ratings_sha256:
        raise FinalTestError(f"ratings.csv SHA-256 {raw_sha} differs from the frozen identity.")

    run_dir.create()
    try:
        stages: dict[str, float] = {}

        def timed(name, function):
            start = perf_counter()
            value = function()
            stages[name] = perf_counter() - start
            return value

        # ---- Training side: pre-2018 only --------------------------------
        run_dir.stage("load pre-2018 history")
        history = timed("load_history", lambda: load_history(ratings_path))
        if len(history) != expected.pre_2018_rows or not (history["timestamp"] < TEST_START).all():
            raise FinalTestError(f"Pre-2018 history has {len(history):,} rows, expected "
                                 f"{expected.pre_2018_rows:,}.")
        pre_2017 = history.loc[history["timestamp"] < VALIDATION_START,
                               ["userId", "movieId", "rating"]]
        pre_2017_fp = ma.history_fingerprint(pre_2017)
        if pre_2017_fp != expected.pre_2017_history:
            raise FinalTestError("Pre-2017 ratings differ from the frozen training fingerprint.")
        eligible_users = np.sort(pre_2017["userId"].unique())
        del pre_2017
        catalogue = checked_catalogue(history, catalogue_path, expected)
        model_history = history[["userId", "movieId", "rating"]]
        history_fp = ma.history_fingerprint(model_history)

        run_dir.stage("fit models on pre-2018 history" if reuse_models_from is None
                      else "load pre-2018 model artifacts")
        models, fit_seconds, artifacts = fit_or_reuse(
            specs, model_history, history_fp, model_dir, reuse_models_from)
        start = perf_counter()
        popularity = PopularityModel().fit(model_history)
        stages["popularity"] = perf_counter() - start
        del model_history
        models_ready_utc = _now()

        # ---- Held-out side: first access to 2018-2019 --------------------
        run_dir.stage("load 2018-2019 outcomes and build the evaluation cohort")
        outcomes_opened_utc = _now()
        outcomes = timed("load_test_outcomes", lambda: load_test_outcomes(ratings_path))
        start = perf_counter()
        positives, positive_counts = build_test_positives(history, outcomes, catalogue,
                                                          eligible_users)
        if positives.empty:
            raise FinalTestError("No eligible test positives.")
        rating_pairs, rating_counts = build_rating_pairs(
            history, outcomes, catalogue, np.sort(positives["userId"].unique()))
        outcome_rows = len(outcomes)
        del outcomes
        cohort = EvaluationCohort(catalogue, positives)
        cohort.set_history(history)
        stages["build_cohort"] = perf_counter() - start
        user_history = history.loc[history["userId"].isin(cohort.users), ["userId", "timestamp"]]
        pre_2018_counts = user_history["userId"].value_counts()
        pre_2017_counts = user_history.loc[
            user_history["timestamp"] < VALIDATION_START, "userId"].value_counts()
        del history, user_history

        need = memory_estimate_gb(len(cohort.users), len(cohort.movie_ids))
        available = psutil.virtual_memory().available / 1024**3
        print(f"Cohort: {len(cohort.users):,} users x {len(cohort.movie_ids):,} movies; "
              f"estimated peak about {need:.1f} GB, available now {available:.1f} GB"
              + (" (WARNING: may swap or fail)" if need > available else ""), flush=True)

        run_dir.stage("score components once")
        scorers = {role: TimedScorer(models[role]) for role in FIT_ORDER}
        start = perf_counter()
        components = hybrid.component_scores(
            scorers["item_cf"], scorers["matrix_factorization"], scorers["fallback"], cohort)
        total_scoring = perf_counter() - start
        score_seconds = {role: scorers[role].seconds for role in FIT_ORDER}
        stages["fill_and_assembly"] = total_scoring - sum(score_seconds.values())
        if (scorers["item_cf"].calls, scorers["matrix_factorization"].calls) != (1, 1):
            raise FinalTestError("Each component must be scored exactly once.")

        run_dir.stage("rank top-10 lists")
        seen = cohort.seen_mask()
        n_eligible = (~seen).sum(axis=1)
        lists = {}
        lists["matrix_factorization"] = eligible_top10(
            timed("top10_mf", lambda: cohort.rank_top_k(components.mf)), n_eligible)
        lists["item_cf"] = eligible_top10(
            timed("top10_item_cf", lambda: cohort.rank_top_k(components.item_cf)), n_eligible)
        blended = timed("blend_hybrid",
                        lambda: hybrid.blend(components, config["item_cf_weight"]))
        lists["hybrid"] = eligible_top10(
            timed("top10_hybrid", lambda: cohort.rank_top_k(blended)), n_eligible)
        del blended
        endpoints = endpoint_checks(components, cohort, lists, n_eligible)

        # Tuned bias baseline: raw (unclipped) scores for ranking.
        scorers[BIAS_ROLE] = TimedScorer(models[BIAS_ROLE])
        bias_scores, bias_missing = score_grid(scorers[BIAS_ROLE], cohort,
                                               fallback=models["fallback"])
        if bias_missing:
            raise FinalTestError("The bias baseline returned non-finite scores.")
        score_seconds[BIAS_ROLE] = scorers[BIAS_ROLE].seconds
        lists["bias"] = eligible_top10(
            timed("top10_bias", lambda: cohort.rank_top_k(bias_scores)), n_eligible)
        del bias_scores

        start = perf_counter()
        popularity_scores = popularity.score_candidates(cohort.users, cohort.movie_ids)
        lists["popularity"] = eligible_top10(cohort.rank_top_k(popularity_scores), n_eligible)
        del popularity_scores
        stages["popularity"] += perf_counter() - start
        for name, ranked in lists.items():
            check_lists(name, ranked, cohort, seen)

        run_dir.stage("save component grids")
        grid_path = grid_cache.grid_path(TEST_START, grid_dir)
        grid_meta = grid_cache.expected_metadata(
            history_fp, cohort.users, cohort.movie_ids, cutoff=TEST_START, specs=specs)
        grid_cache.save_component_grids(
            components, grid_path, grid_meta, cutoff=TEST_START,
            model_dir=reuse_models_from or model_dir)

        run_dir.stage("metrics and outputs")
        out = run_dir.path
        n_positives = positives.groupby("userId").size().reindex(cohort.users)
        per_user = pd.DataFrame({
            "userId": cohort.users,
            "pre_2017_rating_count": pre_2017_counts.reindex(cohort.users).to_numpy(),
            "pre_2018_rating_count": pre_2018_counts.reindex(cohort.users).to_numpy(),
            "eligible_candidates": n_eligible,
            "test_positives": n_positives.to_numpy(),
        })
        direct_unseen = int((components.item_cf_direct & ~seen).sum())
        summary_rows = []
        for name in METHOD_ROLES:
            summary, user_metrics = cohort.summary(lists[name])
            if not np.array_equal(user_metrics["userId"].to_numpy(), cohort.users):
                raise FinalTestError("Per-user metrics are misaligned.")
            per_user[f"ndcg_at_10_{name}"] = user_metrics["ndcg_at_10"].to_numpy()
            per_user[f"recall_at_10_{name}"] = user_metrics["recall_at_10"].to_numpy()
            row = {"method": name, "role": METHOD_ROLES[name], **summary,
                   "returned_slots": sum(len(l) for l in lists[name])}
            if name in DIRECT_SHARE_METHODS:
                share = direct_slot_share(lists[name], components)
                row["direct_item_cf_slots"] = share["direct_item_cf_slots"]
            summary_rows.append(row)
            _write_csv(recommendations_frame(cohort, lists[name]), out / f"top10_{name}.csv")
        # Paired inputs for P3.8 (P1.6): hybrid minus the frozen comparator.
        per_user["ndcg_diff_hybrid_minus_mf"] = (
            per_user["ndcg_at_10_hybrid"] - per_user["ndcg_at_10_matrix_factorization"])
        _write_csv(per_user, out / "per_user_metrics.csv")
        summary_frame = pd.DataFrame(summary_rows)
        summary_frame["direct_item_cf_slots"] = summary_frame["direct_item_cf_slots"].astype("Int64")
        _write_csv(summary_frame, out / "summary_metrics.csv")
        _write_csv(positives, out / "test_positives.csv")
        run_dir.stage("rating metrics")
        per_pair, rating_frame = evaluate_ratings(
            components, models[BIAS_ROLE], models["fallback"], rating_pairs,
            config["item_cf_weight"])
        _write_csv(rating_frame, out / "rating_metrics.csv")
        # mtime=0 keeps the compressed file byte-reproducible.
        per_pair.to_csv(out / "rating_pairs.csv.gz", index=False, lineterminator="\n",
                        compression={"method": "gzip", "mtime": 0})
        rating_record = {
            "pair_definition": "Observed ratings (all values) with 2018-01-01 <= time < "
                               "2020-01-01 UTC by the evaluated ranking users (at least one "
                               "test positive) on catalogue movies not rated by that user "
                               "before 2018, one row per user-movie pair, sorted by userId "
                               "then movieId.",
            "counts": rating_counts,
            "predictions": {
                "item_cf, matrix_factorization, hybrid": "cached component grids (non-finite "
                "scores already filled by the lambda 10/10 fallback); raw scores blended as "
                "w*item_cf + (1-w)*mf with w = 1, 0 and the frozen weight, then clipped once "
                "to [0.5, 5] (src.recommenders.hybrid.rating_predictions)",
                "bias": "lambda 320/320 predict(), fallback for non-finite values, clipped "
                        "to [0.5, 5] (src.experiments.run_phase2_validation.rating_predictions)",
                "popularity": POPULARITY_RATING_NOTE,
            },
            "clip": [0.5, 5.0],
            "formulas": "src.evaluation.metrics.rmse and src.evaluation.metrics.mae over all pairs, equally weighted",
            "item_cf_pairs_scored_directly": int(per_pair["item_cf_scored_directly"].sum()),
            "reproduce_from": "rating_pairs.csv.gz (observed rating, each clipped prediction)",
        }

        n_cells = int(components.mf.size)
        fallback_counts = {
            "grid_cells": n_cells,
            "eligible_candidate_pairs": int(n_eligible.sum()),
            "item_cf_filled_cells": components.fallback_counts["item_cf"],
            "mf_filled_cells": components.fallback_counts["mf"],
            "item_cf_filled_share_of_cells": components.fallback_counts["item_cf"] / n_cells,
            "item_cf_filled_eligible_pairs": int(n_eligible.sum()) - direct_unseen,
        }
        _write_json_atomically(out / "fallback_counts.json", fallback_counts)
        runtime = runtime_report(fit_seconds, score_seconds, stages,
                                 components.fallback_counts["mf"], reuse_models_from is not None)
        runtime["hardware"] = {"logical_cpus": psutil.cpu_count(logical=True),
                               "total_memory_gb": round(psutil.virtual_memory().total / 1024**3, 1)}
        _write_json_atomically(out / "runtime.json", runtime)

        info = ma._informational()
        libraries = {k: info[k] for k in ("python", "numpy", "pandas", "scipy")}
        record = {
            "task": "P3.9 final held-out evaluation",
            "frozen_configuration": {k: config[k] for k in (
                "item_cf_weight", "comparator", "component_settings",
                "scoring_and_ranking_rules", "practical_margin", "uncertainty",
                "final_test_plan")},
            "pre_test_additions_not_in_frozen_draft": {
                "ids": list(PRE_TEST_ADDITIONS),
                "bias_baseline_settings": ma.model_settings(BiasModel(**specs[BIAS_ROLE][1])),
                "bias_baseline_source": {
                    "path": "outputs/phase2_selected_config_extended.json",
                    "sha256_lf": BIAS_SELECTION_SHA256},
                "final_test_rmse_mae": "see rating_evaluation",
            },
            "rating_evaluation": rating_record,
            "frozen_draft": {"path": "deliverables/phase3_frozen_experiment_draft.json",
                             "sha256_lf": FROZEN_DRAFT_SHA256,
                             "status_field_in_file": config["draft_file_status"]},
            "configuration_confirmation": CONFIGURATION_CONFIRMATION,
            "not_done_here": ["paired bootstrap (P3.8)", "exposure analysis (P3.6)",
                              "conclusions (P3.10)"],
            "clipping_policy": "Ranking is never clipped. Rating metrics blend raw scores "
                               "(hybrid), then clip once to [0.5, 5]. MF's [1, 5] training "
                               "monitor is a fitting setting only.",
            "seeds": {"matrix_factorization": config["component_settings"]
                      ["matrix_factorization"]["seed"],
                      "fallback": config["component_settings"]["fallback"]["seed"],
                      "item_cf": "deterministic (no seed)",
                      "bias_baseline": specs[BIAS_ROLE][1].get("seed", 0),
                      "bootstrap_reserved_for_p3_8": config["uncertainty"]["seed"]},
            "data_identity": {
                "raw_ratings_sha256": raw_sha,
                "pre_2017_history": pre_2017_fp,
                "pre_2018_training_history": history_fp,
                "training_cutoff_utc": TEST_START,
                "outcome_window_utc": [TEST_START, TEST_END],
                "outcome_rows": outcome_rows,
                "catalogue_file_sha256": expected.catalogue_file_sha256,
                "cohort": grid_cache.cohort_identity(cohort.users, cohort.movie_ids),
                "eligible_users_pre_2017": int(len(eligible_users)),
                # Keys come from the Phase 1 helper; relabel its 2017-specific wording.
                "positive_pair_counts": {
                    {"Users meeting pre-2017 history minimum": "Pre-2017-eligible users",
                     "Distinct positive pairs in 2017": "Distinct positive pairs in 2018-2019"
                     }.get(k, k): int(v)
                    for k, v in positive_counts.items()},
                "less_popular_movies": len(cohort.less_popular),
            },
            "isolation": {"models_ready_utc": models_ready_utc,
                          "test_outcomes_first_loaded_utc": outcomes_opened_utc},
            "model_artifacts": artifacts,
            "model_artifacts_reused_from": (reuse_models_from.as_posix()
                                            if reuse_models_from else None),
            "component_grid_cache": {
                "path": grid_path.as_posix(),
                "content_sha256": grid_cache.read_grid_metadata(grid_path)["content_sha256"]},
            "endpoint_checks": endpoints,
            "fallback_counts": fallback_counts,
            "code": {**git_state,
                     "git_state_note": "Taken before the run created files. The flag covers "
                                       "modified and untracked files that Git does not ignore; "
                                       "source_sha256_lf identifies the exact source files under src/.",
                     "source_sha256_lf": source_hashes},
            "libraries": libraries,
            "libraries_differ_from_validation": {
                k: {"validation": config["draft_libraries"][k], "final_test": v}
                for k, v in libraries.items() if config["draft_libraries"][k] != v},
            "run_started_utc": run_dir.state["started_utc"],
        }
        record["output_sha256"] = {
            path.name: _file_sha256(path)
            for path in sorted(out.iterdir()) if path.name not in (MARKER, STATUS)}
        _write_json_atomically(out / "run_record.json", record)
        final = run_dir.complete()
    except BaseException as error:
        if run_dir.path.exists():
            run_dir.fail(error)
            print(f"\nRUN FAILED. Partial files are in {run_dir.path} and must not be used.",
                  file=sys.stderr)
        raise

    verify_run(final)
    print(f"\nFINAL TEST COMPLETE -> {final}")
    print(summary_frame.drop(columns="role").to_string(index=False))
    print(rating_frame.drop(columns="note").to_string(index=False))
    print(f"Runtime mode: {runtime['mode']}; configured hybrid end-to-end seconds: "
          f"{runtime['configured_hybrid_end_to_end_seconds']}")
    return final


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--confirm-final-test", action="store_true",
                        help="required: confirms you intend to score the 2018-2019 holdout")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME,
                        help="new folder under the output root (must start with 'final_test')")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS_ROOT)
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--reuse-models-from", type=Path,
                        help="load pre-2018 model artifacts from this folder instead of fitting; "
                             "runtime is then labelled artifact reuse")
    parser.add_argument("--verify", type=Path, help="verify a finished run folder and exit")
    args = parser.parse_args(argv)
    if args.verify:
        try:
            record = verify_run(args.verify)
        except FinalTestError as error:
            print(error)
            return 1
        except (OSError, ValueError, KeyError) as error:
            print(f"No completed run: {args.verify} could not be read ({type(error).__name__}).")
            return 1
        print(f"{args.verify}: complete; {len(record['output_sha256'])} files match their hashes.")
        return 0
    if not args.confirm_final_test:
        parser.error("pass --confirm-final-test to run the held-out evaluation")
    config = load_frozen_config()
    run(
        ratings_path=DEFAULT_RATINGS_PATH,
        catalogue_path=CATALOGUE_PATH,
        expected=real_expectations(config),
        outputs_root=args.output_root,
        artifact_root=args.artifact_root,
        output_name=args.output_name,
        reuse_models_from=args.reuse_models_from,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
