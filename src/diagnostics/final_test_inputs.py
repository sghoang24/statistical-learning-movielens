"""Validated, read-only access to the completed P3.9 outputs and artifacts.

Shared by the final-test P3.4 and P3.5 diagnostics. Nothing is fitted, scored
or written here, and ``ratings.csv`` is never opened.

The published archive is checked against its pinned run-record hash. New runs
are checked against the output hashes in their own run record.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splits import TEST_START

FINAL_TEST = Path("outputs/final_test")
ARTIFACTS = Path("artifacts/final_test/final_test")
RUN_RECORD_SHA256 = "e6949ca2b32cb2d0ce239c4be7352d97d5dd793ecb7d21f00546d83a249d769b"
EXPECTED_USERS = 4_535


class InputError(RuntimeError):
    """A final-test input is missing, altered or incompatible."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InputError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_analysis_paths(parser) -> None:
    parser.add_argument("--run-dir", type=Path, default=FINAL_TEST,
                        help="completed holdout run to analyze")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="destination for diagnostic outputs")


def verify_final_test(folder: Path = FINAL_TEST, record_sha: str | None = None):
    """Return (run record, {file: sha256}) after checking status and all hashes."""
    folder = Path(folder)
    require(not folder.name.endswith(".incomplete")
            and not (folder / "INCOMPLETE_DO_NOT_USE.txt").exists(),
            f"{folder} is marked incomplete")
    actual_record_sha = sha256(folder / "run_record.json")
    if record_sha is None and folder.resolve() == FINAL_TEST.resolve():
        record_sha = RUN_RECORD_SHA256
    if record_sha is not None:
        require(actual_record_sha == record_sha,
                "run_record.json differs from the version recorded for the final test")
    record = json.loads((folder / "run_record.json").read_text(encoding="utf-8"))
    status = json.loads((folder / "RUN_STATUS.json").read_text(encoding="utf-8"))
    require(status["status"] == "complete", "final-test run is not complete")
    hashes = {}
    for name, expected in record["output_sha256"].items():
        hashes[name] = sha256(folder / name)
        require(hashes[name] == expected, f"{name} differs from its saved hash")
    hashes["run_record.json"] = actual_record_sha
    hashes["RUN_STATUS.json"] = sha256(folder / "RUN_STATUS.json")
    return record, hashes


def load_rated_structure(path: Path, expected_content_sha: str, expected_history: dict):
    """(user ids -> row, movie id per column, indptr, indices) of pre-2018 ratings.

    Read from the saved Item-CF artifact's ``binary_`` matrix (one entry per
    rated user-movie pair in its training data). The whole artifact is checked
    against its content hash; no model object is built.
    """
    from src.artifacts import model_artifacts as ma

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive[ma.METADATA_KEY]))
        arrays = {key: archive[key] for key in archive.files if key != ma.METADATA_KEY}
    require(meta["role"] == "item_cf" and meta["training_cutoff_utc"] == TEST_START,
            "artifact is not the pre-2018 Item-CF model")
    require(meta["content_sha256"] == expected_content_sha,
            "Item-CF artifact is not the one in the run record")
    require(ma._content_sha256(arrays, meta["attributes"]) == expected_content_sha,
            "Item-CF artifact arrays fail the content hash")
    require(meta["training_history"] == expected_history,
            "Item-CF artifact was fitted on a different history")
    users = pd.Series(arrays["user_index_/values"], index=arrays["user_index_/index"])
    movies = pd.Series(arrays["movie_index_/index"], index=arrays["movie_index_/values"])
    movie_by_column = movies.sort_index().to_numpy()
    return users, movie_by_column, arrays["binary_/indptr"], arrays["binary_/indices"]


def seen_mask(users: pd.Series, movie_by_column: np.ndarray, indptr: np.ndarray,
              indices: np.ndarray, cohort_users: np.ndarray, catalogue_ids: np.ndarray):
    """Boolean (cohort user x catalogue movie) mask of pre-2018 ratings, by original IDs.

    Also returns each user's number of rated movies including non-catalogue ones.
    """
    rows = users.reindex(cohort_users)
    require(not rows.isna().any(), "a cohort user is missing from the training matrix")
    column_of = pd.Series(np.arange(len(catalogue_ids)), index=catalogue_ids)
    catalogue_column = column_of.reindex(movie_by_column).fillna(-1).to_numpy(np.int64)
    mask = np.zeros((len(cohort_users), len(catalogue_ids)), dtype=bool)
    rated_total = np.empty(len(cohort_users), dtype=np.int64)
    for out_row, row in enumerate(rows.to_numpy(np.int64)):
        columns = indices[indptr[row]:indptr[row + 1]]
        rated_total[out_row] = len(columns)
        mapped = catalogue_column[columns]
        mask[out_row, mapped[mapped >= 0]] = True
    return mask, rated_total


def load_grids(path: Path, record: dict) -> dict:
    """The saved component grids, checked against the run record. No scoring."""
    from src.artifacts import grid_cache

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive[grid_cache.METADATA_KEY]))
        arrays = {key: archive[key] for key in grid_cache.ARRAY_KEYS}
    expected = record["component_grid_cache"]["content_sha256"]
    require(meta["content_sha256"] == expected, "grid cache is not the one in the run record")
    require(grid_cache._content_sha256(arrays, meta["fallback_counts"]) == expected,
            "grid cache arrays fail the content hash")
    require(meta["training_cutoff_utc"] == TEST_START, "grid cache has a different cutoff")
    require(grid_cache.cohort_identity(arrays["users"], arrays["movie_ids"])
            == record["data_identity"]["cohort"], "grid cohort or catalogue differs")
    for role, artifact in record["model_artifacts"].items():
        if role in meta["model_artifact_sha256"]:
            require(meta["model_artifact_sha256"][role] == artifact["content_sha256"],
                    f"grid cache was scored with a different {role} artifact")
    shape = (len(arrays["users"]), len(arrays["movie_ids"]))
    for key in ("item_cf", "mf", "item_cf_direct"):
        require(arrays[key].shape == shape, f"{key} grid has the wrong shape")
    require(np.isfinite(arrays["item_cf"]).all() and np.isfinite(arrays["mf"]).all(),
            "non-finite grid score")
    arrays["fallback_counts"] = meta["fallback_counts"]
    return arrays
