"""Recreate the frozen analysis, or verify and export figures from its archive."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from src.data.ratings import DEFAULT_RATINGS_PATH

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("outputs/final_test")


def run_module(module: str, *args) -> None:
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def reproduce_validation(run_root: Path) -> None:
    from src.experiments import run_hybrid_endpoints, run_hybrid_sweep
    from src.experiments.run_final_test import load_frozen_config
    from src.experiments.run_phase2_validation import build_cohort, load_validation_history

    expected_weight = load_frozen_config()["item_cf_weight"]
    output_dir = run_root / "validation"
    run_module("src.experiments.run_phase2_validation", "--output-dir", output_dir)
    history = load_validation_history()
    cohort = build_cohort(history)
    endpoint_report = output_dir / "phase3_hybrid_endpoint_check.json"
    paths = {
        "model_dir": run_root / "validation_models",
        "grid_dir": run_root / "validation_grids",
    }
    report = run_hybrid_endpoints.run(
        history, cohort, output_path=endpoint_report, saved_top10_dir=output_dir, **paths)
    if not report["passed_in_process_endpoints"]:
        raise RuntimeError(f"Validation endpoints failed. See {endpoint_report}")
    sweep = run_hybrid_sweep.run(history, cohort, output_dir=output_dir,
                                 endpoint_report=endpoint_report, **paths)
    if sweep["selected_w"] != expected_weight:
        raise RuntimeError(f"Validation selected {sweep['selected_w']}; frozen weight is "
                           f"{expected_weight}. See {output_dir}.")

def reproduce_holdout(run_root: Path) -> Path:
    run_module("src.data.prepare_datasets")
    manifest = Path("data/processed/dataset_manifest.json")
    reference = Path("deliverables/reference_dataset_manifest.json")
    generated = json.loads(manifest.read_text(encoding="utf-8"))
    expected = json.loads(reference.read_text(encoding="utf-8"))
    if generated != expected:
        raise RuntimeError(f"Processed snapshot differs from {reference}")
    reproduce_validation(run_root)
    run_module("src.experiments.run_final_test", "--confirm-final-test", "--output-root", run_root,
               "--artifact-root", run_root / "holdout_artifacts")
    return run_root / "final_test"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="store_true", help="use the published holdout archive")
    mode.add_argument("--confirm-final-test", action="store_true",
                      help="refit on raw data and score the frozen holdout")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    fresh = args.confirm_final_test
    if fresh and not DEFAULT_RATINGS_PATH.is_file():
        parser.error("ratings.csv is missing; run python -m analysis.get_data first")
    run_root = Path("artifacts/reproduction") / uuid4().hex[:12]
    run_root.mkdir(parents=True)
    print(f"Run directory: {run_root}", flush=True)

    holdout = reproduce_holdout(run_root) if fresh else ARCHIVE
    diagnostics = run_root / "diagnostics"
    paths = ("--run-dir", holdout, "--output-dir", diagnostics)
    for module in ("analyze_bootstrap", "analyze_history_subgroups",
                   "analyze_final_test_rating_vs_ranking"):
        run_module(f"src.diagnostics.{module}", *paths)
    figure_options = ()
    if fresh:
        run_module("src.diagnostics.analyze_exposure", *paths)
        run_module("src.diagnostics.analyze_final_test_disagreement", *paths)
        audit = run_root / "data_audit.json"
        run_module("src.data.audit_dataset", "--output", audit)
        figure_options = ("--data-audit", audit)
    run_module("src.diagnostics.export_figures", *paths, "--figures-dir", run_root / "figures",
               *figure_options)
    print(f"Reproduction complete: {run_root}")


if __name__ == "__main__":
    main()
