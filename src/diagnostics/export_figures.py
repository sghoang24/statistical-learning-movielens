"""Export publication figures from verified holdout results and the data audit."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.diagnostics.final_test_inputs import add_analysis_paths, require, verify_final_test

MODEL_LABELS = {
    "hybrid": "Hybrid",
    "matrix_factorization": "MF",
    "item_cf": "Item-CF",
    "popularity": "Popularity",
    "bias": "Bias",
}


def export_results(plt, run_dir: Path, audit_dir: Path, figures: Path, hashes: dict) -> None:
    metrics = pd.read_csv(run_dir / "summary_metrics.csv").set_index("method")
    metrics = metrics.sort_values("mean_ndcg_at_10").rename(index=MODEL_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, values, label in (
        (axes[0], metrics["mean_ndcg_at_10"], "Mean NDCG@10"),
        (axes[1], 100 * metrics["coverage_fraction"], "Catalogue coverage (%)"),
    ):
        bars = ax.barh(values.index, values, color="#28679b")
        ax.bar_label(bars, fmt="%.3g", padding=4)
        ax.set(xlabel=label, xlim=(0, values.max() * 1.23))
    fig.suptitle(f"2018–2019 holdout · {int(metrics['users'].iloc[0]):,} users")
    fig.savefig(figures / "holdout_comparison.pdf")
    plt.close(fig)

    bootstrap = json.loads((audit_dir / "phase3_bootstrap_results.json").read_text(encoding="utf-8"))
    require(bootstrap["input_sha256"] == hashes, "bootstrap belongs to a different holdout run")
    difference = bootstrap["observed_mean_difference"]
    low, high = (bootstrap["interval_95_percentile"][key] for key in ("lower", "upper"))
    margin = bootstrap["practical_margin"]
    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    ax.axvline(0, color="#676767", linestyle="--", label="Zero gain")
    ax.axvline(margin, color="#9d4a18", linestyle="--", label=f"Practical margin (+{margin:.2f})")
    ax.errorbar(difference, 0, xerr=[[difference - low], [high - difference]],
                fmt="o", color="#28679b", capsize=5, label="Mean difference and 95% CI")
    ax.set(yticks=[], ylim=(-1, 1), xlabel="NDCG@10 difference (Hybrid − MF)",
           title="2018–2019 holdout · paired user bootstrap")
    ax.legend(loc="lower center", frameon=False)
    fig.savefig(figures / "holdout_bootstrap.pdf")
    plt.close(fig)


def export_eda(plt, audit_path: Path, figures: Path) -> None:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for split in audit["splits"]:
        values = split["ratings_by_star"]
        total = split["valid_ratings"]
        if total:
            axes[0].plot([float(star) for star in values], [100 * n / total for n in values.values()],
                         marker="o", label=split["split"].title())
    axes[0].set(xlabel="Observed rating (stars)", ylabel="Valid ratings within split (%)")
    axes[0].legend(frameon=False)
    history = pd.DataFrame(audit["train_history_bands"]).rename(columns={"userId": "Users", "movieId": "Movies"})
    (100 * history / history.sum()).plot.bar(ax=axes[1], rot=0)
    axes[1].set(xlabel="Pre-2017 ratings per user or movie", ylabel="Within-group share (%)")
    fig.savefig(figures / "rating_distributions.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_paths(parser)
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--data-audit", type=Path, help="generate the data exploration figure too")
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, hashes = verify_final_test(args.run_dir)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    export_results(plt, args.run_dir, args.output_dir, args.figures_dir, hashes)
    if args.data_audit:
        export_eda(plt, args.data_audit, args.figures_dir)
    print(f"Saved figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
