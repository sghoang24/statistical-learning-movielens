"""Profile the raw ratings and export aggregate data-quality and EDA results."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.prepare_datasets import file_checksum
from src.data.ratings import DEFAULT_RATINGS_PATH, RATING_DTYPES
from src.data.splits import split_ratings

HISTORY_BANDS = (0, 4, 9, 19, 99, float("inf"))
HISTORY_LABELS = ("1–4", "5–9", "10–19", "20–99", "100+")


def profile(ratings: pd.DataFrame) -> dict:
    stars = ratings["rating"]
    valid_stars = stars.between(0.5, 5) & stars.mul(2).mod(1).eq(0)
    timestamp = pd.to_datetime(ratings["timestamp"], unit="s", utc=True, errors="coerce")
    valid_timestamp = timestamp.notna() & timestamp.ge(pd.Timestamp("1970-01-01", tz="UTC"))
    usable = ratings.loc[valid_timestamp]
    train, validation, test = split_ratings(usable)

    splits = []
    for name, frame in zip(("train", "validation", "test"), (train, validation, test), strict=True):
        valid = frame.loc[valid_stars.loc[frame.index], "rating"]
        positive_count = int(valid.gt(3).sum())
        counts = valid.value_counts().reindex([i / 2 for i in range(1, 11)], fill_value=0)
        splits.append({
            "split": name,
            "rows": len(frame),
            "valid_ratings": len(valid),
            "positive_ratings": positive_count,
            "positive_fraction": positive_count / len(valid) if len(valid) else None,
            "ratings_by_star": {str(star): int(n) for star, n in counts.items()},
        })

    history = {}
    activity_dependence = {}
    valid_train = train.loc[valid_stars.loc[train.index]]
    for column in ("userId", "movieId"):
        counts = train[column].value_counts()
        bands = pd.cut(counts, HISTORY_BANDS, labels=HISTORY_LABELS).value_counts(sort=False)
        history[column] = {str(band): int(n) for band, n in bands.items()}
        groups = valid_train.groupby(column)["rating"].agg(["size", "mean"])
        ranks = groups.rank()
        # Pearson correlation of average ranks is Spearman's rho.
        correlation = ranks["size"].corr(ranks["mean"]) if (ranks.nunique() > 1).all() else None
        activity_dependence[column] = float(correlation) if correlation is not None else None
    user_count = sum(history["userId"].values())
    movie_count = sum(history["movieId"].values())
    observed_pairs = len(train[["userId", "movieId"]].dropna().drop_duplicates())
    possible_pairs = user_count * movie_count

    return {
        "rows": len(ratings),
        "missing_by_column": {key: int(value) for key, value in ratings.isna().sum().items()},
        "extra_identical_rows": int(ratings.duplicated().sum()),
        "extra_rows_sharing_user_movie_pair": int(ratings.duplicated(["userId", "movieId"]).sum()),
        "invalid_nonmissing_ratings": int((stars.notna() & ~valid_stars.fillna(False)).sum()),
        "invalid_nonmissing_timestamps": int((ratings["timestamp"].notna() & ~valid_timestamp).sum()),
        "nonpositive_ids_by_column": {
            name: int(ratings[name].le(0).sum()) for name in ("userId", "movieId")
        },
        "valid_timestamp_rows_outside_splits": len(usable) - sum(s["rows"] for s in splits),
        "train_history_bands": history,
        "train_spearman_valid_rating_count_vs_mean_rating": activity_dependence,
        "train_observed_user_movie_pairs": observed_pairs,
        "train_possible_user_movie_pairs": possible_pairs,
        "train_observed_fraction": observed_pairs / possible_pairs if possible_pairs else None,
        "splits": splits,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS_PATH)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/data_audit.json"))
    args = parser.parse_args(argv)

    # Nullable integers let the audit report missing IDs and timestamps.
    dtypes = {**RATING_DTYPES, "userId": "Int32", "movieId": "Int32", "timestamp": "Int64"}
    ratings = pd.read_csv(args.ratings, usecols=list(dtypes), dtype=dtypes)
    report = profile(ratings)
    report["source_sha256"] = file_checksum(args.ratings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
