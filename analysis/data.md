# MovieLens 25M data

The source is the [MovieLens 25M release](https://grouplens.org/datasets/movielens/25m/). The analysis uses the four columns of `ratings.csv`. GroupLens assigns anonymized user IDs and supplies no demographics. The pipeline uses those IDs only to join a user's ratings and form their history. The project's pinned source checksum and prepared table checksums are in the [reference manifest](../deliverables/reference_dataset_manifest.json).

GroupLens allows research use under its [usage terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html) and requires separate permission to redistribute the dataset. Cite F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). The retrieval script records the download date for new downloads. The acquisition date for the original experiment still needs confirmation from the team.

| Field | Definition |
| --- | --- |
| `userId`, `movieId` | Source identifiers for the user and film |
| `rating` | Observed explicit rating on a 0.5–5 star scale in half-star steps |
| `timestamp` | Unix seconds in UTC when the rating was recorded |
| `pre_2017_rating_count` | Number of ratings in pre-2017 history for the corresponding movie in the catalogue or user in the holdout metrics |
| `pre_2018_rating_count` | Number of ratings recorded for an evaluated user before the holdout cutoff |
| `user_index`, `movie_index` | Zero-based mapping of ascending source IDs in a phase's training history |
| `rank` | Position of a recommendation in a user's returned list, starting at 1 |
| `eligible_candidates` | Fixed catalogue titles remaining after removing movies already rated by that user before the phase cutoff |
| Observed positive | A distinct eligible user–movie pair rated above 3 within the evaluation window |
| Direct Item-CF score | A candidate or rating pair for which Item-CF yields a finite score before bias fallback |

The raw observation is a rating by a user for a movie. Ranking metrics use the user as the evaluation unit. A user needs pre-2017 history, and movies need at least 10 ratings in that history to enter the fixed catalogue. At each cutoff, candidate generation excludes the user's previously rated movies. The ranking cohort includes users with at least one eligible observed positive in that window. See the [data preparation record](../deliverables/MovieLens_P1.7_Dataset_Preparation.md) for joins, threshold and derived outputs.

The [data audit script](../src/data/audit_dataset.py) records missing, duplicate and invalid values, distributions by split, pre-2017 user/item activity and matrix sparsity. It exports aggregates. Unrated pairs are unobserved and explicit stars are a proxy for user preference. The release includes users who had supplied at least 20 ratings overall, while model evaluation further conditions on the historical and positive-label rules above. Performance for new users and demographic groups remains unmeasured.
