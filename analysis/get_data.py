"""Retrieve and verify the MovieLens 25M ratings snapshot."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from src.data.prepare_datasets import file_checksum
from src.data.ratings import DEFAULT_RATINGS_PATH

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "deliverables" / "reference_dataset_manifest.json"
URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-file", type=Path, help="use an existing GroupLens download")
    args = parser.parse_args(argv)
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["source"]["sha256"]
    target = DEFAULT_RATINGS_PATH
    if target.exists():
        if file_checksum(target) != expected:
            raise SystemExit(f"Existing snapshot has the wrong SHA-256: {target}")
        print(f"Verified existing snapshot: {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        area = Path(temp)
        archive = args.zip_file
        retrieved = None
        if archive is None:
            archive = area / "ml-25m.zip"
            with urlopen(URL, timeout=60) as response, archive.open("wb") as output:
                copyfileobj(response, output)
            retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")

        staged = area / target.name
        with ZipFile(archive) as zipped:
            with zipped.open("ml-25m/ratings.csv") as source, staged.open("wb") as output:
                copyfileobj(source, output)
        if file_checksum(staged) != expected:
            raise SystemExit("ratings.csv differs from the pinned MovieLens 25M snapshot.")
        staged.replace(target)

    provenance = {
        "source": URL,
        "ratings_sha256": expected,
        "downloaded_utc": retrieved,
        "mode": "official download" if retrieved else "provided ZIP, original download date unknown",
    }
    target.with_name("retrieval.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and extracted {target}")


if __name__ == "__main__":
    main()
