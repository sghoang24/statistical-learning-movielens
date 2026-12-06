"""Save the figures embedded in notebook/MovieLens_Final.ipynb into figures/.

Reads the notebook outputs only; nothing is re-executed. Names follow the
order the figures appear in the notebook.
"""

import base64
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebook" / "MovieLens_Final.ipynb"
FIGURES = ROOT / "figures"

NAMES = [
    "01_temporal_split.png",
    "02_cohort_size.png",
    "03_validation_weight_sweep.png",
    "04_test_ranking_exposure.png",
    "05_test_rating_error.png",
    "06_test_bootstrap.png",
    "07_test_history_subgroups.png",
]

def png_size(data: bytes) -> tuple[int, int]:
    return struct.unpack(">II", data[16:24])

def main() -> None:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    images = [
        base64.b64decode("".join(output["data"]["image/png"]))
        for cell in cells
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    if len(images) != len(NAMES):
        raise SystemExit(f"Expected {len(NAMES)} figures, found {len(images)}.")

    FIGURES.mkdir(exist_ok=True)
    for name, data in zip(NAMES, images):
        (FIGURES / name).write_bytes(data)
        width, height = png_size(data)
        print(f"{name:36s} {width}x{height}  {len(data) / 1024:.0f} KB")

if __name__ == "__main__":
    main()
