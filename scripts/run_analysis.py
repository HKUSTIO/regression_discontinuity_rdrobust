import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.regression_discontinuity import estimate_fuzzy_rd, estimate_sharp_rd


def main() -> None:
    config = json.loads((ROOT / "config" / "assignment.json").read_text(encoding="utf-8"))
    cleaned_dir = ROOT / "cleaned"
    output_dir = ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    sharp = pd.read_csv(cleaned_dir / "sharp_rd.csv")
    fuzzy = pd.read_csv(cleaned_dir / "fuzzy_rd.csv")

    results = {
        "sharp": estimate_sharp_rd(
            data=sharp,
            cutoff=float(config["cutoff"]),
            bandwidth=float(config["bandwidth"]),
            epsilon=float(config["limit_epsilon"]),
        ),
        "fuzzy": estimate_fuzzy_rd(
            data=fuzzy,
            cutoff=float(config["cutoff"]),
            bandwidth=float(config["bandwidth"]),
            base_probability_scale=float(config["fuzzy"]["base_probability_scale"]),
            jump_probability=float(config["fuzzy"]["jump_probability"]),
            epsilon=float(config["limit_epsilon"]),
        ),
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
