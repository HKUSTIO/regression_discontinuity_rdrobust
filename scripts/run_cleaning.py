import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.regression_discontinuity import generate_fuzzy_rd_data, generate_sharp_rd_data


def main() -> None:
    config = json.loads((ROOT / "config" / "assignment.json").read_text(encoding="utf-8"))
    cleaned_dir = ROOT / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    sharp = generate_sharp_rd_data(config)
    fuzzy = generate_fuzzy_rd_data(config)

    sharp.to_csv(cleaned_dir / "sharp_rd.csv", index=False)
    fuzzy.to_csv(cleaned_dir / "fuzzy_rd.csv", index=False)


if __name__ == "__main__":
    main()
