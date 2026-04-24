import json
from pathlib import Path


def test_output_files_exist_after_run():
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "cleaned" / "sharp_rd.csv",
        root / "cleaned" / "fuzzy_rd.csv",
        root / "output" / "results.json",
    ]
    for path in required:
        assert path.exists(), f"Missing file: {path}"


def test_results_json_keys():
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "output" / "results.json").read_text(encoding="utf-8"))
    assert {"sharp", "fuzzy"}.issubset(results.keys())
    assert {"true_jump", "naive_difference_in_means", "local_linear_jump"}.issubset(results["sharp"].keys())
    required_fuzzy = {
        "true_itt_jump",
        "true_first_stage_jump",
        "true_late",
        "naive_itt_y",
        "naive_first_stage",
        "naive_wald",
        "local_linear_itt_y",
        "local_linear_first_stage",
        "local_linear_late",
    }
    assert required_fuzzy.issubset(results["fuzzy"].keys())


def test_rendered_html_exists_and_contains_sections():
    root = Path(__file__).resolve().parents[1]
    html_path = root / "report" / "solution.html"
    assert html_path.exists(), "Missing report/solution.html."
    html = html_path.read_text(encoding="utf-8")
    required_strings = [
        "Sharp RD design",
        "Fuzzy RD design",
        "local_linear_jump",
        "local_linear_late",
    ]
    for token in required_strings:
        assert token in html
