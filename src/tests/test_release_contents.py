from pathlib import Path


def test_public_release_contains_each_manuscript_figure_source_csv():
    root = Path(__file__).resolve().parents[2]
    names = {path.name for path in (root / "results" / "figure_source_data").glob("*.csv")}
    assert {
        "ijar_validated_ablation_condition_seed.csv",
        "ijar_pareto_coverage_set_size.csv",
        "ijar_condition_seed_safety_minus_mondrian.csv",
    } <= names
