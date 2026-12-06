import pandas as pd
import pytest

from smarteda import SmartEDA, detect_quality_issues, profile_train_test


def test_quality_diagnostics_detect_ids_constants_and_target_copy():
    df = pd.DataFrame(
        {
            "id_cliente": [1, 2, 3, 4],
            "constant": ["x", "x", "x", "x"],
            "target_copy": [0, 1, 0, 1],
            "target": [0, 1, 0, 1],
        }
    )
    diagnostics = detect_quality_issues(df, target="target")

    assert diagnostics["summary"]["constant_columns"] == 1
    assert diagnostics["summary"]["possible_id_columns"] == 1
    assert any(item["check"] == "exact_target_copy" for item in diagnostics["possible_leakage"])


def test_train_test_profile_detects_distribution_and_schema_changes():
    train = pd.DataFrame({"x": range(100), "segment": ["A"] * 90 + ["B"] * 10})
    test = pd.DataFrame({"x": range(100, 200), "segment": ["C"] * 100, "new": 1})

    comparison = profile_train_test(train, test)
    rows = {row["column"]: row for row in comparison["features"]}

    assert comparison["summary"]["new_in_test"] == ["new"]
    assert rows["x"]["drift_level"] == "high"
    assert rows["segment"]["unseen_category_rate"] == 1.0


def test_smarteda_accepts_optional_polars():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})

    eda = SmartEDA(frame)
    assert isinstance(eda.df, pd.DataFrame)


def test_smarteda_accepts_optional_duckdb():
    duckdb = pytest.importorskip("duckdb")
    relation = duckdb.sql("select * from (values (1, 'a'), (2, 'b')) t(x, y)")

    eda = SmartEDA(relation)
    assert isinstance(eda.df, pd.DataFrame)



def test_constant_reference_reports_departure_instead_of_false_zero_psi():
    reference = pd.DataFrame({"sensor": [0.0] * 10})
    shifted = pd.DataFrame({"sensor": [10.0] * 10})
    score = profile_train_test(reference, shifted)["features"][0]
    assert score["metric"] == "constant_change_rate"
    assert score["drift_score"] == 1.0
    assert score["drift_level"] == "high"
    assert score["drift_reason"] == "constant_reference"

    unchanged = profile_train_test(reference, reference)["features"][0]
    assert unchanged["drift_score"] == 0.0
    assert unchanged["drift_level"] == "low"


def test_unavailable_drift_score_is_not_reported_as_low(tmp_path):
    reference = pd.DataFrame({"sensor": [0.0, 1.0, 2.0]})
    comparison = pd.DataFrame({"sensor": [float("nan"), float("inf"), float("nan")]})
    result = profile_train_test(reference, comparison)
    row = result["features"][0]
    assert row["drift_score"] is None
    assert row["drift_level"] == "not_comparable"
    assert result["summary"]["not_comparable_features"] == 1

    eda = SmartEDA(reference)
    eda.profile_train_test(comparison)
    eda.monitor_windows({"missing": comparison})
    report = tmp_path / "not-comparable.html"
    eda.generate_html_report(str(report))
    html = report.read_text(encoding="utf-8")
    assert "Não comparáveis" in html
    assert "no_finite_values" in html


def test_quantile_bins_that_collapse_do_not_imply_zero_drift():
    reference = pd.DataFrame({"sensor": [0.0] * 99 + [1.0]})
    comparison = pd.DataFrame({"sensor": [10.0] * 100})
    row = profile_train_test(reference, comparison)["features"][0]
    assert row["drift_score"] is None
    assert row["drift_reason"] == "insufficient_reference_bins"
