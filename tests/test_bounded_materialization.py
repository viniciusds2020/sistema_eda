import pandas as pd
import pytest

from smarteda import Config, SmartEDA, to_pandas


def test_pandas_materialization_limit_is_respected():
    frame = pd.DataFrame({"x": range(1000)})
    bounded = to_pandas(frame, max_rows=100, random_state=42)
    assert len(bounded) == 100


def test_polars_lazyframe_samples_past_prefix_with_a_stable_seed():
    pl = pytest.importorskip("polars")
    lazy = pl.DataFrame({"x": range(1000)}).lazy()
    bounded = to_pandas(lazy, max_rows=75)
    assert len(bounded) == 75
    assert bounded["x"].max() > 75
    pd.testing.assert_frame_equal(bounded, to_pandas(lazy, max_rows=75))
    assert to_pandas(lazy, max_rows=4, sample_strategy="head")["x"].tolist() == [0, 1, 2, 3]


def test_duckdb_relation_samples_past_prefix_with_a_stable_seed():
    duckdb = pytest.importorskip("duckdb")
    relation = duckdb.sql("select range as x from range(1000)")
    bounded = to_pandas(relation, max_rows=60)
    assert len(bounded) == 60
    assert bounded["x"].max() > 60
    pd.testing.assert_frame_equal(bounded, to_pandas(relation, max_rows=60))
    assert to_pandas(relation, max_rows=4, sample_strategy="head")["x"].tolist() == [0, 1, 2, 3]


def test_smarteda_uses_sample_size_as_materialization_limit():
    frame = pd.DataFrame({"x": range(1000)})
    eda = SmartEDA(frame, config=Config(sample_size=80, include_plots=False))
    assert len(eda.df) == 80



def test_temporal_signals_are_not_calculated_from_a_bounded_random_sample(tmp_path):
    frame = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=100), "x": range(100)})
    eda = SmartEDA(frame, config=Config(sample_size=20, include_plots=False))

    result = eda.analyze()
    assert result["overview"]["sample_strategy"] == "random"
    assert result["time_series_diagnostics"]["summary"]["status"] == "skipped_random_sample"
    assert not result["time_series_diagnostics"]["signals"]

    report = tmp_path / "bounded.html"
    eda.generate_html_report(str(report))
    assert "uma amostra aleatória pode omitir intervalos" in report.read_text(encoding="utf-8")


def test_head_strategy_flows_into_comparisons():
    frame = pd.DataFrame({"x": range(100)})
    eda = SmartEDA(frame, config=Config(sample_size=10, sample_strategy="head"))
    assert eda.df["x"].tolist() == list(range(10))
    row = eda.profile_train_test(frame).iloc[0]
    assert row["test_mean"] == 4.5
    assert eda.results["train_test_profile"]["summary"]["sample_strategy"] == "head"
