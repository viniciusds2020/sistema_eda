import numpy as np
import pandas as pd
import pytest

from smarteda import Config, SmartEDA


def test_numeric_plan_compares_baseline_and_model_without_using_target_or_mutating():
    n = 100
    frame = pd.DataFrame(
        {
            "renda": [np.nan] * 20 + list(range(20, n)),
            "idade": np.linspace(20.0, 70.0, n),
            "alvo": np.tile([0, 1], n // 2),
            "cliente_id": range(n),
        }
    )
    original = frame.copy(deep=True)
    eda = SmartEDA(frame, target="alvo")
    plan = eda.missingness_plan()
    row = plan["columns"][0]
    assert row["missing_rate"] == 0.2
    assert row["candidates"][0]["method"] == "median"
    challenger = row["candidates"][1]
    assert challenger["method"] == "hist_gradient_boosting_regressor"
    assert [item["column"] for item in challenger["predictors"]] == ["idade"]
    assert "macro-F1" in " ".join(plan["validation"])
    assert plan["supervised_alternatives"][0]["role"] == "native_missing_baseline"
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(eda.df, original)
    assert eda.results["missingness_plan"] == plan


def test_categorical_plan_covers_explicit_category_and_classifier():
    frame = pd.DataFrame(
        {
            "canal": pd.Categorical(
                [None] * 20 + ["app", "loja"] * 40, categories=["app", "loja", "unused"]
            ),
            "idade": np.linspace(21.0, 70.0, 100),
        }
    )
    row = SmartEDA(frame).missingness_plan()["columns"][0]
    assert [item["method"] for item in row["candidates"]] == [
        "explicit_missing_category",
        "hist_gradient_boosting_classifier",
    ]


def test_small_sample_all_missing_and_labels_do_not_suggest_a_model():
    frame = pd.DataFrame(
        {
            "x": [1.0] * 3 + [np.nan] * 7,
            "empty": [np.nan] * 10,
            "target": [1.0] * 5 + [np.nan] * 5,
        }
    )
    rows = {
        row["column"]: row for row in SmartEDA(frame, target="target").missingness_plan()["columns"]
    }
    assert rows["target"]["status"] == "label_policy"
    assert rows["empty"]["status"] == "source_review"
    assert rows["target"]["candidates"] == rows["empty"]["candidates"] == []
    assert [item["method"] for item in rows["x"]["candidates"]] == ["median"]


def test_temporal_plan_uses_only_history_and_does_not_impute_time_axis():
    frame = pd.DataFrame(
        {
            "dia": [pd.NaT, *pd.date_range("2026-01-01", periods=9)],
            "valor": [np.nan, *range(9)],
        }
    )
    eda = SmartEDA(frame)
    plan = eda.missingness_plan(time_column="dia")
    rows = {row["column"]: row for row in plan["columns"]}
    assert rows["dia"]["status"] == "source_review"
    assert "bounded_forward_fill" in [item["method"] for item in rows["valor"]["candidates"]]
    assert "somente observações anteriores" in rows["valor"]["candidates"][1]["constraint"]
    assert "sem backfill" in plan["validation"][0]
    with pytest.raises(ValueError, match="datetime"):
        eda.missingness_plan(time_column="valor")


def test_agent_explains_imputation_without_replacing_values_or_training():
    frame = pd.DataFrame({"renda": [1.0, 2.0, np.nan], "idade": [20, 40, 60]})
    eda = SmartEDA(frame)
    inquiry = 'Como imputar a coluna "renda"?'
    answer = eda.explain(inquiry)
    assert answer["topic"] == "imputation"
    assert "mediana" in answer["answer"]
    assert answer["evidence"][0]["source"] == "/missingness_plan/columns/0/missing_rate"
    assert eda.ask(inquiry) == answer["answer"]
    assert eda.explain('Como imputar a coluna "idade"?')["status"] == "insufficient_evidence"
    assert eda.df["renda"].isna().sum() == 1


def test_missingness_association_suggests_indicator_without_inferring_a_cause():
    frame = pd.DataFrame({"renda": [np.nan] * 40 + list(range(60)), "alvo": [1] * 40 + [0] * 60})
    row = SmartEDA(frame, target="alvo").missingness_plan()["columns"][0]
    assert row["target_association"]["associated"] is True
    assert row["target_association"]["adjusted_pvalue"] < 0.05
    assert any("associação não prova causa" in warning for warning in row["warnings"])


def test_randomly_truncated_temporal_input_does_not_suggest_forward_fill():
    frame = pd.DataFrame({"dia": pd.date_range("2026-01-01", periods=20), "x": [1.0, np.nan] * 10})
    eda = SmartEDA(frame, config=Config(sample_size=10))
    plan = eda.missingness_plan(time_column="dia")
    assert "amostra aleatória" in plan["validation"][0]
    assert plan["columns"]
    assert all(
        method["method"] != "bounded_forward_fill"
        for row in plan["columns"]
        for method in row["candidates"]
    )
