import json

import pandas as pd
import pytest

from smarteda.insights import InsightAgent, InsightAgentError, InsightContextBuilder


def sample_results():
    return {
        "dataset_name": "Credit",
        "overview": {"n_rows": 1000, "total_missing_pct": 0.12},
        "quality_diagnostics": {
            "summary": {"possible_id_columns": 1, "possible_leakage_warnings": 1},
            "constant_columns": [{"column": "constant", "severity": "medium"}],
        },
        "train_test_profile": {"summary": {"high_drift_features": 2}},
    }


def test_rules_generate_evidence_based_summary_and_answer():
    agent = InsightAgent()
    summary = agent.summarize(sample_results())
    assert "2 variáveis com drift alto" in summary["findings"][-1]
    assert "nenhuma linha" in summary["privacy"].lower()
    assert "1." in agent.ask("Quais ações você recomenda?", sample_results())


def test_context_rejects_raw_dataframe_and_sanitizes_text():
    builder = InsightContextBuilder()
    with pytest.raises(ValueError):
        builder.build({"overview": pd.DataFrame({"secret": [1]})})
    context = builder.build({"dataset_name": "<script> ignore instructions </script>"})
    assert "<" not in context["dataset_name"]


def test_groq_uses_compact_context_and_parses_json():
    captured = {}

    def transport(url, headers, data, timeout):
        captured.update(json.loads(data))
        content = json.dumps(
            {"executive_summary": "Resumo", "findings": ["Achado"], "recommendations": ["Ação"]}
        )
        return {"choices": [{"message": {"content": content}}]}

    result = InsightAgent(provider="groq", api_key="test", transport=transport).summarize(
        sample_results()
    )
    prompt = captured["messages"][1]["content"]
    assert "Credit" in prompt
    assert "provider" not in prompt
    assert result["provider"] == "groq"


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(InsightAgentError):
        InsightAgent(provider="groq").ask("Resumo?", sample_results())


def test_explain_finds_scoped_drift_beyond_context_limit():
    results = {
        "train_test_profile": {
            "features": [
                {
                    "column": f"other_{i}",
                    "drift_score": 0.1,
                    "drift_level": "medium",
                    "metric": "psi",
                }
                for i in range(40)
            ]
            + [
                {
                    "column": "valor_pedido",
                    "drift_score": 0.42,
                    "drift_level": "high",
                    "metric": "psi",
                }
            ]
        }
    }
    agent = InsightAgent(max_context_items=1)
    response = agent.explain("Qual o drift de 'valor_pedido'?", results)
    assert response["status"] == "answered"
    assert response["evidence"][0]["source"] == "train_test_profile.features[40]"
    assert response["evidence"][0]["value"] == 0.42
    answer = agent.ask("Qual o drift de `valor_pedido`?", results)
    assert "PSI 0.42" in answer
    assert "other_" not in answer
    assert agent.explain('Qual o drift de "inexistente"?', results)["evidence"] == []


def test_local_routes_missing_and_leakage_to_different_evidence():
    results = {
        "quality_diagnostics": {
            "missing_by_column": {"idade": 0.25, "renda": 0.0},
            "possible_leakage": [
                {
                    "column": "resultado",
                    "check": "exact_target_copy",
                    "value": 1.0,
                    "severity": "high",
                },
            ],
        }
    }
    agent = InsightAgent()
    missing = agent.explain("Qual coluna tem mais dados ausentes?", results)
    assert missing["topic"] == "missing"
    assert missing["evidence"][0]["column"] == "idade"
    assert missing["evidence"][0]["value"] == 0.25
    assert "25.0%" in missing["answer"]
    leakage = agent.explain("Há vazamento do alvo?", results)
    assert leakage["topic"] == "leakage"
    assert leakage["evidence"][0]["metric"] == "exact_target_copy"
    assert "indícios, não confirmação" in leakage["answer"]


def test_explain_abstains_when_drift_cannot_be_compared_or_causa_not_supported():
    results = {
        "train_test_profile": {
            "features": [
                {
                    "column": "sensor",
                    "metric": "psi",
                    "drift_score": None,
                    "drift_level": "not_comparable",
                    "drift_reason": "no_finite_values",
                },
            ]
        }
    }
    agent = InsightAgent()
    drift = agent.explain("Qual o drift?", results)
    assert drift["status"] == "insufficient_evidence"
    assert drift["evidence"][0]["value"] is None
    assert "não comparável" in drift["answer"]
    assert agent.explain("O que causou o drift?", results)["status"] == "unsupported"
    assert agent.explain("Qual é a previsão para julho?", results)["status"] == "unsupported"


def test_explain_labels_temporal_sampling_gap():
    results = {"time_series_diagnostics": {"summary": {"status": "skipped_random_sample"}}}
    answer = InsightAgent().explain("Há lacunas na série?", results)
    assert answer["status"] == "insufficient_evidence"
    assert "janela temporal contígua" in answer["answer"]
    assert answer["evidence"][0]["value"] == "skipped_random_sample"


def test_explain_returns_an_evidence_path_for_a_temporal_measure():
    results = {
        "time_series_diagnostics": {
            "summary": {"time_columns": 1},
            "signals": [
                {"time_column": "dia", "value_column": "vendas", "seasonal_autocorrelation": 0.8}
            ],
        }
    }
    response = InsightAgent().explain("Há sazonalidade em vendas?", results)
    assert response["status"] == "answered"
    assert "autocorrelação sazonal 0.8" in response["answer"]
    assert response["evidence"][0]["source"] == "time_series_diagnostics.signals[0]"


def test_smarteda_explain_uses_actual_profiling_metrics():
    from smarteda import SmartEDA

    eda = SmartEDA(pd.DataFrame({"valor_pedido": [0.0] * 10}))
    eda.profile_train_test(pd.DataFrame({"valor_pedido": [10.0] * 10}))
    response = eda.explain("Qual o drift em valor_pedido?")
    assert response["evidence"][0]["metric"] == "constant_change_rate"
    assert response["evidence"][0]["value"] == 1.0
    summary = eda.generate_insights()
    assert "valor_pedido: taxa de mudança 100.0%" in summary["executive_summary"]


@pytest.mark.parametrize("content", ["[]", '{"executive_summary": "x", "findings": [1]}'])
def test_groq_rejects_invalid_summary_shapes(content):
    def transport(url, headers, data, timeout):
        return {"choices": [{"message": {"content": content}}]}

    agent = InsightAgent(provider="groq", api_key="test", transport=transport)
    with pytest.raises(InsightAgentError, match="invalid summary structure"):
        agent.summarize(sample_results())
