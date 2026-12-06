import json

import pandas as pd
import pytest

from smarteda import SmartEDA
from smarteda.insights import InsightAgent, InsightAgentError
from smarteda.insights.grounding import evidence_catalog


def _make_results(size=64):
    reference = pd.DataFrame({"renda": range(size), "idade": range(50, size + 50)})
    eda = SmartEDA(reference)
    october = reference.assign(renda=reference["renda"] + 100)
    november = reference.assign(idade=reference["idade"] + 100)
    eda.profile_train_test(october)
    eda.run_distribution_tests(october)
    eda.monitor_windows({"outubro": october, "novembro": november})
    return eda.results


def _provider_reply(evidence_id):
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "status": "answered",
                            "findings": [evidence_id],
                            "hypotheses": [],
                            "recommendations": [],
                        }
                    )
                }
            }
        ]
    }


def test_catalog_matches_column_window_and_exact_metric_before_calling_groq():
    results = _make_results()
    question = 'Qual o PSI da coluna "renda" na janela "outubro"?'

    def transport(url, headers, data, timeout):
        catalog = json.loads(json.loads(data)["messages"][-1]["content"])["catalog"]
        assert len(catalog) == 1
        key, entry = next(iter(catalog.items()))
        assert entry["window"] == "outubro"
        assert entry["column"] == "renda"
        assert entry["metric"] == "psi"
        assert entry["source"].startswith("/longitudinal_monitoring/profiles/outubro/")
        return _provider_reply(key)

    groq = InsightAgent(provider="groq", api_key="test", transport=transport)
    assert "renda (outubro): psi" in groq.ask(question, results)
    local = InsightAgent().explain(question, results)
    assert local["status"] == "answered"
    assert local["evidence"][0]["window"] == "outubro"
    assert local["evidence"][0]["metric"] == "psi"


def test_groq_rejects_a_real_citation_from_another_window():
    results = _make_results()
    wrong_catalog = evidence_catalog(
        results, 'Qual o PSI da coluna "renda" na janela "novembro"?', 30
    )
    wrong_id = next(iter(wrong_catalog))

    def transport(url, headers, data, timeout):
        catalog = json.loads(json.loads(data)["messages"][-1]["content"])["catalog"]
        assert wrong_id not in catalog
        return _provider_reply(wrong_id)

    agent = InsightAgent(provider="groq", api_key="test", transport=transport)
    with pytest.raises(InsightAgentError, match="unknown evidence ID"):
        agent.ask('Qual o PSI da coluna "renda" na janela "outubro"?', results)


@pytest.mark.parametrize(
    "question",
    (
        'Qual o PSI da coluna "inexistente"?',
        'Qual o drift da coluna "renda" na janela "janeiro"?',
        'Qual o Jensen–Shannon da coluna "renda" na janela "outubro"?',
        'Qual o KS da coluna "renda" na janela "outubro"?',
    ),
)
def test_an_unavailable_scope_never_substitutes_an_unrelated_entry(question):
    results = _make_results()

    def transport(*args):
        pytest.fail("No provider call for an unavailable scope")

    local = InsightAgent().explain(question, results)
    assert local["status"] == "insufficient_evidence"
    groq = InsightAgent(provider="groq", api_key="test", transport=transport)
    assert "Não há evidência suficiente" in groq.ask(question, results)


def test_known_small_sample_is_not_sent_for_inference():
    results = _make_results(size=8)
    question = 'Qual o drift da coluna "renda" na janela "outubro"?'
    local = InsightAgent().explain(question, results)
    assert local["status"] == "insufficient_evidence"
    assert "amostra insuficiente" in local["answer"]

    def transport(*args):
        pytest.fail("No provider call for a small comparison")

    agent = InsightAgent(provider="groq", api_key="test", transport=transport)
    assert "amostra insuficiente" in agent.ask(question, results)


def test_noncomparable_drift_keeps_its_reason():
    results = {
        "train_test_profile": {
            "features": [
                {
                    "column": "renda",
                    "metric": "psi",
                    "drift_score": None,
                    "drift_level": "not_comparable",
                    "drift_reason": "no_finite_values",
                },
            ]
        }
    }

    def transport(*args):
        pytest.fail("No provider call for a non-comparable metric")

    agent = InsightAgent(provider="groq", api_key="test", transport=transport)
    assert "no_finite_values" in agent.ask("Qual o PSI de renda?", results)


def test_window_missing_rate_uses_comparison_not_global_overview():
    results = _make_results()
    question = 'Qual a ausência da coluna "renda" na janela "outubro"?'
    catalog = evidence_catalog(results, question, 30)
    assert {entry["metric"] for entry in catalog.values()} == {"missing_rate"}
    item = next(iter(catalog.values()))
    assert item["window"] == "outubro"
    assert item["source"].endswith("/test_missing_rate")
    evidence = InsightAgent().explain(question, results)["evidence"]
    assert evidence[0]["window"] == "outubro"


def test_finite_counts_take_precedence_over_nominal_size_for_numeric_drift():
    results = {
        "train_test_profile": {
            "summary": {"train_rows": 500, "test_rows": 500, "high_drift_features": 1},
            "features": [
                {
                    "column": "renda",
                    "metric": "psi",
                    "drift_score": 0.9,
                    "drift_level": "high",
                    "test_finite_count": 8,
                    "train_finite_count": 500,
                },
            ],
        },
    }
    question = 'Qual o PSI de "renda"?'
    assert InsightAgent().explain(question, results)["status"] == "insufficient_evidence"
    assert not evidence_catalog(results, question, 30)
    assert "1 variáveis com drift alto" not in InsightAgent().summarize(results)["findings"]
