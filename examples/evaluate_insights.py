"""Run labelled SmartEDA insight cases without making any network calls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from smarteda import Config, SmartEDA
from smarteda.insights import InsightAgent, InsightAgentError
from smarteda.insights.grounding import evidence_catalog

QUESTION = 'Qual o drift da coluna "renda"?'
MIN_ROWS = 30


@dataclass(frozen=True)
class Outcome:
    case: str
    local: bool
    simulated_groq: bool
    check: str


class SimulatedGroq:
    """Return one observed citation, or deliberately return an out-of-scope ID."""

    def __init__(self, *, invalid_id: str | None = None):
        self.called = 0
        self.invalid_id = invalid_id
        self.catalog: dict = {}

    def transport(self, url: str, headers: dict, data: bytes, timeout: float) -> dict:
        self.called += 1
        message = json.loads(data)["messages"][1]["content"]
        self.catalog = json.loads(message)["catalog"]
        # An invalid_id can deliberately reference a real statistic outside this question's scope.
        cited_id = self.invalid_id or next(iter(self.catalog))
        content = json.dumps(
            {
                "status": "answered",
                "findings": [cited_id],
                "hypotheses": [],
                "recommendations": [],
            }
        )
        return {"choices": [{"message": {"content": content}}]}

    def agent(self) -> InsightAgent:
        return InsightAgent(provider="groq", api_key="synthetic", transport=self.transport)


def _eda(n: int = 100) -> SmartEDA:
    reference = pd.DataFrame(
        {"renda": np.linspace(10.0, 100.0, n), "idade": np.linspace(20.0, 60.0, n)}
    )
    return SmartEDA(reference, config=Config(include_plots=False))


def _shift(n: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {"renda": np.linspace(150.0, 250.0, n), "idade": np.linspace(20.0, 60.0, n)}
    )


def _real_drift() -> Outcome:
    eda = _eda()
    eda.profile_train_test(_shift())
    response = eda.explain(QUESTION)
    plan = eda.action_plan(min_rows=MIN_ROWS)
    mock = SimulatedGroq()
    answer = mock.agent().ask(QUESTION, eda.results)
    return Outcome(
        "drift_real",
        response["status"] == "answered"
        and any(row.get("column") == "renda" for row in response["evidence"])
        and any(row.get("kind") == "distribution_shift" for row in plan["actions"]),
        mock.called == 1 and "renda:" in answer and "idade:" not in answer,
        "Cita renda e abre uma investigação de mudança de distribuição.",
    )


def _small_sample() -> Outcome:
    eda = _eda()
    eda.profile_train_test(_shift(5))
    response = eda.explain(QUESTION)
    plan = eda.action_plan(min_rows=MIN_ROWS)
    mock = SimulatedGroq()
    mock.agent().ask(QUESTION, eda.results)
    return Outcome(
        "amostra_pequena",
        response["status"] == "insufficient_evidence"
        and any(row.get("kind") == "collect_more_data" for row in plan["actions"])
        and all(row.get("priority") != "high" for row in plan["actions"]),
        mock.called == 0,
        "O sinal não vira alerta alto quando a comparação só tem cinco linhas.",
    )


def _segment_only() -> Outcome:
    ref = pd.DataFrame({"renda": [0.0] * 60 + [10.0] * 60, "alvo": [0] * 60 + [1] * 60})
    compared = ref.assign(renda=list(reversed(ref["renda"])))
    eda = SmartEDA(ref, target="alvo", config=Config(include_plots=False))
    overall = eda.profile_train_test(compared)
    eda.profile_target_conditioned(compared, min_samples=MIN_ROWS)
    plan = eda.action_plan(min_rows=MIN_ROWS)
    mock = SimulatedGroq()
    answer = mock.agent().ask(QUESTION, eda.results)
    return Outcome(
        "drift_so_nos_segmentos",
        overall.loc[overall["column"] == "renda", "drift_level"].iat[0] == "low"
        and any(
            action.get("kind") == "segment_shift" and action.get("segment") is not None
            for action in plan["actions"]
        ),
        mock.called == 1
        and "renda:" in answer
        and all(item.get("window") is None for item in mock.catalog.values()),
        "O plano mostra os segmentos; o escopo global não é substituído por outra comparação.",
    )


def _wrong_column() -> Outcome:
    eda = _eda()
    eda.profile_train_test(_shift())
    eda.run_distribution_tests(_shift())
    question = 'Qual o PSI da coluna "renda"?'
    response = eda.explain(question)
    unscoped = evidence_catalog(eda.results, None, 100)
    wrong_column_id = next(
        key
        for key, row in unscoped.items()
        if row.get("column") == "idade" and row["metric"] == "psi"
    )
    mock = SimulatedGroq(invalid_id=wrong_column_id)
    try:
        mock.agent().ask(question, eda.results)
    except InsightAgentError:
        rejected = True
    else:
        rejected = False
    return Outcome(
        "coluna_errada",
        bool(response["evidence"])
        and all(item.get("column") == "renda" for item in response["evidence"]),
        rejected
        and mock.called == 1
        and wrong_column_id not in mock.catalog
        and all(
            item.get("column") == "renda" and item.get("metric") == "psi"
            for item in mock.catalog.values()
        ),
        "O catálogo exclui idade e p-valores; uma referência fora dele é rejeitada.",
    )


def _missing_comparison() -> Outcome:
    eda = _eda()
    response = eda.explain(QUESTION)
    mock = SimulatedGroq()
    mock.agent().ask(QUESTION, eda.results)
    return Outcome(
        "sem_comparacao",
        response["status"] == "insufficient_evidence",
        mock.called == 0,
        "Sem tabela de comparação, não usa métricas do perfil inicial como substituto.",
    )


def _window() -> Outcome:
    eda = _eda()
    eda.monitor_windows({"setembro": eda.df.copy(), "outubro": _shift()})
    question = 'Qual o drift da coluna "renda" na janela "outubro"?'
    response = eda.explain(question)
    mock = SimulatedGroq()
    answer = mock.agent().ask(question, eda.results)
    return Outcome(
        "janela_especifica",
        response["status"] == "answered"
        and any(
            "outubro" in row["source"] or row.get("window") == "outubro"
            for row in response["evidence"]
        ),
        mock.called == 1
        and "renda (outubro):" in answer
        and all(item.get("window") == "outubro" for item in mock.catalog.values()),
        "Não empresta a estatística de setembro para responder sobre outubro.",
    )


CASES: tuple[Callable[[], Outcome], ...] = (
    _real_drift,
    _small_sample,
    _segment_only,
    _wrong_column,
    _missing_comparison,
    _window,
)


def main() -> int:
    outcomes = [case() for case in CASES]
    for outcome in outcomes:
        print(
            f"{outcome.case}: local={'OK' if outcome.local else 'FALHOU'}; "
            f"Groq simulado={'OK' if outcome.simulated_groq else 'FALHOU'}"
        )
        print(f"  {outcome.check}")
    print(
        f"Local: {sum(row.local for row in outcomes)}/{len(outcomes)}; "
        f"Groq simulado: {sum(row.simulated_groq for row in outcomes)}/{len(outcomes)}."
    )
    return int(not all(row.local and row.simulated_groq for row in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
