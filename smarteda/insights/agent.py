"""Deterministic insights and optional Groq/Llama interpretation."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from smarteda.insights.context import InsightContextBuilder
from smarteda.insights.evidence import explain as explain_evidence
from smarteda.insights.evidence import topic_for
from smarteda.insights.grounding import (
    GROQ_SYSTEM_PROMPT,
    InvalidGrounding,
    evidence_catalog,
    grounded_report,
)
from smarteda.insights.relevance import profile_is_small, profile_rows, small_sample


class InsightAgentError(RuntimeError):
    """Raised when the external insight provider cannot answer safely."""


Transport = Callable[[str, dict[str, str], bytes, float], dict[str, Any]]


class InsightAgent:
    """Answer questions from compact SmartEDA statistics, never dataset rows."""

    def __init__(
        self,
        provider: str = "rules",
        model: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
        max_context_items: int = 30,
        timeout: float = 30.0,
        transport: Optional[Transport] = None,
    ):
        if provider not in {"rules", "groq"}:
            raise ValueError("provider must be 'rules' or 'groq'.")
        self.provider = provider
        self.model = model
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.timeout = timeout
        self.context_builder = InsightContextBuilder(max_items=max_context_items)
        self.transport = transport or self._http_transport

    def summarize(self, results: dict[str, Any]) -> dict[str, Any]:
        if self.provider == "rules":
            context = self.context_builder.build(results)
            profiles = list(profile_rows(results, frozenset()))
            profile_summary = context.get("train_test_profile", {}).get("summary")
            if profiles and profile_summary is not None:
                profile_summary["high_drift_features"] = sum(
                    row.get("drift_level") == "high" and not profile_is_small(row, counts)
                    for _, row, counts, _ in profiles
                )
            summary = self._rule_summary(context)
            drift = self.explain("Qual foi o drift?", results)
            if drift["evidence"] and (
                drift["evidence"][0].get("level") == "high"
                or (
                    drift["evidence"][0].get("metric") == "constant_change_rate"
                    and drift["evidence"][0].get("small_sample")
                    and (drift["evidence"][0].get("value") or 0) >= 0.25
                )
            ):
                summary["findings"].insert(0, drift["answer"].splitlines()[0])
                summary["findings"] = summary["findings"][:8]
                summary["executive_summary"] = " ".join(summary["findings"][:3])
            return summary
        return self._groq_report(results)

    def ask(self, question: str, results: dict[str, Any]) -> str:
        question = " ".join(question.split())[:500]
        if not question:
            raise ValueError("question must not be empty.")
        if self.provider == "rules":
            if topic_for(question) is not None:
                return self.explain(question, results)["answer"]
            normalized = question.casefold()
            if any(term in normalized for term in (
                "recom", "fazer", "ação", "acao", "resumo", "executivo", "geral",
            )):
                return self._rule_answer(question, self.summarize(results))
            return self.explain(question, results)["answer"]
        report = self._groq_report(results, question)
        if report["status"] == "insufficient_evidence":
            return report["executive_summary"]
        groups = (
            ("Achados", "findings"),
            ("Hipóteses a validar", "hypotheses"),
            ("Recomendações", "recommendations"),
        )
        return "\n\n".join(
            title + ":\n" + "\n".join(report[key]) for title, key in groups if report[key]
        )

    def explain(self, question: str, results: dict[str, Any]) -> dict[str, Any]:
        """Return local evidence, status and an answer without contacting a model."""
        question = " ".join(question.split())[:500]
        if not question:
            raise ValueError("question must not be empty.")
        return explain_evidence(question, results)

    def _rule_summary(self, context: dict[str, Any]) -> dict[str, Any]:
        overview = context.get("overview", {})
        quality = context.get("quality_diagnostics", {})
        drift = context.get("train_test_profile", {})
        tests = context.get("statistical_drift_tests", {})
        conditioned = context.get("target_conditioned_drift", {})
        longitudinal = context.get("longitudinal_monitoring", {})
        preprocessing = context.get("preprocessing_diagnostics", {})
        time_series = context.get("time_series_diagnostics", {})
        findings: list[str] = []
        recommendations: list[str] = []

        missing = float(overview.get("total_missing_pct", 0) or 0)
        if missing > 0.1:
            findings.append(f"Ausência global elevada: {missing:.1%}.")
            recommendations.append("Investigar mecanismo de ausência antes da imputação.")
        qsummary = quality.get("summary", {})
        ids = int(qsummary.get("possible_id_columns", 0) or 0)
        leakage = int(qsummary.get("possible_leakage_warnings", 0) or 0)
        constants = len(quality.get("constant_columns", []))
        if ids:
            findings.append(f"Foram detectadas {ids} possíveis colunas de ID.")
            recommendations.append("Excluir possíveis IDs da modelagem após validação de domínio.")
        if leakage:
            findings.append(f"Existem {leakage} alertas de possível target leakage.")
            recommendations.append("Bloquear promoção do modelo até revisar o possível leakage.")
        if constants:
            findings.append(f"Existem {constants} variáveis constantes.")
            recommendations.append("Remover variáveis constantes do pipeline de features.")
        dsummary = drift.get("summary", {})
        high_drift = int(dsummary.get("high_drift_features", 0) or 0)
        if high_drift and not small_sample(dsummary.get("train_rows"), dsummary.get("test_rows")):
            findings.append(f"Há {high_drift} variáveis com drift alto entre treino e teste.")
            recommendations.append("Priorizar variáveis com maior efeito e impacto no modelo.")
        significant = int(tests.get("summary", {}).get("significant_after_correction", 0) or 0)
        if significant:
            findings.append(f"{significant} testes permanecem significativos após correção.")
        conditional = int(conditioned.get("summary", {}).get("high_drift_findings", 0) or 0)
        if conditional:
            findings.append(f"Drift alto condicionado ao target em {conditional} achados.")
        windows = int(longitudinal.get("summary", {}).get("windows_with_high_drift", 0) or 0)
        if windows:
            findings.append(f"{windows} janelas longitudinais apresentam drift alto.")
        prep_summary = preprocessing.get("summary", {})
        prep_actions = preprocessing.get("prioritized_actions", [])
        if prep_actions:
            findings.append(
                f"O diagnóstico de pré-processamento priorizou {len(prep_actions)} ações."
            )
            recommendations.extend(
                str(row.get("action", "")) for row in prep_actions[:3] if row.get("action")
            )
        non_normal = int(prep_summary.get("non_normal_numeric_columns", 0) or 0)
        if non_normal:
            findings.append(f"{non_normal} variáveis numéricas rejeitaram normalidade.")
        temporal_summary = time_series.get("summary", {})
        temporal_actions = time_series.get("prioritized_actions", [])
        if temporal_summary.get("time_columns", 0):
            findings.append(
                f"Foram analisados {temporal_summary['time_columns']} eixos temporais e "
                f"{temporal_summary.get('signals_analyzed', 0)} sinais."
            )
        if temporal_summary.get("target_temporal_shifts", 0):
            findings.append(
                f"Há {temporal_summary['target_temporal_shifts']} mudanças temporais no target."
            )
        recommendations.extend(
            str(row.get("action", "")) for row in temporal_actions[:3] if row.get("action")
        )
        if not findings:
            findings.append(
                "Nenhum alerta crítico foi encontrado nos resultados disponíveis."
                if overview else "Não há estatísticas suficientes para avaliar alertas."
            )
            recommendations.append(
                "Manter monitoramento e validar os achados com conhecimento de domínio."
            )
        return {
            "provider": self.provider,
            "model": self.model if self.provider == "groq" else None,
            "executive_summary": " ".join(findings[:3]),
            "findings": findings[:8],
            "recommendations": list(dict.fromkeys(recommendations))[:8],
            "privacy": "Somente estatísticas agregadas; nenhuma linha do dataset foi enviada.",
        }

    @staticmethod
    def _rule_answer(question: str, summary: dict[str, Any]) -> str:
        normalized = question.casefold()
        if any(term in normalized for term in ("recom", "fazer", "ação", "acao")):
            values = summary["recommendations"]
        elif any(term in normalized for term in ("resumo", "executivo", "geral")):
            return summary["executive_summary"]
        else:
            values = summary["findings"]
        return " ".join(f"{index + 1}. {item}" for index, item in enumerate(values))

    def _groq_report(
        self, results: dict[str, Any], question: Optional[str] = None
    ) -> dict[str, Any]:
        catalog = evidence_catalog(results, question, self.context_builder.max_items)
        if catalog:
            # Only typed aggregates and bounded labels cross the provider boundary.
            dataset = results.get("dataset_name")
            prompt = json.dumps(
                {
                    "question": question or "Resuma os diagnósticos estatísticos disponíveis.",
                    "dataset_name": " ".join(dataset.split())[:120] if isinstance(dataset, str) else None,
                    "catalog": catalog,
                },
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            text = self._groq_text(prompt, response_format={"type": "json_object"})
            try:
                response = json.loads(text)
            except json.JSONDecodeError as exc:
                raise InsightAgentError("Groq returned invalid JSON.") from exc
        else:
            response = {
                "status": "insufficient_evidence", "findings": [], "hypotheses": [],
                "recommendations": [],
            }
        try:
            report = grounded_report(response, catalog)
        except InvalidGrounding as exc:
            raise InsightAgentError(str(exc)) from exc
        if not catalog and question:
            local = self.explain(question, results)
            if local["status"] == "insufficient_evidence":
                report["executive_summary"] += " " + local["answer"]
        report.update({
            "provider": "groq",
            "model": self.model,
            "privacy": "Somente estatísticas agregadas; nenhuma linha do dataset foi enviada.",
        })
        return report

    def _groq_text(self, prompt: str, response_format: Optional[dict[str, str]] = None) -> str:
        if not self.api_key:
            raise InsightAgentError("Set GROQ_API_KEY to use provider='groq'.")
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800,
            "messages": [
                {"role": "system", "content": GROQ_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if response_format:
            payload["response_format"] = response_format
        response = self.transport(
            "https://api.groq.com/openai/v1/chat/completions",
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json.dumps(payload).encode("utf-8"),
            self.timeout,
        )
        try:
            return str(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise InsightAgentError("Unexpected Groq response.") from exc

    @staticmethod
    def _http_transport(
        url: str, headers: dict[str, str], data: bytes, timeout: float
    ) -> dict[str, Any]:
        try:
            with urlopen(
                Request(url, data=data, headers=headers, method="POST"), timeout=timeout
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise InsightAgentError(f"Groq request failed: {exc}") from exc
