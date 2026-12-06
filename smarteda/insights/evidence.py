"""Local question routing and citations into SmartEDA aggregate results."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

SUPPORTED = "Pergunte sobre drift, valores ausentes, vazamento de alvo ou diagnóstico temporal."
TOPICS = {
    "drift": ("drift", "mudanca de distribuicao", "mudou entre"),
    "missing": ("ausenc", "ausent", "faltant", "missing", "nulo"),
    "leakage": ("leakage", "vazamento"),
    "temporal": ("temporal", "sazonal", "gap", "lacuna", "estacionar", "serie", "adf"),
}
DRIFT_SEVERITY = {"high": 0, "medium": 1, "low": 2, "not_comparable": 3}
DRIFT_LABELS = {
    "psi": "PSI",
    "js_divergence": "Jensen–Shannon",
    "constant_change_rate": "taxa de mudança",
}
LEVEL_LABELS = {
    "high": "alto",
    "medium": "médio",
    "low": "baixo",
    "not_comparable": "não comparável",
}


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def topic_for(question: str) -> str | None:
    normalized = normalize(question)
    if re.search(r"\b(causa|causou|causaram|causal|causalidade)\b", normalized):
        return "causal"
    return next(
        (topic for topic, terms in TOPICS.items() if any(term in normalized for term in terms)),
        None,
    )


def _text(value: Any) -> str:
    return " ".join(str(value).split())[:160]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _section(results: dict[str, Any], key: str) -> dict[str, Any]:
    value = results.get(key)
    return value if isinstance(value, dict) else {}


def _reply(
    topic: str, status: str, answer: str, evidence: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {"topic": topic, "status": status, "answer": answer, "evidence": evidence or []}


def _scope(question: str, names: list[str]) -> set[str] | None:
    # Quoted names are explicit, including names that could not be found.
    quoted = [normalize(name.strip()) for name in re.findall(r'[`"“]([^`"”]+)[`"”]', question)]
    if quoted:
        return set(quoted)
    plain = normalize(question)
    for_index = {
        normalize(name)
        for name in names
        if name and re.search(rf"(?<!\w){re.escape(normalize(name))}(?!\w)", plain)
    }
    return for_index or None


def _drift(question: str, results: dict[str, Any]) -> dict[str, Any]:
    profile = _section(results, "train_test_profile")
    rows = profile.get("features", [])
    scope = _scope(question, [str(row["column"]) for row in rows])
    indexed = [
        (idx, row)
        for idx, row in enumerate(rows)
        if scope is None or normalize(str(row["column"])) in scope
    ]
    if not indexed:
        return _reply(
            "drift",
            "insufficient_evidence",
            "Não encontrei um perfil comparativo para o escopo pedido. "
            "Execute profile_train_test() com a referência e a comparação.",
        )
    # Compare severity first; raw scores are only comparable within the same metric.
    indexed.sort(
        key=lambda pair: (
            DRIFT_SEVERITY.get(pair[1].get("drift_level"), 4),
            str(pair[1].get("metric")),
            -(_number(pair[1].get("drift_score")) or 0),
            str(pair[1]["column"]),
        )
    )
    evidence, lines = [], []
    for idx, row in indexed[:5]:
        column = _text(row["column"])
        metric = _text(row.get("metric", "drift_score"))
        score = _number(row.get("drift_score"))
        level = _text(row.get("drift_level", "not_comparable"))
        reason = _text(row.get("drift_reason") or "")
        evidence.append(
            {
                "source": f"train_test_profile.features[{idx}]",
                "column": column,
                "metric": metric,
                "value": score,
                "level": level,
                "reason": reason or None,
            }
        )
        label = DRIFT_LABELS.get(metric, metric)
        if score is None:
            lines.append(f"{column}: {label} não comparável" + (f" ({reason})." if reason else "."))
        else:
            value = f"{score:.1%}" if metric == "constant_change_rate" else f"{score:.4g}"
            lines.append(f"{column}: {label} {value}, nível {LEVEL_LABELS.get(level, level)}.")
    status = (
        "answered" if any(row["value"] is not None for row in evidence) else "insufficient_evidence"
    )
    return _reply("drift", status, "\n".join(lines), evidence)


def _missing(question: str, results: dict[str, Any]) -> dict[str, Any]:
    rates = _section(_section(results, "quality_diagnostics"), "missing_by_column")
    scope = _scope(question, list(rates))
    ranked = [
        (name, _number(value))
        for name, value in rates.items()
        if scope is None or normalize(name) in scope
    ]
    ranked = sorted(
        ((name, value) for name, value in ranked if value is not None),
        key=lambda pair: (-pair[1], pair[0]),
    )[:5]
    if not ranked:
        return _reply(
            "missing",
            "insufficient_evidence",
            "Não há taxas de ausência para o escopo pedido no diagnóstico de qualidade.",
        )
    evidence = [
        {
            "source": "quality_diagnostics.missing_by_column",
            "column": _text(name),
            "metric": "missing_rate",
            "value": value,
        }
        for name, value in ranked
    ]
    lines = [f"{_text(name)}: {value:.1%} de valores ausentes." for name, value in ranked]
    return _reply("missing", "answered", "\n".join(lines), evidence)


def _leakage(question: str, results: dict[str, Any]) -> dict[str, Any]:
    quality = _section(results, "quality_diagnostics")
    rows = quality.get("possible_leakage", [])
    scope = _scope(
        question, list(quality.get("missing_by_column", {})) + [str(row["column"]) for row in rows]
    )
    indexed = [
        (idx, row)
        for idx, row in enumerate(rows)
        if scope is None or normalize(str(row["column"])) in scope
    ]
    indexed.sort(key=lambda pair: (pair[1].get("severity") != "high", str(pair[1]["column"])))
    if not indexed:
        return _reply(
            "leakage",
            "insufficient_evidence",
            "Não encontrei alertas registrados nesse escopo. "
            "Isso não comprova ausência de vazamento; confirme o alvo e a origem das variáveis.",
        )
    evidence = [
        {
            "source": f"quality_diagnostics.possible_leakage[{idx}]",
            "column": _text(row["column"]),
            "metric": _text(row.get("check", "warning")),
            "value": _number(row.get("value")),
            "severity": _text(row.get("severity", "")),
        }
        for idx, row in indexed[:5]
    ]
    lines = [f"{item['column']}: alerta {item['metric']}." for item in evidence]
    lines.append("São indícios, não confirmação. Valide se a variável existia na hora da previsão.")
    return _reply("leakage", "answered", "\n".join(lines), evidence)


def _temporal(question: str, results: dict[str, Any]) -> dict[str, Any]:
    temporal = _section(results, "time_series_diagnostics")
    summary = _section(temporal, "summary")
    if summary.get("status") == "skipped_random_sample":
        return _reply(
            "temporal",
            "insufficient_evidence",
            "O diagnóstico temporal foi pulado porque a amostra aleatória atingiu o limite. "
            "Envie uma janela temporal contígua.",
            [
                {
                    "source": "time_series_diagnostics.summary",
                    "metric": "status",
                    "value": "skipped_random_sample",
                }
            ],
        )
    if not summary.get("time_columns"):
        return _reply(
            "temporal",
            "insufficient_evidence",
            "Não há eixos temporais analisados. Verifique a coluna de data e o diagnóstico.",
        )
    normalized = normalize(question)
    asks_signal = any(term in normalized for term in ("sazonal", "adf", "estacionar"))
    if asks_signal:
        signals = temporal.get("signals", [])
        scope = _scope(question, [str(row["value_column"]) for row in signals])
        seasonal = "sazonal" in normalized
        metric = "seasonal_autocorrelation" if seasonal else "adf_pvalue"
        evidence = []
        for idx, row in enumerate(signals):
            name = str(row["value_column"])
            if scope is not None and normalize(name) not in scope:
                continue
            value = _number(
                row.get(metric) if seasonal else row.get("stationarity", {}).get("pvalue")
            )
            if value is None:
                continue
            evidence.append(
                {
                    "source": f"time_series_diagnostics.signals[{idx}]",
                    "column": _text(name),
                    "time_column": _text(row["time_column"]),
                    "metric": metric,
                    "value": value,
                }
            )
            if len(evidence) == 5:
                break
        if not evidence:
            return _reply(
                "temporal",
                "insufficient_evidence",
                "Não há medida temporal disponível para o escopo pedido.",
            )
        label = "autocorrelação sazonal" if seasonal else "p-valor do ADF"
        lines = [
            f"{item['column']} ({item['time_column']}): {label} {item['value']:.4g}."
            for item in evidence
        ]
        lines.append("Use a medida como diagnóstico, não como conclusão isolada.")
        return _reply("temporal", "answered", "\n".join(lines), evidence)

    axes = temporal.get("time_axes", [])
    scope = _scope(question, [str(row["column"]) for row in axes])
    evidence = [
        {
            "source": f"time_series_diagnostics.time_axes[{idx}]",
            "column": _text(row["column"]),
            "metric": "reported_gaps",
            "value": len(row.get("gaps", [])),
        }
        for idx, row in enumerate(axes)
        if scope is None or normalize(str(row["column"])) in scope
    ][:5]
    if not evidence:
        return _reply(
            "temporal",
            "insufficient_evidence",
            "Não encontrei um eixo temporal para o escopo pedido.",
        )
    lines = [
        f"{item['column']}: {item['value']} lacuna(s) registrada(s) no diagnóstico."
        for item in evidence
    ]
    return _reply("temporal", "answered", "\n".join(lines), evidence)


def explain(question: str, results: dict[str, Any]) -> dict[str, Any]:
    topic = topic_for(question)
    if topic == "drift":
        return _drift(question, results)
    if topic == "missing":
        return _missing(question, results)
    if topic == "leakage":
        return _leakage(question, results)
    if topic == "temporal":
        return _temporal(question, results)
    if topic == "causal":
        return _reply(
            topic,
            "unsupported",
            "O SmartEDA descreve evidências estatísticas, não identifica causas.",
        )
    return _reply("unknown", "unsupported", SUPPORTED)
