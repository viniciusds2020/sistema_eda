"""Local question routing and citations into SmartEDA aggregate results."""

from __future__ import annotations

import math
import re
from typing import Any

from smarteda.insights.relevance import (
    MIN_DRIFT_SAMPLE,
    identifier,
    normalize,
    parse_scope,
    pointer,
    profile_is_small,
    profile_rows,
    small_sample,
)

SUPPORTED = "Pergunte sobre drift, valores ausentes, vazamento de alvo ou diagnóstico temporal."
TOPICS = {
    "imputation": ("imput", "preencher", "preenchimento"),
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


def topic_for(question: str) -> str | None:
    scope = parse_scope(question)
    normalized = scope.text
    if re.search(r"\b(causa|causou|causaram|causal|causalidade)\b", normalized):
        return "causal"
    if re.search(r"\b(previs[aã]o|forecast|prever)\b", normalized):
        return "unsupported"
    if scope.metrics & {
        "psi",
        "js_divergence",
        "constant_change_rate",
        "ks_statistic",
        "adjusted_pvalue",
    }:
        return "drift"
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


def _scope(question: str, names: list[str]) -> frozenset[str] | None:
    return parse_scope(question, names).columns or None


def _drift(question: str, results: dict[str, Any]) -> dict[str, Any]:
    base_scope = parse_scope(question)
    if len(base_scope.windows) > 1:
        return _reply("drift", "insufficient_evidence", "Consulte uma janela nomeada por pergunta.")

    if base_scope.metrics & {"ks_statistic", "adjusted_pvalue"}:
        return _statistical_drift(question, results)

    records = list(profile_rows(results, base_scope.windows))
    scope = parse_scope(question, [str(row["column"]) for _, row, _, _ in records])
    selected = [
        (path, row, summary, window)
        for path, row, summary, window in records
        if (not scope.columns or identifier(str(row["column"])) in scope.columns)
        and (not scope.metrics or row.get("metric") in scope.metrics)
    ]
    if not selected:
        action = (
            "Execute monitor_windows() para a janela nomeada."
            if scope.windows
            else ("Execute profile_train_test() com a referência e a comparação.")
        )
        return _reply(
            "drift",
            "insufficient_evidence",
            f"Não encontrei um perfil comparativo para a coluna, métrica e janela pedidas. {action}",
        )

    # Scores of unlike metrics are not directly comparable.
    selected.sort(
        key=lambda item: (
            profile_is_small(item[1], item[2]),
            DRIFT_SEVERITY.get(item[1].get("drift_level"), 4),
            str(item[1].get("metric")),
            -(_number(item[1].get("drift_score")) or 0),
            str(item[1]["column"]),
        )
    )
    evidence, lines = [], []
    comparable = False
    for path, row, summary, window in selected[:5]:
        column = _text(row["column"])
        metric = _text(row.get("metric", "drift_score"))
        score = _number(row.get("drift_score"))
        level = _text(row.get("drift_level", "not_comparable"))
        reason = _text(row.get("drift_reason") or "")
        is_small = profile_is_small(row, summary)
        source = (
            pointer(*path, "drift_score")
            if window is not None
            else f"train_test_profile.features[{path[-1]}]"
        )
        evidence.append(
            {
                "source": source,
                "column": column,
                "metric": metric,
                "value": score,
                "level": "not_comparable" if is_small else level,
                "reason": reason or ("small_sample" if is_small else None),
                "window": window,
                "small_sample": is_small,
            }
        )
        subject = f"{column} ({window})" if window is not None else column
        label = DRIFT_LABELS.get(metric, metric)
        if score is None:
            lines.append(
                f"{subject}: {label} não comparável" + (f" ({reason})." if reason else ".")
            )
        elif is_small:
            if metric == "constant_change_rate":
                lines.append(
                    f"{subject}: {label} {score:.1%} nos dados observados; amostra insuficiente."
                )
            else:
                lines.append(f"{subject}: amostra insuficiente para sustentar o {label}.")
        else:
            comparable = True
            value = f"{score:.1%}" if metric == "constant_change_rate" else f"{score:.4g}"
            lines.append(f"{subject}: {label} {value}, nível {LEVEL_LABELS.get(level, level)}.")
    if any(item["small_sample"] for item in evidence):
        lines.append(
            f"Para interpretar o alerta, reavalie com pelo menos {MIN_DRIFT_SAMPLE} observações por lado."
        )
    return _reply(
        "drift", "answered" if comparable else "insufficient_evidence", "\n".join(lines), evidence
    )


def _statistical_drift(question: str, results: dict[str, Any]) -> dict[str, Any]:
    rows = _section(results, "statistical_drift_tests").get("features", ())
    scope = parse_scope(question, [str(row["column"]) for row in rows])
    if scope.windows:
        return _reply(
            "drift",
            "insufficient_evidence",
            "Os testes de distribuição disponíveis não estão vinculados à janela pedida.",
        )
    evidence, lines = [], []
    insufficient = False
    for idx, row in enumerate(rows):
        column = str(row["column"])
        if scope.columns and identifier(column) not in scope.columns:
            continue
        if "ks_statistic" in scope.metrics and row.get("effect_name") != "ks_statistic":
            continue
        if small_sample(row.get("n_train"), row.get("n_test")):
            insufficient = True
            continue
        for field, metric in (
            ("effect_size", "ks_statistic"),
            ("adjusted_pvalue", "adjusted_pvalue"),
        ):
            value = _number(row.get(field))
            if metric not in scope.metrics or value is None:
                continue
            evidence.append(
                {
                    "source": pointer("statistical_drift_tests", "features", idx, field),
                    "column": _text(column),
                    "metric": metric,
                    "value": value,
                    "window": None,
                }
            )
            lines.append(f"{_text(column)}: {metric} {value:.4g}.")
    if not evidence:
        message = (
            "A amostra é insuficiente para o teste pedido."
            if insufficient
            else (
                "Não encontrei o teste pedido para essa coluna. Execute run_distribution_tests()."
            )
        )
        return _reply("drift", "insufficient_evidence", message)
    return _reply("drift", "answered", "\n".join(lines[:5]), evidence[:5])


def _missing(question: str, results: dict[str, Any]) -> dict[str, Any]:
    window_scope = parse_scope(question).windows
    if window_scope:
        if len(window_scope) > 1:
            return _reply(
                "missing", "insufficient_evidence", "Consulte uma janela nomeada por pergunta."
            )
        records = list(profile_rows(results, window_scope))
        scope = parse_scope(question, [str(row["column"]) for _, row, _, _ in records])
        evidence = []
        for path, row, _, window in records:
            column = str(row["column"])
            rate = _number(row.get("test_missing_rate"))
            if rate is None or (scope.columns and identifier(column) not in scope.columns):
                continue
            evidence.append(
                {
                    "source": pointer(*path, "test_missing_rate"),
                    "column": _text(column),
                    "metric": "missing_rate",
                    "value": rate,
                    "window": window,
                }
            )
        evidence.sort(key=lambda item: (-item["value"], item["column"]))
        if not evidence:
            return _reply(
                "missing", "insufficient_evidence", "Não há taxa de ausência na janela pedida."
            )
        lines = [
            f"{item['column']} ({item['window']}): {item['value']:.1%} de valores ausentes."
            for item in evidence[:5]
        ]
        return _reply("missing", "answered", "\n".join(lines), evidence[:5])

    rates = _section(_section(results, "quality_diagnostics"), "missing_by_column")
    scope = _scope(question, list(rates))
    ranked = [
        (name, _number(value))
        for name, value in rates.items()
        if scope is None or identifier(name) in scope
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
        if scope is None or identifier(str(row["column"])) in scope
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
            if scope is not None and identifier(name) not in scope:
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
        if scope is None or identifier(str(row["column"])) in scope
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


def _imputation(question: str, results: dict[str, Any]) -> dict[str, Any]:
    plan = _section(results, "missingness_plan")
    rows = plan.get("columns", [])
    scope = parse_scope(question, [row["column"] for row in rows])
    if scope.windows:
        return _reply(
            "imputation", "insufficient_evidence",
            "Não há plano de imputação para essa janela. Analise o recorte separadamente.",
        )
    selected = [
        (idx, row) for idx, row in enumerate(rows)
        if not scope.columns or identifier(row["column"]) in scope.columns
    ][:3]
    if not selected:
        return _reply(
            "imputation", "insufficient_evidence",
            "Não encontrei candidatos para esse escopo. Consulte missingness_plan() e a coluna pedida.",
        )
    labels = {
        "median": "mediana",
        "explicit_missing_category": "categoria de ausência",
        "bounded_forward_fill": "preenchimento limitado com histórico anterior",
        "hist_gradient_boosting_regressor": "regressor HistGradientBoosting",
        "hist_gradient_boosting_classifier": "classificador HistGradientBoosting",
    }
    lines, evidence = [], []
    for idx, row in selected:
        candidates = row["candidates"]
        names = [labels.get(item["method"], item["method"]) for item in candidates]
        detail = "Compare " + " com ".join(names) if len(names) > 1 else (
            "Use como referência: " + names[0] if names else "Revise a origem ou a política de rótulos"
        )
        lines.append(f"{row['column']}: {row['missing_rate']:.1%} de ausentes. {detail}.")
        evidence.append({
            "source": pointer("missingness_plan", "columns", idx, "missing_rate"),
            "column": row["column"], "metric": "missing_rate", "value": row["missing_rate"],
        })
    lines.append("São candidatos, não resultados medidos. Ajuste e compare dentro da validação.")
    status = "answered" if any(row["candidates"] for _, row in selected) else "insufficient_evidence"
    return _reply("imputation", status, "\n".join(lines), evidence)


def explain(question: str, results: dict[str, Any]) -> dict[str, Any]:
    topic = topic_for(question)
    if topic == "drift":
        return _drift(question, results)
    if topic == "missing":
        return _missing(question, results)
    if topic == "imputation":
        return _imputation(question, results)
    if parse_scope(question).windows and topic in ("temporal", "leakage", None):
        return _reply(
            topic or "unknown",
            "insufficient_evidence",
            "Não há evidência desse diagnóstico vinculada à janela pedida.",
        )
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
