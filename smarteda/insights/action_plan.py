"""Deterministic investigation priorities built from aggregate evidence."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

PRIORITIES = {"high": 0, "medium": 1, "low": 2}
KIND_ORDER = {
    "possible_leakage": 0,
    "missingness_shift": 1,
    "segment_shift": 2,
    "distribution_shift": 3,
    "collect_more_data": 4,
}
Action = dict[str, Any]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    number = _number(value)
    if number is None or number < 0 or not number.is_integer():
        return None
    return int(number)


def _pointer(*parts: Any) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def _evidence(path: tuple, metric: str, value: float | int | str) -> dict[str, Any]:
    return {"source": _pointer(*path), "metric": metric, "value": value}


def _item(
    kind: str,
    priority: str,
    title: str,
    evidence: list[dict[str, Any]],
    limitation: str,
    next_verification: str,
    *,
    column: Any = None,
    segment: Any = None,
    window: Any = None,
) -> Action:
    return {
        "kind": kind,
        "priority": priority,
        "title": title,
        "column": str(column) if column is not None else None,
        "segment": str(segment) if segment is not None else None,
        "window": str(window) if window is not None else None,
        "evidence": evidence,
        "limitation": limitation,
        "next_verification": next_verification,
    }


def _comparison_actions(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    path: tuple,
    *,
    min_rows: int,
    window: Any = None,
    conditioned: bool = False,
) -> list[Action]:
    actions = []
    for index, row in enumerate(rows):
        column = row["column"]
        row_path = (*path, "features", index)
        scope = {"column": column, "segment": row.get("target_segment"), "window": window}
        if conditioned:
            count_path = row_path
            count_names = ("segment_train_count", "segment_test_count")
        else:
            count_path = (*path, "summary")
            count_names = ("train_rows", "test_rows")
        counts = [
            (name, _count((row if conditioned else summary).get(name))) for name in count_names
        ]
        count_evidence = [
            _evidence((*count_path, name), name, count)
            for name, count in counts
            if count is not None
        ]
        enough = all(count is not None and count >= min_rows for _, count in counts)

        candidates = []
        missing = _number(row.get("missing_rate_delta"))
        before = _number(row.get("train_missing_rate"))
        after = _number(row.get("test_missing_rate"))
        if missing is not None and missing >= 0.1 and before is not None and after is not None:
            candidates.append(
                (
                    "missingness_shift",
                    f"Ausência em {column}: {before:.1%} na referência e {after:.1%} na comparação.",
                    [
                        _evidence((*row_path, "train_missing_rate"), "train_missing_rate", before),
                        _evidence((*row_path, "test_missing_rate"), "test_missing_rate", after),
                        _evidence((*row_path, "missing_rate_delta"), "missing_rate_delta", missing),
                    ],
                    "Separe as taxas por origem e período; confira as regras de conversão e ingestão.",
                )
            )
        score = _number(row.get("drift_score"))
        if row.get("drift_level") == "high" and score is not None:
            metric = str(row.get("metric", "drift_score"))
            segment = row.get("target_segment")
            label = f" no segmento {segment}" if conditioned else ""
            candidates.append(
                (
                    "segment_shift" if conditioned else "distribution_shift",
                    f"Drift alto em {column}{label} ({metric}: {score:.3g}).",
                    [_evidence((*row_path, "drift_score"), metric, score)],
                    (
                        "Repita a comparação no mesmo segmento e verifique a estabilidade das classes."
                        if conditioned
                        else "Compare as distribuições por origem e em outra janela com o mesmo recorte."
                    ),
                )
            )
        observed_rates = [
            _evidence((*row_path, name), name, rate)
            for name, rate in (("train_missing_rate", before), ("test_missing_rate", after))
            if rate is not None
        ]
        for kind, title, evidence, next_step in candidates:
            enough_for_action = enough
            exact_counts = []
            if kind != "missingness_shift":
                effective_counts = []
                for (_, count), rate, finite_name in zip(
                    counts, (before, after), ("train_finite_count", "test_finite_count")
                ):
                    finite_count = _count(row.get(finite_name))
                    if finite_count is not None:
                        exact_counts.append(
                            _evidence((*row_path, finite_name), finite_name, finite_count)
                        )
                        effective_counts.append(finite_count)
                    elif count is not None and rate is not None:
                        # Non-null counts are an upper bound on usable numeric observations.
                        effective_counts.append(round(count * (1 - rate)))
                    else:
                        effective_counts.append(count)
                enough_for_action = all(
                    count is not None and count >= min_rows for count in effective_counts
                )
                evidence = evidence + exact_counts + observed_rates
            if not enough_for_action:
                actions.append(
                    _item(
                        "collect_more_data",
                        "medium",
                        f"Amostra insuficiente para priorizar a variação observada em {column}.",
                        evidence + count_evidence,
                        "A variação é descritiva e o número de observações úteis é baixo ou desconhecido.",
                        f"Obtenha pelo menos {min_rows} linhas úteis em cada recorte e repita o diagnóstico.",
                        **scope,
                    )
                )
                continue
            limitation = "A métrica descreve a mudança, não sua causa nem impacto no modelo."
            if (
                kind != "missingness_shift"
                and row.get("kind") == "numeric"
                and len(exact_counts) < 2
            ):
                limitation += (
                    " Sem contagens finitas, observações não ausentes são um limite superior."
                )
            if conditioned:
                limitation += " O recorte é condicionado ao alvo."
            if summary.get("max_rows_per_dataset") is not None:
                limitation += " Os totais se referem às linhas analisadas sob um limite de amostra."
            actions.append(
                _item(
                    kind, "high", title, evidence + count_evidence, limitation, next_step, **scope
                )
            )
    return actions


def _leakage_actions(results: dict[str, Any], min_rows: int, target: str | None) -> list[Action]:
    quality = results.get("quality_diagnostics", {})
    count = _count(quality.get("summary", {}).get("rows"))
    missing = quality.get("missing_by_column", {})
    candidates = []
    for index, row in enumerate(quality.get("possible_leakage", [])):
        check = row.get("check")
        if check not in {"exact_target_copy", "near_perfect_target_correlation"}:
            continue
        value = _number(row.get("value"))
        if value is None:
            continue
        column = row["column"]
        evidence = [
            _evidence(("quality_diagnostics", "possible_leakage", index, "value"), check, value)
        ]
        if count is not None:
            evidence.append(_evidence(("quality_diagnostics", "summary", "rows"), "rows", count))
        overlap_lower_bound = None
        if target is not None and count is not None:
            left_rate = _number(missing.get(str(column)))
            right_rate = _number(missing.get(target))
            if left_rate is not None and right_rate is not None:
                overlap_lower_bound = max(
                    0, count - round(count * left_rate) - round(count * right_rate)
                )
                evidence.extend(
                    _evidence(
                        ("quality_diagnostics", "missing_by_column", name), "missing_rate", rate
                    )
                    for name, rate in ((str(column), left_rate), (target, right_rate))
                )
        limitation = "O indício não confirma vazamento."
        if overlap_lower_bound is None:
            limitation += " A quantidade de pares válidos é desconhecida."
        else:
            limitation += (
                f" Pelas taxas de ausência, há no mínimo {overlap_lower_bound} pares não ausentes;"
                " isso não prova disponibilidade antes da previsão."
            )
        candidates.append(
            _item(
                "possible_leakage",
                "high"
                if overlap_lower_bound is not None and overlap_lower_bound >= min_rows
                else "medium",
                f"Possível vazamento de alvo em {column}.",
                evidence,
                limitation,
                "Confirme se a coluna estava disponível antes da previsão e refaça a validação sem ela.",
                column=column,
            )
        )
    return candidates


def build_action_plan(
    results: dict[str, Any], *, limit: int = 3, min_rows: int = 30, target: str | None = None
) -> dict[str, Any]:
    """Rank investigation suggestions, never diagnoses or automatic actions."""
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if not isinstance(min_rows, int) or isinstance(min_rows, bool) or min_rows < 2:
        raise ValueError("min_rows must be an integer of at least 2")

    candidates = _leakage_actions(results, min_rows, target)
    comparison = results.get("train_test_profile", {})
    candidates.extend(
        _comparison_actions(
            comparison.get("summary", {}),
            comparison.get("features", []),
            ("train_test_profile",),
            min_rows=min_rows,
        )
    )
    conditioned = results.get("target_conditioned_drift", {})
    candidates.extend(
        _comparison_actions(
            conditioned.get("summary", {}),
            conditioned.get("features", []),
            ("target_conditioned_drift",),
            min_rows=min_rows,
            conditioned=True,
        )
    )
    for index, segment in enumerate(conditioned.get("segments", [])):
        if segment.get("status") != "insufficient_samples":
            continue
        evidence = [
            _evidence(("target_conditioned_drift", "segments", index, name), name, count)
            for name in ("train_count", "test_count")
            if (count := _count(segment.get(name))) is not None
        ]
        if evidence:
            candidates.append(
                _item(
                    "collect_more_data",
                    "medium",
                    f"Segmento {segment['target_segment']} não comparado.",
                    evidence,
                    "O diagnóstico não calculou drift nesse segmento por falta de amostra.",
                    "Colete mais observações no segmento e repita o diagnóstico condicionado.",
                    segment=segment["target_segment"],
                )
            )

    windows = results.get("longitudinal_monitoring", {}).get("profiles", {})
    for window, profile in windows.items():
        candidates.extend(
            _comparison_actions(
                profile.get("summary", {}),
                profile.get("features", []),
                ("longitudinal_monitoring", "profiles", window),
                min_rows=min_rows,
                window=window,
            )
        )

    def rank(item: Action) -> tuple:
        evidence = item["evidence"]
        if item["kind"] == "missingness_shift":
            primary = next(row for row in evidence if row["metric"] == "missing_rate_delta")
        else:
            primary = evidence[0]
        effect = _number(primary["value"])
        return (
            PRIORITIES[item["priority"]],
            KIND_ORDER[item["kind"]],
            # Group metrics before ordering by magnitude; PSI and JS scores are not comparable.
            primary["metric"],
            -abs(effect) if effect is not None else 0.0,
            item["column"] or "",
            item["window"] or "",
            item["segment"] or "",
        )

    candidates.sort(key=rank)
    selected = []
    seen = set()
    for item in candidates:
        key = (item["kind"], item["column"], item["window"], item["segment"])
        if key not in seen:
            seen.add(key)
            selected.append(item)
        if len(selected) >= limit:
            break

    has_data = bool(results.get("overview", {}).get("n_rows"))
    if selected:
        status = "actionable"
    elif has_data or comparison.get("features") or conditioned.get("features"):
        status = "no_action"
    else:
        status = "insufficient_evidence"
    return {"status": status, "actions": selected}
