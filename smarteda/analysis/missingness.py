"""Plan missing-data experiments without fitting estimators or changing the input."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from smarteda.analysis.preprocessing import _fdr_bh, _missing_target_pvalue, _target_type

_IDENTIFIER = re.compile(r"(^id$|^id_|_id$|uuid|guid|identifier|^codigo_)", re.I)


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_complex_dtype(series):
        return "numeric"
    if (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return "categorical"
    return "unsupported"


def _usable(series: pd.Series) -> pd.Series:
    if _kind(series) == "numeric":
        return pd.Series(
            np.isfinite(series.to_numpy(dtype=float, na_value=np.nan)), index=series.index
        )
    return series.notna()


def _candidate(name: str, role: str, constraint: str, **details: Any) -> dict[str, Any]:
    return {"method": name, "role": role, "constraint": constraint, **details}


def plan_missingness(
    df: pd.DataFrame,
    *,
    target: str | None = None,
    time_column: str | None = None,
    min_observed: int = 50,
    alpha: float = 0.05,
    classification_threshold: int = 10,
) -> dict[str, Any]:
    """Return per-column baselines and challengers for evaluation, not fitted imputers."""
    if not isinstance(min_observed, int) or isinstance(min_observed, bool) or min_observed < 10:
        raise ValueError("min_observed must be an integer of at least 10.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if time_column is not None:
        if time_column not in df or not pd.api.types.is_datetime64_any_dtype(df[time_column]):
            raise ValueError("time_column must name a datetime column.")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique.")

    n_rows = len(df)
    y = df[target] if target is not None and target in df else None
    target_kind = _target_type(y, classification_threshold) if y is not None else None
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        missing = series.isna()
        n_missing = int(missing.sum())
        if not n_missing:
            continue
        kind = _kind(series)
        available = _usable(series)
        n_usable = int(available.sum())
        usable = series[available]
        distinct = int(usable.nunique())
        row: dict[str, Any] = {
            "column": str(column),
            "kind": kind,
            "missing_count": n_missing,
            "missing_rate": n_missing / n_rows,
            "observed_count": int(series.notna().sum()),
            "usable_count": n_usable,
            "distinct_usable": distinct,
            "status": "compare_candidates",
            "candidates": [],
            "warnings": [],
            "target_association": None,
        }
        rows.append(row)
        candidates, warnings = row["candidates"], row["warnings"]
        if column == target:
            row["status"] = "label_policy"
            warnings.append(
                "Não impute o alvo para avaliação supervisionada; revise as linhas sem rótulo."
            )
            continue
        if not n_usable:
            row["status"] = "source_review"
            warnings.append(
                "Sem valores utilizáveis para estimar a imputação; revise a origem ou a exclusão."
            )
            continue
        if kind == "unsupported" or column == time_column or _IDENTIFIER.search(str(column)):
            row["status"] = "source_review"
            warnings.append(
                "Não invente identificadores, datas essenciais ou valores de tipo não suportado."
            )
            continue

        if kind == "numeric":
            candidates.append(
                _candidate("median", "baseline", "Ajuste a mediana no fold de treino.")
            )
        else:
            candidates.append(
                _candidate(
                    "explicit_missing_category",
                    "baseline",
                    "Use uma categoria reservada que não colida com um valor real.",
                )
            )
        if time_column is not None:
            candidates.append(
                _candidate(
                    "bounded_forward_fill",
                    "challenger",
                    "Use somente observações anteriores, por entidade e com limite de lacuna.",
                )
            )

        if int(series.notna().sum()) > n_usable:
            warnings.append("Valores infinitos não contam como exemplos utilizáveis.")
        if n_usable < min_observed or n_missing < 5:
            warnings.append(
                "Poucos exemplos utilizáveis ou ausentes para testar um imputador por modelo."
            )
        else:
            can_model = distinct > 1
            if kind == "categorical":
                # Avoid a classifier for near-identifiers or classes with too few labels.
                class_counts = usable.value_counts()
                observed_counts = class_counts[class_counts > 0]
                can_model = can_model and distinct <= 20 and int(observed_counts.min()) >= 5
            predictors = []
            if can_model:
                for other in df.columns:
                    if other in (column, target, time_column) or _IDENTIFIER.search(str(other)):
                        continue
                    # Keep the suggested candidate reproducible without requiring categoric encoding.
                    if _kind(df[other]) != "numeric":
                        continue
                    present = _usable(df[other])
                    overlap = int((available & present).sum())
                    coverage = int((missing & present).sum()) / n_missing
                    if (
                        overlap >= min_observed
                        and coverage >= 0.5
                        and df.loc[available & present, other].nunique() > 1
                    ):
                        predictors.append((-coverage, -overlap, str(other)))
            if predictors:
                selected = sorted(predictors)[:5]
                candidates.append(
                    _candidate(
                        "hist_gradient_boosting_regressor"
                        if kind == "numeric"
                        else "hist_gradient_boosting_classifier",
                        "challenger",
                        "Preveja só esta coluna; use preditores disponíveis na aplicação e nunca o alvo.",
                        predictors=[
                            {
                                "column": name,
                                "observed_overlap": -overlap,
                                "coverage_on_missing_rows": -coverage,
                            }
                            for coverage, overlap, name in selected
                        ],
                    )
                )
            else:
                warnings.append(
                    "Não há suporte suficiente por classe ou preditores numéricos elegíveis."
                )

        if y is not None:
            test, pvalue = _missing_target_pvalue(missing, y, str(target_kind))
            if pvalue is not None and np.isfinite(pvalue):
                row["target_association"] = {"test": test, "pvalue": pvalue}

    tested = [row for row in rows if row["target_association"] is not None]
    adjusted = _fdr_bh([row["target_association"]["pvalue"] for row in tested])
    for row, pvalue in zip(tested, adjusted):
        row["target_association"].update(adjusted_pvalue=pvalue, associated=pvalue < alpha)
        if pvalue < alpha:
            row["warnings"].append(
                "Teste um indicador de ausência se ele estiver disponível na previsão; associação não prova causa."
            )

    rows.sort(key=lambda row: (-row["missing_rate"], row["column"]))
    if time_column is not None:
        validation = (
            "Use janelas ordenadas; ajuste no passado e valide em períodos seguintes, sem backfill."
        )
    else:
        validation = (
            "Ajuste cada imputador somente no fold de treino, com o mesmo split para todos."
        )
    supervised_alternatives = []
    if rows and y is not None and y.notna().sum() >= min_observed and y.nunique() > 1:
        supervised_alternatives.append(
            _candidate(
                "hist_gradient_boosting_classifier"
                if target_kind == "classification"
                else "hist_gradient_boosting_regressor",
                "native_missing_baseline",
                "Compare o modelo final aceitando NaN nas entradas numéricas. "
                "Valide categorias e demais transformações no treino; não preencha NaN do alvo.",
            )
        )
    return {
        "status": "review" if rows else ("no_missing_values" if n_rows else "no_data"),
        "rows_analyzed": n_rows,
        "columns": rows,
        "supervised_alternatives": supervised_alternatives,
        "validation": [
            validation,
            "Masque valores observados na validação para comparar MAE (numérico) ou macro-F1 (categórico).",
            "Se houver alvo, compare também a métrica da tarefa em dados retidos e por segmento.",
            "O erro em dados mascarados não prova desempenho nos valores realmente ausentes.",
        ],
    }
