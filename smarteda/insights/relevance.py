"""Resolve the supported evidence scopes against real SmartEDA comparisons."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

MIN_DRIFT_SAMPLE = 30
_LABEL = r'(?P<label>`[^`]+`|"[^"]+"|“[^”]+”|[\w][\w./~:-]*)'
_WINDOW = re.compile(r"\b(?:janela|window|per[ií]odo)(?:\s+(?:de|em))?\s+" + _LABEL, re.I)
_COLUMN = re.compile(r"\b(?:coluna|vari[aá]vel|campo)\s+" + _LABEL, re.I)
_QUOTES = re.compile(r'`([^`]+)`|"([^"]+)"|“([^”]+)”')
_GENERIC = {
    "a",
    "ainda",
    "com",
    "e",
    "em",
    "está",
    "ficou",
    "foi",
    "mais",
    "menos",
    "mudou",
    "precisa",
    "recebeu",
    "tem",
    "teve",
    "apresenta",
    "mostra",
    "deve",
    "deveria",
    "posso",
}
_METRICS = {
    "psi": r"\bpsi\b",
    "js_divergence": r"\b(?:jensen[\s–—-]+shannon|jsd|js_divergence)\b",
    "constant_change_rate": r"\b(?:taxa de mudanca|constant_change_rate)\b",
    "ks_statistic": r"\b(?:ks|kolmogorov[\s–—-]+smirnov)\b",
    "adjusted_pvalue": r"\b(?:p[ -]?valor ajustado|p[ -]?value ajustado|adjusted_pvalue)\b",
    "adf_pvalue": r"\b(?:adf|estacionar\w*)\b",
    "seasonal_autocorrelation": r"\b(?:sazonal\w*|seasonal_autocorrelation)\b",
    "reported_gaps": r"\b(?:gaps?|lacunas?|reported_gaps)\b",
}


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def identifier(value: str) -> str:
    """Case-insensitive identifier matching that does not remove accents."""
    return unicodedata.normalize("NFKC", value.strip()).casefold()


def _label(value: str) -> str:
    if value[0] in '`"“':
        return value[1:-1].strip()
    return value.rstrip(".:").strip()


@dataclass(frozen=True)
class EvidenceScope:
    columns: frozenset[str]
    windows: frozenset[str]
    metrics: frozenset[str]
    text: str


def parse_scope(question: str, names: list[str] | tuple[str, ...] = ()) -> EvidenceScope:
    """Recognize named/quoted columns and explicit named windows, even when absent."""
    windows = frozenset(identifier(_label(match["label"])) for match in _WINDOW.finditer(question))
    remaining = _WINDOW.sub(" ", question)
    explicit = {
        identifier(_label(match["label"]))
        for match in _COLUMN.finditer(remaining)
        if match["label"][0] in '`"“' or identifier(_label(match["label"])) not in _GENERIC
    }
    quoted = {
        identifier(next(group for group in match.groups() if group is not None))
        for match in _QUOTES.finditer(remaining)
    }
    unquoted = identifier(_QUOTES.sub(" ", remaining))
    implicit = {
        identifier(name)
        for name in names
        if name and re.search(rf"(?<!\w){re.escape(identifier(name))}(?!\w)", unquoted)
    }
    # Explicit targets take precedence over words that happen to be column names.
    columns = frozenset(explicit | quoted or implicit)
    matched_columns = explicit | quoted
    clean = _QUOTES.sub(" ", remaining)
    for name in matched_columns:
        clean = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", clean, flags=re.I)
    text = normalize(clean)
    metrics = frozenset(metric for metric, pattern in _METRICS.items() if re.search(pattern, text))
    return EvidenceScope(columns, windows, metrics, text)


def small_sample(*counts: Any) -> bool:
    """Operational screening floor; missing counts do not imply a small sample."""
    return any(
        isinstance(count, Real)
        and not isinstance(count, bool)
        and math.isfinite(count)
        and count < MIN_DRIFT_SAMPLE
        for count in counts
    )


def profile_rows(
    results: Mapping[str, Any],
    windows: frozenset[str],
) -> Iterator[tuple[tuple[str | int, ...], Mapping, Mapping, str | None]]:
    """Yield exact paths, comparisons and counts; never substitute another window."""
    if windows:
        monitoring = results.get("longitudinal_monitoring", {})
        profiles = monitoring.get("profiles", {}) if isinstance(monitoring, Mapping) else {}
        if not isinstance(profiles, Mapping):
            return
        for window, profile in profiles.items():
            if isinstance(window, str) and identifier(window) in windows:
                yield from _profile_features(
                    ("longitudinal_monitoring", "profiles", window),
                    profile,
                    window,
                )
        return
    yield from _profile_features(("train_test_profile",), results.get("train_test_profile"), None)


def _profile_features(
    prefix: tuple[str, ...],
    profile: Any,
    window: str | None,
) -> Iterator[tuple[tuple[str | int, ...], Mapping, Mapping, str | None]]:
    if not isinstance(profile, Mapping):
        return
    rows, summary = profile.get("features", ()), profile.get("summary", {})
    if not isinstance(rows, (list, tuple)):
        return
    for idx, row in enumerate(rows):
        if isinstance(row, Mapping):
            yield (
                (*prefix, "features", idx),
                row,
                summary if isinstance(summary, Mapping) else {},
                window,
            )


def profile_is_small(row: Mapping, summary: Mapping) -> bool:
    counts = [summary.get("train_rows"), summary.get("test_rows")]
    if row.get("metric") in {"psi", "constant_change_rate"}:
        for idx, side in enumerate(("train", "test")):
            finite = row.get(f"{side}_finite_count")
            if isinstance(finite, Real) and not isinstance(finite, bool) and math.isfinite(finite):
                counts[idx] = finite
                continue
            rate = row.get(f"{side}_missing_rate")
            if (
                isinstance(counts[idx], Real)
                and isinstance(rate, Real)
                and 0 <= rate <= 1
                and math.isfinite(counts[idx])
            ):
                counts[idx] = round(counts[idx] * (1 - rate))
    return small_sample(*counts)


def pointer(*parts: str | int) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)
