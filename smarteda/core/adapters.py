"""Adapters for bounded conversion from pandas, Polars, and DuckDB."""

from __future__ import annotations

from operator import index
from typing import Any

import pandas as pd


def to_pandas(
    frame: Any,
    *,
    copy: bool = True,
    max_rows: int | None = None,
    random_state: int = 42,
    sample_strategy: str = "random",
) -> pd.DataFrame:
    """Convert a supported table to pandas with optional bounded materialization.

    Random sampling is the default. Lazy adapters limit the result before
    conversion to pandas; sampling may still scan the whole source.
    Use "head" only when the first rows are the intended slice.
    """
    if sample_strategy not in {"random", "head"}:
        raise ValueError("sample_strategy must be 'random' or 'head'.")
    if max_rows is not None:
        max_rows = index(max_rows)
        if max_rows <= 0:
            raise ValueError("max_rows must be positive or None.")
    seed = index(random_state) % (2**32)
    use_head = sample_strategy == "head"

    if isinstance(frame, pd.DataFrame):
        if max_rows is not None and len(frame) > max_rows:
            frame = frame.head(max_rows) if use_head else frame.sample(n=max_rows, random_state=seed)
        return frame.copy() if copy else frame

    module = frame.__class__.__module__.split(".", 1)[0]

    if module == "polars":
        if frame.__class__.__name__ == "LazyFrame":
            if max_rows is not None:
                if use_head:
                    frame = frame.limit(max_rows)
                else:
                    import polars as pl

                    # Select by hashed row position, not by values or sort order of the data.
                    position = pl.int_range(0, pl.len(), dtype=pl.UInt64)
                    frame = frame.select(pl.all().sort_by(position.hash(seed=seed)).head(max_rows))
            frame = frame.collect()
        elif max_rows is not None and frame.height > max_rows:
            if use_head:
                frame = frame.head(max_rows)
            else:
                frame = frame.sample(n=max_rows, seed=seed, shuffle=True)
        converted = frame.to_pandas()
        return converted.copy() if copy else converted

    if module in {"duckdb", "_duckdb"} and hasattr(frame, "df"):
        if max_rows is not None:
            if use_head:
                frame = frame.limit(max_rows)
            else:
                # Integers are normalized above; the source name is a fixed local alias.
                frame = frame.query(
                    "_smarteda_source",
                    f"SELECT * FROM _smarteda_source "
                    f"USING SAMPLE reservoir({max_rows} ROWS) REPEATABLE({seed})",
                )
        converted = frame.df()
        if not isinstance(converted, pd.DataFrame):
            raise TypeError("DuckDB relation did not return a pandas DataFrame.")
        return converted.copy() if copy else converted

    raise TypeError(
        "Unsupported data object. Expected pandas.DataFrame, "
        "polars.DataFrame/LazyFrame, or duckdb.DuckDBPyRelation."
    )
