"""Row selection shared by the reshape functions."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def rows_with_two_values(frame: Any) -> Optional[np.ndarray]:
    """Positions of the rows ``frame.dropna(thresh=2)`` keeps, or ``None`` for all.

    Counts missing values column by column, which is much cheaper than the
    row-wise count ``dropna`` makes.
    """
    if isinstance(frame, pd.DataFrame):
        columns = [column.isna().to_numpy() for _, column in frame.items()]
    else:
        columns = [
            (column.is_null() | column.is_nan() if column.dtype.is_float() else column.is_null()).to_numpy()
            for column in frame.get_columns()
            if column.null_count() or column.dtype.is_float()
        ]
        columns += [np.zeros(frame.height, dtype=bool)] * (frame.width - len(columns))
    if len(columns) >= 2 and not any(missing.any() for missing in columns):
        return None
    present = np.zeros(len(frame), dtype=np.int64)
    for missing in columns:
        present += ~missing
    return np.flatnonzero(present >= 2)


def assemble(data: Any, source: np.ndarray, new_columns: Dict[str, Any], names: Optional[List[str]] = None) -> Any:
    """``data`` at rows ``source`` with ``new_columns`` replacing or added after its columns.

    ``names`` renames ``data``'s columns first. Only the columns that are kept
    are taken, so replaced ones are never copied.
    """
    names = list(data.columns) if names is None else names
    kept = [position for position, name in enumerate(names) if name not in new_columns]
    if isinstance(data, pd.DataFrame):
        taken = data.iloc[:, kept].take(source)
        columns: Dict[str, Any] = {}
        for position, name in enumerate(names):
            columns[name] = new_columns[name] if name in new_columns else taken.iloc[:, kept.index(position)]
        for name, values in new_columns.items():
            columns.setdefault(name, values)
        return pd.DataFrame(columns, index=taken.index, copy=False)
    import polars as pl

    taken = data.select(pl.nth(kept).gather(source))
    series = [
        pl.Series(name, new_columns[name]) if name in new_columns else taken.to_series(kept.index(position)).alias(name)
        for position, name in enumerate(names)
    ]
    series += [pl.Series(name, values) for name, values in new_columns.items() if name not in names]
    return pl.DataFrame(series)
