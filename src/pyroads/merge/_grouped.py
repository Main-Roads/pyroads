"""Factorizing and decoding category columns the native encoder cannot read."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd


def factorize(values: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Return int64 codes (-1 for missing) and the matching unique values."""
    if isinstance(values, list):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        values = array
    codes, uniques = pd.factorize(values, sort=False, use_na_sentinel=True)
    return codes.astype(np.int64, copy=False), np.asarray(uniques, dtype=object)


def polars_factorize(series: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Polars equivalent of :func:`factorize`."""
    import polars as pl

    if series.dtype != pl.String:
        return factorize(series.to_list())
    uniques = series.drop_nulls().unique(maintain_order=True)
    codes = series.replace_strict(
        uniques, np.arange(len(uniques)), default=-1, return_dtype=pl.Int64
    ).to_numpy()
    return codes.astype(np.int64, copy=False), np.asarray(uniques.to_list(), dtype=object)


def decode(codes: np.ndarray, uniques: np.ndarray) -> np.ndarray:
    """Map codes back to their values, with ``None`` for -1."""
    result = np.full(len(codes), None, dtype=object)
    valid = codes >= 0
    result[valid] = uniques[codes[valid]]
    return result
