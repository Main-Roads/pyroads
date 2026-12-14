"""Null for "nothing to reduce" in Polars summaries.

pandas sees a null and a NaN alike, so the Polars edge carries, for each
summarised column, an indicator of its non-null values through the pandas
pipeline (under a name no user column has). After the summary, a reducer
whose group had no valid operand gives null; ``size`` and ``count`` keep
their values and ``sum`` keeps pandas' 0.0. A callback marks its result
missing by returning ``None`` or ``pd.NA``.
"""

from __future__ import annotations

import functools
import uuid
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np
import pandas as pd

KEEP_VALUE = {"size", "count", "nunique", "sum"}
_MASK_PREFIX = f"__pyroads_null_{uuid.uuid4().hex}_"


def hidden_name(tag: str) -> str:
    # No "lag" or "lead" in the name: get_segments drops such columns.
    return f"__pyroads_{tag}_{uuid.uuid4().hex}"


def add_indicators(frame: Any, columns: List[str]) -> tuple[Any, Dict[str, str]]:
    """Count usable operands, excluding both nulls and skipped floating NaNs."""
    import polars as pl

    validity = {column: hidden_name("valid") for column in columns if column in frame.columns}
    schema = frame.schema
    indicators = []
    for column, name in validity.items():
        valid = pl.col(column).is_not_null()
        if schema[column].is_float():
            valid &= pl.col(column).is_not_nan()
        indicators.append(valid.cast(pl.Float64).alias(name))
    frame = frame.with_columns(indicators)
    return frame, validity


class Summary:
    """The summary settings and bookkeeping for one pandas ``groupby().agg``."""

    def __init__(self, summarise: Dict[str, Any], validity: Dict[str, str]):
        self.validity = validity
        self.position = hidden_name("row")
        self.missing_rows: Dict[Callable, Set[Any]] = {}
        self.summarise = {column: self._wrap(column, spec) for column, spec in summarise.items()}

    def _wrap(self, column: str, spec: Any) -> Any:
        if column not in self.validity:
            return spec
        if isinstance(spec, list):
            return [self._wrap_one(item) for item in spec]
        return self._wrap_one(spec)

    def _wrap_one(self, function: Any) -> Any:
        if not callable(function):
            return function

        @functools.wraps(function)
        def wrapped(values: pd.Series) -> Any:
            result = function(values)
            if result is None or result is pd.NA:
                self.missing_rows[wrapped].add(values.index[0])
                return np.nan
            return result

        self.missing_rows[wrapped] = set()
        return wrapped

    def aggregations(self) -> Dict[str, Any]:
        """Extra aggregations: valid-operand counts and each group's first row."""
        extra: Dict[str, Any] = {name: "sum" for name in self.validity.values()}
        extra[self.position] = "first"
        return extra

    def take_masks(self, result: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """Drop the extra aggregations from ``result`` (MultiIndex columns) and
        return, for each summary column that can be missing, where it is."""
        first_rows = result[(self.position, "first")]
        masks: Dict[str, np.ndarray] = {}
        for column, name in self.validity.items():
            specs = self.summarise[column]
            specs = specs if isinstance(specs, list) else [specs]
            labels = [label for label in result.columns if label[0] == column]
            valid_count = result[(name, "sum")].to_numpy()
            for label, spec in zip(labels, specs):
                if isinstance(spec, str):
                    if spec in KEEP_VALUE:
                        continue
                    invalid = valid_count == 0
                else:
                    invalid = first_rows.isin(list(self.missing_rows[spec])).to_numpy()
                masks["_".join(label)] = invalid
        return result.drop(columns=[*self.validity.values(), self.position], level=0), masks


def mask_column(target: str) -> str:
    return _MASK_PREFIX + target


def mask_targets(frame: Any) -> Dict[str, str]:
    return {column: column[len(_MASK_PREFIX):] for column in frame.columns if str(column).startswith(_MASK_PREFIX)}


def polars_result(frame: Any) -> Any:
    """Apply native summary masks without converting the source or result to pandas."""
    import polars as pl

    targets = mask_targets(frame)
    if not targets:
        return frame
    return frame.with_columns(
        pl.when(pl.col(mask)).then(None).otherwise(pl.col(target)).alias(target)
        for mask, target in targets.items()
    ).drop(list(targets))


def finish(result: pd.DataFrame, inputs: List[Any], rename: Optional[Callable[[str], str]] = None) -> Any:
    """Convert a pandas result with mask columns to Polars, applying the masks.

    Columns carried over from a Polars input that held no NaN get null back
    where pandas gave NaN, as for the other functions.
    """
    import polars as pl

    from pyroads._dataframe import _nan_to_null, _to_polars

    targets = mask_targets(result)
    masks = {target if rename is None else rename(target): result[column].to_numpy(dtype=bool) for column, target in targets.items()}
    converted = _to_polars(result.drop(columns=list(targets)), pl)
    converted = _nan_to_null(converted, inputs, set(), set(masks), pl)
    return converted.with_columns(
        pl.when(pl.Series(mask)).then(None).otherwise(pl.col(target)).alias(target)
        for target, mask in masks.items()
        if mask.any() and target in converted.columns
    )
