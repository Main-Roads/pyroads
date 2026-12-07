import os
import warnings
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from deprecated import deprecated

import pandas as pd

PerformanceMetrics = Dict[str, float]
PerformanceCallback = Callable[[str, PerformanceMetrics], None]

_performance_logger: Optional[PerformanceCallback] = None


def configure_performance_logger(callback: Optional[PerformanceCallback]) -> None:
    """Register a callback to receive merge performance metrics.

    Pass ``None`` to disable logging. The callback receives an event label and a
    dictionary containing numeric metrics captured for the completed merge.
    """

    global _performance_logger
    _performance_logger = callback


def _emit_performance_event(event: str, **metrics: float) -> None:
    if _performance_logger is not None:
        _performance_logger(
            event, {key: float(value) for key, value in metrics.items()}
        )


def _configure_default_performance_logger_from_env() -> None:
    mode = os.getenv("MERGE_SEGMENTS_PERF_LOG")
    if mode and mode.lower() == "stdout":

        def _stdout_logger(event: str, log_metrics: PerformanceMetrics) -> None:
            ordered = ", ".join(
                f"{key}={value:.6f}" for key, value in sorted(log_metrics.items())
            )
            print(f"[pyroads.merge][perf] {event}: {ordered}")

        configure_performance_logger(_stdout_logger)



class AggregationType(Enum):
    KeepLongest = 2
    Average = 3
    LengthWeightedAverage = 4
    LengthWeightedPercentile = 5
    First = 6
    SumProportionOfData = 7
    SumProportionOfTarget = 8
    Sum = 9
    IndexOfMax = 10
    IndexOfMin = 11
    Min = 12
    Max = 13


class Aggregation:
    def __init__(
        self, aggregation_type: AggregationType, percentile: Optional[float] = None
    ):
        """Don't initialise this class directly, please use one of the static factory functions"""
        self.type: AggregationType = aggregation_type
        self.percentile: Optional[float] = percentile
        pass

    @staticmethod
    def First():
        return Aggregation(AggregationType.First)

    @staticmethod
    def KeepLongest():
        return Aggregation(AggregationType.KeepLongest)

    @staticmethod
    def LengthWeightedAverage():
        return Aggregation(AggregationType.LengthWeightedAverage)

    @staticmethod
    def Average():
        """
        The average non-blank overlapping value. If all overlapping values are blank, keep blank.
        """
        return Aggregation(AggregationType.Average)

    @staticmethod
    def LengthWeightedPercentile(percentile: float):
        """
        The length weighted percentile of overlapping values.
        This is similar to a normal percentile calculation, but the length of the overlapping segment is taken into account.

        There is a complicated sort-by-Value, followed by an interpolation step.
        In the following diagram the `▴` shows the value of the 75th percentile.
        The `▴` is at 75% of the total length (chainage/SLK length) of all overlapping values
        (not including the length of half the first segment and half the last segment)
        and is interpolated between center-point values (`○`) of the last two segments:

        ```text
              |                          _○_
              |                         |   |
              |                      ▴  |   |   <---- 75th percentile value
        Value |              _____○_____|   |
              |        __○__|           |   |
              |       |     |           |   |
              |  __○__|     |           |   |
              | |     |     |           |   |
                   |<-----SLK Length----->|
                   0%                ↑   100%
                                     │
              75th percentile ───────┘
        ```
        """
        if percentile > 1.0 or percentile < 0.0:
            raise ValueError(
                f"Percentile out of range. Must be greater than 0.0 and less than 1.0. Got {percentile}."
                + (" Do you need to divide by 100?" if percentile > 1.0 else "")
            )
        return Aggregation(
            AggregationType.LengthWeightedPercentile, percentile=percentile
        )

    @staticmethod
    @deprecated(
        version="0.4.3",
        reason="Aggregation type is renamed; Please use `Aggregation.SumProportionOfData()` for equivalent behaviour.",
    )
    def ProportionalSum():
        """
        DEPRECATED: Please use `merge.Aggregation.SumProportionOfData()` for equivalent behaviour. `ProportionalSum()` will be removed in the future.

        The sum of all overlapping `data` segments,
        where the value of each overlapping segment is multiplied by
        the length of the overlap divided by the length of the `data` segment.
        This is the same behaviour as the old VBA macro.
        See also `SumProportionOfTarget()`
        """
        return Aggregation(AggregationType.SumProportionOfData)

    @staticmethod
    def SumProportionOfTarget():
        """
        The sum of all overlapping `data` segments,
        where the value of each overlapping segment is multiplied by
        the length of the overlap divided by the length of the `target` segment.

        This aggregation method is suitable when aggregating columns measured in
        `Units per Kilometre` or `% of length`. The aggregated value will have the same unit.
        The assumption is that the % of length is spread evenly across the whole data segment.
        (This aggregation was created to deal with the cracking dataset which is given in 10 metre segments with a % cracked.
        Note that a better aggregation should be used if there is concern regarding the relative width between the `data` and `target` segments)

        The result below is calculated as `result = (20%*10 + 40%*5)/40 = 10%`

        ```text
        data   :   |-- len=20---value=20% --|                 |----------------------- len=50 --- value=40% ----------------|
        target :              |------------- len=40 ------------------|
        overlap:              |--- len=10 --|                 |-len=5-|
        result :              |------------ value=10% ----------------|
        ```

        See also `SumProportionOfData()`
        """
        return Aggregation(AggregationType.SumProportionOfTarget)

    @staticmethod
    def SumProportionOfData():
        """
        The sum of all overlapping `data` segments,
        where the value of each overlapping segment is multiplied by
        the length of the overlap divided by the length of the `data` segment.
        This is the same behaviour as the old VBA macro.
        See also `SumProportionOfTarget()`
        """
        return Aggregation(AggregationType.SumProportionOfData)

    @staticmethod
    def Sum():
        """This is the sum of values touching the target. Even if only part of the value is overlapping the target segment, the entire data value will be added to the sum"""
        return Aggregation(AggregationType.Sum)

    @staticmethod
    def IndexOfMax():
        """The index (or row label) of the `data` DataFrame, of the maximum overlapping segment"""
        return Aggregation(AggregationType.IndexOfMax)

    @staticmethod
    def IndexOfMin():
        """The index (or row label) of the `data` DataFrame, of the minimum overlapping segment"""
        return Aggregation(AggregationType.IndexOfMin)

    @staticmethod
    def Max():
        """Value of the maximum overlapping segment"""
        return Aggregation(AggregationType.Max)

    @staticmethod
    def Min():
        """Value of the minimum overlapping segment"""
        return Aggregation(AggregationType.Min)


class Action:
    def __init__(
        self, column_name: str, aggregation: Aggregation, rename: Optional[str] = None
    ):
        self.column_name: str = column_name
        self.rename = rename if rename is not None else self.column_name
        self.aggregation: Aggregation = aggregation


def on_slk_intervals(
    target: Any,
    data: Any,
    join_left: List[str],
    column_actions: List[Action],
    from_to: Tuple[str, str],
    legacy: Optional[bool] = None,
    verbose: bool = False,
    n_jobs: Optional[int] = None,
) -> Any:
    """Merge and aggregate interval data onto target segments.

    Every join group is merged in one native call that releases the GIL and
    runs groups in parallel. ``target`` and ``data`` must both be pandas
    DataFrames or both be Polars DataFrames; the result has the same type.

    Args:
        target: DataFrame containing the segments onto which data will be merged.
        data: DataFrame providing the measurements to aggregate.
        join_left: Ordered list of column names that define grouping keys. Rows
            whose key contains a missing value are not matched.
        column_actions: Sequence of Action instances describing aggregations.
        from_to: Tuple containing the start and end column names for intervals
            (half-open: start inclusive, end exclusive).
        legacy: Deprecated and ignored; passing it warns. The legacy dense
            implementation was removed in pyroads 0.10, and both values use the
            native merge. The argument will be removed in pyroads 1.0.
        verbose: If True, prints diagnostic messages.
        n_jobs: Number of native worker threads. Defaults to the global pool,
            sized by ``RAYON_NUM_THREADS`` or the number of CPUs.

    Returns:
        A new DataFrame with the same rows as target plus aggregated columns.

    Examples:
        >>> result = on_slk_intervals(target, data, ["road"], actions, ("from", "to"))
        >>> result = on_slk_intervals(target, data, ["road"], actions, ("from", "to"), n_jobs=4)
    """
    if legacy is not None:
        warnings.warn(
            "`legacy` is deprecated and has no effect: pyroads 0.10 always uses the native merge. "
            "Omit the argument; it will be removed in pyroads 1.0.",
            DeprecationWarning,
            stacklevel=2,
        )
    if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1):
        raise ValueError("`n_jobs` must be a positive integer.")

    if _detect_dataframe_backend(target, data) == "polars":
        from ._polars_merge import merge_polars

        return merge_polars(
            target=cast(Any, target),
            data=cast(Any, data),
            join_left=join_left,
            column_actions=column_actions,
            from_to=from_to,
            verbose=verbose,
            n_jobs=n_jobs,
        )

    from ._pandas_merge import merge_pandas

    return merge_pandas(
        target=target,
        data=data,
        join_left=join_left,
        column_actions=column_actions,
        from_to=from_to,
        verbose=verbose,
        n_jobs=n_jobs,
    )


def _detect_dataframe_backend(target: object, data: object) -> str:
    """Detect whether inputs are pandas or Polars DataFrames.

    Returns "pandas" or "polars". Raises ``TypeError`` if `target`
    and `data` belong to different backends.
    """

    def _backend_of(frame: object) -> Optional[str]:
        if isinstance(frame, pd.DataFrame):
            return "pandas"
        try:
            import polars as pl

            if isinstance(frame, (pl.DataFrame, pl.LazyFrame)):
                return "polars"
        except ImportError:
            pass
        return None

    target_backend = _backend_of(target)
    data_backend = _backend_of(data)

    if target_backend is None or data_backend is None:
        # Fall through to pandas validation, which will raise a clear,
        # consistent InvalidDataFrameError for unsupported types.
        return "pandas"

    if target_backend != data_backend:
        raise TypeError(
            "`target` and `data` must be the same DataFrame type. Got "
            f"target={target_backend!r} ({type(target)}) and "
            f"data={data_backend!r} ({type(data)})."
        )

    return target_backend



_configure_default_performance_logger_from_env()
