"""The original pandas implementation of ``on_slk_intervals``, kept as a test oracle.

It builds a dense overlap table per join group, so it is slow, but it is
simple enough to check by reading. Tests compare the native merge with it.
"""

from typing import Any, List, Tuple

import numpy as np
import pandas
import pandas as pd

from pyroads.merge import _validation as validation
from pyroads.merge.merge import Action, AggregationType


def tqdm(iterable, **kwargs):
    return iterable


def _normalize_group_key(values) -> tuple:
    """Return deterministic tuple keys for groupby outputs."""
    if isinstance(values, tuple):
        return values
    if isinstance(values, list):
        return tuple(values)
    return (values,)


def _keep_longest_tie_first(values: Any, overlaps: Any) -> Any:
    """Return the value with the largest total overlap, preferring first-seen ties."""

    codes, uniques = pd.factorize(values, sort=False)
    if len(uniques) == 0:
        return np.nan
    totals = np.bincount(
        codes,
        weights=np.asarray(overlaps, dtype=float),
        minlength=len(uniques),
    )
    return uniques[int(totals.argmax())]




def _validate_inputs(
    target: object,
    data: object,
    join_left: List[str],
    column_actions: List[Action],
    from_to: Tuple[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate common merge inputs and return DataFrame views."""
    if not isinstance(join_left, list):
        raise TypeError("`join_left` must be a list of column names.")

    target_df = validation.ensure_dataframe("target", target)
    data_df = validation.ensure_dataframe("data", data)

    validation.ensure_simple_index("target", target_df)
    validation.ensure_simple_index("data", data_df)
    validation.ensure_required_columns(target_df, data_df, join_left, from_to)

    slk_from, slk_to = from_to
    validation.ensure_nonzero_lengths("target", target_df, slk_from, slk_to)
    validation.ensure_nonzero_lengths("data", data_df, slk_from, slk_to)
    validation.ensure_output_columns_available(target_df.columns, column_actions)
    validation.ensure_aggregation_column_types(data_df, column_actions)

    return target_df, data_df



def on_slk_intervals_reference(
    target: pd.DataFrame,
    data: pd.DataFrame,
    join_left: List[str],
    column_actions: List[Action],
    from_to: Tuple[str, str],
    verbose: bool = False,
):
    slk_from, slk_to = from_to

    result_index: list[Any] = []
    result_rows: list[list[Any]] = []

    target, data = _validate_inputs(target, data, join_left, column_actions, from_to)

    # ReIndex data for faster O(N) lookup
    data = data.assign(data_id=data.index)
    data = data.set_index([*join_left, "data_id"])
    data = data.sort_index()

    # Group target data by Road Number and Carriageway
    try:
        target_groups = target.groupby(join_left)
    except KeyError:
        matching_columns = [col for col in join_left if col in target.columns]
        raise Exception(
            f"Parameter join_left={join_left} did not match"
            + (
                " any columns in the target DataFrame"
                if len(matching_columns) == 0
                else f" all columns in target DataFrame. Only matched columns {matching_columns}"
            )
        )

    # Main Loop
    # TODO: address pandas warning regarding groupers with length of 1; will not return a tuple. Annoying, why?
    for target_group_index, target_group in target_groups:
        try:
            data_matching_target_group = data.loc[target_group_index]
        except KeyError:
            # There was no data matching the target group. Skip adding output. output to these rows will be NaN for all columns.
            continue
        except TypeError as e:
            # The datatype of group_index is picky... sometimes it wants a tuple, sometimes it will accept a list
            # this appears to be a bug or inconsistency with pandas when using multi-index dataframes.
            print(f"Error: Could not group the following data by {target_group_index}:")
            print(f"type(group_index)  {type(target_group_index)}:")
            print("the data:")
            print(data)
            raise e

        # Iterate row by row through the target group
        for target_index, target_row in target_group.iterrows():
            # Select data with overlapping slk interval
            data_to_aggregate_for_target_group = data_matching_target_group[
                (data_matching_target_group[slk_from] < target_row[slk_to])
                & (data_matching_target_group[slk_to] > target_row[slk_from])
            ]  # .copy()
            # TODO: the copy function on the line above has a lot to do with the slowness of this algorithm
            #       because all columns are copied, not just the ones we are aggregating, for wide dataframes
            #       there is potentially a huge amount of memory allocated and deallocated that doesnt need to be.
            #       only needs to be copied so that the "overlap_len" column can be added. If we can avoid adding
            #       this column we might do a lot better.

            # if no data matches the target group then skip
            if data_to_aggregate_for_target_group.empty:
                continue

            # compute overlaps for each row of data
            overlap_min = np.maximum(
                data_to_aggregate_for_target_group[slk_from], target_row[slk_from]
            )
            overlap_max = np.minimum(
                data_to_aggregate_for_target_group[slk_to], target_row[slk_to]
            )

            # overlap_len = np.maximum(overlap_max - overlap_min, 0)  # np.maximum() is not needed due to filters above
            overlap_len = overlap_max - overlap_min

            # expect this to trigger warning about setting value on view?
            # does not seem to though
            # data_to_aggregate_for_target_group["overlap_len"] = overlap_len  # Remove this... there is no reason to attached overlap_len to the original dataframe

            # for each column of data that we keep, we must aggregate each field down to a single value
            # create a blank row to store the result of each column
            aggregated_result_row: list[Any] = []
            for column_action_index, column_action in enumerate(column_actions):
                column_len_to_aggregate: Any = data_to_aggregate_for_target_group.loc[
                    :, [column_action.column_name]
                ].assign(
                    overlap_len=overlap_len
                )  # assign is done here so that NaN data can be dropped at the same time as the overlap lengths. Later we also benefit from the combination by being able to concurrently sort both columns.
                column_len_to_aggregate = column_len_to_aggregate[
                    ~column_len_to_aggregate.iloc[:, 0].isna()
                    & (column_len_to_aggregate["overlap_len"] > 0)
                ]

                if column_len_to_aggregate.empty:
                    # Infill with np.nan or we will lose our column position.
                    aggregated_result_row.append(np.nan)
                    continue

                column_to_aggregate: pandas.Series = column_len_to_aggregate.iloc[:, 0]
                column_to_aggregate_overlap_len: pandas.Series = (
                    column_len_to_aggregate.iloc[:, 1]
                )

                if column_action.aggregation.type == AggregationType.Average:
                    aggregated_result_row.append(column_to_aggregate.mean())

                elif column_action.aggregation.type == AggregationType.First:
                    aggregated_result_row.append(column_to_aggregate.iloc[0])

                elif (
                    column_action.aggregation.type
                    == AggregationType.LengthWeightedAverage
                ):
                    total_overlap_length = column_to_aggregate_overlap_len.sum()
                    aggregated_result_row.append(
                        (column_to_aggregate * column_to_aggregate_overlap_len).sum()
                        / total_overlap_length
                    )

                elif column_action.aggregation.type == AggregationType.KeepLongest:
                    aggregated_result_row.append(
                        _keep_longest_tie_first(
                            column_to_aggregate,
                            column_to_aggregate_overlap_len,
                        )
                    )

                elif (
                    column_action.aggregation.type
                    == AggregationType.LengthWeightedPercentile
                ):
                    column_len_to_aggregate = column_len_to_aggregate.sort_values(
                        by=column_action.column_name, ascending=True
                    )

                    column_to_aggregate = column_len_to_aggregate.iloc[
                        :, 0
                    ]  # TODO: Why is this repeated?
                    column_to_aggregate_overlap_len = column_len_to_aggregate.iloc[
                        :, 1
                    ]  # TODO: Why is this repeated?

                    rolling_mean: Any = column_to_aggregate_overlap_len.rolling(2).mean()
                    x_coords: Any = rolling_mean.fillna(0).cumsum()
                    total = float(x_coords.iloc[-1])
                    if total <= 0:
                        aggregated_result_row.append(column_to_aggregate.iloc[-1])
                        continue
                    x_coords /= total
                    percentile = column_action.aggregation.percentile
                    if percentile is None:
                        raise ValueError(
                            "LengthWeightedPercentile requires a numeric percentile."
                        )
                    result = np.interp(
                        float(percentile), x_coords.to_numpy(), column_to_aggregate
                    )
                    aggregated_result_row.append(result)

                elif (
                    column_action.aggregation.type
                    == AggregationType.SumProportionOfData
                ):
                    data_to_aggregate_for_target_group_slk_length = (
                        data_to_aggregate_for_target_group[slk_to]
                        - data_to_aggregate_for_target_group[slk_from]
                    )
                    aggregated_result_row.append(
                        (
                            column_to_aggregate
                            * column_to_aggregate_overlap_len
                            / data_to_aggregate_for_target_group_slk_length
                        ).sum()
                    )

                elif (
                    column_action.aggregation.type
                    == AggregationType.SumProportionOfTarget
                ):
                    # data_to_aggregate_for_target_group_slk_length = data_to_aggregate_for_target_group[slk_to]-data_to_aggregate_for_target_group[slk_from]
                    target_length = target_row[slk_to] - target_row[slk_from]
                    aggregated_result_row.append(
                        (column_to_aggregate * column_to_aggregate_overlap_len).sum()
                        / target_length
                    )

                elif column_action.aggregation.type == AggregationType.Sum:
                    aggregated_result_row.append(column_to_aggregate.sum())

                elif column_action.aggregation.type == AggregationType.IndexOfMax:
                    aggregated_result_row.append(column_to_aggregate.idxmax())

                elif column_action.aggregation.type == AggregationType.IndexOfMin:
                    aggregated_result_row.append(column_to_aggregate.idxmin())

                elif column_action.aggregation.type == AggregationType.Max:
                    aggregated_result_row.append(column_to_aggregate.max())

                elif column_action.aggregation.type == AggregationType.Min:
                    aggregated_result_row.append(column_to_aggregate.min())

            result_index.append(target_index)
            result_rows.append(aggregated_result_row)

    result = target.join(
        pd.DataFrame(
            result_rows,
            columns=pd.Index([x.rename for x in column_actions]),
            index=pd.Index(result_index),
        )
    )
    if len(result.index) != len(target.index):
        raise Exception(
            "Oh no... the merge algorithim has somehow created addtional rows :O. This is a rare bug that I think is fixed now, but if you do see this message please contact the author."
        )
    return result


