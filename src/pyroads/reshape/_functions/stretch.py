from typing import Any, Optional, Union, Literal

import numpy as np
import pandas as pd

from .as_metres import as_metres
from ._rows import assemble, rows_with_two_values
from pyroads import _threads
from pyroads._backend import native
from pyroads._dataframe import _to_pandas, supports_pandas_and_polars
from pyroads.segmenter._util import _native_frames as frames


def stretch(
		data: Any,
		start: Optional[str] = None,
		end: Optional[str] = None,
		start_true: Optional[str] = None,
		end_true: Optional[str] = None,
		segment_size: Union[int, Literal["GCD"]] = 'GCD',
		sort: Optional[list[str]] = None,
		as_km: bool = True,
		keep_ranges: bool = False,
		n_jobs: Optional[int] = None,
	) -> Any:
	"""
	Replicates rows such that all observations have the same SLK length.

	One of the following combinations must be provided:

	* `start` and `end`
	* `start_true` and `end_true`
	* `start`, `end`, `start_true` and `end_true`

	## Parameters: 

		data (pd.DataFrame): Dataframe containing the data to be stretched.
		start (str): Column name of the `start SLK` of the segment in kilometres.
		end (str): Column name of the `end SLK` of the segment in kilometres.
		start_true (str): Column name of the `start true distance` of the segment in kilometres.
		end_true (str): Column name of the `end true distance` of the segment in kilometres.
		segment_size (int, 'GCD'): Number of metres per segment or Greatest Common Divisor.
		sort (list[str]): Columns to sort the dataframe by.
		as_km (bool): Return output will be in kilometres.
		keep_ranges (bool): Retains the slk_from and slk_to columns, but the values are repeated. Useful for regrouping into original intervals later.
		n_jobs (int): Native threads; see `pyroads.set_num_threads`.
	"""

	kind = frames.kind_of(data)
	mapping = {start: 'START_SLK', start_true: 'START_TRUE', end: 'END_SLK', end_true: 'END_TRUE'}
	renamed = [mapping.get(column, column) for column in frames.column_names(data)]
	original = dict(zip(reversed(renamed), reversed(frames.column_names(data))))
	starts = [col for col in ['START_SLK', 'START_TRUE'] if col in original]
	ends = [col for col in ['END_SLK', 'END_TRUE'] if col in original]
	names = [v for k, v in zip([start, start_true], ['SLK', 'true_SLK']) if k is not None]
	SLKs = starts + ends
	if (
		not starts
		or not len(starts) == len(ends) == len(names)
		or len(set(renamed)) != len(renamed)
		or not all(frames.is_numeric(data, original[slk]) for slk in SLKs)
	):
		return _stretch_by_pandas(data, start, end, start_true, end_true, segment_size, sort, as_km, keep_ranges)

	rows = rows_with_two_values(data)
	if isinstance(sort, list):
		missing = [name for name in sort if name not in original]
		if missing:
			raise KeyError(missing[0])
		keys = frames.select(data, [original[name] for name in sort])
		keys = (keys if kind == "pandas" else _to_pandas(keys)).reset_index(drop=True).set_axis(sort, axis=1)
		if rows is not None:
			keys = keys.iloc[rows]
		rows = keys.sort_values(sort).index.to_numpy(dtype=np.int64)

	table = frames.table(kind, frames.measure_columns(kind, data, [original[slk] for slk in SLKs]))
	size = None if segment_size == 'GCD' else float(segment_size)
	try:
		gcd, source, columns = native.stretch_frame(table, rows, size, _threads.resolve(n_jobs))
	except ValueError as error:
		if str(error) == "not finite":
			for slk in SLKs:
				column = data[original[slk]]
				column = column if kind == "pandas" else column.to_pandas()
				as_metres(column if rows is None else column.iloc[rows])
		raise
	if size is not None and size > gcd:
		print(f'`segment_size` is too large. Defaulting to the GCD, of {gcd}m.')

	new_columns: dict[str, Any] = {}
	for index, (start_slk, end_slk, name) in enumerate(zip(starts, ends, names)):
		new_starts, new_ends, source_starts = columns[3 * index: 3 * index + 3]
		new_columns[start_slk] = source_starts.astype(np.int64)
		new_columns[name] = new_starts / 1000 if as_km else new_starts
		new_columns[end_slk] = new_ends
	if keep_ranges and as_km:
		for slk in SLKs:
			new_columns[slk] = new_columns[slk] / 1000
	result = assemble(data, source, new_columns, renamed)
	if kind == "pandas":
		result = result.reset_index(drop=True)
	return result if keep_ranges else result.drop(SLKs, axis=1) if kind == "pandas" else result.drop(SLKs)


def _stretch_by_pandas(
		data: Any,
		start: Optional[str],
		end: Optional[str],
		start_true: Optional[str],
		end_true: Optional[str],
		segment_size: Union[int, Literal["GCD"]],
		sort: Optional[list[str]],
		as_km: bool,
		keep_ranges: bool,
	) -> Any:
	"""The pandas implementation, for inputs the native one does not take."""
	if not isinstance(data, pd.DataFrame):
		return _stretch_by_pandas_polars(data, start, end, start_true, end_true, segment_size, sort, as_km, keep_ranges)
	new_data = data.reset_index(drop=True)
	new_data = new_data.dropna(thresh=2)  # drop any row that does not contain at least two non-missing values.
	
	# rename columns for consistency of output
	new_data = new_data.rename(columns={start: 'START_SLK', start_true: 'START_TRUE', end: 'END_SLK', end_true: 'END_TRUE'})
	
	starts = [col for col in ['START_SLK', 'START_TRUE'] if col in new_data.columns]
	ends = [col for col in ['END_SLK', 'END_TRUE'] if col in new_data.columns]
	names = [v for k, v in zip([start, start_true], ['SLK', 'true_SLK']) if k is not None]
	SLKs = starts + ends
	
	if isinstance(sort, list):
		new_data = new_data.sort_values(sort)
	
	# Change SLK variables to 32 bit integers of metres to avoid the issue with calculations on floating numbers
	new_data[SLKs] = new_data[SLKs].apply(as_metres)
	
	lengths = (new_data[ends[0]] - new_data[starts[0]]).to_numpy()
	gcd = np.gcd.reduce(lengths)
	
	if segment_size == 'GCD':
		segment_length = float(gcd)
	else:
		segment_length = float(segment_size)

	if segment_length > gcd:
		segment_length = float(gcd)
		print(f'`segment_size` is too large. Defaulting to the GCD, of {gcd}m.')
	
	# Reshape data into size specified in 'obs_length'.
	primary_starts = new_data[starts[0]].to_numpy(dtype=np.float64)
	primary_ends = new_data[ends[0]].to_numpy(dtype=np.float64)
	source_indices, part_indices = native.fixed_segment_rows(
		np.ascontiguousarray(primary_starts),
		np.ascontiguousarray(primary_ends),
		segment_length,
	)
	source_indices = np.asarray(source_indices, dtype=np.int64)
	part_indices = np.asarray(part_indices, dtype=np.int64)
	new_data = new_data.iloc[source_indices].copy()
	is_last_part = np.r_[
		source_indices[1:] != source_indices[:-1],
		True,
	] if len(source_indices) else np.empty(0, dtype=bool)

	for start_slk, end_slk, name in zip(starts, ends, names):
		source_start = new_data[start_slk].to_numpy(dtype=np.float64)
		source_end = new_data[end_slk].to_numpy(dtype=np.float64)
		new_starts = source_start + part_indices * segment_length
		new_ends = new_starts + segment_length
		new_ends[is_last_part] = source_end[is_last_part]
		new_data[name] = new_starts / 1000 if as_km else new_starts
		new_data[end_slk] = new_ends
	
	new_data = new_data.reset_index(drop=True)
	
	# Drop the variables no longer required
	if keep_ranges:
		if as_km:
			for SLK in SLKs:
				new_data[SLK] = new_data[SLK] / 1000
	else:
		new_data = new_data.drop([SLK for SLK in SLKs], axis=1)
		new_data = new_data.reset_index(drop=True)
	
	return new_data


_stretch_by_pandas_polars = supports_pandas_and_polars(
	_stretch_by_pandas,
	computed=lambda arguments: [
		*(arguments[name] for name in ("start", "end", "start_true", "end_true")),
		"SLK", "true_SLK", "START_SLK", "END_SLK", "START_TRUE", "END_TRUE",
	],
)
