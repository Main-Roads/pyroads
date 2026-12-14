from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from .stretch import stretch
from .as_metres import as_metres
from . import _validity
from ._rows import rows_with_two_values
from pyroads import _threads
from pyroads._backend import native
from pyroads.segmenter._util import _native_frames as frames

def get_segments(
	data: Any, 
	id_vars: Union[str, list],
	SLK: Optional[str] = None, 
	true_SLK: Optional[str] = None, 
	start: Optional[str] = None, 
	end: Optional[str] = None, 
	start_true: Optional[str] = None, 
	end_true: Optional[str] = None, 
	split_at: Union[str, list, bool] = False, 
	summarise: Union[dict, bool] = True, 
	segment_size: Optional[int] = None,
	*,
	n_jobs: Optional[int] = None,
	_validity_columns: Optional[Dict[str, str]] = None,
	) -> Any:

	"""
	Aggregates observations into segments grouped by categorical variables.
	Optionally, the output can simply return IDs for future aggregation.

	One of the following combinations must be provided:

	* `SLK`
	* `true_SLK`
	* `SLK` and `true_SLK`
	* `start` and `end`
	* `start_true` and `end_true`
	* `start`, `end`, `start_true` and `end_true`

	Parameters:
	-----------
	data (DataFrame):  Dataframe containing the data to be reshaped
	id_vars (label or list of labels)  :		   Column(s) to use as identifier variables for the linear reference points.
	SLK (label):               Column name of the linear reference point.
	true_SLK (label):          Column name of the linear reference point, in true distance.
	start (label):       Column name of the start of the segment.
	end (label):         Column name of the end of the segment.
	start_true (label):  Column name of the start of the segment, in true distance.
	end_true (label):    Column name of the end of the segment, in true distance.
	n_jobs (int):        Native threads for this call; see `pyroads.set_num_threads`.
	split_at (label, list of labels, or bool): Variable(s) other than the `id_vars` by which to split segments where there is discontinuity. If true, all non-reference point labels will be used. If false, splits are only done at discontinuities in `id_vars` and gaps/overlaps in the linear references.	
	summarise (dict or bool):
	Returns:
		(DataFrame) new dataframe with containing all input columns segmented by and summarised on.
	
	Examples
	--------

	>>> df = pd.DataFrame({'ROAD': ['H001', 'H001', 'H001', 'H001', 'H001', 'H001'], 'CWAY': ['S', 'S', 'S', 'S', 'L', 'L'],
	'START_SLK': [12.2, 12.25, 12.3, 12.6, 0, 0.4], 
	'END_SLK': [12.25, 12.3, 12.6, 13, 0.4, 0.86],
	'ROUGHNESS': [0.2, 0.6, 0.7, 0.5, 2, 3],
	'CAT': ['a', 'b', 'b', 'c', 'f', 'f'],
	'SURF_TYPE': ['Asphalt', 'Asphalt', 'Seal', 'Seal', 'Seal', 'Seal']})
	>>> df
	    ROAD  CWAY START_SLK  END_SLK  SURF_TYPE
	0   H001    S   12.2      12.25    Asphalt
	1   H001    S   12.25     12.3     Asphalt
	2   H001    S   12.3      12.6     Seal
	3   H001    S   12.6      13       Seal
	4   H001    L   0         0.4      Seal
	5   H001    L   0.4       0.86     Seal
			
	Get segments for `id_vars` `ROAD` and `CWAY` only.
	>>> get_segments(df, id_vars = ['ROAD', 'CWAY'], start = 'START_SLK', end = 'END_SLK')
	    ROAD  CWAY  START_SLK  END_SLK
	0   H001   L    0.0        0.86
	1   H001   S    12.2       13

	Get segments for `id_vars` `ROAD` and `CWAY` split at changes in `SURF_TYPE`.
	>>> get_segments(df, id_vars = ['ROAD', 'CWAY'], start = 'START_SLK', end = 'END_SLK')
	    ROAD  CWAY  START_SLK  END_SLK SURF_TYPE
	0   H001   L      0.0       0.86    Sealf
	1   H001   S      12.2      12.3    Asphalt
	2   H001   S      12.3      13      Seal

	Split at changes in `SURF_TYPE`, and summarise `ROUGHNESS` and `CAT`, by mean and most common values respectively.
	>>> from pyroads.calc import most_common
	>>> reshape.get_segments(df, id_vars = ['ROAD', 'CWAY'], start = 'START_SLK', end = 'END_SLK', summarise= {'ROUGHNESS': 'mean', 'CAT': most_common}, id = True)	    
	    ROAD  CWAY  START_SLK  END_SLK  SURF_TYPE  ROUGHNESS_mean  CAT_most_common
	0   H001   L     0.0	   0.86      Seal       2.534884         f
	1   H001   S     12.2	   12.3      Seal       0.400000         a
	2   H001   S     12.3	   13        Seal       0.585714         c
	"""
	n_threads = _threads.resolve(n_jobs)
	new_data = data

	#If using point parameters, make sure they are in metres
	if bool(SLK or true_SLK):
		new_data = data.copy()
		if not isinstance(segment_size, int):
			raise ValueError("`segment_size` must be provided when using pre-stretched data")
		else:
			if true_SLK is not None:
				if not (new_data[true_SLK].dtype != int or new_data[true_SLK].dtype != np.int64): 
					new_data.loc[:, true_SLK] = as_metres(new_data.loc[:, true_SLK])
			if SLK is not None:
				if not (new_data[SLK].dtype != int or new_data[SLK].dtype != np.int64): 
					new_data.loc[:, SLK] = as_metres(new_data.loc[:, SLK])	
	# Otherwise stretch into equal length segments
	else:
		starts = [col for col in [start, start_true] if col in new_data.columns]
		ends = [col for col in [end, end_true] if col in new_data.columns]
		lengths = as_metres(new_data[ends[0]]) - as_metres(new_data[starts[0]])
		segment_size = int(np.gcd.reduce(lengths))
		if summarise is True or _reducible(data, summarise):
			result = _run_summary(
				data, id_vars, split_at, start, end, start_true, end_true, segment_size, summarise, _validity_columns, n_threads
			)
			if result is not None:
				return result
		new_data = stretch(data, start=start, end=end, start_true=start_true, end_true=end_true, segment_size = segment_size, as_km=False, n_jobs=n_jobs)
		if bool(start):
			SLK = 'SLK'
		if bool(start_true):
			true_SLK = 'true_SLK'
	
	# Detect whether operating on SLK, True SLK, or both.
	SLKs = [slk for slk in [true_SLK, SLK] if slk is not None]
				
	#allow id_vars and split_at to have only one value
	if isinstance(split_at, str):
		split_at = [split_at]
	if isinstance(id_vars, str):
		id_vars = [id_vars]

	#Remove all rows where the SLK and/or id variables are missing
	new_data = new_data.dropna(subset = SLKs + id_vars)

	# split_at - the variables for which to ensure are not broken between segments
	if bool(split_at):
		# If split_at is True, group by all columns other than the `id_vars` (ID variables)
		if split_at is True:
			split_at = [col for col in new_data.columns if col not in id_vars + SLKs]
			if isinstance(summarise, dict):
				split_at = [col for col in new_data.columns if col not in id_vars + SLKs + list(summarise.keys())]
			if _validity_columns:
				split_at = [col for col in split_at if col not in _validity_columns.values()]
			if summarise is False:
				masks = _validity.mask_targets(new_data)
				split_at = [col for col in split_at if col not in masks]
	# If split_at is False, the variable is an empty list
	else:
		split_at = []
	
	# Sort by all id_vars, then SLK, then split_at if declared
	new_data = new_data.drop_duplicates(subset = id_vars + SLKs + split_at)
	new_data = new_data.sort_values(id_vars + SLKs + split_at, na_position="first").reset_index(drop=True)
	
	#Check for Points of Equation
	#If both SLK and true SLK are declared, create a column equal to the difference between the two and check for changes in the variable
	if bool(true_SLK and SLK):
		new_data['slk_diff'] = new_data[true_SLK] - new_data[SLK]
		new_data.insert(0, "groupkey", _groups(new_data, split_at + id_vars + ['slk_diff'])[0].ngroup())
	else:
		new_data.insert(0, "groupkey", _groups(new_data, split_at + id_vars)[0].ngroup())
	
	# Create lag and lead columns for SLK, true SLK, and the split_at key to check whether a new group has started
	for var in SLKs:
		new_data['lead_' + var] = new_data[var].shift(-1, fill_value=0)
		new_data['lag_' + var] = new_data[var].shift(1, fill_value=0)
	new_data['lead_groupkey'] = new_data['groupkey'].shift(-1, fill_value=0)
	new_data['lag_groupkey'] = new_data['groupkey'].shift(1, fill_value=max(new_data['groupkey']))
	# Create columns based on whether they represent the start or end of a section.
	starts, ends = {}, {}
	
	for var in SLKs:
		# if the lagged SLKs are not one observation length less than the actual or the lagged group-key is different.
		starts[var] = np.where(
			(new_data['lag_' + var] == (new_data[var] - segment_size)) & 
			(new_data['lag_groupkey'] == new_data['groupkey']),
			False, True)  
		# if the lead SLKs are not one observation length more than the actual or the lead group-key is different.
		ends[var] = np.where(
			(new_data['lead_' + var] == (new_data[var] + segment_size)) & 
			(new_data['lead_groupkey'] == new_data['groupkey']), 
			False, True)
			
	new_data.loc[:, 'start_bool'] = np.prod([i for i in starts.values()], axis=0, dtype=bool)
	new_data.loc[:, 'end_bool'] = np.prod([i for i in ends.values()], axis=0, dtype=bool)
	
	new_data['segment_id'] = new_data.groupby('groupkey')['start_bool'].cumsum()
	new_data['segment_id'] = new_data.groupby(['groupkey', 'segment_id']).ngroup()
	
	new_data = new_data.drop(['start_bool', 'end_bool', 'groupkey'] + [col for col in new_data.columns if 'lag' in col or 'lead' in col], axis=1)
	
	return _summarised(new_data, SLKs, id_vars, split_at, summarise, segment_size, _validity_columns)


def _groups(data: Any, keys: List[str]) -> tuple[Any, List[int]]:
	"""Group by `keys`, with missing values as groups of their own that sort first.

	Earlier versions filled missing split values with -1, which fails for text
	and categorical columns and merged them with real -1s; it also put them
	first, which a "has a value" key before each such column keeps. Returns the
	groups and the positions of those extra index levels.
	"""
	by: List[Any] = []
	extra: List[int] = []
	for key in keys:
		column = data[key]
		missing = column.isna()
		if missing.any():
			extra.append(len(by))
			by.append(pd.Series(~missing.to_numpy(), index=data.index, name=f"__has_{len(by)}"))
		by.append(key)
	return data.groupby(by, dropna=False, observed=True), extra


def _summarised(
	new_data: Any,
	SLKs: List[str],
	id_vars: List[str],
	split_at: List[str],
	summarise: Any,
	segment_size: Any,
	_validity_columns: Optional[Dict[str, str]],
) -> Any:
	"""Summarise rows labelled with `segment_id` (one per stretched cell) into segments."""
	#Summarise the data by `segment_id`
	#By default, summarise the SLK into min and max columns, representing Start and End SLK respectively
	if bool(summarise):
		agg_dict = {SLK: [min, max] for SLK in SLKs}
		summary = None
		# If an aggregation dictionary is provided to `summarise`, add the methods to the SLK method detailed in the previous step
		if isinstance(summarise, dict):
			if _validity_columns:
				# Polars input: also count the valid operands of each group.
				summary = _validity.Summary(summarise, _validity_columns)
				new_data[summary.position] = np.arange(len(new_data))
				agg_dict.update(summary.summarise)
				agg_dict.update(summary.aggregations())
			else:
				agg_dict.update(summarise)
		groups, extra_levels = _groups(new_data, ['segment_id'] + id_vars + split_at)
		new_data = groups.agg(agg_dict)
		if extra_levels:
			new_data = new_data.droplevel(extra_levels)
		masks = {}
		if summary is not None:
			new_data, masks = summary.take_masks(new_data)
		new_data.columns = ["_".join(x) for x in new_data.columns]
		for target, invalid in masks.items():
			new_data[_validity.mask_column(target)] = invalid
		new_data = new_data.rename(columns={'SLK_min': 'START_SLK', 'SLK_max': 'END_SLK', 'true_SLK_min': 'START_TRUE', 'true_SLK_max': 'END_TRUE'})  # pyright: ignore[reportCallIssue]
		start_cols = [col for col in ['START_SLK', 'START_TRUE'] if col in new_data.columns]
		end_cols = [col for col in ['END_SLK', 'END_TRUE'] if col in new_data.columns]
	else:
		# Without a summary, return every row with the id of its segment.
		start_cols, end_cols = [slk for slk in ['SLK', 'true_SLK'] if slk in SLKs], []
	slks = start_cols + end_cols
	
	# Increment slk_ends by the observation length
	for col in end_cols:
		new_data[col] = new_data[col] + segment_size
	
	# Turn into km
	new_data.loc[:, slks] = new_data[slks]/1000
	
	if bool(summarise):
		# Add the groupbys back to the columns
		new_data = new_data.reset_index('segment_id', drop=True)
		new_data = new_data.reset_index()
	
	# Missing split values come back as NaN, as they always have.
	for column in split_at:
		if new_data[column].dtype == object:
			new_data[column] = new_data[column].where(new_data[column].notna(), np.nan)
	new_data = new_data.sort_values(id_vars + start_cols + end_cols)

	#sort columns
	new_data = new_data[id_vars + slks + split_at + [col for col in new_data.columns if col not in id_vars + slks + split_at]]

	new_data = new_data.reset_index(drop=True)
	
	return new_data


_HELPER_COLUMNS = {
	"SLK", "true_SLK", "START_SLK", "END_SLK", "START_TRUE", "END_TRUE", "segment_id", "groupkey", "slk_diff",
	"start_bool", "end_bool", "__count", "__row",
}
_REDUCERS = {"mean", "sum", "min", "max", "first", "last", "count", "size"}


def _spec_name(spec: Any) -> str:
	return spec if isinstance(spec, str) else getattr(spec, "__name__", "<lambda>")


def _reducible(data: Any, summarise: Any) -> bool:
	"""Whether every summary is a built-in reducer the rows can give without
	stretching, or a named function that can be called once per segment."""
	if not isinstance(summarise, dict) or not summarise:
		return False
	for column, specs in summarise.items():
		specs = specs if isinstance(specs, list) else [specs]
		names = [_spec_name(spec) for spec in specs]
		if column not in data.columns or not specs or len(set(names)) != len(names):
			return False
		for spec, name in zip(specs, names):
			if callable(spec) and not isinstance(spec, str):
				# pandas renames repeated lambdas; keep those on the stretched path.
				if name.startswith("<"):
					return False
				continue
			if not (isinstance(spec, str) and spec in _REDUCERS):
				return False
			dtype = data[column].dtype
			if not (isinstance(dtype, np.dtype) and dtype.kind in "if" and dtype.itemsize == 8):
				return False
	return True


def _polars_runs(arguments: Dict[str, Any]) -> Any:
	"""Single-measure built-in summaries can use Arrow keys and gather directly."""
	import polars as pl

	n_threads = _threads.resolve(arguments["n_jobs"])
	left = arguments["data"] if "data" in arguments else arguments["left"]
	right = arguments.get("right")
	start, end = arguments["start"], arguments["end"]
	ids = arguments["id_vars"]
	ids = [ids] if isinstance(ids, str) else list(ids or [])
	summary = arguments["summarise"]
	if (not ids or not start or not end or arguments.get("SLK") or arguments.get("true_SLK")
		or any(arguments.get(key) is not None for key in ("start_true", "end_true", "start_true_left",
			"start_true_right", "end_true_left", "end_true_right", "left_id_vars", "right_id_vars"))
		or not (summary is True or isinstance(summary, dict) and summary)):
		return None
	specifications = summary if isinstance(summary, dict) else {}
	outputs = list(specifications)
	split = arguments["split_at"]
	if right is not None and split != "left":
		return None
	if split is True or split == "left" and right is not None:
		split = [name for name in left.columns if name not in [*ids, start, end, *outputs]]
	elif isinstance(split, str):
		split = [split]
	elif not split:
		split = []
	if not isinstance(split, list) or set(split) & set(ids + outputs) or set(outputs) & set(ids + [start, end]):
		return None
	for frame in [left] if right is None else [left, right]:
		if not isinstance(frame, pl.DataFrame) or not frame.height or any(
			name in _HELPER_COLUMNS or "lag" in name or "lead" in name for name in frame.columns
		):
			return None
		if any(name not in frame.columns for name in [*ids, start, end]):
			return None
		if any(frame[name].dtype != pl.Float64 or not frame[name].is_finite().all() or frame[name].null_count()
			for name in [start, end]):
			return None
	if any(name not in left.columns or left[name].dtype not in (pl.String, pl.Int64, pl.Float64) for name in ids + split):
		return None
	values = left if right is None else right
	for name in outputs:
		spec = specifications[name]
		specs = spec if isinstance(spec, list) else [spec]
		if (name not in values.columns or values[name].dtype not in (pl.Int64, pl.Float64)
			or right is not None and name in left.columns or not specs
			or any(not isinstance(spec, str) or spec not in _REDUCERS for spec in specs)
			or len(set(specs)) != len(specs)):
			return None

	def metres(frame):
		return as_metres(frame[start].to_numpy()), as_metres(frame[end].to_numpy())

	begin, finish = metres(left)
	lengths = finish - begin
	step = int(np.gcd.reduce(lengths))
	if step <= 0:
		return None
	validity = {name: name for name in outputs}
	if right is None:
		cells = left.select(ids + split).with_columns(pl.Series("SLK", begin))
		return _runs(cells, lengths // step, np.arange(len(left)), left, ["SLK"], ids, split, step, summary, validity, n_threads)

	if any(left[name].dtype != right[name].dtype for name in ids):
		return None
	r_start, r_end = metres(right)
	step = int(np.gcd(step, np.gcd.reduce(r_end - r_start)))
	columns = frames.key_columns("polars", [left, right], ids, strict=True)
	a, b, offset, counts, overlap = native.interval_pieces(
		frames.table("polars", [*columns[0], pl.Series(begin), pl.Series(finish)]),
		frames.table("polars", [*columns[1], pl.Series(r_start), pl.Series(r_end)]),
		len(ids), step, False, None, None, n_threads,
	)
	if overlap or not len(a):
		return None
	# Splitting on left attributes alone keeps the first right match per cell.
	keep = np.r_[True, (a[1:] != a[:-1]) | (offset[1:] != offset[:-1])]
	a, b, offset, counts = a[keep], b[keep], offset[keep], counts[keep]
	pieces = left.select(pl.col(ids + split).gather(a)).with_columns(pl.Series("SLK", begin[a] + offset * step))
	if outputs:
		import pyarrow as pa
		indices = pl.Series(pa.array(b, mask=b < 0))
		pieces = pieces.with_columns(right[name].gather(indices) for name in outputs)
	ranges = arguments["use_ranges"]
	if ranges:
		pieces = pieces.with_columns(pl.Series("org_START_SLK", begin[a] / 1000), pl.Series("org_END_SLK", finish[a] / 1000))
		ids = [*ids, "org_START_SLK", "org_END_SLK"]
	result = _runs(pieces, counts, np.arange(len(a)), pieces, ["SLK"], ids, split, step, summary, validity, n_threads)
	if result is not None and ranges:
		result = result.drop(["START_SLK", "END_SLK"]).rename({"org_START_SLK": "START_SLK", "org_END_SLK": "END_SLK"})
		names = list(result.columns)
		for name in ["START_SLK", "END_SLK"]:
			names.insert(len(ids), names.pop(names.index(name)))
		result = result.select(names)
	return result


def _reductions(
	frame: Any,
	rows: np.ndarray,
	count: np.ndarray,
	heads: np.ndarray,
	summarise: Dict[str, Any],
	validity: Optional[Dict[str, str]],
	n_threads: int,
) -> Dict[str, np.ndarray]:
	"""Summary columns per segment, as pandas gives them over the stretched cells."""
	offsets = np.r_[heads, len(rows)].astype(np.int64)
	cells = count.astype(np.int64, copy=False)
	size = None
	out: Dict[str, np.ndarray] = {}
	for column, specs in summarise.items():
		specs = specs if isinstance(specs, list) else [specs]
		named = [spec for spec in specs if isinstance(spec, str)]
		results: Dict[str, np.ndarray] = {}
		if "size" in named:
			if size is None:
				size = np.add.reduceat(cells, heads)
			results["size"] = size
		requested = set(named) - {"size"}
		if validity and column in validity and requested - _validity.KEEP_VALUE:
			requested.add("count")
		if requested:
			results.update(_built_in_reductions(frame[column].to_numpy()[rows], cells, heads, offsets, requested, n_threads))
		for spec in specs:
			if isinstance(spec, str):
				out[f"{column}_{spec}"] = results[spec]
			else:
				values, missing = _called(frame[column], rows, cells, heads, spec, bool(validity and column in validity))
				out[f"{column}_{_spec_name(spec)}"] = values
				if missing is not None:
					out[_validity.mask_column(f"{column}_{_spec_name(spec)}")] = missing
		if validity and column in validity and "count" in results:
			invalid = results["count"] == 0
			for spec in named:
				if spec not in _validity.KEEP_VALUE:
					out[_validity.mask_column(f"{column}_{spec}")] = invalid
	return out


def _built_in_reductions(
	values: np.ndarray, cells: np.ndarray, heads: np.ndarray, offsets: np.ndarray, requested: set[str], n_threads: int
) -> Dict[str, np.ndarray]:
	results: Dict[str, np.ndarray] = {}
	if requested & {"count", "mean"}:
		results["count"] = np.add.reduceat(np.where(np.isnan(values), 0, cells), heads)
	reducers = requested - {"count", "mean"}
	if values.dtype.kind == "i":
		if "sum" in requested:
			results["sum"] = np.add.reduceat(values * cells, heads)
		if "min" in requested:
			results["min"] = np.minimum.reduceat(values, heads)
		if "max" in requested:
			results["max"] = np.maximum.reduceat(values, heads)
		if "first" in requested:
			results["first"] = values[heads]
		if "last" in requested:
			results["last"] = values[offsets[1:] - 1]
		reducers = set()
	if "mean" in requested:
		reducers.add("sum")
	if reducers:
		names = sorted(reducers)
		reduced = native.repeated_reductions(np.ascontiguousarray(values, dtype=np.float64), cells, offsets, names, n_threads)
		floats = dict(zip(names, reduced))
		if "mean" in requested:
			with np.errstate(invalid="ignore", divide="ignore"):
				results["mean"] = floats["sum"] / results["count"]
		if values.dtype.kind != "i":
			results.update(floats)
	return results


def _called(
	column: Any, rows: np.ndarray, cells: np.ndarray, heads: np.ndarray, function: Any, polars: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
	"""`function` called once per segment on its values, one per stretched cell.

	pandas calls the function and assembles the results, as it does for the
	stretched rows: a frame with one row per segment is grouped by segment,
	and each call receives that segment's values with the labels the
	stretched rows would have had. For Polars input, a result of None or
	pd.NA is missing.
	"""
	tails = np.r_[heads[1:], len(rows)]
	first_cell = np.r_[0, np.cumsum(cells)]
	missing = np.zeros(len(heads), dtype=bool)

	def call(group: pd.Series) -> Any:
		segment = int(group.index.to_numpy()[0])
		positions = np.repeat(rows[heads[segment]:tails[segment]], cells[heads[segment]:tails[segment]])
		values = column.take(positions)
		start = int(first_cell[heads[segment]])
		values.index = pd.RangeIndex(start, start + len(values))
		result = function(values)
		if polars and (result is None or result is pd.NA):
			missing[segment] = True
			return np.nan
		return result

	stand_in = column.take(rows[heads]).set_axis(pd.RangeIndex(len(heads)))
	values = stand_in.groupby(level=0).agg(call).to_numpy()
	return values, (missing if polars else None)


def _run_summary(
	data: Any,
	id_vars: Union[str, list],
	split_at: Union[str, list, bool],
	start: Optional[str],
	end: Optional[str],
	start_true: Optional[str],
	end_true: Optional[str],
	segment_size: int,
	summarise: Any,
	validity: Optional[Dict[str, str]],
	n_threads: int,
) -> Optional[pd.DataFrame]:
	"""The first and last stretched cell of each segment, without stretching.

	`stretch` repeats every row once per `segment_size` metres, and the
	summary only needs each segment's first and last cell, plus reductions
	the rows can give directly. When rows do not overlap within their
	`id_vars` (so their cells never interleave in the sort), a segment is a
	run of touching rows with the same group key. Returns the summary inputs,
	or None to stretch as before.
	"""
	measures = [start, end] + ([start_true, end_true] if start_true is not None else [])
	id_vars = [id_vars] if isinstance(id_vars, str) else list(id_vars)
	summarised = list(summarise) if isinstance(summarise, dict) else []
	hidden = list(validity.values()) if validity else []
	if (
		segment_size <= 0
		or start is None
		or end is None
		or (start_true is None) != (end_true is None)
		or not data.columns.is_unique
		or not all(name in data.columns for name in measures)
		or any(name in _HELPER_COLUMNS or "lag" in str(name) or "lead" in str(name) for name in data.columns)
	):
		return None
	rows = rows_with_two_values(data)
	frame = data if rows is None else data.iloc[rows]
	# As `stretch`, which converts every measure in this order.
	metres = {name: as_metres(frame[name]) for name in [start, start_true, end, end_true] if name is not None}
	count = np.maximum(np.ceil((metres[end] - metres[start]).to_numpy(dtype=np.float64) / segment_size), 0)
	keep = (count > 0) & frame[id_vars].notna().all(axis=1).to_numpy()
	if not keep.any():
		return None
	SLKs = (["true_SLK"] if start_true is not None else []) + ["SLK"]
	if isinstance(split_at, str):
		split_at = [split_at]
	columns = [name for name in data.columns if name not in measures]
	if split_at is True:
		split_at = [col for col in columns if col not in id_vars + summarised + hidden]
	elif not split_at:
		split_at = []
	cells = frame.loc[keep, id_vars + list(split_at)]
	cells["SLK"] = metres[start].to_numpy(dtype=np.float64)[keep]
	if start_true is not None:
		cells["true_SLK"] = metres[start_true].to_numpy(dtype=np.float64)[keep]
	return _runs(cells, count[keep], np.flatnonzero(keep), frame, SLKs, id_vars, list(split_at), segment_size, summarise, validity, n_threads)


def _runs(
	cells: Any,
	count: np.ndarray,
	rows: np.ndarray,
	frame: Any,
	SLKs: List[str],
	id_vars: List[str],
	split_at: List[str],
	segment_size: int,
	summarise: Any,
	validity: Optional[Dict[str, str]],
	n_threads: int,
) -> Any:
	"""Segments of runs of cells, given each run's first cell and its number of cells.

	`cells` holds the keys, split values and first cell of each run (one per
	row of `rows` in `frame`); a segment continues while runs with the same
	group key touch. Returns the summaries or None when runs overlap within their
	`id_vars` (their cells would interleave in the sort).
	"""
	kind = frames.kind_of(cells)
	keys = frames.key_columns(kind, [cells], id_vars + split_at, strict=True)[0]
	if len(SLKs) > 1:
		difference = cells["true_SLK"] - cells["SLK"]
		if kind == "pandas":
			import pyarrow as pa
			difference = pa.array(difference)
		keys.append(difference)
	count = np.ascontiguousarray(count, dtype=np.int64)
	bounds = native.segment_runs(frames.table(kind, keys), len(id_vars),
		np.ascontiguousarray(cells[SLKs[0]].to_numpy(), dtype=np.float64), count, segment_size, n_threads)
	if bounds is None or not len(bounds[0]):
		return None
	order, heads = bounds
	first = order[heads]
	last = order[np.r_[heads[1:], len(order)] - 1]
	measures = {}
	for prefix, indices in (("START", first), ("END", last)):
		for name in reversed(SLKs):
			values = cells[name].to_numpy()[indices]
			if prefix == "END":
				values = values + count[last] * segment_size
			measures[prefix + ("_TRUE" if name == "true_SLK" else "_SLK")] = values / 1000
	reduced = _reductions(frame, rows[order], count[order], heads, summarise, validity, n_threads) if isinstance(summarise, dict) else {}
	if kind == "polars":
		import polars as pl
		columns = {name: cells[name].gather(first) for name in id_vars}
		columns.update(measures)
		columns.update({name: cells[name].gather(first) for name in split_at})
		return _validity.polars_result(pl.DataFrame({**columns, **reduced}))
	result = cells[id_vars + split_at].take(first).reset_index(drop=True)
	for name in split_at:
		if result[name].dtype == object:
			result[name] = result[name].where(result[name].notna(), np.nan)
	for index, (name, values) in enumerate(measures.items(), len(id_vars)):
		result.insert(index, name, values)
	for name, values in reduced.items():
		result[name] = values
	if len(SLKs) > 1:
		result = result.sort_values(id_vars + list(measures), ignore_index=True)
	return result
