from typing import Any, Dict, List, Optional

from .get_segments import _HELPER_COLUMNS, _reducible, _runs, get_segments
from .stretch import stretch
from .as_metres import as_metres
from ._rows import rows_with_two_values
from pyroads import _threads
from pyroads._backend import native
from pyroads.segmenter._util import _native_frames as frames
import numpy as np
import pandas as pd
import pyarrow as pa


def interval_merge(
	left: Any,
	right: Any,
	id_vars: Any = None,
	start: Any = None,
	end: Any = None,
	start_true: Any = None,
	end_true: Any = None,
	left_id_vars: Any = None,
	right_id_vars: Any = None,
	start_left: Any = None,
	end_left: Any = None,
	start_right: Any = None,
	end_right: Any = None,
	start_true_left: Any = None,
	end_true_left: Any = None,
	start_true_right: Any = None,
	end_true_right: Any = None,
	split_at: Any = 'left',
	summarise: Any = True,
	use_ranges: Any = True,
	*,
	n_jobs: Optional[int] = None,
	_validity_columns: Any = None):
	"""Join intervals and summarise them, optionally overriding native threads with `n_jobs`."""
	n_threads = _threads.resolve(n_jobs)
	
	#Set all of the right and left variables depending on what parameters the user chose
	if id_vars is not None:
		if left_id_vars is None:
			left_id_vars = id_vars
		else:
			if isinstance(left_id_vars, str) and len(left_id_vars.split()) == 1:
				left_id_vars = [left_id_vars]
			left_id_vars = id_vars + left_id_vars
		if right_id_vars is None:
			right_id_vars = id_vars
		else:
			if isinstance(right_id_vars, str) and len(right_id_vars.split()) == 1:
				right_id_vars = [right_id_vars]
			right_id_vars = id_vars + right_id_vars
	if start is not None:
		start_left, start_right = start, start
	if end is not None:
		end_left, end_right = end, end
	if start_true is not None:
		start_true_left, start_true_right = start_true, start_true
	if end_true is not None:
		end_true_left, end_true_right = end_true, end_true

	# Define the interval columns for the datasets
	starts_left = [start for start in [start_left, start_true_left] if start is not None]
	ends_left = [end for end in [end_left, end_true_left] if end is not None]
	starts_right = [start for start in [start_right, start_true_right] if start is not None]
	ends_right = [end for end in [end_right, end_true_right] if end is not None]
	slk_interval_cols = starts_left + starts_right + ends_left + ends_right
	
	# Project before copying wide inputs.
	left_copy = left.copy(deep=False)
	right_copy = right.copy(deep=False)
	#drop segment id columns if in datasets
	if 'segment_id' in left.columns:
		left_copy = left_copy.drop('segment_id', axis=1)
	if 'segment_id' in right_copy.columns:
		right_copy = right_copy.drop('segment_id', axis=1)
	

	# Get a list of all the columns that will be used, and drop all of the rest

	## List of columns that will be summarised on
	if isinstance(summarise, dict):
		summarise_cols = list(summarise.keys())
	else:
		summarise_cols = []		
	if _validity_columns:
		# Indicators of valid summary operands travel like summarised columns.
		summarise_cols = summarise_cols + list(_validity_columns.values())
	## List of ID variables
	### Find the number of ID variables to join on
	id_len = min(len(left_id_vars), len(right_id_vars))  # max number of mutual IDs
	### Rename the right ID Vars to be congruent with the left
	id_dict = dict(zip(right_id_vars[0:id_len], left_id_vars[0:id_len]))
	right_copy.columns = [id_dict.get(name, name) for name in right_copy.columns]
	id_vars = left_id_vars[0:id_len]
	## List of columns that will be grouped on
	if isinstance(split_at, list):
		split_at = split_at
	elif split_at is True:
		split_at = [col for col in [col for col in left_copy.columns]  + [col for col in right_copy.columns] if col not in slk_interval_cols + id_vars + summarise_cols] + [var for var in left_id_vars + right_id_vars if var not in id_vars]
	elif split_at == 'left':
		split_at = [col for col in left_copy.columns if col not in starts_left + ends_left + left_id_vars + summarise_cols] + [var for var in left_id_vars if var not in id_vars]
	elif split_at == 'right':
		split_at = [col for col in right_copy.columns if col not in starts_right + ends_right + id_vars + summarise_cols] + [var for var in left_id_vars if var not in id_vars]
	else:
		split_at = []
	
	## Add the lists of id_vars, summarise_cols, slk_intervals, and split_at together as the columns to keep
	keep_cols = id_vars+ slk_interval_cols + split_at + summarise_cols

	## Drop everything outside of the keep cols
	right_copy = right_copy.loc[:, [col for col in right_copy.columns if col in keep_cols]]
	left_copy = left_copy.loc[:, [col for col in left_copy.columns if col in keep_cols]]
	
	# Stretch both dataframes by a shared Greatest Common Divisor (GCD) of lengths

	##convert SLKs to integer metres for easier operations
	left_metres = left_copy.loc[:, starts_left + ends_left].apply(as_metres)
	right_metres = right_copy.loc[:, starts_right + ends_right].apply(as_metres)

	## Find the GCD of every SLK and true length on both sides
	lengths = [
		(metres[end] - metres[start]).to_numpy()
		for metres, starts, ends in ((left_metres, starts_left, ends_left), (right_metres, starts_right, ends_right))
		for start, end in zip(starts, ends)
	]
	gcd = np.gcd.reduce(np.concatenate(lengths))
	
	# rename SLKs congruently
	#Dictionary with which to rename the SLK columns
	slk_dict: dict[Any, Any] = {
		start_right: 'START_SLK' if bool(start_right) else None, 
		start_true_right: 'START_TRUE' if bool(start_true_right) else None, 
		end_right: 'END_SLK' if bool(end_right) else None, 
		end_true_right: 'END_TRUE' if bool(end_true_right) else None, 
		start_left: 'START_SLK' if bool(start_left) else None, 
		start_true_left: 'START_TRUE' if bool(start_true_left) else None, 
		end_left: 'END_SLK' if bool(end_left) else None, 
		end_true_left: 'END_TRUE' if bool(end_true_left) else None}
	##Don't include the missing parameters
	for key in list(slk_dict.keys()):
		if key is None:
			slk_dict[key] = None
	##rename
	left_copy = left_copy.rename(columns=slk_dict)
	right_copy = right_copy.rename(columns=slk_dict)

	# Each left row's own range, in kilometres rounded to the metre, to give
	# back with its segment.
	left_measures = [slk_dict[name] for name in (start_left, start_true_left, end_left, end_true_left) if bool(name)]
	slks = [name for name in dict.fromkeys(slk_dict.values()) if name in left_measures] if use_ranges else []
	for slk in slks:
		left_copy['org_' + slk] = as_metres(left_copy[slk]) / 1000

	segment_ids = id_vars + ['org_' + i for i in slks] if use_ranges else id_vars
	left_names = ([slk_dict[start_left]] if bool(start_left) else []) + ([slk_dict[start_true_left]] if bool(start_true_left) else [])
	right_names = ([slk_dict[start_right]] if bool(start_right) else []) + ([slk_dict[start_true_right]] if bool(start_true_right) else [])
	summarised_df = None
	if bool(summarise) and int(gcd) > 0:
		summarised_df = _summary_without_stretching(
			left_copy, right_copy, id_vars, segment_ids, slk_dict, (start_left, start_true_left, end_left, end_true_left),
			(start_right, start_true_right, end_right, end_true_right), left_names == right_names, int(gcd), use_ranges,
			split_at, summarise, _validity_columns, n_threads,
		)
	if summarised_df is None:
		#Stretch onto a grid of `gcd` metres, keeping positions in metres so that
		#`get_segments` sees neighbouring cells as touching.
		left_stretched = stretch(left_copy, start=slk_dict[start_left], end=slk_dict[end_left], start_true=slk_dict[start_true_left], end_true=slk_dict[end_true_left], segment_size = gcd, as_km=False, n_jobs=n_jobs)
		right_stretched = stretch(right_copy, start=slk_dict[start_right], end=slk_dict[end_right], start_true=slk_dict[start_true_right], end_true=slk_dict[end_true_right], segment_size = gcd, as_km=False, n_jobs=n_jobs)

		# Now that they have the same names, the mutual ID variables are the same as the parameter left_id_vars to the maximum mutual length of the id_vars
		left_stretched = left_stretched.set_index(id_vars + [col for col in ['SLK', 'true_SLK'] if col in left_stretched.columns])
		right_stretched = right_stretched.set_index(id_vars + [col for col in ['SLK', 'true_SLK'] if col in right_stretched.columns])

		# join by index
		joined = left_stretched.join(right_stretched, how='left')

		if use_ranges:
			joined = joined.reset_index()
		else:
			joined = joined[~joined.index.duplicated(keep='first')].reset_index()

		summarised_df = get_segments(joined, true_SLK='true_SLK' if 'true_SLK' in joined.columns else None, SLK='SLK' if 'SLK' in joined.columns else None, segment_size = int(gcd), id_vars=segment_ids, split_at=split_at, summarise=summarise, n_jobs=n_jobs, _validity_columns=_validity_columns)
	id_vars = segment_ids

	# Drop the duplicates of the SLK columns caused by `get_segments` if the original ranges are being used for the segments
	if use_ranges:
		summarised_df = summarised_df.drop(slks, axis=1)
		summarised_df.columns = [col[4:] if col[:4] == "org_" else col for col in summarised_df.columns]
	
	#Order the columns to be the id_vars followed by the SLKs
	for slk in slks:
		x = 0
		summarised_df.insert(len(id_vars) + x, slk, summarised_df.pop(slk))
		x = x + 1
	
	summarised_df = summarised_df.drop_duplicates()
	summarised_df = summarised_df.reset_index(drop=True)
	
	return summarised_df


_CELL_NAMES = {'START_SLK': 'SLK', 'START_TRUE': 'true_SLK'}


def _summary_without_stretching(
	left: pd.DataFrame,
	right: pd.DataFrame,
	id_vars: List[str],
	segment_ids: List[str],
	slk_dict: Dict[Any, Any],
	left_measures: tuple,
	right_measures: tuple,
	same_measures: bool,
	step: int,
	use_ranges: bool,
	split_at: List[str],
	summarise: Any,
	validity: Optional[Dict[str, str]],
	n_threads: int,
) -> Optional[pd.DataFrame]:
	"""What `get_segments` gives for the stretched and joined rows, from the
	pieces where left rows meet right rows, without stretching. Returns None
	for inputs that need the stretched rows (see `_runs`)."""
	starts = [slk_dict[name] for name in left_measures[:2] if bool(name)]
	ends = [slk_dict[name] for name in left_measures[2:] if bool(name)]
	right_starts = [slk_dict[name] for name in right_measures[:2] if bool(name)]
	right_ends = [slk_dict[name] for name in right_measures[2:] if bool(name)]
	measures = starts + ends
	left_part = [column for column in left.columns if column not in id_vars and column not in measures]
	right_part = [column for column in right.columns if column not in id_vars and column not in right_starts + right_ends]
	if (
		not same_measures
		or starts != right_starts
		or ends != right_ends
		or len(starts) != len(ends)
		or not left.columns.is_unique
		or not right.columns.is_unique
		or set(left_part) & set(right_part)
		or any(name in _HELPER_COLUMNS or "lag" in str(name) or "lead" in str(name) for name in left_part + right_part)
	):
		return None
	try:
		keys = frames.key_columns("pandas", [left, right], id_vars, strict=True)
	except TypeError:
		return None
	metres = {
		side: {name: np.asarray(as_metres(frame[name].to_numpy()), dtype=np.int64) for name in measures}
		for side, frame in (("left", left), ("right", right))
	}

	def table(side: str, frame_keys: List[Any]) -> Any:
		columns = [metres[side][starts[0]], metres[side][ends[0]]] + ([metres[side][starts[1]]] if len(starts) > 1 else [])
		return frames.table("pandas", [*frame_keys, *map(pa.array, columns)])

	left_rows, right_rows = rows_with_two_values(left), rows_with_two_values(right)
	left_row, right_row, first_cell, cells, overlap = native.interval_pieces(
		table("left", keys[0]), table("right", keys[1]), len(id_vars), step, len(starts) > 1, left_rows, right_rows, n_threads
	)
	if overlap:
		return None

	# The joined rows, one per piece: left columns at the left row, right
	# columns at the right row (missing where none, as a left join gives).
	pieces = left[id_vars].take(left_row).reset_index(drop=True)
	for name in starts:
		pieces[_CELL_NAMES[name]] = (metres["left"][name][left_row] + first_cell * step).astype(np.float64)
	pieces = pd.concat(
		[
			pieces,
			left[left_part].take(left_row).reset_index(drop=True),
			right[right_part].set_axis(pd.RangeIndex(len(right))).reindex(right_row).reset_index(drop=True),
		],
		axis=1,
	)
	SLKs = [_CELL_NAMES[name] for name in ('START_TRUE', 'START_SLK') if name in starts]
	if use_ranges:
		keep = ~pieces.duplicated(subset=segment_ids + SLKs + split_at)
	else:
		# A left join keeps only the first right row of each cell here.
		keep = ~pd.DataFrame({"row": left_row, "cell": first_cell}).duplicated().to_numpy()
	pieces = pieces[np.asarray(keep)].reset_index(drop=True)
	cells = cells[np.asarray(keep)]
	if isinstance(summarise, dict) and not _reducible(pieces, summarise):
		return None
	return _runs(
		pieces[segment_ids + SLKs + split_at], cells, np.arange(len(pieces)), pieces, SLKs, segment_ids, split_at,
		step, summarise, validity, n_threads,
	)
