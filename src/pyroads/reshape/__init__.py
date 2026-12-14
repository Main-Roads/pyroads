from ._functions.get_segments import get_segments as get_segments
from ._functions.get_segments import _polars_runs
from ._functions.interval_merge import interval_merge as interval_merge
from ._functions.make_segments import make_segments as make_segments
from ._functions.stretch import stretch as stretch
from ._functions.as_metres import as_metres as as_metres
from ._functions import _validity
from .._dataframe import _is_polars_dataframe, _to_pandas, supports_pandas_and_polars
import inspect as _inspect
from functools import wraps as _wraps


def _summarising(function, frame_arguments, rename=None):
	"""Accept Polars frames, giving null where a summary had nothing to reduce."""
	signature = _inspect.signature(function)

	@_wraps(function)
	def wrapper(*args, **kwargs):
		bound = signature.bind(*args, **kwargs)
		bound.apply_defaults()
		arguments = dict(bound.arguments)
		if not any(_is_polars_dataframe(arguments[name]) for name in frame_arguments):
			return function(*args, **kwargs)
		if all(_is_polars_dataframe(arguments[name]) for name in frame_arguments):
			result = _polars_runs(arguments)
			if result is not None:
				return result
		summarise = arguments["summarise"]
		inputs = [arguments[name] for name in frame_arguments if _is_polars_dataframe(arguments[name])]
		validity = {}
		for name in frame_arguments:
			frame = arguments[name]
			if _is_polars_dataframe(frame) and isinstance(summarise, dict):
				frame, columns = _validity.add_indicators(frame, [column for column in summarise if column not in validity])
				validity.update(columns)
			elif _is_polars_dataframe(frame) and summarise is False:
				# Carried values lose their null bitmap on conversion to numpy.
				frame = frame.with_columns(
					frame[column].is_null().alias(_validity.mask_column(column))
					for column, dtype in frame.schema.items()
					if dtype.is_float() and frame[column].is_nan().any()
				)
			arguments[name] = _to_pandas(frame)
		arguments["_validity_columns"] = validity or None
		return _validity.finish(function(**arguments), inputs, rename)

	wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
		parameters=[parameter for parameter in signature.parameters.values() if parameter.name != "_validity_columns"]
	)
	return wrapper


get_segments = _summarising(get_segments, ["data"])
interval_merge = _summarising(
	interval_merge, ["left", "right"], rename=lambda column: column[4:] if column[:4] == "org_" else column
)
as_metres = supports_pandas_and_polars(as_metres)