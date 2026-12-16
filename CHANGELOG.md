# Changelog

## 0.10.0 - 2026-12-16

### Breaking

- The Rust extension is required. pyroads no longer falls back to Numba or
  Python code: if `pyroads._native` cannot be imported, `import pyroads`
  fails with an installation hint. Numba is no longer a dependency.
- pyarrow 14 or newer is a required dependency, pandas must be 2.0 or newer,
  and the `polars` extra needs Polars 1.3 or newer.
- `on_slk_intervals` is the only merge entry point. Removed:
  `on_slk_intervals_numba`, `on_slk_intervals_auto`,
  `on_slk_intervals_fallback`, `on_slk_intervals_optimized`,
  `on_slk_intervals_legacy`, `on_slk_intervals_polars`, `is_numba_available`
  and `is_polars_available`. Pass Polars frames straight to
  `on_slk_intervals`; `on_slk_intervals_polars(..., n_jobs=4)` becomes
  `on_slk_intervals(..., n_jobs=4)`, which now works for pandas too.
- The `legacy` argument of `on_slk_intervals` is deprecated and has no effect:
  passing it (`True` or `False`) emits a `DeprecationWarning` and runs the
  native merge, since the legacy dense implementation was removed. It will
  be removed in 1.0.
- `Aggregation.KeepLongestSegment()`, deprecated since 0.1.0, is removed; use
  `Aggregation.KeepLongest()`.
- For Polars input, missing results are `null` instead of NaN: merge results
  with nothing to aggregate, `split_rows_by_segmentation` index columns where
  one side has no row, value columns of rows that overlap no input row, float
  columns carried over from the input, and `get_segments` / `interval_merge`
  summaries whose group had no value to reduce (or whose callback returned
  `None`). `size`, `count` and `sum` keep their values (`sum` of nothing is
  0.0, as in pandas). A NaN produced by arithmetic (such as `inf - inf`)
  stays NaN, and pandas results are unchanged. Replace `is_nan()` /
  `fill_nan(...)` on these results with `is_null()` / `fill_null(...)`.
- Polars results keep the input's column types: `Categorical` keys stay
  `Categorical` (they came back as `String`), integer value columns of
  `split_rows_by_category_to_max_segment_length` stay integers with null where
  there is no value (they became `Float64`), and empty results keep their
  column types.
- The performance logger reports both pandas and Polars merges as
  `on_slk_intervals`.
- `interval_merge` returns one row per left row (with `use_ranges=True`, the
  default) or per run of touching left rows with equal split values
  (`use_ranges=False`), with right values summarised over the whole row and
  weighted by length. It used to return one row per grid cell of the common
  step, each with its own end, and summaries of that cell alone: positions
  were in kilometres while the step was in metres, so no two cells were seen
  as touching.

### Added

- `pyroads.set_num_threads(n)` sets the number of native threads for every
  later call, and `pyroads.get_num_threads()` reports it. `n_jobs=` sets it for
  one call of `on_slk_intervals`, `cross_sections`,
  `cross_sections_normalised`, `split_rows_by_segmentation`,
  `segment_by_categories_and_slk_discontinuities` (and the `_true_` variant),
  `split_rows_by_category_to_max_segment_length`, both homogeneous
  segmentation methods, `make_segments`, `stretch`, `get_segments` and
  `interval_merge`. Results do not depend on the thread count.

### Performance

The segmenter, homogeneous segmentation, `make_segments` and `stretch` use
native kernels that read pandas and Polars columns through Arrow. Row
positions let each library gather pass-through columns. Homogeneous
segmentation keeps pandas length reductions where needed for numerical
parity. Bisection borrows ordered Float64 variables and gathers other
variables only when a split is needed.

Overlay writes directly to the result columns, and maximum-length splitting
sizes those columns before writing each segment in place. Segmentation ranks
single-dictionary categories in their declared order without hashing every
row, and skips parallel key preparation for small frames. Pandas-only
reshape calls no longer load Polars to detect the input type.

Earlier development measurements, 0.9.1 -> 0.10.0, on one 12-core Linux
machine (`benchmarks/run.py`). Peaks are warm RSS increases above live
inputs, not allocated bytes; allocator reuse can give a zero increase.

| Workload | Rows in | pandas: ms | pandas: peak MiB | Polars: ms | Polars: peak MiB |
|---|---:|---:|---:|---:|---:|
| `on_slk_intervals` | 1,200,000 | 314 -> 151 | 71 -> 54 | 291 -> 126 | 80 -> 53 |
| `split_rows_by_segmentation` | 700,000 | 597 -> 150 | 221 -> 26 | 1163 -> 132 | 238 -> 52 |
| discontinuity segment ids | 500,000 | 88 -> 29 | 26 -> 0 | 293 -> 29 | 54 -> 0 |
| `cross_sections` | 800,000 | 931 -> 155 | 254 -> 31 | 2016 -> 149 | 408 -> 82 |
| `split_rows_by_category_to_max_segment_length` | 100,000 | 381 -> 99 | 121 -> 39 | failed -> 55 | -> 32 |
| MCV homogeneous segmentation | 200,000 | 155 -> 136 | 10 -> 7 | 129 -> 136 | 12 -> 11 |
| `make_segments` | 200,000 | 128 -> 56 | 41 -> 27 | 521 -> 46 | 70 -> 32 |
| `stretch` | 200,000 | 101 -> 53 | 99 -> 53 | 769 -> 41 | 154 -> 46 |
| `get_segments` on a 1 m grid | 500 | 352 -> 19 | 57 -> 0 | 332 -> 29 | 57 -> 0 |

- Overlay merges two ordered endpoint streams. Cross-sections read events
  from sorted positions and emit normalised measures once per section.
- Merge actions read values through a shared permutation instead of copying
  reordered columns. Results return to target order in place and Polars text
  results are gathered without lists.
- Non-overlapping run summaries group keys in Rust. Common single-measure
  Polars summaries bypass pandas. Only floating sums and means revisit each
  virtual cell for compensated addition.
- `get_segments` no longer stretches rows onto the grid of the greatest
  common divisor of their lengths when rows do not overlap: one 1,001 m row
  among 1,000 m rows used to multiply the rows a thousandfold. Built-in
  summaries (`mean`, `sum`, `min`, `max`, `first`, `last`, `count`, `size`) are
  computed from the rows, with pandas' own summation order, and named summary
  functions are called once per segment with its values (one per grid cell),
  so results are unchanged.
- `interval_merge` no longer stretches both inputs onto the common grid and
  joins the cells: a native sweep finds where left rows meet right rows.
  Where only the first match counts, it skips shadowed matches before
  constructing summary inputs. 20,000 left rows against
  100,000 right rows on a 20 m grid: about 4.4 s and 66 MiB -> 0.37 s and
  15 MiB (with the corrected output above). Overlapping left rows, right
  rows kept apart by split columns, and other summaries still use the grid.
- The merge keeps only the group order once groups are known, and reads row
  positions through it instead of copying them.
- The extension is built with link-time optimisation (1.7 MB -> 1.1 MB).

### Fixed

- Native thread defaults also cover helpers and fallback kernels.
- Unsigned keys sort correctly above `2**63 - 1`; mixing such keys with
  signed integer keys raises an error instead of aliasing negative values.
- Polars callback masks are independent per output. All-NaN groups have no
  valid operands for reductions such as `max` and `mean`.

- With Polars input, `segment_by_categories_and_slk_discontinuities` and the
  `_true_` variant returned ids in sorted order, so they landed on the wrong
  rows unless the input was already sorted.
- `split_rows_by_category_to_max_segment_length` failed for Polars input.
- Polars results of functions that run on pandas internally failed with
  `TypeError` when a text column had a missing value.
- `get_segments(..., summarise=False)` raised `UnboundLocalError`; it now
  returns each row with the id of its segment.
- `get_segments` failed on pandas 3 when a text or categorical `split_at`
  column had missing values, and merged missing values with real `-1`
  values. Missing values now form their own segments, as before.

### Packaging

- One `abi3` wheel per platform (Windows x86-64, Linux x86-64 and aarch64)
  covers CPython 3.10 and newer, and is tested on 3.10-3.14. The README
  install snippet selects these wheels.
- Release candidates (`v0.10.0rc1`) are published as GitHub pre-releases.
- The wheel check installs the wheel with its dependencies and runs a few
  public calls.
- CI also tests the minimum supported pandas, NumPy, pyarrow and Polars, and
  runs the benchmarks as an advisory job.

### Internal

- `benchmarks/run.py` measures the time and peak memory of public calls for
  pandas, `object`, `category` and Polars inputs, at full size or small
  (`--scale`), and the import time; `benchmarks/baseline-0.9.1.json` holds the
  0.9.1 numbers.
- `test/golden` pins 0.9.1 results for pandas input and checks Polars input
  against them.
- The legacy pandas merge survives as a test oracle in
  `test/merge/_reference.py`.

## 0.9.1 - 2026-12-03

### Packaging

- GitHub Releases now include Linux aarch64 (ARM64) wheels for CPython
  3.10-3.13, built and validated on native Arm runners, alongside the
  existing Windows x86-64 and Linux x86-64 wheels.
- The README install snippet selects the Linux wheel matching the machine
  architecture.

### Internal

- Fixed type errors reported by Pyright with the NumPy 2.4 stubs; no
  behaviour change.
- CI builds Linux check wheels for the supported CPython versions only.

## 0.9.0 - 2026-11-04

### Performance

- `segmenter.cross_sections` sweeps every group in one native call, tracks
  only the sources active in each section, and grows its output as needed.
  One road with three lanes of 6,000 rows went from 1.48s to 0.15s, and a
  120,000-row group that used to raise `MemoryError` (about 215 GiB) now
  takes 0.49s.
- `check_linear_index_is_ordered_and_disjoint` and
  `check_monotonically_increasing_segments` no longer loop over groups: 1M
  rows in 20k groups went from about 12s to 0.12s. These checks run before
  `cross_sections` and `split_rows_by_segmentation`.
- The interval merge overlap search no longer scans data that cannot overlap
  a target. One group of 400k data rows went from 10.6s to 0.02s; results
  are bit-identical.
- The native merge finds and aggregates overlaps one block of targets at a
  time instead of storing every pair, and splits a single large group
  across threads: one group with 2M data rows and 200k wide targets went
  from 1.34s to 0.28s and its peak memory from 854 MB to 359 MB.
- `on_slk_intervals` uses the native path for every data index. String
  indexes, and the deprecated `KeepLongestSegment` on text columns, used to
  fall back to the dense O(targets x data) implementation (0.37s -> 0.008s
  on a 60k-row example).
- Merge group ids are built from runs of equal keys (pandas and Polars), and
  rows are grouped, gathered and returned to target order inside the native
  kernel. 300k targets / 3M data rows with two string keys and seven
  actions: 0.63s -> 0.43s when rows are grouped by key, 1.76s -> 0.96s when
  shuffled, and 0.81s -> 0.22s for Polars input.
- Homogeneous segmentation (MCV and SHS) bisects segments recursively in
  Rust instead of building a DataFrame per segment on every iteration: on
  200k rows MCV went from 37s to 2.8s and SHS from 0.71s to 0.17s.
- `split_rows_by_segmentation` overlays all groups in one native call: 720k
  rows in 3,000 roads went from 6.5s to 0.45s.
- `split_rows_by_category_to_max_segment_length` is vectorized: 90k rows
  went from 0.77s to 0.10s.
- `segment_by_categories_and_slk_discontinuities` and the `_true_` variant
  sort only the key columns, in parallel in Rust: 3M rows went from 0.59s
  to 0.38s when pre-sorted and from 1.86s to 1.13s when shuffled.
- `reshape.make_segments` is about twice as fast, and segment boundaries are
  available as flat arrays (`linspace_steps_flat`,
  `fixed_segment_boundaries_flat`). The native boundary functions fill one
  buffer instead of one vector per row (2M rows: 142ms -> 53ms for
  `linspace_steps`).
- Numeric columns are converted between pandas and Polars without Python
  lists (2M rows: 1.20s -> 0.32s and 1.68s -> 0.62s).
- Numba is imported only when a Numba fallback kernel runs.

### Fixed

- `check_linear_index_is_ordered_and_disjoint` compared every row with the
  first row of its group instead of the previous row, so overlapping rows
  could pass. **Inputs with overlapping rows that used to be accepted now
  raise `ValueError`**, including overlaps caused by floating-point noise
  such as `0.1 * 3` versus `0.3`.
- Homogeneous segmentation:
  - gave unsorted input the ids of other rows; ids now follow their rows;
  - failed with a length mismatch when a variable had missing values; those
    rows now get `<NA>` and the result has the nullable `Int64` dtype;
  - returned a `0..n-1` index instead of the input index when all rows
    fitted in one segment;
  - never finished when a row was longer than the maximum segment length.
- `on_slk_intervals` truncated a float data index (`IndexOfMax` returned
  `20.0` for `20.7`), and a negative integer index made `Max`, `Min`,
  `IndexOfMax` and `IndexOfMin` return NaN.
- `split_rows_by_category_to_max_segment_length` gave zero-length output rows
  the values of the row before their group, which could belong to another
  road; they now get missing values. Value columns follow the input column
  order instead of depending on Python's hash seed.
- `reshape.interval_merge` ignored the SLK lengths of the left frame when
  both SLK and true columns were given, so the two frames could be cut on
  different grids and fail to join. Its output column order no longer
  depends on Python's hash seed.

### Changed

- With a string or other non-numeric data index, `on_slk_intervals` now
  breaks ties in `Max`, `Min`, `IndexOfMax`, `IndexOfMin`, `KeepLongest` and
  `LengthWeightedPercentile` like the native path does for numeric indexes,
  and can differ from earlier results in the last digits because sums are
  taken in a different order. `First` still picks the first overlapping row.
- In the private `pyroads._native` module, `merge_groups` now takes unsorted
  group ids and one array per value column, and `find_overlapping_intervals_parallel`,
  `aggregate_all_targets_numeric_batch`, `merge_numeric_group`,
  `longest_overlap_positions_parallel` and `cross_sections` were removed in
  favour of batch functions (`cross_sections_batch`, `overlay_events_batch`,
  `longest_overlap_positions_grouped`, `homogeneous_splits`,
  `order_by_key_and_measure`).
- Polars and pyarrow are in the `dev` dependency group, so the Polars tests
  run in development environments.

## 0.8.0 - 2026-10-08

### Performance

- Interval merges now process every join group in one native call that
  releases the GIL and runs groups in parallel. On a 4,000-group benchmark
  (200k target rows, 800k data rows) Polars inputs went from 16.7s to 0.12s
  and pandas inputs from 2.9s to 0.12s; with a categorical `KeepLongest`
  action, from 22.7s to 0.17s (Polars) and 9.0s to 0.15s (pandas).
- Polars string columns are factorized natively for `KeepLongest`.
- Native kernels run serially on small inputs instead of waking the Rayon
  thread pool for every call.

### Changed

- Polars merges no longer match rows whose join key is missing, consistent
  with the pandas backend.
- `on_slk_intervals_polars(n_jobs=...)` now sizes the native thread pool; the
  Python thread pool was removed. Non-positive values raise `ValueError`.
- The Numba fallback notice is a one-time `RuntimeWarning` instead of a
  message printed on every call.

### Added

- `examples/merge/benchmark_backends.py` and a test that fails when Polars
  merges are more than 1.5 times slower than pandas.
- CI runs the Polars tests, Rust unit tests, and `cargo fmt --check`.

## 0.7.0 - 2026-09-29

### Performance

- Fused numeric interval overlap and aggregation in Rust.
- Reused categorical factorization across merge groups.
- Removed an extra native round trip from cross-section processing.
- Fused homogeneous bisection and stretch row expansion in Rust.

## 0.6.0 - 2026-09-16

### Changed

- Added native Rust routing for numeric and categorical interval merge actions.
- Added Polars support across the public dataframe APIs.
- Removed the Dask backend.

## 0.5.0 - 2026-09-01

### Added

- Added Rayon-backed Rust kernels for the heaviest segmentation, reshaping, and
  interval merge operations.
- Added native extension packaging for GitHub source installs and platform
  wheels.
- Added automated GitHub Release wheels for Windows x86-64 and Linux x86-64.

### Changed

- Rust is now used automatically when the native extension is available, with
  the existing Numba/Python implementations retained as a fallback.
- Added `pyroads.backend()` to report the active Rust or Python backend.
- Added developer documentation for building, testing, linting, and releasing
  the project.

## 0.4.0 - 2026-08-11

### Added

- Consolidated four Main Roads WA Python packages into `pyroads`:
  - `pyroads` road-data utilities;
  - `segmenter`;
  - `homogeneous-segmentation`;
  - `merge-segments`.
- Added public modules for segmentation, homogeneous segmentation, interval
  merging, mappings, reshaping, and road-network data retrieval.
- Added Numba-backed interval and segmentation kernels, with optimized merge
  and cross-section paths.
- Added an optional Polars merge backend.
- Added consolidated tests, examples, documentation images, and benchmarks.

### Changed

- Moved the former standalone APIs under the `pyroads` namespace while keeping
  compatibility options where practical.
- The optimized interval merge is now the default; `legacy=True` remains
  available for compatibility.
- Numba is a required dependency for the default implementation.
