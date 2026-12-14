use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

#[cfg(feature = "alloc-stats")]
mod allocations;
mod arrow_io;
mod checks;
mod encode;
mod homogeneous;
mod merge;
mod reshape;
mod segment;

// Below these sizes, waking the Rayon pool costs more than the work itself.
pub(crate) const PARALLEL_MIN_ITEMS: usize = 4_096;
const PARALLEL_MIN_ELEMENTS: usize = 65_536;

fn collect_indexed<T, F>(count: usize, parallel: bool, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if parallel {
        (0..count).into_par_iter().map(f).collect()
    } else {
        (0..count).map(f).collect()
    }
}

fn longest_overlap_positions_impl(
    output_from: &[f64],
    output_to: &[f64],
    source_from: &[f64],
    source_to: &[f64],
) -> Vec<i64> {
    let mut positions = vec![-1_i64; output_from.len()];
    let mut source_start = 0;
    for output_index in 0..output_from.len() {
        while source_start < source_from.len()
            && source_to[source_start] <= output_from[output_index]
        {
            source_start += 1;
        }
        let mut candidate = source_start;
        let mut best_overlap = 0.0;
        while candidate < source_from.len() && source_from[candidate] < output_to[output_index] {
            let overlap = output_to[output_index].min(source_to[candidate])
                - output_from[output_index].max(source_from[candidate]);
            if overlap > best_overlap {
                best_overlap = overlap;
                positions[output_index] = candidate as i64;
            }
            candidate += 1;
        }
    }
    positions
}

/// Longest-overlap search for many groups in one call. Group `g` matches
/// outputs `output_offsets[g]..output_offsets[g + 1]` against source rows
/// `source_starts[g]..source_ends[g]`. Returns absolute source positions, or
/// -1 where nothing overlaps.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn longest_overlap_positions_grouped<'py>(
    py: Python<'py>,
    output_from: PyReadonlyArray1<'py, f64>,
    output_to: PyReadonlyArray1<'py, f64>,
    output_offsets: PyReadonlyArray1<'py, i64>,
    source_from: PyReadonlyArray1<'py, f64>,
    source_to: PyReadonlyArray1<'py, f64>,
    source_starts: PyReadonlyArray1<'py, i64>,
    source_ends: PyReadonlyArray1<'py, i64>,
) -> PyResult<Py<PyArray1<i64>>> {
    let output_from = output_from.as_slice()?;
    let output_to = output_to.as_slice()?;
    let source_from = source_from.as_slice()?;
    let source_to = source_to.as_slice()?;
    if output_from.len() != output_to.len() || source_from.len() != source_to.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "interval start and end arrays must have matching lengths",
        ));
    }
    let output_offsets = to_offsets("output_offsets", output_offsets.as_slice()?)?;
    check_offsets("output_offsets", &output_offsets, output_from.len())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let source_starts = to_offsets("source_starts", source_starts.as_slice()?)?;
    let source_ends = to_offsets("source_ends", source_ends.as_slice()?)?;
    let groups = output_offsets.len() - 1;
    if source_starts.len() != groups
        || source_ends.len() != groups
        || source_starts
            .iter()
            .zip(&source_ends)
            .any(|(&start, &end)| start > end || end > source_from.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "source ranges must match the groups and lie within the source arrays",
        ));
    }

    let mut positions = vec![-1_i64; output_from.len()];
    py.detach(|| {
        with_threads(0, || {
            let chunks = split_by_offsets(&mut positions, &output_offsets, 1);
            let work = |(group, chunk): (usize, &mut [i64])| {
                let (start, end) = (output_offsets[group], output_offsets[group + 1]);
                let (source_start, source_end) = (source_starts[group], source_ends[group]);
                let found = longest_overlap_positions_impl(
                    &output_from[start..end],
                    &output_to[start..end],
                    &source_from[source_start..source_end],
                    &source_to[source_start..source_end],
                );
                for (slot, position) in chunk.iter_mut().zip(found) {
                    *slot = if position < 0 {
                        -1
                    } else {
                        position + source_start as i64
                    };
                }
            };
            if groups > 1 && output_from.len() >= PARALLEL_MIN_ITEMS {
                chunks.into_par_iter().enumerate().for_each(work);
            } else {
                chunks.into_iter().enumerate().for_each(work);
            }
        })
    })
    .map_err(segment::value_error)?;
    Ok(PyArray1::from_vec(py, positions).unbind())
}

#[derive(Default)]
struct OverlayRows {
    true_from: Vec<f64>,
    true_to: Vec<f64>,
    slk_from: Vec<f64>,
    slk_to: Vec<f64>,
    original_index: Vec<i64>,
    additional_index: Vec<i64>,
}

impl OverlayRows {
    fn append(&mut self, other: OverlayRows) {
        self.true_from.extend(other.true_from);
        self.true_to.extend(other.true_to);
        self.slk_from.extend(other.slk_from);
        self.slk_to.extend(other.slk_to);
        self.original_index.extend(other.original_index);
        self.additional_index.extend(other.additional_index);
    }
}

/// Sorted from/to events of two segmentations for one or more groups.
/// `event_type` is 0 for a from event and 1 for a to event; `df_num` is 0 for
/// the original segmentation and 1 for the additional one.
#[cfg(test)]
struct OverlayEvents<'a> {
    measure_true: &'a [f64],
    measure_slk: &'a [f64],
    event_type: &'a [i64],
    df_num: &'a [i64],
    original_index: &'a [i64],
}

#[cfg(test)]
impl OverlayEvents<'_> {
    /// Sweep events `start..end` and emit one row per interval covered by
    /// either segmentation.
    fn sweep(&self, start: usize, end: usize) -> OverlayRows {
        OverlayRows::sweep((start..end).map(|i| {
            (
                self.measure_true[i],
                self.measure_slk[i],
                self.df_num[i] as usize,
                if self.event_type[i] == 0 {
                    self.original_index[i]
                } else {
                    -1
                },
            )
        }))
    }
}

impl OverlayRows {
    fn sweep(events: impl Iterator<Item = (f64, f64, usize, i64)>) -> Self {
        let capacity = events.size_hint().0 / 2;
        let mut rows = OverlayRows {
            true_from: Vec::with_capacity(capacity),
            true_to: Vec::with_capacity(capacity),
            slk_from: Vec::with_capacity(capacity),
            slk_to: Vec::with_capacity(capacity),
            original_index: Vec::with_capacity(capacity),
            additional_index: Vec::with_capacity(capacity),
        };
        let mut active = [-1_i64; 2];
        let mut last_true = 0.0;
        let mut last_slk = 0.0;

        for (current_true, current_slk, part, position) in events {
            if current_true - last_true > 0.0
                && current_slk - last_slk > 0.0
                && (active[0] >= 0 || active[1] >= 0)
            {
                rows.true_from.push(last_true);
                rows.true_to.push(current_true);
                rows.slk_from.push(last_slk);
                rows.slk_to.push(current_slk);
                rows.original_index.push(active[0]);
                rows.additional_index.push(active[1]);
            }

            active[part] = position;
            last_true = current_true;
            last_slk = current_slk;
        }
        rows
    }
}

#[cfg(test)]
fn overlay_events_run(events: &OverlayEvents, offsets: &[usize]) -> (OverlayRows, Vec<i64>) {
    let groups = offsets.len().saturating_sub(1);
    let parallel = groups > 1 && events.measure_true.len() >= PARALLEL_MIN_ITEMS;
    let results = collect_indexed(groups, parallel, |group| {
        events.sweep(offsets[group], offsets[group + 1])
    });
    let mut combined = OverlayRows::default();
    let mut row_offsets = Vec::with_capacity(groups + 1);
    row_offsets.push(0_i64);
    for rows in results {
        combined.append(rows);
        row_offsets.push(combined.true_from.len() as i64);
    }
    (combined, row_offsets)
}

#[derive(Default)]
struct CrossSectionRows {
    normalised: bool,
    true_from: Vec<f64>,
    true_to: Vec<f64>,
    slk_from: Vec<f64>,
    slk_to: Vec<f64>,
    #[cfg(test)]
    path: Vec<i64>,
    source: Vec<i64>,
    overlap: Vec<f64>,
    section: Vec<i64>,
}

impl CrossSectionRows {
    #[cfg(test)]
    fn append(&mut self, other: CrossSectionRows, section_offset: i64) {
        self.true_from.extend(other.true_from);
        self.true_to.extend(other.true_to);
        self.slk_from.extend(other.slk_from);
        self.slk_to.extend(other.slk_to);
        self.path.extend(other.path);
        self.source.extend(other.source);
        self.overlap.extend(other.overlap);
        self.section.extend(
            other
                .section
                .into_iter()
                .map(|section| section + section_offset),
        );
    }
}

/// Events of one or more groups, each group sorted by true measure.
/// `event_type` is 0 for a start and 1 for an end.
struct CrossSectionEvents<'a> {
    measure_true: &'a [f64],
    measure_slk: &'a [f64],
    event_type: &'a [i64],
    path: &'a [i64],
    source: &'a [i64],
}

impl<'a> CrossSectionEvents<'a> {
    #[cfg(test)]
    fn slice(&self, start: usize, end: usize) -> CrossSectionEvents<'a> {
        CrossSectionEvents {
            measure_true: &self.measure_true[start..end],
            measure_slk: &self.measure_slk[start..end],
            event_type: &self.event_type[start..end],
            path: &self.path[start..end],
            source: &self.source[start..end],
        }
    }
}

struct CrossSectionSweep {
    paths: Vec<i64>,
    source_offset: i64,
    source_path: Vec<usize>,
    path_position: Vec<usize>,
    overlap: Vec<f64>,
    touched: Vec<usize>,
}

impl CrossSectionSweep {
    /// Emit sources that overlapped the current section, ordered by the
    /// position of their path in `section_paths` and then by source id.
    fn emit(
        &mut self,
        rows: &mut CrossSectionRows,
        section: i64,
        measure_true: (f64, f64),
        measure_slk: (f64, f64),
    ) {
        let (source_path, path_position) = (&self.source_path, &self.path_position);
        self.touched
            .sort_unstable_by_key(|&source| (path_position[source_path[source]], source));
        for (i, &source) in self.touched.iter().enumerate() {
            if !rows.normalised || i == 0 {
                rows.true_from.push(measure_true.0);
                rows.true_to.push(measure_true.1);
                rows.slk_from.push(measure_slk.0);
                rows.slk_to.push(measure_slk.1);
            }
            #[cfg(test)]
            rows.path.push(self.paths[self.source_path[source]]);
            rows.source.push(source as i64 + self.source_offset);
            rows.overlap.push(self.overlap[source]);
            rows.section.push(section);
            self.overlap[source] = 0.0;
        }
        self.touched.clear();
    }
}

/// Sweep one group and append its rows. Returns the number of sections emitted.
/// Path and source ids may be any values; sources must span at most
/// `event count` consecutive ids.
fn cross_sections_group(
    events: &CrossSectionEvents,
    rows: &mut CrossSectionRows,
) -> Result<i64, String> {
    let event_count = events.measure_true.len();
    if event_count == 0 {
        return Ok(0);
    }
    let mut paths = events.path.to_vec();
    paths.sort_unstable();
    paths.dedup();
    let source_offset = *events.source.iter().min().unwrap_or(&0);
    let source_span = events
        .source
        .iter()
        .map(|&source| (source - source_offset) as usize)
        .max()
        .map_or(0, |span| span + 1);
    if source_span > event_count {
        return Err("cross-section source ids must be dense within each group".to_string());
    }
    let path_count = paths.len();
    let mut sweep = CrossSectionSweep {
        paths,
        source_offset,
        source_path: vec![0; source_span],
        path_position: vec![0; path_count],
        overlap: vec![0.0; source_span],
        touched: Vec::new(),
    };
    let mut source_previous = vec![-1_i64; source_span];
    let mut source_next = vec![-1_i64; source_span];
    let mut path_head = vec![-1_i64; path_count];
    let mut path_tail = vec![-1_i64; path_count];
    let mut active_paths: Vec<usize> = Vec::with_capacity(path_count);
    let mut section_paths: Vec<usize> = Vec::with_capacity(path_count);
    let mut section_number = 0_i64;
    let mut section_true = (0.0, 0.0);
    let mut section_slk = (0.0, 0.0);

    for event_index in 0..event_count {
        if event_index > 0 && !active_paths.is_empty() {
            let interval_true = (
                events.measure_true[event_index - 1],
                events.measure_true[event_index],
            );
            let interval_slk = (
                events.measure_slk[event_index - 1],
                events.measure_slk[event_index],
            );
            if interval_true.1 > interval_true.0 && interval_slk.1 > interval_slk.0 {
                if section_paths.is_empty() || section_paths != active_paths {
                    if !section_paths.is_empty() {
                        sweep.emit(rows, section_number, section_true, section_slk);
                        section_number += 1;
                    }
                    section_true.0 = interval_true.0;
                    section_slk.0 = interval_slk.0;
                    section_paths.clone_from(&active_paths);
                    for (position, &path) in section_paths.iter().enumerate() {
                        sweep.path_position[path] = position;
                    }
                }
                section_true.1 = interval_true.1;
                section_slk.1 = interval_slk.1;
                let length = interval_true.1 - interval_true.0;
                for &path in &active_paths {
                    let mut source = path_head[path];
                    while source >= 0 {
                        let source_index = source as usize;
                        if sweep.overlap[source_index] == 0.0 {
                            sweep.touched.push(source_index);
                        }
                        sweep.overlap[source_index] += length;
                        source = source_next[source_index];
                    }
                }
            }
        }

        let path = sweep
            .paths
            .binary_search(&events.path[event_index])
            .unwrap_or_default();
        let source = (events.source[event_index] - source_offset) as usize;
        sweep.source_path[source] = path;
        if events.event_type[event_index] == 0 {
            source_previous[source] = path_tail[path];
            source_next[source] = -1;
            if path_tail[path] >= 0 {
                source_next[path_tail[path] as usize] = source as i64;
            } else {
                path_head[path] = source as i64;
                active_paths.push(path);
            }
            path_tail[path] = source as i64;
        } else {
            let previous_source = source_previous[source];
            let next_source = source_next[source];
            if previous_source >= 0 {
                source_next[previous_source as usize] = next_source;
            } else {
                path_head[path] = next_source;
            }
            if next_source >= 0 {
                source_previous[next_source as usize] = previous_source;
            } else {
                path_tail[path] = previous_source;
            }
            if path_head[path] < 0
                && let Some(position) = active_paths.iter().position(|&active| active == path)
            {
                active_paths.remove(position);
            }
        }
    }

    if section_paths.is_empty() {
        return Ok(0);
    }
    sweep.emit(rows, section_number, section_true, section_slk);
    Ok(section_number + 1)
}

#[cfg(test)]
fn cross_sections_run(
    events: &CrossSectionEvents,
    offsets: &[usize],
) -> Result<CrossSectionRows, String> {
    let groups = offsets.len().saturating_sub(1);
    let parallel = groups > 1 && events.measure_true.len() >= PARALLEL_MIN_ITEMS;
    let results = collect_indexed(groups, parallel, |group| {
        let mut rows = CrossSectionRows::default();
        let group_events = events.slice(offsets[group], offsets[group + 1]);
        cross_sections_group(&group_events, &mut rows).map(|sections| (rows, sections))
    });
    let mut combined = CrossSectionRows::default();
    let mut section_offset = 0;
    for result in results {
        let (rows, sections) = result?;
        combined.append(rows, section_offset);
        section_offset += sections;
    }
    Ok(combined)
}

/// Split `items` into consecutive row blocks described by `offsets`.
fn split_by_offsets<'a, T>(
    mut rest: &'a mut [T],
    offsets: &[usize],
    width: usize,
) -> Vec<&'a mut [T]> {
    let mut chunks = Vec::with_capacity(offsets.len().saturating_sub(1));
    for window in offsets.windows(2) {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut((window[1] - window[0]) * width);
        chunks.push(head);
        rest = tail;
    }
    chunks
}

fn output_length<T>(rows: usize, width: usize) -> Result<usize, String> {
    rows.checked_mul(width)
        .filter(|&n| std::alloc::Layout::array::<T>(n).is_ok())
        .ok_or_else(|| "output exceeds the addressable array size".into())
}

fn check_offsets(name: &str, offsets: &[usize], total: usize) -> Result<(), String> {
    if offsets.first() != Some(&0) || offsets.last() != Some(&total) {
        return Err(format!("{name} must start at 0 and end at {total}"));
    }
    if offsets.windows(2).any(|window| window[1] < window[0]) {
        return Err(format!("{name} must be non-decreasing"));
    }
    Ok(())
}

fn to_offsets(name: &str, offsets: &[i64]) -> PyResult<Vec<usize>> {
    offsets
        .iter()
        .map(|&offset| {
            usize::try_from(offset).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!("{name} must be non-negative"))
            })
        })
        .collect()
}

type IdPair = (Py<PyArray1<i64>>, Py<PyArray1<i64>>);
type Boundaries = (Py<PyArray1<f64>>, Py<PyArray1<i64>>);

/// The pool used for a non-default thread count. Only the most recently
/// requested width is kept, so repeated calls reuse its workers without
/// accumulating pools.
static SIZED_POOL: Mutex<Option<(usize, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

fn sized_pool(n_threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let mut cached = SIZED_POOL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((width, pool)) = cached.as_ref()
        && *width == n_threads
    {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|error| error.to_string())?,
    );
    *cached = Some((n_threads, Arc::clone(&pool)));
    Ok(pool)
}

static DEFAULT_THREADS: AtomicUsize = AtomicUsize::new(0);

#[pyfunction]
fn set_default_threads(n_threads: usize) {
    DEFAULT_THREADS.store(n_threads, AtomicOrdering::Relaxed);
}

/// The effective width of the default pool.
#[pyfunction]
fn global_num_threads() -> usize {
    match DEFAULT_THREADS.load(AtomicOrdering::Relaxed) {
        0 => rayon::current_num_threads(),
        width => width,
    }
}

/// A zero width inherits the process default, including for internal fallback kernels.
fn with_threads<R: Send>(n_threads: usize, f: impl FnOnce() -> R + Send) -> Result<R, String> {
    let n_threads = if n_threads == 0 {
        DEFAULT_THREADS.load(AtomicOrdering::Relaxed)
    } else {
        n_threads
    };
    if n_threads == 0 || n_threads == rayon::current_num_threads() {
        return Ok(f());
    }
    Ok(sized_pool(n_threads)?.install(f))
}

/// Reference implementation kept to test `linspace_steps_emit` against.
#[cfg(test)]
fn linspace_steps_impl(
    measure_from: f64,
    measure_to: f64,
    multiples: f64,
    minimum_length: f64,
) -> Vec<f64> {
    if measure_from > measure_to {
        return Vec::new();
    }
    let left = (measure_from / multiples).ceil();
    let right = (measure_to / multiples).floor();
    if right < left {
        return vec![measure_from, measure_to];
    }
    let count = (right - left) as usize;
    let mut result: Vec<f64> = (0..=count)
        .map(|index| (index as f64 + left) * multiples)
        .collect();
    if result.is_empty() {
        return vec![measure_from, measure_to];
    }
    if result[0] != measure_from {
        if ((result[0] - measure_from) * 1e6).round() / 1e6 < minimum_length {
            result[0] = measure_from;
        } else {
            result.insert(0, measure_from);
        }
    }
    let last = result.len() - 1;
    if result[last] != measure_to {
        if ((measure_to - result[last]) * 1e6).round() / 1e6 < minimum_length {
            result[last] = measure_to;
        } else {
            result.push(measure_to);
        }
    }
    result
}

/// Emit the values of `linspace_steps_impl` one at a time without allocating.
fn linspace_steps_emit(
    measure_from: f64,
    measure_to: f64,
    multiples: f64,
    minimum_length: f64,
    mut emit: impl FnMut(f64),
) {
    if measure_from > measure_to {
        return;
    }
    let left = (measure_from / multiples).ceil();
    let right = (measure_to / multiples).floor();
    if right < left {
        emit(measure_from);
        emit(measure_to);
        return;
    }
    let count = (right - left) as usize;
    let grid = |index: usize| (index as f64 + left) * multiples;
    let mut first = grid(0);
    let mut prepend = false;
    if first != measure_from {
        if ((first - measure_from) * 1e6).round() / 1e6 < minimum_length {
            first = measure_from;
        } else {
            prepend = true;
        }
    }
    let last = if count == 0 { first } else { grid(count) };
    let (mut replace_last, mut append) = (false, false);
    if last != measure_to {
        if ((measure_to - last) * 1e6).round() / 1e6 < minimum_length {
            replace_last = true;
        } else {
            append = true;
        }
    }
    if prepend {
        emit(measure_from);
    }
    for index in 0..=count {
        let value = if index == count && replace_last {
            measure_to
        } else if index == 0 {
            first
        } else {
            grid(index)
        };
        emit(value);
    }
    if append {
        emit(measure_to);
    }
}

#[pyfunction]
fn linspace_steps_batch<'py>(
    py: Python<'py>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    multiples: PyReadonlyArray1<'py, f64>,
    minimum_lengths: PyReadonlyArray1<'py, f64>,
) -> PyResult<Boundaries> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    let multiples = multiples.as_slice()?;
    let minimum_lengths = minimum_lengths.as_slice()?;
    let count = measure_from.len();
    if measure_to.len() != count || multiples.len() != count || minimum_lengths.len() != count {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "linspace batch arrays must have matching lengths",
        ));
    }
    let row = |index: usize, emit: &mut dyn FnMut(f64)| {
        linspace_steps_emit(
            measure_from[index],
            measure_to[index],
            multiples[index],
            minimum_lengths[index],
            emit,
        )
    };
    let (values, offsets) = py
        .detach(|| {
            with_threads(0, || {
                let counts: Vec<usize> =
                    collect_indexed(count, count >= PARALLEL_MIN_ITEMS, |index| {
                        let mut steps = 0;
                        row(index, &mut |_| steps += 1);
                        steps
                    });
                fill_rows(&counts, |index, slice: &mut [f64]| {
                    let mut position = 0;
                    row(index, &mut |value| {
                        slice[position] = value;
                        position += 1;
                    });
                })
            })
        })
        .and_then(|result| result)
        .map_err(segment::value_error)?;
    Ok((
        PyArray1::from_vec(py, values).unbind(),
        PyArray1::from_vec(py, offsets).unbind(),
    ))
}

/// Number of fixed-length parts covering `start..end`.
fn fixed_segment_count(start: f64, end: f64, segment_length: f64) -> usize {
    ((end - start) / segment_length).ceil().max(0.0) as usize
}

/// Allocate one output buffer for rows of known sizes and fill each row's
/// slice with `fill(row, slice)`, in parallel for large inputs.
fn fill_rows<T, F>(counts: &[usize], fill: F) -> Result<(Vec<T>, Vec<i64>), String>
where
    T: Default + Clone + Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0_usize);
    for &count in counts {
        offsets.push(
            offsets[offsets.len() - 1]
                .checked_add(count)
                .ok_or("output row count overflow")?,
        );
    }
    let total = output_length::<T>(offsets[counts.len()], 1)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|err| format!("cannot allocate {total} output values: {err}"))?;
    values.resize(total, T::default());
    let chunks = split_by_offsets(&mut values, &offsets, 1);
    let work = |(row, chunk): (usize, &mut [T])| fill(row, chunk);
    if counts.len() >= PARALLEL_MIN_ITEMS {
        chunks.into_par_iter().enumerate().for_each(work);
    } else {
        chunks.into_iter().enumerate().for_each(work);
    }
    Ok((
        values,
        offsets.into_iter().map(|offset| offset as i64).collect(),
    ))
}

fn check_fixed_segment_input(
    measure_from: &[f64],
    measure_to: &[f64],
    segment_length: f64,
) -> PyResult<()> {
    if measure_from.len() != measure_to.len() || segment_length <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fixed segment arrays must match and segment_length must be positive",
        ));
    }
    Ok(())
}

#[pyfunction]
fn fixed_segment_boundaries_batch<'py>(
    py: Python<'py>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    segment_length: f64,
) -> PyResult<Boundaries> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    check_fixed_segment_input(measure_from, measure_to, segment_length)?;
    let (values, offsets) = py
        .detach(|| {
            with_threads(0, || {
                let counts: Vec<usize> = measure_from
                    .iter()
                    .zip(measure_to)
                    .map(|(&start, &end)| {
                        fixed_segment_count(start, end, segment_length)
                            .checked_add(1)
                            .ok_or("boundary count overflow")
                    })
                    .collect::<Result<_, _>>()?;
                fill_rows(&counts, |row, boundaries: &mut [f64]| {
                    let start = measure_from[row];
                    let last = boundaries.len() - 1;
                    for (part, boundary) in boundaries[..last].iter_mut().enumerate() {
                        *boundary = start + part as f64 * segment_length;
                    }
                    boundaries[last] = measure_to[row];
                })
            })
        })
        .and_then(|result| result)
        .map_err(segment::value_error)?;
    Ok((
        PyArray1::from_vec(py, values).unbind(),
        PyArray1::from_vec(py, offsets).unbind(),
    ))
}

#[pyfunction]
fn fixed_segment_rows<'py>(
    py: Python<'py>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    segment_length: f64,
) -> PyResult<IdPair> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    check_fixed_segment_input(measure_from, measure_to, segment_length)?;
    let (source_indices, part_indices) = py
        .detach(|| {
            with_threads(0, || {
                let counts: Vec<usize> = measure_from
                    .iter()
                    .zip(measure_to)
                    .map(|(&start, &end)| fixed_segment_count(start, end, segment_length))
                    .collect();
                let (source_indices, _) = fill_rows(&counts, |row, sources: &mut [i64]| {
                    sources.fill(row as i64);
                })?;
                let (part_indices, _) = fill_rows(&counts, |_, parts: &mut [i64]| {
                    for (part, value) in parts.iter_mut().enumerate() {
                        *value = part as i64;
                    }
                })?;
                Ok((source_indices, part_indices))
            })
        })
        .and_then(|result| result)
        .map_err(segment::value_error)?;
    Ok((
        PyArray1::from_vec(py, source_indices).unbind(),
        PyArray1::from_vec(py, part_indices).unbind(),
    ))
}

fn segment_ids_impl(
    category_boundaries: &[u8],
    measure_from: &[f64],
    measure_to: &[f64],
    second_from: Option<&[f64]>,
    second_to: Option<&[f64]>,
) -> PyResult<Vec<i64>> {
    let count = category_boundaries.len();
    if measure_from.len() != count
        || measure_to.len() != count
        || second_from.is_some_and(|values| values.len() != count)
        || second_to.is_some_and(|values| values.len() != count)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "segment boundary arrays must have matching lengths",
        ));
    }
    let mut segment_ids = Vec::with_capacity(count);
    let mut segment_id = -1_i64;
    for index in 0..count {
        let starts_new_segment = index == 0
            || category_boundaries[index] != 0
            || (index > 0
                && rounded_thousand(measure_to[index - 1])
                    != rounded_thousand(measure_from[index]))
            || (index > 0
                && second_from.is_some_and(|values| {
                    rounded_thousand(second_to.expect("matching second_to")[index - 1])
                        != rounded_thousand(values[index])
                }));
        if starts_new_segment {
            segment_id += 1;
        }
        segment_ids.push(segment_id);
    }
    Ok(segment_ids)
}

fn rounded_thousand(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[pyfunction]
fn segment_ids_by_discontinuity<'py>(
    py: Python<'py>,
    category_boundaries: PyReadonlyArray1<'py, u8>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<i64>>> {
    let category_boundaries = category_boundaries.as_slice()?;
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    let values = if category_boundaries.is_empty() {
        Vec::new()
    } else {
        segment_ids_impl(category_boundaries, measure_from, measure_to, None, None)?
    };
    Ok(PyArray1::from_vec(py, values).unbind())
}

#[pyfunction]
fn segment_ids_by_true_discontinuity<'py>(
    py: Python<'py>,
    category_boundaries: PyReadonlyArray1<'py, u8>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    true_from: PyReadonlyArray1<'py, f64>,
    true_to: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<i64>>> {
    let category_boundaries = category_boundaries.as_slice()?;
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    let true_from = true_from.as_slice()?;
    let true_to = true_to.as_slice()?;
    let values = if category_boundaries.is_empty() {
        Vec::new()
    } else {
        segment_ids_impl(
            category_boundaries,
            measure_from,
            measure_to,
            Some(true_from),
            Some(true_to),
        )?
    };
    Ok(PyArray1::from_vec(py, values).unbind())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "alloc-stats")]
    m.add_function(wrap_pyfunction!(allocations::allocation_stats, m)?)?;
    m.add_function(wrap_pyfunction!(merge::merge_frames, m)?)?;
    m.add_function(wrap_pyfunction!(global_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_default_threads, m)?)?;
    m.add_function(wrap_pyfunction!(segment::cross_sections_frame, m)?)?;
    m.add_function(wrap_pyfunction!(segment::overlay_frames, m)?)?;
    m.add_function(wrap_pyfunction!(segment::check_measure, m)?)?;
    m.add_function(wrap_pyfunction!(segment::segment_ids_frame, m)?)?;
    m.add_function(wrap_pyfunction!(segment::max_length_frame, m)?)?;
    m.add_function(wrap_pyfunction!(homogeneous::homogeneous_rows, m)?)?;
    m.add_class::<homogeneous::HomogeneousRows>()?;
    m.add_function(wrap_pyfunction!(reshape::make_segments_frame, m)?)?;
    m.add_function(wrap_pyfunction!(reshape::stretch_frame, m)?)?;
    m.add_function(wrap_pyfunction!(reshape::segment_runs, m)?)?;
    m.add_function(wrap_pyfunction!(reshape::repeated_reductions, m)?)?;
    m.add_function(wrap_pyfunction!(reshape::interval_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(merge::group_ids, m)?)?;
    m.add_function(wrap_pyfunction!(linspace_steps_batch, m)?)?;
    m.add_function(wrap_pyfunction!(
        homogeneous::optimal_bisections_pq_full,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(homogeneous::homogeneous_splits, m)?)?;
    m.add_function(wrap_pyfunction!(segment_ids_by_discontinuity, m)?)?;
    m.add_function(wrap_pyfunction!(segment_ids_by_true_discontinuity, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_segment_boundaries_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_segment_rows, m)?)?;

    m.add_function(wrap_pyfunction!(homogeneous::cumulative_p, m)?)?;
    m.add_function(wrap_pyfunction!(homogeneous::cumulative_q, m)?)?;
    m.add_function(wrap_pyfunction!(longest_overlap_positions_grouped, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sized_pool_is_reused_for_the_same_width_only() {
        let first = sized_pool(3).unwrap();
        assert!(Arc::ptr_eq(&first, &sized_pool(3).unwrap()));
        let other = sized_pool(2).unwrap();
        assert_eq!(other.current_num_threads(), 2);
        assert!(!Arc::ptr_eq(&first, &sized_pool(3).unwrap()));
        assert_eq!(with_threads(2, rayon::current_num_threads).unwrap(), 2);
        assert_eq!(with_threads(0, || 7).unwrap(), 7);
        set_default_threads(2);
        let inherited = with_threads(0, rayon::current_num_threads);
        let overridden = with_threads(1, rayon::current_num_threads);
        set_default_threads(0);
        assert_eq!(inherited.unwrap(), 2);
        assert_eq!(overridden.unwrap(), 1);
    }

    #[test]
    fn cross_sections_emit_sections_in_path_order() {
        // Group 0: path 7 covers [0, 10], path 3 covers [5, 15].
        // Group 1: path 7 covers [0, 2].
        let measure = vec![0.0, 5.0, 10.0, 15.0, 0.0, 2.0];
        let events = CrossSectionEvents {
            measure_true: &measure,
            measure_slk: &measure,
            event_type: &[0, 0, 1, 1, 0, 1],
            path: &[7, 3, 7, 3, 7, 7],
            source: &[0, 1, 0, 1, 2, 2],
        };
        let rows = cross_sections_run(&events, &[0, 4, 6]).unwrap();
        assert_eq!(rows.section, vec![0, 1, 1, 2, 3]);
        assert_eq!(rows.path, vec![7, 7, 3, 3, 7]);
        assert_eq!(rows.source, vec![0, 0, 1, 1, 2]);
        assert_eq!(rows.overlap, vec![5.0, 5.0, 5.0, 5.0, 2.0]);
        assert_eq!(rows.true_from, vec![0.0, 5.0, 5.0, 10.0, 0.0]);
        assert_eq!(rows.true_to, vec![5.0, 10.0, 10.0, 15.0, 2.0]);
    }

    #[test]
    fn cross_sections_reject_sparse_sources() {
        let measure = vec![0.0, 1.0];
        let events = CrossSectionEvents {
            measure_true: &measure,
            measure_slk: &measure,
            event_type: &[0, 1],
            path: &[0, 0],
            source: &[0, 5],
        };
        assert!(cross_sections_run(&events, &[0, 2]).is_err());
    }

    #[test]
    fn overlay_events_sweep_each_group_separately() {
        // Group 0: original [0, 2], additional [1, 3]. Group 1: original [5, 6].
        let measure = vec![0.0, 1.0, 2.0, 3.0, 5.0, 6.0];
        let events = OverlayEvents {
            measure_true: &measure,
            measure_slk: &measure,
            event_type: &[0, 0, 1, 1, 0, 1],
            df_num: &[0, 1, 0, 1, 0, 0],
            original_index: &[0, 0, 0, 0, 1, 1],
        };
        let (rows, row_offsets) = overlay_events_run(&events, &[0, 4, 6]);
        assert_eq!(row_offsets, vec![0, 3, 4]);
        assert_eq!(rows.true_from, vec![0.0, 1.0, 2.0, 5.0]);
        assert_eq!(rows.true_to, vec![1.0, 2.0, 3.0, 6.0]);
        assert_eq!(rows.original_index, vec![0, 0, -1, 1]);
        assert_eq!(rows.additional_index, vec![-1, 0, 0, -1]);
    }

    #[test]
    fn fill_rows_writes_each_row_slice() {
        let (values, offsets) = fill_rows(&[2, 0, 3], |row, slice: &mut [i64]| {
            for (part, value) in slice.iter_mut().enumerate() {
                *value = row as i64 * 10 + part as i64;
            }
        })
        .unwrap();
        assert_eq!(values, vec![0, 1, 20, 21, 22]);
        assert_eq!(offsets, vec![0, 2, 2, 5]);
        assert_eq!(fixed_segment_count(0.0, 250.0, 100.0), 3);
        assert_eq!(fixed_segment_count(5.0, 5.0, 100.0), 0);
    }

    #[test]
    fn oversized_outputs_fail_before_allocation() {
        assert!(output_length::<f64>(usize::MAX / 2, 3).is_err());
        assert!(output_length::<f64>(usize::MAX / 8, 1).is_err());
        assert!(fill_rows(&[usize::MAX, 1], |_, _: &mut [i64]| unreachable!()).is_err());
    }

    #[test]
    fn linspace_steps_emit_matches_the_allocating_version() {
        let mut seed = 3_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / (1_u64 << 31) as f64
        };
        for case in 0..20_000 {
            let start = (next() * 1000.0 * 1000.0).round() / 1000.0;
            let end = if case % 50 == 0 {
                start
            } else {
                start + (next() * 3.0 * 1000.0).round() / 1000.0
            };
            let multiples = [0.1, 0.25, 0.5, 1.0][case % 4];
            let minimum = [0.0, 0.05, 0.3][case % 3];
            let mut streamed = Vec::new();
            linspace_steps_emit(start, end, multiples, minimum, |value| streamed.push(value));
            let expected = linspace_steps_impl(start, end, multiples, minimum);
            assert_eq!(
                streamed.len(),
                expected.len(),
                "{start} {end} {multiples} {minimum}"
            );
            for (left, right) in streamed.iter().zip(&expected) {
                assert!(
                    left.to_bits() == right.to_bits(),
                    "{start} {end} {multiples} {minimum}"
                );
            }
        }
    }
}
