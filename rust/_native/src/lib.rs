use std::cmp::Ordering;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;

type OverlapResult = (Vec<i64>, Vec<i64>, Vec<f64>);

const AGG_AVERAGE: i64 = 3;
const AGG_LENGTH_WEIGHTED_AVERAGE: i64 = 4;
const AGG_LENGTH_WEIGHTED_PERCENTILE: i64 = 5;
const AGG_FIRST: i64 = 6;
const AGG_SUM_PROPORTION_OF_DATA: i64 = 7;
const AGG_SUM_PROPORTION_OF_TARGET: i64 = 8;
const AGG_SUM: i64 = 9;
const AGG_INDEX_OF_MAX: i64 = 10;
const AGG_INDEX_OF_MIN: i64 = 11;
const AGG_MIN: i64 = 12;
const AGG_MAX: i64 = 13;
const AGG_KEEP_LONGEST_SEGMENT: i64 = 1;
const AGG_KEEP_LONGEST: i64 = 2;

// Below these sizes, waking the Rayon pool costs more than the work itself.
const PARALLEL_MIN_ITEMS: usize = 4_096;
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

fn for_each_indexed_mut<T, F>(items: &mut [T], parallel: bool, f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    if parallel {
        items
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, item)| f(index, item));
    } else {
        items
            .iter_mut()
            .enumerate()
            .for_each(|(index, item)| f(index, item));
    }
}

fn for_each_chunk_mut<T, F>(items: &mut [T], chunk_size: usize, parallel: bool, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if parallel {
        items
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(index, chunk)| f(index, chunk));
    } else {
        items
            .chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(index, chunk)| f(index, chunk));
    }
}

fn weighted_percentile(values: &[f64], weights: &[f64], percentile: f64) -> f64 {
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .zip(weights.iter())
        .filter_map(|(&value, &weight)| {
            if value.is_nan() || weight <= 0.0 {
                None
            } else {
                Some((value, weight))
            }
        })
        .collect();
    if pairs.is_empty() {
        return f64::NAN;
    }
    if pairs.len() == 1 {
        return pairs[0].0;
    }
    pairs.sort_unstable_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(Ordering::Equal));
    let mut coordinates = vec![0.0; pairs.len()];
    let mut cumulative = 0.0;
    for index in 1..pairs.len() {
        cumulative += (pairs[index - 1].1 + pairs[index].1) * 0.5;
        coordinates[index] = cumulative;
    }
    let total = coordinates[pairs.len() - 1];
    if total <= 0.0 {
        return pairs[pairs.len() - 1].0;
    }
    for coordinate in &mut coordinates {
        *coordinate /= total;
    }
    if percentile <= coordinates[0] {
        return pairs[0].0;
    }
    if percentile >= coordinates[pairs.len() - 1] {
        return pairs[pairs.len() - 1].0;
    }
    for index in 1..pairs.len() {
        if coordinates[index] >= percentile {
            let x0 = coordinates[index - 1];
            let x1 = coordinates[index];
            if x1 == x0 {
                return pairs[index - 1].0;
            }
            let fraction = (percentile - x0) / (x1 - x0);
            return pairs[index - 1].0 + fraction * (pairs[index].0 - pairs[index - 1].0);
        }
    }
    pairs[pairs.len() - 1].0
}

fn aggregate_target(
    values: &[f64],
    overlaps: &[f64],
    data_lengths: &[f64],
    original_indices: &[i64],
    target_length: f64,
    agg_type: i64,
    percentile: f64,
) -> f64 {
    match agg_type {
        AGG_AVERAGE => {
            let valid: Vec<f64> = values
                .iter()
                .copied()
                .filter(|value| !value.is_nan())
                .collect();
            if valid.is_empty() {
                f64::NAN
            } else {
                valid.iter().sum::<f64>() / valid.len() as f64
            }
        }
        AGG_LENGTH_WEIGHTED_AVERAGE => {
            let (sum, weight) = values.iter().zip(overlaps).fold(
                (0.0, 0.0),
                |(sum, weight), (&value, &overlap)| {
                    if value.is_nan() || overlap <= 0.0 {
                        (sum, weight)
                    } else {
                        (sum + value * overlap, weight + overlap)
                    }
                },
            );
            if weight == 0.0 {
                f64::NAN
            } else {
                sum / weight
            }
        }
        AGG_LENGTH_WEIGHTED_PERCENTILE => weighted_percentile(values, overlaps, percentile),
        AGG_FIRST => values
            .iter()
            .zip(original_indices)
            .filter(|(value, _)| !value.is_nan())
            .min_by_key(|(_, index)| *index)
            .map(|(value, _)| *value)
            .unwrap_or(f64::NAN),
        AGG_SUM => {
            let mut sum = 0.0;
            let mut found = false;
            for &value in values {
                if !value.is_nan() {
                    sum += value;
                    found = true;
                }
            }
            if found { sum } else { f64::NAN }
        }
        AGG_SUM_PROPORTION_OF_DATA => {
            let mut sum = 0.0;
            let mut found = false;
            for ((&value, &overlap), &length) in values.iter().zip(overlaps).zip(data_lengths) {
                if !value.is_nan() && length > 0.0 {
                    sum += value * overlap / length;
                    found = true;
                }
            }
            if found { sum } else { f64::NAN }
        }
        AGG_SUM_PROPORTION_OF_TARGET => {
            if target_length <= 0.0 {
                return f64::NAN;
            }
            let mut sum = 0.0;
            let mut found = false;
            for (&value, &overlap) in values.iter().zip(overlaps) {
                if !value.is_nan() {
                    sum += value * overlap;
                    found = true;
                }
            }
            if found { sum / target_length } else { f64::NAN }
        }
        AGG_MAX | AGG_INDEX_OF_MAX => {
            let mut best_value = f64::NEG_INFINITY;
            let mut best_index = -1;
            for (&value, &index) in values.iter().zip(original_indices) {
                if !value.is_nan() && value > best_value {
                    best_value = value;
                    best_index = index;
                }
            }
            if best_index < 0 {
                f64::NAN
            } else if agg_type == AGG_MAX {
                best_value
            } else {
                best_index as f64
            }
        }
        AGG_MIN | AGG_INDEX_OF_MIN => {
            let mut best_value = f64::INFINITY;
            let mut best_index = -1;
            for (&value, &index) in values.iter().zip(original_indices) {
                if !value.is_nan() && value < best_value {
                    best_value = value;
                    best_index = index;
                }
            }
            if best_index < 0 {
                f64::NAN
            } else if agg_type == AGG_MIN {
                best_value
            } else {
                best_index as f64
            }
        }
        AGG_KEEP_LONGEST_SEGMENT => {
            let mut best_overlap = -1.0;
            let mut best_value = f64::NAN;
            for (&value, &overlap) in values.iter().zip(overlaps) {
                if !value.is_nan() && overlap > best_overlap {
                    best_overlap = overlap;
                    best_value = value;
                }
            }
            best_value
        }
        AGG_KEEP_LONGEST => {
            let mut totals: Vec<(f64, f64, usize)> = Vec::new();
            for (order, (&value, &overlap)) in values.iter().zip(overlaps).enumerate() {
                if value.is_nan() {
                    continue;
                }
                if let Some((_, total, _)) = totals
                    .iter_mut()
                    .find(|(candidate, _, _)| *candidate == value)
                {
                    *total += overlap;
                } else {
                    totals.push((value, overlap, order));
                }
            }
            let mut best_value = f64::NAN;
            let mut best_total = -1.0;
            let mut best_order = usize::MAX;
            for (value, total, order) in totals {
                let tied = (total - best_total).abs() <= 1e-8 + 1e-5 * best_total.abs();
                if total > best_total || (tied && order < best_order) {
                    best_value = value;
                    best_total = total;
                    best_order = order;
                }
            }
            best_value
        }
        _ => f64::NAN,
    }
}

#[pyfunction]
fn cumulative_p<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let data = data.as_slice()?;
    if data.len() < 2 {
        return Ok(PyArray1::from_vec(py, Vec::new()).unbind());
    }
    let n = data.len() - 1;
    let mut left_sum = vec![0.0; n];
    let mut right_sum = vec![0.0; n];
    let mut left_square_sum = vec![0.0; n];
    let mut right_square_sum = vec![0.0; n];
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    for index in 0..n {
        sum += data[index];
        square_sum += data[index] * data[index];
        left_sum[index] = sum;
        left_square_sum[index] = square_sum;
    }
    sum = 0.0;
    square_sum = 0.0;
    for index in (0..n).rev() {
        let data_index = index + 1;
        sum += data[data_index];
        square_sum += data[data_index] * data[data_index];
        right_sum[index] = sum;
        right_square_sum[index] = square_sum;
    }
    let result: Vec<f64> = collect_indexed(n, n >= PARALLEL_MIN_ELEMENTS, |index| {
        let left_n = (index + 1) as f64;
        let right_n = (n - index) as f64;
        let left = ((left_n * left_square_sum[index] / (left_sum[index] * left_sum[index]) - 1.0)
            * left_n
            / (left_n - 1.0))
            .sqrt();
        let right = ((right_n * right_square_sum[index] / (right_sum[index] * right_sum[index])
            - 1.0)
            * right_n
            / (right_n - 1.0))
            .sqrt();
        (left + right) / 2.0
    });
    Ok(PyArray1::from_vec(py, result).unbind())
}

#[pyfunction]
fn cumulative_q<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let data = data.as_slice()?;
    if data.len() < 2 {
        return Ok(PyArray1::from_vec(py, Vec::new()).unbind());
    }
    let n = data.len() - 1;
    let mut left_sum = vec![0.0; n];
    let mut right_sum = vec![0.0; n];
    let mut left_square_sum = vec![0.0; n];
    let mut right_square_sum = vec![0.0; n];
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    for index in 0..n {
        sum += data[index];
        square_sum += data[index] * data[index];
        left_sum[index] = sum;
        left_square_sum[index] = square_sum;
    }
    sum = 0.0;
    square_sum = 0.0;
    for index in (0..n).rev() {
        let data_index = index + 1;
        sum += data[data_index];
        square_sum += data[data_index] * data[data_index];
        right_sum[index] = sum;
        right_square_sum[index] = square_sum;
    }
    let total_sum: f64 = data.iter().sum();
    let total_square_sum: f64 = data.iter().map(|value| value * value).sum();
    let denominator = total_square_sum - total_sum * total_sum / data.len() as f64;
    let result: Vec<f64> = collect_indexed(n, n >= PARALLEL_MIN_ELEMENTS, |index| {
        let left_n = (index + 1) as f64;
        let right_n = (n - index) as f64;
        1.0 - ((left_square_sum[index] - left_sum[index] * left_sum[index] / left_n)
            + (right_square_sum[index] - right_sum[index] * right_sum[index] / right_n))
            / denominator
    });
    Ok(PyArray1::from_vec(py, result).unbind())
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

#[pyfunction]
fn longest_overlap_positions<'py>(
    py: Python<'py>,
    output_from: PyReadonlyArray1<'py, f64>,
    output_to: PyReadonlyArray1<'py, f64>,
    source_from: PyReadonlyArray1<'py, f64>,
    source_to: PyReadonlyArray1<'py, f64>,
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
    let positions = longest_overlap_positions_impl(output_from, output_to, source_from, source_to);
    Ok(PyArray1::from_vec(py, positions).unbind())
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
    });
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

    #[allow(clippy::type_complexity)]
    fn into_python(
        self,
        py: Python<'_>,
    ) -> (
        Py<PyArray1<f64>>,
        Py<PyArray1<f64>>,
        Py<PyArray1<f64>>,
        Py<PyArray1<f64>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<i64>>,
    ) {
        (
            PyArray1::from_vec(py, self.true_from).unbind(),
            PyArray1::from_vec(py, self.true_to).unbind(),
            PyArray1::from_vec(py, self.slk_from).unbind(),
            PyArray1::from_vec(py, self.slk_to).unbind(),
            PyArray1::from_vec(py, self.original_index).unbind(),
            PyArray1::from_vec(py, self.additional_index).unbind(),
        )
    }
}

/// Sorted from/to events of two segmentations for one or more groups.
/// `event_type` is 0 for a from event and 1 for a to event; `df_num` is 0 for
/// the original segmentation and 1 for the additional one.
struct OverlayEvents<'a> {
    measure_true: &'a [f64],
    measure_slk: &'a [f64],
    event_type: &'a [i64],
    df_num: &'a [i64],
    original_index: &'a [i64],
}

impl<'a> OverlayEvents<'a> {
    fn new(
        measure_true: &'a [f64],
        measure_slk: &'a [f64],
        event_type: &'a [i64],
        df_num: &'a [i64],
        original_index: &'a [i64],
    ) -> PyResult<Self> {
        let count = measure_true.len();
        if measure_slk.len() != count
            || event_type.len() != count
            || df_num.len() != count
            || original_index.len() != count
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "overlay event arrays must have matching lengths",
            ));
        }
        Ok(OverlayEvents {
            measure_true,
            measure_slk,
            event_type,
            df_num,
            original_index,
        })
    }

    /// Sweep events `start..end` and emit one row per interval covered by
    /// either segmentation.
    fn sweep(&self, start: usize, end: usize) -> OverlayRows {
        let capacity = (end - start).saturating_sub(1);
        let mut rows = OverlayRows {
            true_from: Vec::with_capacity(capacity),
            true_to: Vec::with_capacity(capacity),
            slk_from: Vec::with_capacity(capacity),
            slk_to: Vec::with_capacity(capacity),
            original_index: Vec::with_capacity(capacity),
            additional_index: Vec::with_capacity(capacity),
        };
        let mut original_index = -1_i64;
        let mut additional_index = -1_i64;
        let mut last_true = 0.0;
        let mut last_slk = 0.0;

        for row_index in start..end {
            let current_true = self.measure_true[row_index];
            let current_slk = self.measure_slk[row_index];
            if row_index > start
                && current_true - last_true > 0.0
                && current_slk - last_slk > 0.0
                && (original_index >= 0 || additional_index >= 0)
            {
                rows.true_from.push(last_true);
                rows.true_to.push(current_true);
                rows.slk_from.push(last_slk);
                rows.slk_to.push(current_slk);
                rows.original_index.push(original_index);
                rows.additional_index.push(additional_index);
            }

            if self.event_type[row_index] == 0 {
                if self.df_num[row_index] == 0 {
                    original_index = self.original_index[row_index];
                } else {
                    additional_index = self.original_index[row_index];
                }
            } else if self.df_num[row_index] == 0 {
                original_index = -1;
            } else {
                additional_index = -1;
            }

            last_true = current_true;
            last_slk = current_slk;
        }
        rows
    }
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn overlay_events<'py>(
    py: Python<'py>,
    event_measure_true: PyReadonlyArray1<'py, f64>,
    event_measure_slk: PyReadonlyArray1<'py, f64>,
    event_type: PyReadonlyArray1<'py, i64>,
    event_df_num: PyReadonlyArray1<'py, i64>,
    event_original_index: PyReadonlyArray1<'py, i64>,
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
)> {
    let events = OverlayEvents::new(
        event_measure_true.as_slice()?,
        event_measure_slk.as_slice()?,
        event_type.as_slice()?,
        event_df_num.as_slice()?,
        event_original_index.as_slice()?,
    )?;
    Ok(events.sweep(0, events.measure_true.len()).into_python(py))
}

/// Sweep every group in one call, releasing the GIL. Returns the six arrays
/// of `overlay_events` for all groups concatenated, plus `row_offsets`: the
/// rows of group `g` are `row_offsets[g]..row_offsets[g + 1]`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn overlay_events_batch<'py>(
    py: Python<'py>,
    event_measure_true: PyReadonlyArray1<'py, f64>,
    event_measure_slk: PyReadonlyArray1<'py, f64>,
    event_type: PyReadonlyArray1<'py, i64>,
    event_df_num: PyReadonlyArray1<'py, i64>,
    event_original_index: PyReadonlyArray1<'py, i64>,
    group_offsets: PyReadonlyArray1<'py, i64>,
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
)> {
    let events = OverlayEvents::new(
        event_measure_true.as_slice()?,
        event_measure_slk.as_slice()?,
        event_type.as_slice()?,
        event_df_num.as_slice()?,
        event_original_index.as_slice()?,
    )?;
    let offsets = to_offsets("group_offsets", group_offsets.as_slice()?)?;
    check_offsets("group_offsets", &offsets, events.measure_true.len())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let (rows, row_offsets) = py.detach(|| overlay_events_run(&events, &offsets));
    let (true_from, true_to, slk_from, slk_to, original_index, additional_index) =
        rows.into_python(py);
    Ok((
        true_from,
        true_to,
        slk_from,
        slk_to,
        original_index,
        additional_index,
        PyArray1::from_vec(py, row_offsets).unbind(),
    ))
}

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
    true_from: Vec<f64>,
    true_to: Vec<f64>,
    slk_from: Vec<f64>,
    slk_to: Vec<f64>,
    path: Vec<i64>,
    source: Vec<i64>,
    overlap: Vec<f64>,
    section: Vec<i64>,
}

impl CrossSectionRows {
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
    fn validate(&self) -> Result<(), String> {
        let count = self.measure_true.len();
        if self.measure_slk.len() != count
            || self.event_type.len() != count
            || self.path.len() != count
            || self.source.len() != count
        {
            return Err("cross-section event arrays must have matching lengths".to_string());
        }
        Ok(())
    }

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
        for &source in &self.touched {
            rows.true_from.push(measure_true.0);
            rows.true_to.push(measure_true.1);
            rows.slk_from.push(measure_slk.0);
            rows.slk_to.push(measure_slk.1);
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
            if path_head[path] < 0 {
                if let Some(position) = active_paths.iter().position(|&active| active == path) {
                    active_paths.remove(position);
                }
            }
        }
    }

    if section_paths.is_empty() {
        return Ok(0);
    }
    sweep.emit(rows, section_number, section_true, section_slk);
    Ok(section_number + 1)
}

/// Sweep every group in one call, releasing the GIL. Section numbers run
/// consecutively across groups. Returns
/// `(true_from, true_to, slk_from, slk_to, path, source, overlap, section)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn cross_sections_batch<'py>(
    py: Python<'py>,
    event_measure_true: PyReadonlyArray1<'py, f64>,
    event_measure_slk: PyReadonlyArray1<'py, f64>,
    event_type: PyReadonlyArray1<'py, i64>,
    event_path: PyReadonlyArray1<'py, i64>,
    event_source: PyReadonlyArray1<'py, i64>,
    group_offsets: PyReadonlyArray1<'py, i64>,
) -> PyResult<(
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
)> {
    let events = CrossSectionEvents {
        measure_true: event_measure_true.as_slice()?,
        measure_slk: event_measure_slk.as_slice()?,
        event_type: event_type.as_slice()?,
        path: event_path.as_slice()?,
        source: event_source.as_slice()?,
    };
    events
        .validate()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let offsets = to_offsets("group_offsets", group_offsets.as_slice()?)?;
    check_offsets("group_offsets", &offsets, events.measure_true.len())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let rows = py
        .detach(|| cross_sections_run(&events, &offsets))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, rows.true_from).unbind(),
        PyArray1::from_vec(py, rows.true_to).unbind(),
        PyArray1::from_vec(py, rows.slk_from).unbind(),
        PyArray1::from_vec(py, rows.slk_to).unbind(),
        PyArray1::from_vec(py, rows.path).unbind(),
        PyArray1::from_vec(py, rows.source).unbind(),
        PyArray1::from_vec(py, rows.overlap).unbind(),
        PyArray1::from_vec(py, rows.section).unbind(),
    ))
}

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

/// Minimum data start over positions of the end-sorted data order. NaN starts
/// are stored as -inf so they are never skipped (they can still overlap).
struct StartMinTree {
    size: usize,
    count: usize,
    nodes: Vec<f64>,
}

impl StartMinTree {
    fn new(starts: impl ExactSizeIterator<Item = f64>) -> Self {
        let count = starts.len();
        let size = count.next_power_of_two().max(1);
        let mut nodes = vec![f64::INFINITY; 2 * size];
        for (position, start) in starts.enumerate() {
            nodes[size + position] = if start.is_nan() {
                f64::NEG_INFINITY
            } else {
                start
            };
        }
        for node in (1..size).rev() {
            nodes[node] = nodes[2 * node].min(nodes[2 * node + 1]);
        }
        StartMinTree { size, count, nodes }
    }

    /// Smallest position `>= position` whose start is below `threshold`, or `count`.
    fn next_below(&self, position: usize, threshold: f64) -> usize {
        if position >= self.count {
            return self.count;
        }
        let mut node = position + self.size;
        while self.nodes[node] >= threshold {
            while node & 1 == 1 {
                node >>= 1;
            }
            if node == 0 {
                return self.count;
            }
            node += 1;
        }
        while node < self.size {
            node *= 2;
            if self.nodes[node] >= threshold {
                node += 1;
            }
        }
        (node - self.size).min(self.count)
    }
}

/// Consecutive non-overlapping candidates scanned before jumping with the tree.
const OVERLAP_SCAN_MISSES: usize = 16;

/// Return every overlapping `(target, data, overlap)` triple. For each target,
/// pairs are emitted in order of data end (the order of a forward scan over
/// the end-sorted data), which fixes the floating-point order of later sums.
fn find_overlaps(
    tgt_starts: &[f64],
    tgt_ends: &[f64],
    data_starts: &[f64],
    data_ends: &[f64],
) -> OverlapResult {
    let mut data_order: Vec<usize> = (0..data_ends.len()).collect();
    data_order.sort_unstable_by(|&left, &right| {
        data_ends[left]
            .partial_cmp(&data_ends[right])
            .unwrap_or(Ordering::Equal)
    });
    let sorted_starts: Vec<f64> = data_order.iter().map(|&row| data_starts[row]).collect();
    let tree = StartMinTree::new(sorted_starts.iter().copied());
    let capacity = tgt_starts.len().saturating_mul(5).max(1000);
    let mut target_indices = Vec::with_capacity(capacity);
    let mut data_indices = Vec::with_capacity(capacity);
    let mut overlap_lengths = Vec::with_capacity(capacity);

    for (target_index, (&target_start, &target_end)) in
        tgt_starts.iter().zip(tgt_ends.iter()).enumerate()
    {
        if target_end <= target_start {
            continue;
        }
        let mut position = 0;
        let mut high = data_order.len();
        while position < high {
            let middle = (position + high) / 2;
            if data_ends[data_order[middle]] <= target_start {
                position = middle + 1;
            } else {
                high = middle;
            }
        }
        let mut misses = 0;
        // Data is sorted by end, so every later row ends after target_start;
        // a row overlaps when it also starts before target_end. Scan forward,
        // and after a run of misses jump to the next row starting early enough.
        while position < data_order.len() {
            if misses >= OVERLAP_SCAN_MISSES {
                position = tree.next_below(position, target_end);
                misses = 0;
                if position >= data_order.len() {
                    break;
                }
            }
            let data_start = sorted_starts[position];
            if data_start >= target_end {
                misses += 1;
                position += 1;
                continue;
            }
            let data_index = data_order[position];
            let overlap_length =
                target_end.min(data_ends[data_index]) - target_start.max(data_start);
            if overlap_length > 0.0 {
                target_indices.push(target_index as i64);
                data_indices.push(data_index as i64);
                overlap_lengths.push(overlap_length);
            }
            misses = 0;
            position += 1;
        }
    }
    (target_indices, data_indices, overlap_lengths)
}

#[pyfunction]
fn find_overlapping_intervals<'py>(
    py: Python<'py>,
    tgt_starts: PyReadonlyArray1<'py, f64>,
    tgt_ends: PyReadonlyArray1<'py, f64>,
    data_starts: PyReadonlyArray1<'py, f64>,
    data_ends: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<i64>>, Py<PyArray1<f64>>)> {
    let tgt_starts = tgt_starts.as_slice()?;
    let tgt_ends = tgt_ends.as_slice()?;
    let data_starts = data_starts.as_slice()?;
    let data_ends = data_ends.as_slice()?;

    if tgt_starts.len() != tgt_ends.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target start and end arrays must have the same length",
        ));
    }
    if data_starts.len() != data_ends.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "data start and end arrays must have the same length",
        ));
    }

    let (target_indices, data_indices, overlap_lengths) =
        find_overlaps(tgt_starts, tgt_ends, data_starts, data_ends);

    Ok((
        PyArray1::from_vec(py, target_indices).unbind(),
        PyArray1::from_vec(py, data_indices).unbind(),
        PyArray1::from_vec(py, overlap_lengths).unbind(),
    ))
}

#[pyfunction]
fn find_overlapping_intervals_parallel<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyList>,
) -> PyResult<Vec<(Py<PyArray1<i64>>, Py<PyArray1<i64>>, Py<PyArray1<f64>>)>> {
    let owned_groups: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = groups
        .iter()
        .map(|group| {
            let tuple = group.cast::<PyTuple>()?;
            if tuple.len() != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "each overlap group must contain four arrays",
                ));
            }
            let target_starts = tuple.get_item(0)?.extract::<PyReadonlyArray1<'_, f64>>()?;
            let target_ends = tuple.get_item(1)?.extract::<PyReadonlyArray1<'_, f64>>()?;
            let data_starts = tuple.get_item(2)?.extract::<PyReadonlyArray1<'_, f64>>()?;
            let data_ends = tuple.get_item(3)?.extract::<PyReadonlyArray1<'_, f64>>()?;
            let target_starts = target_starts.as_slice()?.to_vec();
            let target_ends = target_ends.as_slice()?.to_vec();
            let data_starts = data_starts.as_slice()?.to_vec();
            let data_ends = data_ends.as_slice()?.to_vec();
            if target_starts.len() != target_ends.len() || data_starts.len() != data_ends.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "interval start and end arrays must have matching lengths",
                ));
            }
            Ok((target_starts, target_ends, data_starts, data_ends))
        })
        .collect::<PyResult<_>>()?;

    let results = py.detach(|| {
        owned_groups
            .par_iter()
            .map(|(target_starts, target_ends, data_starts, data_ends)| {
                find_overlaps(target_starts, target_ends, data_starts, data_ends)
            })
            .collect::<Vec<_>>()
    });

    Ok(results
        .into_iter()
        .map(|(target_indices, data_indices, overlap_lengths)| {
            (
                PyArray1::from_vec(py, target_indices).unbind(),
                PyArray1::from_vec(py, data_indices).unbind(),
                PyArray1::from_vec(py, overlap_lengths).unbind(),
            )
        })
        .collect())
}

#[pyfunction]
fn aggregate_all_targets_numeric<'py>(
    py: Python<'py>,
    n_targets: usize,
    target_indices: PyReadonlyArray1<'py, i64>,
    data_indices: PyReadonlyArray1<'py, i64>,
    overlap_lengths: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    data_lengths: PyReadonlyArray1<'py, f64>,
    original_indices: PyReadonlyArray1<'py, i64>,
    target_lengths: PyReadonlyArray1<'py, f64>,
    agg_type: i64,
    percentile: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let target_indices = target_indices.as_slice()?;
    let data_indices = data_indices.as_slice()?;
    let overlap_lengths = overlap_lengths.as_slice()?;
    let values = values.as_slice()?;
    let data_lengths = data_lengths.as_slice()?;
    let original_indices = original_indices.as_slice()?;
    let target_lengths = target_lengths.as_slice()?;
    if target_indices.len() != data_indices.len() || target_indices.len() != overlap_lengths.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "overlap arrays must have matching lengths",
        ));
    }
    if values.len() != data_lengths.len() || values.len() != original_indices.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "data arrays must have matching lengths",
        ));
    }
    if target_lengths.len() != n_targets {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target_lengths must match n_targets",
        ));
    }

    let mut offsets = vec![0usize; n_targets + 1];
    for &target_index in target_indices {
        if target_index < 0 || target_index as usize >= n_targets {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target index is out of bounds",
            ));
        }
        offsets[target_index as usize + 1] += 1;
    }
    for target in 0..n_targets {
        offsets[target + 1] += offsets[target];
    }
    let mut grouped_data_indices = vec![0usize; data_indices.len()];
    let mut grouped_overlaps = vec![0.0; overlap_lengths.len()];
    let mut positions = offsets[..n_targets].to_vec();
    for (position, (&target_index, &data_index)) in
        target_indices.iter().zip(data_indices).enumerate()
    {
        if data_index < 0 || data_index as usize >= values.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "data index is out of bounds",
            ));
        }
        let target = target_index as usize;
        let output_position = positions[target];
        grouped_data_indices[output_position] = data_index as usize;
        grouped_overlaps[output_position] = overlap_lengths[position];
        positions[target] += 1;
    }

    let mut results = vec![f64::NAN; n_targets];
    for_each_indexed_mut(
        &mut results,
        n_targets >= PARALLEL_MIN_ITEMS,
        |target, result| {
            let start = offsets[target];
            let end = offsets[target + 1];
            if start == end {
                return;
            }
            let mut target_values = Vec::with_capacity(end - start);
            let mut target_overlaps = Vec::with_capacity(end - start);
            let mut target_data_lengths = Vec::with_capacity(end - start);
            let mut target_original_indices = Vec::with_capacity(end - start);
            for position in start..end {
                let data_index = grouped_data_indices[position];
                target_values.push(values[data_index]);
                target_overlaps.push(grouped_overlaps[position]);
                target_data_lengths.push(data_lengths[data_index]);
                target_original_indices.push(original_indices[data_index]);
            }
            *result = aggregate_target(
                &target_values,
                &target_overlaps,
                &target_data_lengths,
                &target_original_indices,
                target_lengths[target],
                agg_type,
                percentile,
            );
        },
    );

    Ok(PyArray1::from_vec(py, results).unbind())
}

#[pyfunction]
fn aggregate_all_targets_numeric_batch<'py>(
    py: Python<'py>,
    n_targets: usize,
    target_indices: PyReadonlyArray1<'py, i64>,
    data_indices: PyReadonlyArray1<'py, i64>,
    overlap_lengths: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray2<'py, f64>,
    data_lengths: PyReadonlyArray1<'py, f64>,
    original_indices: PyReadonlyArray1<'py, i64>,
    target_lengths: PyReadonlyArray1<'py, f64>,
    agg_types: PyReadonlyArray1<'py, i64>,
    percentiles: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let target_indices = target_indices.as_slice()?;
    let data_indices = data_indices.as_slice()?;
    let overlap_lengths = overlap_lengths.as_slice()?;
    let value_shape = values.shape().to_vec();
    let values = values.as_slice()?;
    let data_lengths = data_lengths.as_slice()?;
    let original_indices = original_indices.as_slice()?;
    let target_lengths = target_lengths.as_slice()?;
    let agg_types = agg_types.as_slice()?;
    let percentiles = percentiles.as_slice()?;
    if value_shape.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "values must be a two-dimensional array",
        ));
    }
    let action_count = value_shape[0];
    let data_count = value_shape[1];
    if target_indices.len() != data_indices.len() || target_indices.len() != overlap_lengths.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "overlap arrays must have matching lengths",
        ));
    }
    if data_lengths.len() != data_count || original_indices.len() != data_count {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "data arrays must match the values column length",
        ));
    }
    if target_lengths.len() != n_targets
        || agg_types.len() != action_count
        || percentiles.len() != action_count
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "batch aggregation arrays have inconsistent lengths",
        ));
    }

    let mut offsets = vec![0usize; n_targets + 1];
    for &target_index in target_indices {
        if target_index < 0 || target_index as usize >= n_targets {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target index is out of bounds",
            ));
        }
        offsets[target_index as usize + 1] += 1;
    }
    for target in 0..n_targets {
        offsets[target + 1] += offsets[target];
    }
    let mut grouped_data_indices = vec![0usize; data_indices.len()];
    let mut grouped_overlaps = vec![0.0; overlap_lengths.len()];
    let mut positions = offsets[..n_targets].to_vec();
    for (position, (&target_index, &data_index)) in
        target_indices.iter().zip(data_indices).enumerate()
    {
        if data_index < 0 || data_index as usize >= data_count {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "data index is out of bounds",
            ));
        }
        let target = target_index as usize;
        let output_position = positions[target];
        grouped_data_indices[output_position] = data_index as usize;
        grouped_overlaps[output_position] = overlap_lengths[position];
        positions[target] += 1;
    }

    let mut results = vec![f64::NAN; action_count * n_targets];
    if n_targets > 0 {
        for_each_chunk_mut(
            &mut results,
            n_targets,
            action_count > 1 && n_targets >= PARALLEL_MIN_ITEMS,
            |action, action_results| {
                let action_values = &values[action * data_count..(action + 1) * data_count];
                for target in 0..n_targets {
                    let start = offsets[target];
                    let end = offsets[target + 1];
                    if start == end {
                        continue;
                    }
                    let mut target_values = Vec::with_capacity(end - start);
                    let mut target_overlaps = Vec::with_capacity(end - start);
                    let mut target_data_lengths = Vec::with_capacity(end - start);
                    let mut target_original_indices = Vec::with_capacity(end - start);
                    for position in start..end {
                        let data_index = grouped_data_indices[position];
                        target_values.push(action_values[data_index]);
                        target_overlaps.push(grouped_overlaps[position]);
                        target_data_lengths.push(data_lengths[data_index]);
                        target_original_indices.push(original_indices[data_index]);
                    }
                    action_results[target] = aggregate_target(
                        &target_values,
                        &target_overlaps,
                        &target_data_lengths,
                        &target_original_indices,
                        target_lengths[target],
                        agg_types[action],
                        percentiles[action],
                    );
                }
            },
        );
    }

    Ok(PyArray1::from_vec(py, results).unbind())
}

#[pyfunction]
fn merge_numeric_group<'py>(
    py: Python<'py>,
    target_starts: PyReadonlyArray1<'py, f64>,
    target_ends: PyReadonlyArray1<'py, f64>,
    data_starts: PyReadonlyArray1<'py, f64>,
    data_ends: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray2<'py, f64>,
    data_lengths: PyReadonlyArray1<'py, f64>,
    original_indices: PyReadonlyArray1<'py, i64>,
    target_lengths: PyReadonlyArray1<'py, f64>,
    agg_types: PyReadonlyArray1<'py, i64>,
    percentiles: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let target_starts = target_starts.as_slice()?;
    let target_ends = target_ends.as_slice()?;
    let data_starts = data_starts.as_slice()?;
    let data_ends = data_ends.as_slice()?;
    let value_shape = values.shape().to_vec();
    let values = values.as_slice()?;
    let data_lengths = data_lengths.as_slice()?;
    let original_indices = original_indices.as_slice()?;
    let target_lengths = target_lengths.as_slice()?;
    let agg_types = agg_types.as_slice()?;
    let percentiles = percentiles.as_slice()?;

    if target_starts.len() != target_ends.len()
        || data_starts.len() != data_ends.len()
        || target_starts.len() != target_lengths.len()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "merge interval arrays must have matching lengths",
        ));
    }
    if value_shape.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "values must be a two-dimensional array",
        ));
    }
    let action_count = value_shape[0];
    let data_count = value_shape[1];
    if data_lengths.len() != data_count
        || original_indices.len() != data_count
        || agg_types.len() != action_count
        || percentiles.len() != action_count
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "merge action arrays have inconsistent lengths",
        ));
    }

    let (target_indices, data_indices, overlap_lengths) =
        find_overlaps(target_starts, target_ends, data_starts, data_ends);
    let n_targets = target_starts.len();
    let mut offsets = vec![0usize; n_targets + 1];
    for &target_index in &target_indices {
        offsets[target_index as usize + 1] += 1;
    }
    for target in 0..n_targets {
        offsets[target + 1] += offsets[target];
    }
    let mut grouped_data_indices = vec![0usize; data_indices.len()];
    let mut grouped_overlaps = vec![0.0; overlap_lengths.len()];
    let mut positions = offsets[..n_targets].to_vec();
    for (position, (&target_index, &data_index)) in
        target_indices.iter().zip(&data_indices).enumerate()
    {
        let target = target_index as usize;
        let output_position = positions[target];
        grouped_data_indices[output_position] = data_index as usize;
        grouped_overlaps[output_position] = overlap_lengths[position];
        positions[target] += 1;
    }

    let mut results = vec![f64::NAN; action_count * n_targets];
    if n_targets > 0 {
        for_each_chunk_mut(
            &mut results,
            n_targets,
            action_count > 1 && n_targets >= PARALLEL_MIN_ITEMS,
            |action, action_results| {
                let action_values = &values[action * data_count..(action + 1) * data_count];
                for target in 0..n_targets {
                    let start = offsets[target];
                    let end = offsets[target + 1];
                    if start == end {
                        continue;
                    }
                    let mut target_values = Vec::with_capacity(end - start);
                    let mut target_overlaps = Vec::with_capacity(end - start);
                    let mut target_data_lengths = Vec::with_capacity(end - start);
                    let mut target_original_indices = Vec::with_capacity(end - start);
                    for position in start..end {
                        let data_index = grouped_data_indices[position];
                        target_values.push(action_values[data_index]);
                        target_overlaps.push(grouped_overlaps[position]);
                        target_data_lengths.push(data_lengths[data_index]);
                        target_original_indices.push(original_indices[data_index]);
                    }
                    action_results[target] = aggregate_target(
                        &target_values,
                        &target_overlaps,
                        &target_data_lengths,
                        &target_original_indices,
                        target_lengths[target],
                        agg_types[action],
                        percentiles[action],
                    );
                }
            },
        );
    }

    Ok(PyArray1::from_vec(py, results).unbind())
}

#[pyfunction]
fn aggregate_keep_longest_categorical<'py>(
    py: Python<'py>,
    n_targets: usize,
    target_indices: PyReadonlyArray1<'py, i64>,
    data_indices: PyReadonlyArray1<'py, i64>,
    overlap_lengths: PyReadonlyArray1<'py, f64>,
    codes: PyReadonlyArray1<'py, i64>,
) -> PyResult<Py<PyArray1<i64>>> {
    let target_indices = target_indices.as_slice()?;
    let data_indices = data_indices.as_slice()?;
    let overlap_lengths = overlap_lengths.as_slice()?;
    let codes = codes.as_slice()?;
    if target_indices.len() != data_indices.len() || target_indices.len() != overlap_lengths.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "overlap arrays must have matching lengths",
        ));
    }

    let mut offsets = vec![0usize; n_targets + 1];
    for &target_index in target_indices {
        if target_index < 0 || target_index as usize >= n_targets {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target index is out of bounds",
            ));
        }
        offsets[target_index as usize + 1] += 1;
    }
    for target in 0..n_targets {
        offsets[target + 1] += offsets[target];
    }
    let mut grouped_data_indices = vec![0usize; data_indices.len()];
    let mut grouped_overlaps = vec![0.0; overlap_lengths.len()];
    let mut positions = offsets[..n_targets].to_vec();
    for (position, (&target_index, &data_index)) in
        target_indices.iter().zip(data_indices).enumerate()
    {
        if data_index < 0 || data_index as usize >= codes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "data index is out of bounds",
            ));
        }
        let target = target_index as usize;
        let output_position = positions[target];
        grouped_data_indices[output_position] = data_index as usize;
        grouped_overlaps[output_position] = overlap_lengths[position];
        positions[target] += 1;
    }

    let mut results = vec![-1_i64; n_targets];
    for_each_indexed_mut(
        &mut results,
        n_targets >= PARALLEL_MIN_ITEMS,
        |target, result| {
            let start = offsets[target];
            let end = offsets[target + 1];
            *result = keep_longest_code((start..end).map(|position| {
                (
                    codes[grouped_data_indices[position]],
                    grouped_overlaps[position],
                )
            }));
        },
    );
    Ok(PyArray1::from_vec(py, results).unbind())
}

/// Return the code with the largest total overlap; ties go to the first seen.
fn keep_longest_code(pairs: impl Iterator<Item = (i64, f64)>) -> i64 {
    let mut totals: Vec<(i64, f64, usize)> = Vec::new();
    for (order, (code, overlap)) in pairs.enumerate() {
        if code < 0 {
            continue;
        }
        if let Some((_, total, _)) = totals.iter_mut().find(|(value, _, _)| *value == code) {
            *total += overlap;
        } else {
            totals.push((code, overlap, order));
        }
    }
    let mut best_code = -1_i64;
    let mut best_total = -1.0;
    let mut best_order = usize::MAX;
    for (code, total, order) in totals {
        let tied = (total - best_total).abs() <= 1e-8 + 1e-5 * best_total.abs();
        if total > best_total || (tied && order < best_order) {
            best_code = code;
            best_total = total;
            best_order = order;
        }
    }
    best_code
}

const GROUP_TARGET_BLOCK: usize = 1_024;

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

fn check_offsets(name: &str, offsets: &[usize], total: usize) -> Result<(), String> {
    if offsets.first() != Some(&0) || offsets.last() != Some(&total) {
        return Err(format!("{name} must start at 0 and end at {total}"));
    }
    if offsets.windows(2).any(|window| window[1] < window[0]) {
        return Err(format!("{name} must be non-decreasing"));
    }
    Ok(())
}

/// Rows of target and data sorted by group; each group's rows are given by the offsets.
/// Value matrices are row-major with one row per action.
struct GroupedMerge<'a> {
    target_starts: &'a [f64],
    target_ends: &'a [f64],
    target_offsets: &'a [usize],
    data_starts: &'a [f64],
    data_ends: &'a [f64],
    data_offsets: &'a [usize],
    original_indices: &'a [i64],
    numeric_values: &'a [f64],
    agg_types: &'a [i64],
    percentiles: &'a [f64],
    category_codes: &'a [i64],
    n_categorical: usize,
}

impl GroupedMerge<'_> {
    fn validate(&self) -> Result<(), String> {
        let n_targets = self.target_starts.len();
        let n_data = self.data_starts.len();
        let n_numeric = self.agg_types.len();
        if self.target_ends.len() != n_targets {
            return Err("target start and end arrays must have matching lengths".into());
        }
        if self.data_ends.len() != n_data || self.original_indices.len() != n_data {
            return Err("data interval and index arrays must have matching lengths".into());
        }
        if self.percentiles.len() != n_numeric || self.numeric_values.len() != n_numeric * n_data {
            return Err("numeric action arrays have inconsistent shapes".into());
        }
        if self.category_codes.len() != self.n_categorical * n_data {
            return Err("category code array has an inconsistent shape".into());
        }
        if self.target_offsets.len() != self.data_offsets.len() {
            return Err("target and data offsets must describe the same groups".into());
        }
        check_offsets("target_offsets", self.target_offsets, n_targets)?;
        check_offsets("data_offsets", self.data_offsets, n_data)
    }

    fn run(&self) -> (Vec<f64>, Vec<i64>) {
        let groups = self.target_offsets.len().saturating_sub(1);
        self.run_with(groups > 1 && self.target_starts.len() >= PARALLEL_MIN_ITEMS)
    }

    /// Returns row-major `(n_targets, n_numeric)` and `(n_targets, n_categorical)` results.
    fn run_with(&self, parallel: bool) -> (Vec<f64>, Vec<i64>) {
        let n_targets = self.target_starts.len();
        let n_numeric = self.agg_types.len();
        let mut numeric = vec![f64::NAN; n_targets * n_numeric];
        let mut categorical = vec![-1_i64; n_targets * self.n_categorical];
        let numeric_chunks = split_by_offsets(&mut numeric, self.target_offsets, n_numeric);
        let categorical_chunks =
            split_by_offsets(&mut categorical, self.target_offsets, self.n_categorical);
        if parallel {
            numeric_chunks
                .into_par_iter()
                .zip(categorical_chunks)
                .enumerate()
                .for_each(|(group, (numeric_out, categorical_out))| {
                    self.merge_group(group, numeric_out, categorical_out, true)
                });
        } else {
            numeric_chunks
                .into_iter()
                .zip(categorical_chunks)
                .enumerate()
                .for_each(|(group, (numeric_out, categorical_out))| {
                    self.merge_group(group, numeric_out, categorical_out, false)
                });
        }
        (numeric, categorical)
    }

    fn merge_group(
        &self,
        group: usize,
        numeric_out: &mut [f64],
        categorical_out: &mut [i64],
        parallel: bool,
    ) {
        let (target_first, target_last) =
            (self.target_offsets[group], self.target_offsets[group + 1]);
        let (data_first, data_last) = (self.data_offsets[group], self.data_offsets[group + 1]);
        if target_first == target_last || data_first == data_last {
            return;
        }
        let target_starts = &self.target_starts[target_first..target_last];
        let target_ends = &self.target_ends[target_first..target_last];
        let (target_indices, data_indices, overlap_lengths) = find_overlaps(
            target_starts,
            target_ends,
            &self.data_starts[data_first..data_last],
            &self.data_ends[data_first..data_last],
        );
        if target_indices.is_empty() {
            return;
        }

        // find_overlaps emits pairs in target order, so a prefix sum gives each target's range.
        let n_targets = target_last - target_first;
        let mut pair_offsets = vec![0usize; n_targets + 1];
        for &target in &target_indices {
            pair_offsets[target as usize + 1] += 1;
        }
        for target in 0..n_targets {
            pair_offsets[target + 1] += pair_offsets[target];
        }

        let n_numeric = self.agg_types.len();
        let n_data = self.data_starts.len();
        let fill_block = |block_first: usize,
                          block_last: usize,
                          numeric_rows: &mut [f64],
                          categorical_rows: &mut [i64]| {
            let mut values = Vec::new();
            for target in block_first..block_last {
                let (start, end) = (pair_offsets[target], pair_offsets[target + 1]);
                if start == end {
                    continue;
                }
                let rows: Vec<usize> = data_indices[start..end]
                    .iter()
                    .map(|&data_index| data_first + data_index as usize)
                    .collect();
                let overlaps = &overlap_lengths[start..end];
                let data_lengths: Vec<f64> = rows
                    .iter()
                    .map(|&row| self.data_ends[row] - self.data_starts[row])
                    .collect();
                let original: Vec<i64> =
                    rows.iter().map(|&row| self.original_indices[row]).collect();
                let target_length = target_ends[target] - target_starts[target];
                let local = target - block_first;
                for action in 0..n_numeric {
                    let column = &self.numeric_values[action * n_data..(action + 1) * n_data];
                    values.clear();
                    values.extend(rows.iter().map(|&row| column[row]));
                    numeric_rows[local * n_numeric + action] = aggregate_target(
                        &values,
                        overlaps,
                        &data_lengths,
                        &original,
                        target_length,
                        self.agg_types[action],
                        self.percentiles[action],
                    );
                }
                for action in 0..self.n_categorical {
                    let column = &self.category_codes[action * n_data..(action + 1) * n_data];
                    categorical_rows[local * self.n_categorical + action] = keep_longest_code(
                        rows.iter()
                            .zip(overlaps)
                            .map(|(&row, &overlap)| (column[row], overlap)),
                    );
                }
            }
        };

        if parallel && n_targets > GROUP_TARGET_BLOCK {
            let mut blocks: Vec<usize> = (0..n_targets).step_by(GROUP_TARGET_BLOCK).collect();
            blocks.push(n_targets);
            let numeric_blocks = split_by_offsets(numeric_out, &blocks, n_numeric);
            let categorical_blocks = split_by_offsets(categorical_out, &blocks, self.n_categorical);
            numeric_blocks
                .into_par_iter()
                .zip(categorical_blocks)
                .enumerate()
                .for_each(|(block, (numeric_rows, categorical_rows))| {
                    fill_block(
                        blocks[block],
                        blocks[block + 1],
                        numeric_rows,
                        categorical_rows,
                    )
                });
        } else {
            fill_block(0, n_targets, numeric_out, categorical_out);
        }
    }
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

/// Merge every group in one call, releasing the GIL. `n_threads == 0` uses the global pool.
#[pyfunction]
#[pyo3(signature = (
    target_starts, target_ends, target_offsets, data_starts, data_ends, data_offsets,
    original_indices, numeric_values, agg_types, percentiles, category_codes, n_threads = 0
))]
#[allow(clippy::too_many_arguments)]
fn merge_groups<'py>(
    py: Python<'py>,
    target_starts: PyReadonlyArray1<'py, f64>,
    target_ends: PyReadonlyArray1<'py, f64>,
    target_offsets: PyReadonlyArray1<'py, i64>,
    data_starts: PyReadonlyArray1<'py, f64>,
    data_ends: PyReadonlyArray1<'py, f64>,
    data_offsets: PyReadonlyArray1<'py, i64>,
    original_indices: PyReadonlyArray1<'py, i64>,
    numeric_values: PyReadonlyArray2<'py, f64>,
    agg_types: PyReadonlyArray1<'py, i64>,
    percentiles: PyReadonlyArray1<'py, f64>,
    category_codes: PyReadonlyArray2<'py, i64>,
    n_threads: usize,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
    let target_offsets = to_offsets("target_offsets", target_offsets.as_slice()?)?;
    let data_offsets = to_offsets("data_offsets", data_offsets.as_slice()?)?;
    let n_categorical = category_codes.shape()[0];
    let merge = GroupedMerge {
        target_starts: target_starts.as_slice()?,
        target_ends: target_ends.as_slice()?,
        target_offsets: &target_offsets,
        data_starts: data_starts.as_slice()?,
        data_ends: data_ends.as_slice()?,
        data_offsets: &data_offsets,
        original_indices: original_indices.as_slice()?,
        numeric_values: numeric_values.as_slice()?,
        agg_types: agg_types.as_slice()?,
        percentiles: percentiles.as_slice()?,
        category_codes: category_codes.as_slice()?,
        n_categorical,
    };
    merge
        .validate()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let (numeric, categorical) = py
        .detach(|| {
            if n_threads == 0 {
                Ok(merge.run())
            } else {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .map(|pool| pool.install(|| merge.run()))
                    .map_err(|error| error.to_string())
            }
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_vec(py, numeric).unbind(),
        PyArray1::from_vec(py, categorical).unbind(),
    ))
}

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

#[pyfunction]
fn linspace_steps_batch<'py>(
    py: Python<'py>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    multiples: PyReadonlyArray1<'py, f64>,
    minimum_lengths: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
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
    let rows: Vec<Vec<f64>> = collect_indexed(count, count >= PARALLEL_MIN_ITEMS, |index| {
        linspace_steps_impl(
            measure_from[index],
            measure_to[index],
            multiples[index],
            minimum_lengths[index],
        )
    });
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity(count + 1);
    offsets.push(0_i64);
    for row in rows {
        values.extend(row);
        offsets.push(values.len() as i64);
    }
    Ok((
        PyArray1::from_vec(py, values).unbind(),
        PyArray1::from_vec(py, offsets).unbind(),
    ))
}

#[pyfunction]
fn fixed_segment_boundaries_batch<'py>(
    py: Python<'py>,
    measure_from: PyReadonlyArray1<'py, f64>,
    measure_to: PyReadonlyArray1<'py, f64>,
    segment_length: f64,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    if measure_from.len() != measure_to.len() || segment_length <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fixed segment arrays must match and segment_length must be positive",
        ));
    }
    let row_count = measure_from.len();
    let rows: Vec<Vec<f64>> =
        collect_indexed(row_count, row_count >= PARALLEL_MIN_ITEMS, |index| {
            let start = measure_from[index];
            let end = measure_to[index];
            let count = ((end - start) / segment_length).ceil().max(0.0) as usize;
            let mut boundaries: Vec<f64> = (0..count)
                .map(|part| start + part as f64 * segment_length)
                .collect();
            boundaries.push(end);
            boundaries
        });
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(0_i64);
    for row in rows {
        values.extend(row);
        offsets.push(values.len() as i64);
    }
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
) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<i64>>)> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    if measure_from.len() != measure_to.len() || segment_length <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fixed segment arrays must match and segment_length must be positive",
        ));
    }
    let row_count = measure_from.len();
    let rows: Vec<Vec<i64>> =
        collect_indexed(row_count, row_count >= PARALLEL_MIN_ITEMS, |index| {
            let count = ((measure_to[index] - measure_from[index]) / segment_length)
                .ceil()
                .max(0.0) as usize;
            (0..count).map(|part| part as i64).collect()
        });
    let mut source_indices = Vec::new();
    let mut part_indices = Vec::new();
    for (source, parts) in rows.into_iter().enumerate() {
        for part in parts {
            source_indices.push(source as i64);
            part_indices.push(part);
        }
    }
    Ok((
        PyArray1::from_vec(py, source_indices).unbind(),
        PyArray1::from_vec(py, part_indices).unbind(),
    ))
}

fn cumulative_statistic(data: &[f64], q_statistic: bool) -> Vec<f64> {
    if data.len() < 2 {
        return Vec::new();
    }
    let n = data.len() - 1;
    let mut left_sum = vec![0.0; n];
    let mut right_sum = vec![0.0; n];
    let mut left_square_sum = vec![0.0; n];
    let mut right_square_sum = vec![0.0; n];
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    for index in 0..n {
        sum += data[index];
        square_sum += data[index] * data[index];
        left_sum[index] = sum;
        left_square_sum[index] = square_sum;
    }
    sum = 0.0;
    square_sum = 0.0;
    for index in (0..n).rev() {
        let data_index = index + 1;
        sum += data[data_index];
        square_sum += data[data_index] * data[data_index];
        right_sum[index] = sum;
        right_square_sum[index] = square_sum;
    }
    if q_statistic {
        let total_sum: f64 = data.iter().sum();
        let total_square_sum: f64 = data.iter().map(|value| value * value).sum();
        let denominator = total_square_sum - total_sum * total_sum / data.len() as f64;
        (0..n)
            .map(|index| {
                let left_n = (index + 1) as f64;
                let right_n = (n - index) as f64;
                1.0 - ((left_square_sum[index] - left_sum[index] * left_sum[index] / left_n)
                    + (right_square_sum[index] - right_sum[index] * right_sum[index] / right_n))
                    / denominator
            })
            .collect()
    } else {
        (0..n)
            .map(|index| {
                let left_n = (index + 1) as f64;
                let right_n = (n - index) as f64;
                let left =
                    ((left_n * left_square_sum[index] / (left_sum[index] * left_sum[index]) - 1.0)
                        * left_n
                        / (left_n - 1.0))
                        .sqrt();
                let right = ((right_n * right_square_sum[index]
                    / (right_sum[index] * right_sum[index])
                    - 1.0)
                    * right_n
                    / (right_n - 1.0))
                    .sqrt();
                (left + right) / 2.0
            })
            .collect()
    }
}

fn cumulative_statistics(
    variables: &[f64],
    n_variables: usize,
    n_values: usize,
    q_statistic: bool,
) -> Vec<Vec<f64>> {
    collect_indexed(
        n_variables,
        n_variables > 1 && n_variables * n_values >= PARALLEL_MIN_ELEMENTS,
        |variable| {
            cumulative_statistic(
                &variables[variable * n_values..(variable + 1) * n_values],
                q_statistic,
            )
        },
    )
}

#[pyfunction]
fn optimal_bisections_pq<'py>(
    py: Python<'py>,
    variables: PyReadonlyArray2<'py, f64>,
    k_mask: PyReadonlyArray1<'py, u8>,
    statistic: i64,
    goal: i64,
) -> PyResult<Py<PyArray1<i64>>> {
    let variables_shape = variables.shape().to_vec();
    let variables = variables.as_slice()?;
    let k_mask = k_mask.as_slice()?;
    if variables_shape.len() != 2 || variables_shape[1] < 2 || k_mask.len() != variables_shape[1] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid optimal bisection batch shapes",
        ));
    }
    let n_variables = variables_shape[0];
    let n_values = variables_shape[1];
    let k: Vec<usize> = k_mask
        .iter()
        .enumerate()
        .filter_map(|(index, &valid)| if valid != 0 { Some(index) } else { None })
        .collect();
    if k.is_empty() {
        return Ok(PyArray1::from_vec(py, Vec::new()).unbind());
    }
    let statistics = cumulative_statistics(variables, n_variables, n_values, statistic == 1);
    let mut objective = Vec::with_capacity(k.len().saturating_sub(1));
    for &index in k.iter().filter(|&&index| index > 0) {
        let mut total = 0.0;
        for values in &statistics {
            total += values[index - 1];
        }
        objective.push(total / n_variables as f64);
    }
    let best = if goal == 0 {
        objective.iter().copied().fold(f64::INFINITY, f64::min)
    } else {
        objective.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let result: Vec<i64> = objective
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            if value == best {
                Some((index + k[0]) as i64)
            } else {
                None
            }
        })
        .collect();
    Ok(PyArray1::from_vec(py, result).unbind())
}

#[pyfunction]
fn optimal_bisections_pq_full<'py>(
    py: Python<'py>,
    variables: PyReadonlyArray2<'py, f64>,
    lengths: PyReadonlyArray1<'py, f64>,
    minimum_segment_length: f64,
    statistic: i64,
    goal: i64,
) -> PyResult<Py<PyArray1<i64>>> {
    let variables_shape = variables.shape().to_vec();
    let variables = variables.as_slice()?;
    let lengths = lengths.as_slice()?;
    if variables_shape.len() != 2 || variables_shape[1] < 2 || lengths.len() != variables_shape[1] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid optimal bisection input shapes",
        ));
    }

    let n_values = lengths.len();
    let mut left = vec![0.0; n_values];
    let mut right = vec![0.0; n_values];
    let mut total = 0.0;
    for index in 0..n_values {
        total += lengths[index];
        left[index] = total;
    }
    total = 0.0;
    for index in (0..n_values).rev() {
        total += lengths[index];
        right[index] = total;
    }

    // Match the existing Python mask expansion: a split is retained only when
    // its three-position neighborhood contains no invalid boundary.
    let mut k_mask = vec![0_u8; n_values];
    for index in 0..n_values {
        let start = index.saturating_sub(1);
        let end = (index + 1).min(n_values - 1);
        if (start..=end).all(|neighbor| {
            left[neighbor] > minimum_segment_length && right[neighbor] > minimum_segment_length
        }) {
            k_mask[index] = 1;
        }
    }

    let n_variables = variables_shape[0];
    let k: Vec<usize> = k_mask
        .iter()
        .enumerate()
        .filter_map(|(index, &valid)| if valid != 0 { Some(index) } else { None })
        .collect();
    if k.is_empty() {
        return Ok(PyArray1::from_vec(py, Vec::new()).unbind());
    }

    let statistics = cumulative_statistics(variables, n_variables, n_values, statistic == 1);
    let mut objective = Vec::with_capacity(k.len().saturating_sub(1));
    for &index in k.iter().filter(|&&index| index > 0) {
        let mut sum = 0.0;
        for values in &statistics {
            sum += values[index - 1];
        }
        objective.push(sum / n_variables as f64);
    }
    let best = if goal == 0 {
        objective.iter().copied().fold(f64::INFINITY, f64::min)
    } else {
        objective.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let result: Vec<i64> = objective
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            if value == best {
                Some((index + k[0]) as i64)
            } else {
                None
            }
        })
        .collect();
    Ok(PyArray1::from_vec(py, result).unbind())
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
    m.add_function(wrap_pyfunction!(find_overlapping_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(find_overlapping_intervals_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_all_targets_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_all_targets_numeric_batch, m)?)?;
    m.add_function(wrap_pyfunction!(merge_numeric_group, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_keep_longest_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(merge_groups, m)?)?;
    m.add_function(wrap_pyfunction!(linspace_steps_batch, m)?)?;
    m.add_function(wrap_pyfunction!(optimal_bisections_pq, m)?)?;
    m.add_function(wrap_pyfunction!(optimal_bisections_pq_full, m)?)?;
    m.add_function(wrap_pyfunction!(segment_ids_by_discontinuity, m)?)?;
    m.add_function(wrap_pyfunction!(segment_ids_by_true_discontinuity, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_segment_boundaries_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_segment_rows, m)?)?;

    m.add_function(wrap_pyfunction!(cumulative_p, m)?)?;
    m.add_function(wrap_pyfunction!(cumulative_q, m)?)?;
    m.add_function(wrap_pyfunction!(longest_overlap_positions, m)?)?;
    m.add_function(wrap_pyfunction!(longest_overlap_positions_grouped, m)?)?;
    m.add_function(wrap_pyfunction!(overlay_events, m)?)?;
    m.add_function(wrap_pyfunction!(overlay_events_batch, m)?)?;
    m.add_function(wrap_pyfunction!(cross_sections_batch, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Owned {
        target_starts: Vec<f64>,
        target_ends: Vec<f64>,
        target_offsets: Vec<usize>,
        data_starts: Vec<f64>,
        data_ends: Vec<f64>,
        data_offsets: Vec<usize>,
        original_indices: Vec<i64>,
        numeric_values: Vec<f64>,
        agg_types: Vec<i64>,
        percentiles: Vec<f64>,
        category_codes: Vec<i64>,
        n_categorical: usize,
    }

    impl Owned {
        fn merge(&self) -> GroupedMerge<'_> {
            GroupedMerge {
                target_starts: &self.target_starts,
                target_ends: &self.target_ends,
                target_offsets: &self.target_offsets,
                data_starts: &self.data_starts,
                data_ends: &self.data_ends,
                data_offsets: &self.data_offsets,
                original_indices: &self.original_indices,
                numeric_values: &self.numeric_values,
                agg_types: &self.agg_types,
                percentiles: &self.percentiles,
                category_codes: &self.category_codes,
                n_categorical: self.n_categorical,
            }
        }
    }

    fn small_case() -> Owned {
        // Group 0 has two targets and two data rows, group 1 has no data,
        // group 2 has data but no targets.
        Owned {
            target_starts: vec![0.0, 10.0, 0.0],
            target_ends: vec![10.0, 20.0, 10.0],
            target_offsets: vec![0, 2, 3, 3],
            data_starts: vec![0.0, 5.0, 0.0],
            data_ends: vec![15.0, 20.0, 10.0],
            data_offsets: vec![0, 2, 2, 3],
            original_indices: vec![0, 1, 2],
            numeric_values: vec![1.0, 3.0, 9.0, 1.0, 3.0, 9.0],
            agg_types: vec![AGG_LENGTH_WEIGHTED_AVERAGE, AGG_SUM],
            percentiles: vec![0.0, 0.0],
            category_codes: vec![0, 1, 2],
            n_categorical: 1,
        }
    }

    #[test]
    fn merges_each_group_independently() {
        let case = small_case();
        let merge = case.merge();
        merge.validate().unwrap();
        let (numeric, categorical) = merge.run_with(false);

        assert!((numeric[0] - 25.0 / 15.0).abs() < 1e-12);
        assert_eq!(numeric[1], 4.0);
        assert!((numeric[2] - 35.0 / 15.0).abs() < 1e-12);
        assert_eq!(numeric[3], 4.0);
        assert!(numeric[4].is_nan() && numeric[5].is_nan());
        assert_eq!(categorical, vec![0, 1, -1]);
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

    fn brute_force_overlaps(
        tgt_starts: &[f64],
        tgt_ends: &[f64],
        data_starts: &[f64],
        data_ends: &[f64],
    ) -> OverlapResult {
        let mut data_order: Vec<usize> = (0..data_ends.len()).collect();
        data_order.sort_unstable_by(|&left, &right| {
            data_ends[left]
                .partial_cmp(&data_ends[right])
                .unwrap_or(Ordering::Equal)
        });
        let mut result: OverlapResult = (Vec::new(), Vec::new(), Vec::new());
        for target in 0..tgt_starts.len() {
            if tgt_ends[target] <= tgt_starts[target] {
                continue;
            }
            for &row in &data_order {
                if data_ends[row] <= tgt_starts[target] || data_starts[row] >= tgt_ends[target] {
                    continue;
                }
                let overlap =
                    tgt_ends[target].min(data_ends[row]) - tgt_starts[target].max(data_starts[row]);
                if overlap > 0.0 {
                    result.0.push(target as i64);
                    result.1.push(row as i64);
                    result.2.push(overlap);
                }
            }
        }
        result
    }

    #[test]
    fn find_overlaps_matches_brute_force_with_long_intervals() {
        let mut seed = 7_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / (1_u64 << 31) as f64
        };
        let mut data_starts: Vec<f64> = (0..3_000).map(|row| row as f64).collect();
        let mut data_ends: Vec<f64> = data_starts.iter().map(|start| start + 1.0).collect();
        // Long intervals sort last by end and defeat a simple early exit.
        data_starts.extend([0.0, 1_000.0, 2_500.5]);
        data_ends.extend([5_000.0, 4_000.0, 4_500.0]);
        for _ in 0..500 {
            let start = (next() * 3_000.0).floor();
            data_starts.push(start);
            data_ends.push(start + 0.5 + (next() * 40.0).floor());
        }
        let tgt_starts: Vec<f64> = (0..400).map(|target| target as f64 * 7.5).collect();
        let tgt_ends: Vec<f64> = tgt_starts.iter().map(|start| start + 7.5).collect();
        let expected = brute_force_overlaps(&tgt_starts, &tgt_ends, &data_starts, &data_ends);
        let actual = find_overlaps(&tgt_starts, &tgt_ends, &data_starts, &data_ends);
        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.1, expected.1);
        assert_eq!(actual.2, expected.2);
    }

    #[test]
    fn start_min_tree_finds_next_position_below_threshold() {
        let tree = StartMinTree::new([5.0, 9.0, f64::NAN, 7.0, 1.0].into_iter());
        assert_eq!(tree.next_below(0, 6.0), 0);
        assert_eq!(tree.next_below(1, 6.0), 2);
        assert_eq!(tree.next_below(3, 6.0), 4);
        assert_eq!(tree.next_below(3, 1.0), 5);
        assert_eq!(tree.next_below(5, 100.0), 5);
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
    fn keep_longest_code_breaks_ties_by_first_seen() {
        assert_eq!(keep_longest_code([(4, 5.0), (2, 5.0)].into_iter()), 4);
        assert_eq!(
            keep_longest_code([(4, 5.0), (2, 3.0), (2, 3.0)].into_iter()),
            2
        );
        assert_eq!(keep_longest_code([(-1, 5.0)].into_iter()), -1);
    }

    #[test]
    fn rejects_inconsistent_offsets() {
        let mut case = small_case();
        case.data_offsets = vec![0, 2, 3];
        assert!(case.merge().validate().is_err());
        let mut case = small_case();
        case.target_offsets = vec![0, 2, 1, 3];
        assert!(case.merge().validate().is_err());
        let mut case = small_case();
        case.target_offsets = vec![0, 2, 3, 4];
        assert!(case.merge().validate().is_err());
    }

    #[test]
    fn parallel_matches_serial() {
        let mut seed = 42_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / (1_u64 << 31) as f64
        };
        let (groups, targets_per_group, data_per_group) = (6, 3_000, 4_000);
        let mut case = Owned {
            target_starts: Vec::new(),
            target_ends: Vec::new(),
            target_offsets: vec![0],
            data_starts: Vec::new(),
            data_ends: Vec::new(),
            data_offsets: vec![0],
            original_indices: Vec::new(),
            numeric_values: Vec::new(),
            agg_types: vec![AGG_LENGTH_WEIGHTED_PERCENTILE, AGG_FIRST, AGG_KEEP_LONGEST],
            percentiles: vec![0.9, 0.0, 0.0],
            category_codes: Vec::new(),
            n_categorical: 1,
        };
        let mut values = Vec::new();
        for _ in 0..groups {
            for target in 0..targets_per_group {
                case.target_starts.push(target as f64 * 10.0);
                case.target_ends.push(target as f64 * 10.0 + 10.0);
            }
            for _ in 0..data_per_group {
                let start = (next() * targets_per_group as f64 * 10.0).floor();
                case.data_starts.push(start);
                case.data_ends.push(start + 1.0 + (next() * 25.0).floor());
                case.original_indices
                    .push(case.original_indices.len() as i64);
                values.push((next() * 5.0).floor());
                case.category_codes.push((next() * 4.0) as i64);
            }
            case.target_offsets.push(case.target_starts.len());
            case.data_offsets.push(case.data_starts.len());
        }
        for _ in 0..case.agg_types.len() {
            case.numeric_values.extend(&values);
        }

        let merge = case.merge();
        merge.validate().unwrap();
        let (serial_numeric, serial_categorical) = merge.run_with(false);
        let (parallel_numeric, parallel_categorical) = merge.run_with(true);
        assert_eq!(serial_categorical, parallel_categorical);
        assert_eq!(serial_numeric.len(), parallel_numeric.len());
        for (left, right) in serial_numeric.iter().zip(&parallel_numeric) {
            assert!(left.to_bits() == right.to_bits(), "{left} != {right}");
        }
    }
}
