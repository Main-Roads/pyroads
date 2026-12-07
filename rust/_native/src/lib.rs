use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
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

/// Reused `(value, weight)` pairs and coordinates for `weighted_percentile`.
type PercentileScratch = (Vec<(f64, f64)>, Vec<f64>);

thread_local! {
    static PERCENTILE_SCRATCH: std::cell::RefCell<PercentileScratch> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

fn weighted_percentile(values: &[f64], weights: &[f64], percentile: f64) -> f64 {
    PERCENTILE_SCRATCH.with(|scratch| {
        let (pairs, coordinates) = &mut *scratch.borrow_mut();
        weighted_percentile_with(values, weights, percentile, pairs, coordinates)
    })
}

fn weighted_percentile_with(
    values: &[f64],
    weights: &[f64],
    percentile: f64,
    pairs: &mut Vec<(f64, f64)>,
    coordinates: &mut Vec<f64>,
) -> f64 {
    pairs.clear();
    pairs.extend(
        values
            .iter()
            .zip(weights.iter())
            .filter(|&(&value, &weight)| !(value.is_nan() || weight <= 0.0))
            .map(|(&value, &weight)| (value, weight)),
    );
    if pairs.is_empty() {
        return f64::NAN;
    }
    if pairs.len() == 1 {
        return pairs[0].0;
    }
    pairs.sort_unstable_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(Ordering::Equal));
    coordinates.clear();
    coordinates.resize(pairs.len(), 0.0);
    let mut cumulative = 0.0;
    for index in 1..pairs.len() {
        cumulative += (pairs[index - 1].1 + pairs[index].1) * 0.5;
        coordinates[index] = cumulative;
    }
    let total = coordinates[pairs.len() - 1];
    if total <= 0.0 {
        return pairs[pairs.len() - 1].0;
    }
    for coordinate in coordinates.iter_mut() {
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
            let count = values.iter().filter(|value| !value.is_nan()).count();
            if count == 0 {
                f64::NAN
            } else {
                values.iter().filter(|value| !value.is_nan()).sum::<f64>() / count as f64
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
            let mut totals = OverlapTotals::new();
            for (order, (&value, &overlap)) in values.iter().zip(overlaps).enumerate() {
                if !value.is_nan() {
                    // Adding 0.0 maps -0.0 to 0.0, which compare equal.
                    totals.add((value + 0.0).to_bits(), value, overlap, order);
                }
            }
            totals.best().unwrap_or(f64::NAN)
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

/// Data intervals of one group, sorted by end, for repeated overlap queries.
struct OverlapIndex<'a> {
    data_ends: &'a [f64],
    order: Vec<usize>,
    sorted_starts: Vec<f64>,
    tree: StartMinTree,
}

impl<'a> OverlapIndex<'a> {
    fn new(data_starts: &'a [f64], data_ends: &'a [f64]) -> Self {
        let mut order: Vec<usize> = (0..data_ends.len()).collect();
        order.sort_unstable_by(|&left, &right| {
            data_ends[left]
                .partial_cmp(&data_ends[right])
                .unwrap_or(Ordering::Equal)
        });
        let sorted_starts: Vec<f64> = order.iter().map(|&row| data_starts[row]).collect();
        let tree = StartMinTree::new(sorted_starts.iter().copied());
        OverlapIndex {
            data_ends,
            order,
            sorted_starts,
            tree,
        }
    }

    /// Call `emit(data_index, overlap)` for every data interval overlapping
    /// the target, in order of data end. This order fixes the floating-point
    /// order of later sums, so it must not change.
    fn for_each_overlap(
        &self,
        target_start: f64,
        target_end: f64,
        mut emit: impl FnMut(usize, f64),
    ) {
        if target_end <= target_start {
            return;
        }
        let mut position = 0;
        let mut high = self.order.len();
        while position < high {
            let middle = (position + high) / 2;
            if self.data_ends[self.order[middle]] <= target_start {
                position = middle + 1;
            } else {
                high = middle;
            }
        }
        let mut misses = 0;
        // Data is sorted by end, so every later row ends after target_start;
        // a row overlaps when it also starts before target_end. Scan forward,
        // and after a run of misses jump to the next row starting early enough.
        while position < self.order.len() {
            if misses >= OVERLAP_SCAN_MISSES {
                position = self.tree.next_below(position, target_end);
                misses = 0;
                if position >= self.order.len() {
                    break;
                }
            }
            let data_start = self.sorted_starts[position];
            if data_start >= target_end {
                misses += 1;
                position += 1;
                continue;
            }
            let data_index = self.order[position];
            let overlap = target_end.min(self.data_ends[data_index]) - target_start.max(data_start);
            if overlap > 0.0 {
                emit(data_index, overlap);
            }
            misses = 0;
            position += 1;
        }
    }
}

/// Return every overlapping `(target, data, overlap)` triple, targets in
/// order and each target's pairs in order of data end.
fn find_overlaps(
    tgt_starts: &[f64],
    tgt_ends: &[f64],
    data_starts: &[f64],
    data_ends: &[f64],
) -> OverlapResult {
    let index = OverlapIndex::new(data_starts, data_ends);
    let capacity = tgt_starts.len().saturating_mul(5).max(1000);
    let mut target_indices = Vec::with_capacity(capacity);
    let mut data_indices = Vec::with_capacity(capacity);
    let mut overlap_lengths = Vec::with_capacity(capacity);
    for (target_index, (&target_start, &target_end)) in
        tgt_starts.iter().zip(tgt_ends.iter()).enumerate()
    {
        index.for_each_overlap(target_start, target_end, |data_index, overlap| {
            target_indices.push(target_index as i64);
            data_indices.push(data_index as i64);
            overlap_lengths.push(overlap);
        });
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

/// Distinct values held in a plain list before a hash index is built.
const OVERLAP_TOTALS_LINEAR_LIMIT: usize = 16;

/// Total overlap per distinct value, in first-seen order, for KeepLongest.
struct OverlapTotals<V> {
    /// `(key, value, total overlap, first position)`
    entries: Vec<(u64, V, f64, usize)>,
    index: HashMap<u64, usize>,
}

impl<V: Copy> OverlapTotals<V> {
    fn new() -> Self {
        OverlapTotals {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn add(&mut self, key: u64, value: V, overlap: f64, order: usize) {
        let found = if self.index.is_empty() {
            self.entries.iter().position(|entry| entry.0 == key)
        } else {
            self.index.get(&key).copied()
        };
        match found {
            Some(position) => self.entries[position].2 += overlap,
            None => {
                self.entries.push((key, value, overlap, order));
                if !self.index.is_empty() {
                    self.index.insert(key, self.entries.len() - 1);
                } else if self.entries.len() > OVERLAP_TOTALS_LINEAR_LIMIT {
                    self.index = self
                        .entries
                        .iter()
                        .enumerate()
                        .map(|(position, entry)| (entry.0, position))
                        .collect();
                }
            }
        }
    }

    /// The value with the largest total; near-equal totals go to the first seen.
    fn best(&self) -> Option<V> {
        let mut best = None;
        let mut best_total = -1.0;
        let mut best_order = usize::MAX;
        for &(_, value, total, order) in &self.entries {
            let tied = (total - best_total).abs() <= 1e-8 + 1e-5 * f64::abs(best_total);
            if total > best_total || (tied && order < best_order) {
                best = Some(value);
                best_total = total;
                best_order = order;
            }
        }
        best
    }
}

/// Return the code with the largest total overlap; ties go to the first seen.
fn keep_longest_code(pairs: impl Iterator<Item = (i64, f64)>) -> i64 {
    let mut totals = OverlapTotals::new();
    for (order, (code, overlap)) in pairs.enumerate() {
        if code >= 0 {
            totals.add(code as u64, code, overlap, order);
        }
    }
    totals.best().unwrap_or(-1)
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
    numeric_columns: Vec<&'a [f64]>,
    agg_types: &'a [i64],
    percentiles: &'a [f64],
    category_columns: Vec<&'a [i64]>,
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
        if self.percentiles.len() != n_numeric
            || self.numeric_columns.len() != n_numeric
            || self
                .numeric_columns
                .iter()
                .any(|column| column.len() != n_data)
        {
            return Err("numeric action arrays have inconsistent shapes".into());
        }
        if self
            .category_columns
            .iter()
            .any(|column| column.len() != n_data)
        {
            return Err("category code array has an inconsistent shape".into());
        }
        if self.target_offsets.len() != self.data_offsets.len() {
            return Err("target and data offsets must describe the same groups".into());
        }
        check_offsets("target_offsets", self.target_offsets, n_targets)?;
        check_offsets("data_offsets", self.data_offsets, n_data)
    }

    fn run(&self) -> (Vec<f64>, Vec<i64>) {
        // Small groups run in parallel with each other; a group with more
        // than one block of targets also splits its blocks across threads.
        self.run_with(self.target_starts.len() >= PARALLEL_MIN_ITEMS)
    }

    /// Returns row-major `(n_targets, n_numeric)` and `(n_targets, n_categorical)` results.
    fn run_with(&self, parallel: bool) -> (Vec<f64>, Vec<i64>) {
        let n_targets = self.target_starts.len();
        let n_numeric = self.agg_types.len();
        let mut numeric = vec![f64::NAN; n_targets * n_numeric];
        let n_categorical = self.category_columns.len();
        let mut categorical = vec![-1_i64; n_targets * n_categorical];
        let numeric_chunks = split_by_offsets(&mut numeric, self.target_offsets, n_numeric);
        let categorical_chunks =
            split_by_offsets(&mut categorical, self.target_offsets, n_categorical);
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
        let index = OverlapIndex::new(
            &self.data_starts[data_first..data_last],
            &self.data_ends[data_first..data_last],
        );

        // Each block finds and aggregates its targets' overlaps directly, so
        // the group's (target, data, overlap) pairs are never all held at once.
        let n_targets = target_last - target_first;
        let n_numeric = self.agg_types.len();
        let n_categorical = self.category_columns.len();
        let fill_block = |block_first: usize,
                          block_last: usize,
                          numeric_rows: &mut [f64],
                          categorical_rows: &mut [i64]| {
            let mut rows: Vec<usize> = Vec::new();
            let mut overlaps: Vec<f64> = Vec::new();
            let mut data_lengths: Vec<f64> = Vec::new();
            let mut original: Vec<i64> = Vec::new();
            let mut values: Vec<f64> = Vec::new();
            for target in block_first..block_last {
                rows.clear();
                overlaps.clear();
                index.for_each_overlap(
                    target_starts[target],
                    target_ends[target],
                    |data_index, overlap| {
                        rows.push(data_first + data_index);
                        overlaps.push(overlap);
                    },
                );
                if rows.is_empty() {
                    continue;
                }
                data_lengths.clear();
                data_lengths.extend(
                    rows.iter()
                        .map(|&row| self.data_ends[row] - self.data_starts[row]),
                );
                original.clear();
                original.extend(rows.iter().map(|&row| self.original_indices[row]));
                let target_length = target_ends[target] - target_starts[target];
                let local = target - block_first;
                for action in 0..n_numeric {
                    let column = self.numeric_columns[action];
                    values.clear();
                    values.extend(rows.iter().map(|&row| column[row]));
                    numeric_rows[local * n_numeric + action] = aggregate_target(
                        &values,
                        &overlaps,
                        &data_lengths,
                        &original,
                        target_length,
                        self.agg_types[action],
                        self.percentiles[action],
                    );
                }
                for (action, column) in self.category_columns.iter().enumerate() {
                    categorical_rows[local * n_categorical + action] = keep_longest_code(
                        rows.iter()
                            .zip(&overlaps)
                            .map(|(&row, &overlap)| (column[row], overlap)),
                    );
                }
            }
        };

        if parallel && n_targets > GROUP_TARGET_BLOCK {
            let mut blocks: Vec<usize> = (0..n_targets).step_by(GROUP_TARGET_BLOCK).collect();
            blocks.push(n_targets);
            let numeric_blocks = split_by_offsets(numeric_out, &blocks, n_numeric);
            let categorical_blocks = split_by_offsets(categorical_out, &blocks, n_categorical);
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

/// Stable order of the rows with an id (`id >= 0`) grouped by id, and the
/// group offsets into that order. The order is `None` when the rows are
/// already grouped, so callers can use the inputs without copying.
fn group_order(
    name: &str,
    ids: &[i64],
    n_groups: usize,
) -> Result<(Option<Vec<usize>>, Vec<usize>), String> {
    let mut offsets = vec![0_usize; n_groups + 1];
    let mut in_order = true;
    let mut previous = 0_i64;
    for &id in ids {
        if id >= 0 {
            if id as usize >= n_groups {
                return Err(format!("{name} must be below n_groups ({n_groups})"));
            }
            offsets[id as usize + 1] += 1;
        }
        in_order &= id >= previous;
        previous = id;
    }
    for group in 0..n_groups {
        offsets[group + 1] += offsets[group];
    }
    if in_order {
        return Ok((None, offsets));
    }
    let mut next = offsets[..n_groups].to_vec();
    let mut order = vec![0_usize; offsets[n_groups]];
    for (row, &id) in ids.iter().enumerate() {
        if id >= 0 {
            order[next[id as usize]] = row;
            next[id as usize] += 1;
        }
    }
    Ok((Some(order), offsets))
}

/// `values` in `order`, or `None` when no reordering is needed.
fn gather<T: Copy + Send + Sync>(values: &[T], order: Option<&[usize]>) -> Option<Vec<T>> {
    order.map(|order| {
        if order.len() >= PARALLEL_MIN_ELEMENTS {
            order.par_iter().map(|&row| values[row]).collect()
        } else {
            order.iter().map(|&row| values[row]).collect()
        }
    })
}

/// Merge every group in one call, releasing the GIL. Rows are labelled with
/// group ids (-1 for no group) and need not be sorted. Returns row-major
/// `(n_numeric, n_targets)` and `(n_categorical, n_targets)` results in target
/// order; targets without a group or without overlaps get NaN / -1.
/// `n_threads == 0` uses the global pool.
#[pyfunction]
#[pyo3(signature = (
    target_ids, target_starts, target_ends, data_ids, data_starts, data_ends,
    original_indices, numeric_values, agg_types, percentiles, category_codes, n_groups,
    n_threads = 0
))]
#[allow(clippy::too_many_arguments)]
fn merge_groups<'py>(
    py: Python<'py>,
    target_ids: PyReadonlyArray1<'py, i64>,
    target_starts: PyReadonlyArray1<'py, f64>,
    target_ends: PyReadonlyArray1<'py, f64>,
    data_ids: PyReadonlyArray1<'py, i64>,
    data_starts: PyReadonlyArray1<'py, f64>,
    data_ends: PyReadonlyArray1<'py, f64>,
    original_indices: PyReadonlyArray1<'py, i64>,
    numeric_values: Vec<PyReadonlyArray1<'py, f64>>,
    agg_types: PyReadonlyArray1<'py, i64>,
    percentiles: PyReadonlyArray1<'py, f64>,
    category_codes: Vec<PyReadonlyArray1<'py, i64>>,
    n_groups: usize,
    n_threads: usize,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
    let target_ids = target_ids.as_slice()?;
    let target_starts = target_starts.as_slice()?;
    let target_ends = target_ends.as_slice()?;
    let data_ids = data_ids.as_slice()?;
    let data_starts = data_starts.as_slice()?;
    let data_ends = data_ends.as_slice()?;
    let original_indices = original_indices.as_slice()?;
    let agg_types = agg_types.as_slice()?;
    let percentiles = percentiles.as_slice()?;
    let numeric_inputs = numeric_values
        .iter()
        .map(|column| column.as_slice())
        .collect::<Result<Vec<_>, _>>()?;
    let category_inputs = category_codes
        .iter()
        .map(|column| column.as_slice())
        .collect::<Result<Vec<_>, _>>()?;
    // Check lengths before reordering, since gathering indexes every array by row.
    let n_targets = target_ids.len();
    let n_data = data_ids.len();
    if target_starts.len() != n_targets || target_ends.len() != n_targets {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target id and interval arrays must have matching lengths",
        ));
    }
    if data_starts.len() != n_data
        || data_ends.len() != n_data
        || original_indices.len() != n_data
        || numeric_inputs.iter().any(|column| column.len() != n_data)
        || category_inputs.iter().any(|column| column.len() != n_data)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "data id, interval, index and value arrays must have matching lengths",
        ));
    }
    if numeric_inputs.len() != agg_types.len() || percentiles.len() != agg_types.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "numeric values, agg_types and percentiles must have one entry per action",
        ));
    }

    let run = || -> Result<(Vec<f64>, Vec<i64>), String> {
        let (target_order, target_offsets) = group_order("target_ids", target_ids, n_groups)?;
        let (data_order, data_offsets) = group_order("data_ids", data_ids, n_groups)?;
        let target_order = target_order.as_deref();
        let data_order = data_order.as_deref();
        let sorted_target_starts = gather(target_starts, target_order);
        let sorted_target_ends = gather(target_ends, target_order);
        let sorted_data_starts = gather(data_starts, data_order);
        let sorted_data_ends = gather(data_ends, data_order);
        let sorted_original = gather(original_indices, data_order);
        let sorted_numeric: Vec<Option<Vec<f64>>> = numeric_inputs
            .iter()
            .map(|column| gather(column, data_order))
            .collect();
        let sorted_categories: Vec<Option<Vec<i64>>> = category_inputs
            .iter()
            .map(|column| gather(column, data_order))
            .collect();
        let merge = GroupedMerge {
            target_starts: sorted_target_starts.as_deref().unwrap_or(target_starts),
            target_ends: sorted_target_ends.as_deref().unwrap_or(target_ends),
            target_offsets: &target_offsets,
            data_starts: sorted_data_starts.as_deref().unwrap_or(data_starts),
            data_ends: sorted_data_ends.as_deref().unwrap_or(data_ends),
            data_offsets: &data_offsets,
            original_indices: sorted_original.as_deref().unwrap_or(original_indices),
            numeric_columns: sorted_numeric
                .iter()
                .zip(&numeric_inputs)
                .map(|(sorted, &column)| sorted.as_deref().unwrap_or(column))
                .collect(),
            agg_types,
            percentiles,
            category_columns: sorted_categories
                .iter()
                .zip(&category_inputs)
                .map(|(sorted, &column)| sorted.as_deref().unwrap_or(column))
                .collect(),
        };
        merge.validate()?;
        let (numeric_rows, categorical_rows) = merge.run();
        Ok((
            scatter_rows(
                &numeric_rows,
                agg_types.len(),
                target_order,
                target_ids.len(),
                f64::NAN,
            ),
            scatter_rows(
                &categorical_rows,
                category_inputs.len(),
                target_order,
                target_ids.len(),
                -1,
            ),
        ))
    };
    let (numeric, categorical) = py
        .detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok((
        PyArray1::from_vec(py, numeric).unbind(),
        PyArray1::from_vec(py, categorical).unbind(),
    ))
}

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

/// Run `f` on `n_threads` workers; 0 (or the global pool's width) uses the global pool.
fn with_threads<R: Send>(n_threads: usize, f: impl FnOnce() -> R + Send) -> Result<R, String> {
    if n_threads == 0 || n_threads == rayon::current_num_threads() {
        return Ok(f());
    }
    Ok(sized_pool(n_threads)?.install(f))
}

/// Turn row-major `(n_sorted_targets, width)` results into row-major
/// `(width, n_targets)` in target order, filling targets without a group.
fn scatter_rows<T: Copy + Send + Sync>(
    rows: &[T],
    width: usize,
    order: Option<&[usize]>,
    n_targets: usize,
    missing: T,
) -> Vec<T> {
    let mut out = vec![missing; width * n_targets];
    if width == 0 {
        return out;
    }
    let sorted_targets = rows.len() / width;
    for_each_indexed_mut_chunks(&mut out, n_targets, |column, out_column| {
        for position in 0..sorted_targets {
            let target = order.map_or(position, |order| order[position]);
            out_column[target] = rows[position * width + column];
        }
    });
    out
}

fn for_each_indexed_mut_chunks<T, F>(items: &mut [T], chunk_size: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if chunk_size == 0 {
        return;
    }
    if items.len() >= PARALLEL_MIN_ELEMENTS {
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
    let row = |index: usize, emit: &mut dyn FnMut(f64)| {
        linspace_steps_emit(
            measure_from[index],
            measure_to[index],
            multiples[index],
            minimum_lengths[index],
            emit,
        )
    };
    let (values, offsets) = py.detach(|| {
        let counts: Vec<usize> = collect_indexed(count, count >= PARALLEL_MIN_ITEMS, |index| {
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
    });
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
fn fill_rows<T, F>(counts: &[usize], fill: F) -> (Vec<T>, Vec<i64>)
where
    T: Default + Clone + Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0_usize);
    for &count in counts {
        offsets.push(offsets[offsets.len() - 1] + count);
    }
    let mut values = vec![T::default(); offsets[counts.len()]];
    let chunks = split_by_offsets(&mut values, &offsets, 1);
    let work = |(row, chunk): (usize, &mut [T])| fill(row, chunk);
    if counts.len() >= PARALLEL_MIN_ITEMS {
        chunks.into_par_iter().enumerate().for_each(work);
    } else {
        chunks.into_iter().enumerate().for_each(work);
    }
    (
        values,
        offsets.into_iter().map(|offset| offset as i64).collect(),
    )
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
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
    let measure_from = measure_from.as_slice()?;
    let measure_to = measure_to.as_slice()?;
    check_fixed_segment_input(measure_from, measure_to, segment_length)?;
    let (values, offsets) = py.detach(|| {
        let counts: Vec<usize> = measure_from
            .iter()
            .zip(measure_to)
            .map(|(&start, &end)| fixed_segment_count(start, end, segment_length) + 1)
            .collect();
        fill_rows(&counts, |row, boundaries: &mut [f64]| {
            let start = measure_from[row];
            let last = boundaries.len() - 1;
            for (part, boundary) in boundaries[..last].iter_mut().enumerate() {
                *boundary = start + part as f64 * segment_length;
            }
            boundaries[last] = measure_to[row];
        })
    });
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
    check_fixed_segment_input(measure_from, measure_to, segment_length)?;
    let (source_indices, part_indices) = py.detach(|| {
        let counts: Vec<usize> = measure_from
            .iter()
            .zip(measure_to)
            .map(|(&start, &end)| fixed_segment_count(start, end, segment_length))
            .collect();
        let (source_indices, _) = fill_rows(&counts, |row, sources: &mut [i64]| {
            sources.fill(row as i64);
        });
        let (part_indices, _) = fill_rows(&counts, |_, parts: &mut [i64]| {
            for (part, value) in parts.iter_mut().enumerate() {
                *value = part as i64;
            }
        });
        (source_indices, part_indices)
    });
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
    // Right-hand sums need a backward pass; left-hand sums are accumulated
    // in the forward pass that evaluates the statistic, in the same order.
    let mut right_sum = vec![0.0; n];
    let mut right_square_sum = vec![0.0; n];
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    for index in (0..n).rev() {
        let data_index = index + 1;
        sum += data[data_index];
        square_sum += data[data_index] * data[data_index];
        right_sum[index] = sum;
        right_square_sum[index] = square_sum;
    }
    let mut result = Vec::with_capacity(n);
    let mut left_sum = 0.0;
    let mut left_square_sum = 0.0;
    if q_statistic {
        let total_sum: f64 = data.iter().sum();
        let total_square_sum: f64 = data.iter().map(|value| value * value).sum();
        let denominator = total_square_sum - total_sum * total_sum / data.len() as f64;
        for index in 0..n {
            left_sum += data[index];
            left_square_sum += data[index] * data[index];
            let left_n = (index + 1) as f64;
            let right_n = (n - index) as f64;
            result.push(
                1.0 - ((left_square_sum - left_sum * left_sum / left_n)
                    + (right_square_sum[index] - right_sum[index] * right_sum[index] / right_n))
                    / denominator,
            );
        }
    } else {
        for index in 0..n {
            left_sum += data[index];
            left_square_sum += data[index] * data[index];
            let left_n = (index + 1) as f64;
            let right_n = (n - index) as f64;
            let left = ((left_n * left_square_sum / (left_sum * left_sum) - 1.0) * left_n
                / (left_n - 1.0))
                .sqrt();
            let right =
                ((right_n * right_square_sum[index] / (right_sum[index] * right_sum[index]) - 1.0)
                    * right_n
                    / (right_n - 1.0))
                    .sqrt();
            result.push((left + right) / 2.0);
        }
    }
    result
}

fn cumulative_statistics(rows: &[&[f64]], q_statistic: bool) -> Vec<Vec<f64>> {
    let n_values = rows.first().map_or(0, |row| row.len());
    collect_indexed(
        rows.len(),
        rows.len() > 1 && rows.len() * n_values >= PARALLEL_MIN_ELEMENTS,
        |variable| cumulative_statistic(rows[variable], q_statistic),
    )
}

/// Rows of a row-major `(n_rows, n_values)` matrix, restricted to `start..end`.
fn matrix_rows(values: &[f64], n_values: usize, start: usize, end: usize) -> Vec<&[f64]> {
    if n_values == 0 {
        return Vec::new();
    }
    values
        .chunks(n_values)
        .map(|row| &row[start..end])
        .collect()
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
    let rows = matrix_rows(variables, n_values, 0, n_values);
    let statistics = cumulative_statistics(&rows, statistic == 1);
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

/// Positions where the mean P (`q_statistic == false`) or Q statistic over
/// all variables is smallest (or largest when `maximize`), considering only
/// splits that leave more than the minimum length on both sides.
fn optimal_bisection_positions(
    rows: &[&[f64]],
    lengths: &[f64],
    minimum_segment_length: f64,
    q_statistic: bool,
    maximize: bool,
) -> Vec<usize> {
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

    let n_variables = rows.len();
    let k: Vec<usize> = k_mask
        .iter()
        .enumerate()
        .filter_map(|(index, &valid)| if valid != 0 { Some(index) } else { None })
        .collect();
    if k.is_empty() {
        return Vec::new();
    }

    let statistics = cumulative_statistics(rows, q_statistic);
    let mut objective = Vec::with_capacity(k.len().saturating_sub(1));
    for &index in k.iter().filter(|&&index| index > 0) {
        let mut sum = 0.0;
        for values in &statistics {
            sum += values[index - 1];
        }
        objective.push(sum / n_variables as f64);
    }
    let best = if maximize {
        objective.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    } else {
        objective.iter().copied().fold(f64::INFINITY, f64::min)
    };
    objective
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            if value == best {
                Some(index + k[0])
            } else {
                None
            }
        })
        .collect()
}

/// Inputs for bisecting rows until no segment is longer than the maximum.
struct HomogeneousSplitter<'a> {
    variables: &'a [f64],
    lengths: &'a [f64],
    /// Prefix sums of the row lengths in units of 1e-10.
    length_units: &'a [i64],
    minimum_segment_length: f64,
    maximum_segment_length: f64,
    q_statistic: bool,
    maximize: bool,
}

impl HomogeneousSplitter<'_> {
    /// Split positions strictly inside `start..end`.
    fn bisect(&self, start: usize, end: usize) -> Vec<usize> {
        if end - start < 2 {
            return Vec::new();
        }
        let rows = matrix_rows(self.variables, self.lengths.len(), start, end);
        optimal_bisection_positions(
            &rows,
            &self.lengths[start..end],
            self.minimum_segment_length,
            self.q_statistic,
            self.maximize,
        )
        .into_iter()
        .map(|position| position + start)
        .filter(|&position| position > start && position < end)
        .collect()
    }

    /// Length of `start..end` rounded to 10 decimals, as
    /// `numpy.round(sum, 10)` gives for the exact sum.
    fn too_long(&self, start: usize, end: usize) -> bool {
        let units = (self.length_units[end] - self.length_units[start]) as f64;
        let length = ((units / 1e10) * 1e10).round_ties_even() / 1e10;
        length > self.maximum_segment_length
    }

    /// Bisect `start..end`, then every resulting part that is still too
    /// long, until no part is too long or a part cannot be split.
    fn split(&self, start: usize, end: usize, splits: &mut Vec<usize>) {
        let positions = self.bisect(start, end);
        if positions.is_empty() {
            return;
        }
        let mut bounds = Vec::with_capacity(positions.len() + 2);
        bounds.push(start);
        bounds.extend(&positions);
        bounds.push(end);
        splits.extend(&positions);
        let parts: Vec<(usize, usize)> = bounds
            .windows(2)
            .map(|window| (window[0], window[1]))
            .filter(|&(part_start, part_end)| self.too_long(part_start, part_end))
            .collect();
        let large = end - start >= PARALLEL_MIN_ITEMS;
        let nested: Vec<Vec<usize>> = if large && parts.len() > 1 {
            parts
                .par_iter()
                .map(|&(part_start, part_end)| {
                    let mut part_splits = Vec::new();
                    self.split(part_start, part_end, &mut part_splits);
                    part_splits
                })
                .collect()
        } else {
            parts
                .iter()
                .map(|&(part_start, part_end)| {
                    let mut part_splits = Vec::new();
                    self.split(part_start, part_end, &mut part_splits);
                    part_splits
                })
                .collect()
        };
        for part_splits in nested {
            splits.extend(part_splits);
        }
    }
}

/// Sorted split positions for homogeneous segmentation. All rows are
/// bisected first; parts longer than the maximum are then bisected again.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn homogeneous_splits<'py>(
    py: Python<'py>,
    variables: PyReadonlyArray2<'py, f64>,
    lengths: PyReadonlyArray1<'py, f64>,
    length_units: PyReadonlyArray1<'py, i64>,
    minimum_segment_length: f64,
    maximum_segment_length: f64,
    statistic: i64,
    goal: i64,
) -> PyResult<Py<PyArray1<i64>>> {
    let shape = variables.shape().to_vec();
    let splitter = HomogeneousSplitter {
        variables: variables.as_slice()?,
        lengths: lengths.as_slice()?,
        length_units: length_units.as_slice()?,
        minimum_segment_length,
        maximum_segment_length,
        q_statistic: statistic == 1,
        maximize: goal != 0,
    };
    let n_values = splitter.lengths.len();
    if shape.len() != 2 || shape[1] != n_values || splitter.length_units.len() != n_values + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid homogeneous segmentation input shapes",
        ));
    }
    let splits = py.detach(|| {
        let mut splits = Vec::new();
        splitter.split(0, n_values, &mut splits);
        splits.sort_unstable();
        splits.into_iter().map(|position| position as i64).collect()
    });
    Ok(PyArray1::from_vec(py, splits).unbind())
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

    let rows = matrix_rows(variables, lengths.len(), 0, lengths.len());
    let result: Vec<i64> = optimal_bisection_positions(
        &rows,
        lengths,
        minimum_segment_length,
        statistic == 1,
        goal != 0,
    )
    .into_iter()
    .map(|position| position as i64)
    .collect();
    Ok(PyArray1::from_vec(py, result).unbind())
}

/// Row positions ordered by `(key, measure)`, keeping the input order for
/// ties, the same as a stable sort by measure then a stable sort by key.
/// Measures must not be NaN.
#[pyfunction]
fn order_by_key_and_measure<'py>(
    py: Python<'py>,
    key: PyReadonlyArray1<'py, i64>,
    measure: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<i64>>> {
    let key = key.as_slice()?;
    let measure = measure.as_slice()?;
    if key.len() != measure.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "key and measure must have matching lengths",
        ));
    }
    if measure.iter().any(|value| value.is_nan()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "measure must not contain NaN",
        ));
    }
    let order = py.detach(|| {
        let mut order: Vec<i64> = (0..key.len() as i64).collect();
        // Including the position makes every element distinct, so an
        // unstable (parallel) sort gives the stable order.
        let compare = |&left: &i64, &right: &i64| {
            let (left_row, right_row) = (left as usize, right as usize);
            key[left_row]
                .cmp(&key[right_row])
                .then_with(|| {
                    measure[left_row]
                        .partial_cmp(&measure[right_row])
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| left.cmp(&right))
        };
        if order.len() >= PARALLEL_MIN_ELEMENTS {
            order.par_sort_unstable_by(compare);
        } else {
            order.sort_unstable_by(compare);
        }
        order
    });
    Ok(PyArray1::from_vec(py, order).unbind())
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
    m.add_function(wrap_pyfunction!(aggregate_all_targets_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_keep_longest_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(merge_groups, m)?)?;
    m.add_function(wrap_pyfunction!(linspace_steps_batch, m)?)?;
    m.add_function(wrap_pyfunction!(optimal_bisections_pq, m)?)?;
    m.add_function(wrap_pyfunction!(optimal_bisections_pq_full, m)?)?;
    m.add_function(wrap_pyfunction!(homogeneous_splits, m)?)?;
    m.add_function(wrap_pyfunction!(segment_ids_by_discontinuity, m)?)?;
    m.add_function(wrap_pyfunction!(order_by_key_and_measure, m)?)?;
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

    #[test]
    fn sized_pool_is_reused_for_the_same_width_only() {
        let first = sized_pool(3).unwrap();
        assert!(Arc::ptr_eq(&first, &sized_pool(3).unwrap()));
        let other = sized_pool(2).unwrap();
        assert_eq!(other.current_num_threads(), 2);
        assert!(!Arc::ptr_eq(&first, &sized_pool(3).unwrap()));
        assert_eq!(with_threads(2, rayon::current_num_threads).unwrap(), 2);
        assert_eq!(with_threads(0, || 7).unwrap(), 7);
    }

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

    /// Split a row-major `(count, n)` matrix into its rows.
    fn columns<T>(values: &[T], count: usize) -> Vec<&[T]> {
        let width = values.len() / count.max(1);
        (0..count)
            .map(|row| &values[row * width..(row + 1) * width])
            .collect()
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
                numeric_columns: columns(&self.numeric_values, self.agg_types.len()),
                agg_types: &self.agg_types,
                percentiles: &self.percentiles,
                category_columns: columns(&self.category_codes, self.n_categorical),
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
    fn fill_rows_writes_each_row_slice() {
        let (values, offsets) = fill_rows(&[2, 0, 3], |row, slice: &mut [i64]| {
            for (part, value) in slice.iter_mut().enumerate() {
                *value = row as i64 * 10 + part as i64;
            }
        });
        assert_eq!(values, vec![0, 1, 20, 21, 22]);
        assert_eq!(offsets, vec![0, 2, 2, 5]);
        assert_eq!(fixed_segment_count(0.0, 250.0, 100.0), 3);
        assert_eq!(fixed_segment_count(5.0, 5.0, 100.0), 0);
    }

    #[test]
    fn keep_longest_with_many_values_matches_a_linear_scan() {
        let pairs: Vec<(i64, f64)> = (0..400)
            .map(|position| ((position * 37 % 101) as i64, ((position % 7) + 1) as f64))
            .collect();
        let mut expected = -1;
        let mut best_total = -1.0;
        let mut best_order = usize::MAX;
        let mut seen: Vec<(i64, f64, usize)> = Vec::new();
        for (order, &(code, overlap)) in pairs.iter().enumerate() {
            match seen.iter_mut().find(|entry| entry.0 == code) {
                Some(entry) => entry.1 += overlap,
                None => seen.push((code, overlap, order)),
            }
        }
        for (code, total, order) in seen {
            let tied = (total - best_total).abs() <= 1e-8 + 1e-5 * f64::abs(best_total);
            if total > best_total || (tied && order < best_order) {
                expected = code;
                best_total = total;
                best_order = order;
            }
        }
        assert_eq!(keep_longest_code(pairs.into_iter()), expected);
    }

    #[test]
    fn single_large_group_parallel_matches_serial() {
        let mut case = small_case();
        let data_count = 20_000;
        case.target_starts = (0..8_000).map(|target| target as f64 * 2.5).collect();
        case.target_ends = case.target_starts.iter().map(|start| start + 7.5).collect();
        case.target_offsets = vec![0, 8_000];
        case.data_starts = (0..data_count).map(|row| row as f64).collect();
        case.data_ends = case
            .data_starts
            .iter()
            .map(|start| start + 1.0 + (start % 5.0))
            .collect();
        case.data_offsets = vec![0, data_count];
        case.original_indices = (0..data_count as i64).collect();
        case.agg_types = vec![AGG_LENGTH_WEIGHTED_PERCENTILE, AGG_KEEP_LONGEST];
        case.percentiles = vec![0.3, 0.0];
        let values: Vec<f64> = (0..data_count).map(|row| (row % 13) as f64).collect();
        case.numeric_values = [values.clone(), values].concat();
        case.category_codes = (0..data_count as i64).map(|row| row % 40).collect();
        let merge = case.merge();
        merge.validate().unwrap();
        let serial = merge.run_with(false);
        let parallel = merge.run_with(true);
        assert_eq!(serial.1, parallel.1);
        for (left, right) in serial.0.iter().zip(&parallel.0) {
            assert!(left.to_bits() == right.to_bits(), "{left} != {right}");
        }
    }

    #[test]
    fn group_order_is_a_stable_counting_sort() {
        let (order, offsets) = group_order("ids", &[2, -1, 0, 2, 0, 1], 3).unwrap();
        assert_eq!(order, Some(vec![2, 4, 5, 0, 3]));
        assert_eq!(offsets, vec![0, 2, 3, 5]);
        let (order, offsets) = group_order("ids", &[0, 0, 1, 2], 3).unwrap();
        assert_eq!(order, None);
        assert_eq!(offsets, vec![0, 2, 3, 4]);
        assert!(group_order("ids", &[0, 3], 3).is_err());
        // Rows 1, 0 and 2 of the sorted results go back to targets 3, 0, 2.
        let scattered = scatter_rows(
            &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
            2,
            Some(&[3, 0, 2]),
            4,
            -1.0,
        );
        assert_eq!(scattered, vec![2.0, -1.0, 3.0, 1.0, 20.0, -1.0, 30.0, 10.0]);
    }

    #[test]
    fn homogeneous_splitter_stops_at_unsplittable_parts() {
        // Row 2 alone is longer than the maximum and cannot be split further.
        let lengths = vec![0.1, 0.1, 10.0, 0.1];
        let length_units: Vec<i64> = std::iter::once(0)
            .chain(lengths.iter().scan(0_i64, |total, length| {
                *total += (length * 1e10_f64).round() as i64;
                Some(*total)
            }))
            .collect();
        let variables = vec![1.0, 2.0, 3.0, 4.0];
        for maximize in [false, true] {
            let splitter = HomogeneousSplitter {
                variables: &variables,
                lengths: &lengths,
                length_units: &length_units,
                minimum_segment_length: 0.05,
                maximum_segment_length: 1.0,
                q_statistic: maximize,
                maximize,
            };
            let mut splits = Vec::new();
            splitter.split(0, lengths.len(), &mut splits);
            splits.sort_unstable();
            assert!(splits.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(
                splits
                    .iter()
                    .all(|&split| split > 0 && split < lengths.len())
            );
            assert!(!splits.is_empty());
        }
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
