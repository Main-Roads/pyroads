//! Rows prepared for homogeneous segmentation (MCV and SHS).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::arrow_io;
use crate::encode;
use crate::segment::value_error;
use crate::{PARALLEL_MIN_ELEMENTS, PARALLEL_MIN_ITEMS, collect_indexed, with_threads};

/// `numpy.round(value, 10)`.
fn round10(value: f64) -> f64 {
    (value * 1e10).round_ties_even() / 1e10
}

/// The rows of a frame without missing variables. Keep the Arrow owners
/// alive until we know whether bisection needs a dense variable matrix.
#[pyclass(frozen, module = "pyroads._native")]
pub(crate) struct HomogeneousRows {
    variables: Vec<arrow_io::Column>,
    lengths: Vec<f64>,
    /// Lengths in units of 1e-10 as a prefix sum, when they are all finite
    /// and small enough to add exactly.
    length_units: Option<Vec<i64>>,
    /// Input row of each sorted row.
    order: Vec<usize>,
    n_input: usize,
    /// Two kept rows start at the same measure; their order would follow
    /// NumPy's unstable quicksort.
    ties: bool,
}

/// Prepare `table` (measure start, measure end, then the variables) for
/// segmentation. Rows with a missing variable are left out; the others are
/// sorted by start, missing starts last.
#[pyfunction]
#[pyo3(signature = (table, automatic=false))]
pub(crate) fn homogeneous_rows<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    automatic: bool,
) -> PyResult<HomogeneousRows> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() < 2 {
        return Err(value_error(
            "the table must hold the measure start and end, then variables",
        ));
    }
    py.detach(move || -> Result<HomogeneousRows, String> {
        let mut columns = columns;
        let variable_columns = columns.split_off(2);
        let start = encode::as_f64(&columns[0])?;
        let end = encode::as_f64(&columns[1])?;
        let variables = variable_columns
            .iter()
            .map(encode::as_f64)
            .collect::<Result<Vec<_>, _>>()?;
        let n_input = start.len();
        let mut order: Vec<usize> = (0..n_input)
            .filter(|&row| variables.iter().all(|values| !values[row].is_nan()))
            .collect();
        drop(variables);
        // The automatic maximum is the total itself, so no finite dataset
        // can split. Preserve the pandas path for non-finite lengths.
        if automatic
            && order
                .iter()
                .all(|&i| round10(end[i] - start[i]).is_finite())
        {
            return Ok(HomogeneousRows {
                variables: Vec::new(),
                lengths: Vec::new(),
                length_units: None,
                order,
                n_input,
                ties: false,
            });
        }
        let compare = |&a: &usize, &b: &usize| match (start[a].is_nan(), start[b].is_nan()) {
            (false, false) => start[a].total_cmp(&start[b]),
            (left, right) => left.cmp(&right),
        };
        if !order.is_sorted_by(|a, b| !compare(a, b).is_gt()) {
            order.sort_by(compare);
        }
        let ties = order
            .windows(2)
            .any(|pair| start[pair[0]] == start[pair[1]]);
        let lengths: Vec<f64> = order
            .iter()
            .map(|&row| round10(end[row] - start[row]))
            .collect();
        let finite = lengths.iter().all(|length| length.is_finite());
        let length_units = (finite
            && lengths.iter().map(|length| length.abs()).sum::<f64>() * 1e10 < 2f64.powi(52))
        .then(|| {
            let mut prefix = Vec::with_capacity(lengths.len() + 1);
            prefix.push(0_i64);
            let mut total = 0_i64;
            for length in &lengths {
                total += (length * 1e10).round_ties_even() as i64;
                prefix.push(total);
            }
            prefix
        });
        Ok(HomogeneousRows {
            variables: variable_columns,
            lengths,
            length_units,
            order,
            n_input,
            ties,
        })
    })
    .map_err(value_error)
}

#[pymethods]
impl HomogeneousRows {
    /// Lengths of the kept rows in sorted order, rounded to 10 decimals.
    fn lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.lengths)
    }

    /// Whether `segment_ids` reproduces the pandas implementation for these rows.
    #[getter]
    fn supported(&self) -> bool {
        !self.ties && self.length_units.is_some()
    }

    /// 1-based segment ids for every input row; 0 for rows left out. With
    /// `split`, rows are bisected until no segment is longer than the maximum.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (split, minimum_segment_length, maximum_segment_length, statistic, goal, n_threads = 0))]
    fn segment_ids<'py>(
        &self,
        py: Python<'py>,
        split: bool,
        minimum_segment_length: f64,
        maximum_segment_length: f64,
        statistic: i64,
        goal: i64,
        n_threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let n_rows = self.lengths.len();
        let splits = match (&self.length_units, split && n_rows >= 2) {
            (Some(length_units), true) => py
                .detach(|| {
                    with_threads(n_threads, || -> Result<_, String> {
                        let mut variables = Vec::with_capacity(self.variables.len() * n_rows);
                        let in_order = n_rows == self.n_input && self.order.is_sorted();
                        for column in &self.variables {
                            let values = encode::as_f64(column)?;
                            if in_order {
                                variables.extend_from_slice(&values);
                            } else {
                                variables.extend(self.order.iter().map(|&row| values[row]));
                            }
                        }
                        let splitter = HomogeneousSplitter {
                            variables: &variables,
                            lengths: &self.lengths,
                            length_units,
                            minimum_segment_length,
                            maximum_segment_length,
                            q_statistic: statistic == 1,
                            maximize: goal != 0,
                        };
                        let mut splits = Vec::new();
                        splitter.split(0, n_rows, &mut splits);
                        splits.sort_unstable();
                        Ok(splits)
                    })
                })
                .map_err(value_error)?
                .map_err(value_error)?,
            (None, true) => return Err(value_error("these rows need the pandas implementation")),
            _ => Vec::new(),
        };
        let mut ids = vec![0_i64; self.n_input];
        let mut next_split = splits.iter().peekable();
        let mut id = 1;
        for (position, &row) in self.order.iter().enumerate() {
            while next_split.next_if(|&&split| split <= position).is_some() {
                id += 1;
            }
            ids[row] = id;
        }
        Ok(PyArray1::from_vec(py, ids))
    }
}

#[pyfunction]
pub(crate) fn cumulative_p<'py>(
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
    let result = py
        .detach(|| {
            with_threads(0, || {
                collect_indexed(n, n >= PARALLEL_MIN_ELEMENTS, |index| {
                    let left_n = (index + 1) as f64;
                    let right_n = (n - index) as f64;
                    let left = ((left_n * left_square_sum[index]
                        / (left_sum[index] * left_sum[index])
                        - 1.0)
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
            })
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, result).unbind())
}

#[pyfunction]
pub(crate) fn cumulative_q<'py>(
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
    let result = py
        .detach(|| {
            with_threads(0, || {
                collect_indexed(n, n >= PARALLEL_MIN_ELEMENTS, |index| {
                    let left_n = (index + 1) as f64;
                    let right_n = (n - index) as f64;
                    1.0 - ((left_square_sum[index] - left_sum[index] * left_sum[index] / left_n)
                        + (right_square_sum[index] - right_sum[index] * right_sum[index] / right_n))
                        / denominator
                })
            })
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, result).unbind())
}

/// Buffers reused by `optimal_bisection_positions` on each thread, so deep
/// bisections do not allocate (and fault in) fresh row-sized vectors.
#[derive(Default)]
struct BisectScratch {
    left: Vec<f64>,
    right: Vec<f64>,
    right_sum: Vec<f64>,
    right_square_sum: Vec<f64>,
    objective: Vec<f64>,
}

thread_local! {
    static BISECT_SCRATCH: std::cell::RefCell<BisectScratch> =
        std::cell::RefCell::new(BisectScratch::default());
}

/// Add the cumulative P (or Q) statistic of `data` at each split to `total`
/// (`data.len() - 1` values).
fn add_cumulative_statistic(
    data: &[f64],
    q_statistic: bool,
    total: &mut [f64],
    right_sum: &mut Vec<f64>,
    right_square_sum: &mut Vec<f64>,
) {
    if data.len() < 2 {
        return;
    }
    let n = data.len() - 1;
    // Right-hand sums need a backward pass; left-hand sums are accumulated
    // in the forward pass that evaluates the statistic, in the same order.
    right_sum.clear();
    right_sum.resize(n, 0.0);
    right_square_sum.clear();
    right_square_sum.resize(n, 0.0);
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    for index in (0..n).rev() {
        let data_index = index + 1;
        sum += data[data_index];
        square_sum += data[data_index] * data[data_index];
        right_sum[index] = sum;
        right_square_sum[index] = square_sum;
    }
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
            total[index] += 1.0
                - ((left_square_sum - left_sum * left_sum / left_n)
                    + (right_square_sum[index] - right_sum[index] * right_sum[index] / right_n))
                    / denominator;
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
            total[index] += (left + right) / 2.0;
        }
    }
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

/// With nonnegative lengths, the valid neighbourhoods form one interval.
/// Stop summing at each edge as soon as it clears the threshold, preserving
/// the direction of floating-point addition used by the cumulative mask.
fn split_range(lengths: &[f64], minimum: f64) -> Option<std::ops::Range<usize>> {
    if !lengths.iter().all(|&length| length >= 0.0) {
        return None;
    }
    let edge = |reverse: bool| {
        let mut total = 0.0;
        for i in 0..lengths.len() {
            total += lengths[if reverse { lengths.len() - 1 - i } else { i }];
            if total > minimum {
                return i + usize::from(i > 0);
            }
        }
        lengths.len()
    };
    Some(edge(false)..lengths.len() - edge(true))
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
    BISECT_SCRATCH.with(|scratch| {
        let scratch = &mut *scratch.borrow_mut();
        let n_values = lengths.len();
        let range = split_range(lengths, minimum_segment_length);
        let (left, right) = (&mut scratch.left, &mut scratch.right);
        if range.is_none() {
            left.clear();
            left.resize(n_values, 0.0);
            right.clear();
            right.resize(n_values, 0.0);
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
        }

        // Match the existing Python mask expansion: a split is retained only
        // when its three-position neighborhood contains no invalid boundary.
        let fits = |index: usize| {
            left[index] > minimum_segment_length && right[index] > minimum_segment_length
        };
        let valid = |index: usize| {
            if range.is_some() {
                return true;
            }
            let start = index.saturating_sub(1);
            let end = (index + 1).min(n_values - 1);
            (start..=end).all(fits)
        };
        let candidates = range.clone().unwrap_or(0..n_values);
        let Some(first) = candidates.clone().find(|&index| valid(index)) else {
            return Vec::new();
        };

        // Sum the statistic over the variables in order, then average.
        let objective = &mut scratch.objective;
        objective.clear();
        objective.resize(n_values.saturating_sub(1), 0.0);
        for values in rows {
            add_cumulative_statistic(
                values,
                q_statistic,
                objective,
                &mut scratch.right_sum,
                &mut scratch.right_square_sum,
            );
        }
        let n_variables = rows.len() as f64;
        let mut best = if maximize {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        // Positions are counted from the first valid split, as before.
        let mut positions = Vec::new();
        for (rank, index) in (first.max(1)..candidates.end)
            .filter(|&i| valid(i))
            .enumerate()
        {
            let value = objective[index - 1] / n_variables;
            if if maximize { value > best } else { value < best } {
                positions.clear();
                best = value;
            }
            if value == best {
                positions.push(rank + first);
            }
        }
        positions
    })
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
    fn split(&self, mut start: usize, mut end: usize, splits: &mut Vec<usize>) {
        loop {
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
            if let &[(a, b)] = parts.as_slice() {
                (start, end) = (a, b);
                continue;
            }
            if end - start >= PARALLEL_MIN_ITEMS && parts.len() > 1 {
                let nested: Vec<Vec<usize>> = parts
                    .par_iter()
                    .map(|&(part_start, part_end)| {
                        let mut part_splits = Vec::new();
                        self.split(part_start, part_end, &mut part_splits);
                        part_splits
                    })
                    .collect();
                splits.extend(nested.into_iter().flatten());
            } else {
                for (a, b) in parts {
                    self.split(a, b, splits);
                }
            }
            return;
        }
    }
}

/// Sorted split positions for homogeneous segmentation. All rows are
/// bisected first; parts longer than the maximum are then bisected again.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (variables, lengths, length_units, minimum_segment_length, maximum_segment_length, statistic, goal, n_threads=0))]
pub(crate) fn homogeneous_splits<'py>(
    py: Python<'py>,
    variables: PyReadonlyArray2<'py, f64>,
    lengths: PyReadonlyArray1<'py, f64>,
    length_units: PyReadonlyArray1<'py, i64>,
    minimum_segment_length: f64,
    maximum_segment_length: f64,
    statistic: i64,
    goal: i64,
    n_threads: usize,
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
    let splits = py
        .detach(|| {
            with_threads(n_threads, || {
                let mut splits = Vec::new();
                splitter.split(0, n_values, &mut splits);
                splits.sort_unstable();
                splits.into_iter().map(|position| position as i64).collect()
            })
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, splits).unbind())
}

#[pyfunction]
pub(crate) fn optimal_bisections_pq_full<'py>(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_ranges_match_the_expanded_cumulative_mask() {
        for lengths in [&[0.01; 20][..], &[0.0, 0.2, 0.3, 0.0, 0.5], &[], &[1.0]] {
            for minimum in [0.0, 0.05, 0.2, 1.0] {
                let valid: Vec<_> = (0..lengths.len())
                    .filter(|&i| {
                        (i.saturating_sub(1)..=(i + 1).min(lengths.len() - 1)).all(|j| {
                            lengths[..=j].iter().sum::<f64>() > minimum
                                && lengths[j..].iter().rev().sum::<f64>() > minimum
                        })
                    })
                    .collect();
                assert_eq!(
                    split_range(lengths, minimum).unwrap().collect::<Vec<_>>(),
                    valid
                );
            }
        }
        assert!(split_range(&[1.0, -1.0], 0.1).is_none());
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
}
