//! `make_segments` and `stretch`: measure arithmetic on whole columns.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::arrow_io;
use crate::encode;
use crate::segment::value_error;
use crate::{PARALLEL_MIN_ITEMS, fill_rows, fixed_segment_count, with_threads};

/// Errors the Python side turns into the exceptions earlier versions raised.
const NOT_FINITE: &str = "not finite";

/// `np.round(km * 1000).astype(int)`, as f64. Fails on NaN or infinity.
fn metres(
    columns: &[arrow_io::Column],
    rows: &Option<Vec<usize>>,
) -> Result<Vec<Vec<f64>>, String> {
    columns
        .par_iter()
        .map(|column| {
            let values = encode::as_f64(column)?;
            let pick = |row: usize| (values[row] * 1000.0).round_ties_even();
            let out: Vec<f64> = match rows {
                Some(rows) => rows.iter().map(|&row| pick(row)).collect(),
                None => (0..values.len()).map(pick).collect(),
            };
            if out.iter().any(|value| !value.is_finite()) {
                return Err(NOT_FINITE.to_string());
            }
            Ok(out)
        })
        .collect()
}

/// Parts of each row and the position of each part within its row.
fn parts(start: &[f64], end: &[f64], length: f64) -> (Vec<usize>, Vec<f64>) {
    let counts: Vec<usize> = start
        .iter()
        .zip(end)
        .map(|(&start, &end)| fixed_segment_count(start, end, length))
        .collect();
    let (source, _) = fill_rows(&counts, |row, sources: &mut [usize]| sources.fill(row));
    let (part, _) = fill_rows(&counts, |_, parts: &mut [f64]| {
        for (index, part) in parts.iter_mut().enumerate() {
            *part = index as f64;
        }
    });
    (source, part)
}

fn map_output<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if count >= PARALLEL_MIN_ITEMS {
        (0..count).into_par_iter().map(f).collect()
    } else {
        (0..count).map(f).collect()
    }
}

fn input_rows(rows: Option<PyReadonlyArray1<'_, i64>>) -> PyResult<Option<Vec<usize>>> {
    rows.map(|rows| Ok(rows.as_slice()?.iter().map(|&row| row as usize).collect()))
        .transpose()
}

/// Input rows of the output rows, then the output columns.
type Columns = (Vec<usize>, Vec<Vec<f64>>);

type MakeSegmentsResult = (
    Py<PyArray1<i64>>,
    Vec<Py<PyArray1<f64>>>,
    Py<PyArray1<bool>>,
);

/// `make_segments` on its measure columns. `table` holds the start then end
/// column of each measure pair; `rows` the input rows to use (all when
/// `None`). Returns the input row of each output row, the new measure
/// columns (start, end per pair, then the length) and `start_end`.
#[pyfunction]
#[pyo3(signature = (table, rows, max_segment, split_ends, km, n_threads = 0))]
pub(crate) fn make_segments_frame<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    rows: Option<PyReadonlyArray1<'py, i64>>,
    max_segment: f64,
    split_ends: bool,
    km: bool,
    n_threads: usize,
) -> PyResult<MakeSegmentsResult> {
    let columns = arrow_io::import_table(table)?;
    if columns.is_empty() || columns.len() % 2 != 0 {
        return Err(value_error("the table must hold start and end columns"));
    }
    let rows = input_rows(rows)?;
    let run = || -> Result<(Columns, Vec<bool>), String> {
        let measures = metres(&columns, &rows)?;
        let (start, end) = (&measures[0], &measures[1]);
        if start.iter().zip(end).any(|(start, end)| start > end) {
            return Err("measure from must be less than measure to".into());
        }
        if max_segment <= 0.0 {
            return Err("segment_length must be positive".into());
        }
        let (source, part) = parts(start, end, max_segment);
        let m = source.len();
        let start_end: Vec<bool> =
            map_output(m, |i| end[source[i]] - start[source[i]] <= max_segment);
        let mut out = Vec::with_capacity(measures.len() + 1);
        for pair in measures.chunks(2) {
            let (pair_start, pair_end) = (&pair[0], &pair[1]);
            let new_start: Vec<f64> =
                map_output(m, |i| pair_start[source[i]] + part[i] * max_segment);
            // `start.shift(-1) - start == max_segment` crosses source rows.
            let new_end: Vec<f64> = map_output(m, |i| {
                let next = if i + 1 < m {
                    new_start[i + 1]
                } else {
                    f64::NAN
                };
                if next - new_start[i] == max_segment {
                    next
                } else {
                    pair_end[source[i]]
                }
            });
            out.push(new_start);
            out.push(new_end);
        }
        if split_ends && out.len() == 2 {
            let (start, end) = (&out[0], &out[1]);
            let too_short: Vec<bool> =
                map_output(m, |i| end[i] - start[i] < max_segment && !start_end[i]);
            let new_end: Vec<f64> = map_output(m, |i| {
                if i + 1 < m && too_short[i + 1] {
                    (end[i + 1] + start[i]) / 2.0
                } else {
                    end[i]
                }
            });
            let new_start: Vec<f64> = map_output(m, |i| {
                let value = if too_short[i] {
                    if i > 0 { new_end[i - 1] } else { f64::NAN }
                } else {
                    start[i]
                };
                (value / 10.0).round_ties_even() * 10.0
            });
            let new_end = map_output(m, |i| (new_end[i] / 10.0).round_ties_even() * 10.0);
            out = vec![new_start, new_end];
        }
        if km {
            for column in out.iter_mut() {
                column.par_iter_mut().for_each(|value| *value /= 1000.0);
            }
        }
        let length = map_output(m, |i| out[1][i] - out[0][i]);
        out.push(length);
        let source = match &rows {
            Some(rows) => source.into_iter().map(|row| rows[row]).collect(),
            None => source,
        };
        Ok(((source, out), start_end))
    };
    let ((source, out), start_end) = py
        .detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, source.into_iter().map(|row| row as i64).collect()).unbind(),
        out.into_iter()
            .map(|column| PyArray1::from_vec(py, column).unbind())
            .collect(),
        PyArray1::from_vec(py, start_end).unbind(),
    ))
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    (a, b) = (a.unsigned_abs() as i64, b.unsigned_abs() as i64);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

type StretchResult = (i64, Py<PyArray1<i64>>, Vec<Py<PyArray1<f64>>>);

/// `stretch` on its measure columns. `table` holds the start columns, then
/// the end columns, of each measure; `rows` the input rows to use, in order.
/// `segment_size` of `None` uses the greatest common divisor of the lengths
/// in metres, as does a larger size. Returns the GCD, the input row of each
/// output row, then per measure its new start, its new end and its original
/// start (all in metres).
#[pyfunction]
#[pyo3(signature = (table, rows, segment_size, n_threads = 0))]
pub(crate) fn stretch_frame<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    rows: Option<PyReadonlyArray1<'py, i64>>,
    segment_size: Option<f64>,
    n_threads: usize,
) -> PyResult<StretchResult> {
    let columns = arrow_io::import_table(table)?;
    if columns.is_empty() || columns.len() % 2 != 0 {
        return Err(value_error("the table must hold start and end columns"));
    }
    let rows = input_rows(rows)?;
    let n_measures = columns.len() / 2;
    let run = || -> Result<(i64, Columns), String> {
        let measures = metres(&columns, &rows)?;
        let (start, end) = (&measures[0], &measures[n_measures]);
        let divisor = start.iter().zip(end).fold(0, |divisor, (&start, &end)| {
            gcd(divisor, end as i64 - start as i64)
        });
        let length = match segment_size {
            Some(size) if size <= divisor as f64 => size,
            _ => divisor as f64,
        };
        if length <= 0.0 {
            return Err(
                "fixed segment arrays must match and segment_length must be positive".into(),
            );
        }
        let (source, part) = parts(start, end, length);
        let m = source.len();
        let mut out = Vec::with_capacity(3 * n_measures);
        for measure in 0..n_measures {
            let (start, end) = (&measures[measure], &measures[n_measures + measure]);
            let new_start: Vec<f64> = map_output(m, |i| start[source[i]] + part[i] * length);
            let new_end = map_output(m, |i| {
                let last = i + 1 == m || source[i + 1] != source[i];
                if last {
                    end[source[i]]
                } else {
                    new_start[i] + length
                }
            });
            out.push(new_start);
            out.push(new_end);
            out.push(map_output(m, |i| start[source[i]]));
        }
        let source = match &rows {
            Some(rows) => source.into_iter().map(|row| rows[row]).collect(),
            None => source,
        };
        Ok((divisor, (source, out)))
    };
    let (divisor, (source, out)) = py
        .detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(value_error)?;
    Ok((
        divisor,
        PyArray1::from_vec(py, source.into_iter().map(|row| row as i64).collect()).unbind(),
        out.into_iter()
            .map(|column| PyArray1::from_vec(py, column).unbind())
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::gcd;

    #[test]
    fn gcd_is_non_negative_like_numpy() {
        assert_eq!(gcd(0, 0), 0);
        assert_eq!(gcd(0, -40), 40);
        assert_eq!(gcd(60, 40), 20);
    }
}

/// Per-segment reductions of values repeated `counts[row]` times, as pandas'
/// grouped `sum`, `mean`, `min`, `max`, `first`, `last` and `count` would give
/// over the repeated rows. Missing values are NaN. Segment `s` is rows
/// `offsets[s]..offsets[s + 1]`. Sums use pandas' compensated summation, in
/// row order, so they match it exactly.
#[derive(Default)]
struct Reductions {
    sum: Vec<f64>,
    valid: Vec<i64>,
    min: Vec<f64>,
    max: Vec<f64>,
    first: Vec<f64>,
    last: Vec<f64>,
}

fn reduce_repeated(values: &[f64], counts: &[i64], offsets: &[usize]) -> Reductions {
    let segments = offsets.len().saturating_sub(1);
    let one = |segment: usize| {
        let (mut sum, mut compensation, mut valid) = (0.0_f64, 0.0_f64, 0_i64);
        let (mut min, mut max, mut first, mut last) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        for row in offsets[segment]..offsets[segment + 1] {
            let value = values[row];
            if value.is_nan() {
                continue;
            }
            for _ in 0..counts[row] {
                let y = value - compensation;
                let t = sum + y;
                compensation = t - sum - y;
                if compensation.is_nan() {
                    // An infinity: pandas resets the compensation (GH#50367).
                    compensation = 0.0;
                }
                sum = t;
            }
            valid += counts[row];
            if counts[row] > 0 {
                if first.is_nan() {
                    first = value;
                }
                last = value;
                min = if min.is_nan() || value < min {
                    value
                } else {
                    min
                };
                max = if max.is_nan() || value > max {
                    value
                } else {
                    max
                };
            }
        }
        (sum, valid, min, max, first, last)
    };
    let results: Vec<_> = map_output(segments, one);
    let mut out = Reductions::default();
    for (sum, valid, min, max, first, last) in results {
        out.sum.push(sum);
        out.valid.push(valid);
        out.min.push(min);
        out.max.push(max);
        out.first.push(first);
        out.last.push(last);
    }
    out
}

type ReductionsResult = (
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
);

/// `(sum, count, min, max, first, last)` per segment of `values` repeated
/// `counts` times; see `Reductions`.
#[pyfunction]
pub(crate) fn repeated_reductions<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    counts: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
) -> PyResult<ReductionsResult> {
    let values = values.as_slice()?;
    let counts = counts.as_slice()?;
    let offsets: Vec<usize> = offsets
        .as_slice()?
        .iter()
        .map(|&offset| offset as usize)
        .collect();
    if counts.len() != values.len()
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
        || offsets.last().is_some_and(|&end| end > values.len())
    {
        return Err(value_error("counts and offsets must describe the values"));
    }
    let out = py.detach(|| reduce_repeated(values, counts, &offsets));
    Ok((
        PyArray1::from_vec(py, out.sum).unbind(),
        PyArray1::from_vec(py, out.valid).unbind(),
        PyArray1::from_vec(py, out.min).unbind(),
        PyArray1::from_vec(py, out.max).unbind(),
        PyArray1::from_vec(py, out.first).unbind(),
        PyArray1::from_vec(py, out.last).unbind(),
    ))
}
