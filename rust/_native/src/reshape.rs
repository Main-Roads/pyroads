//! `make_segments` and `stretch`: measure arithmetic on whole columns.

use hashbrown::HashMap;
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
fn parts(start: &[f64], end: &[f64], length: f64) -> Result<(Vec<usize>, Vec<f64>), String> {
    let counts: Vec<usize> = start
        .iter()
        .zip(end)
        .map(|(&start, &end)| fixed_segment_count(start, end, length))
        .collect();
    let (source, _) = fill_rows(&counts, |row, sources: &mut [usize]| sources.fill(row))?;
    let (part, _) = fill_rows(&counts, |_, parts: &mut [f64]| {
        for (index, part) in parts.iter_mut().enumerate() {
            *part = index as f64;
        }
    })?;
    Ok((source, part))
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
        let (source, part) = parts(start, end, max_segment)?;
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

type RunBounds = (Py<PyArray1<i64>>, Py<PyArray1<i64>>);

/// Order by identifier and first cell. Overlapping runs need the full grid;
/// otherwise split values only affect adjacency, never row order.
#[pyfunction]
#[pyo3(signature = (table, n_ids, starts, counts, step, n_threads = 0))]
pub(crate) fn segment_runs<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    n_ids: usize,
    starts: PyReadonlyArray1<'py, f64>,
    counts: PyReadonlyArray1<'py, i64>,
    step: i64,
    n_threads: usize,
) -> PyResult<Option<RunBounds>> {
    let keys = arrow_io::import_table(table)?;
    let starts = starts.as_slice()?;
    let counts = counts.as_slice()?;
    if n_ids == 0
        || n_ids > keys.len()
        || step <= 0
        || starts.len() != counts.len()
        || keys.iter().any(|c| c.len() != starts.len())
    {
        return Err(value_error(
            "expected aligned segment keys, starts and counts and a positive step",
        ));
    }
    let run = || -> Result<_, String> {
        let columns: Vec<_> = keys[..n_ids].iter().map(|c| vec![c]).collect();
        let ranks = crate::segment::key_ranks(&columns)?;
        let codes: Vec<_> = ranks.iter().map(|r| (r.parts[0].as_slice(), r.n)).collect();
        let (ids, _) = encode::combine_ranks(&codes, encode::MissingRank::Drop)?;
        drop(ranks);
        let split = keys[n_ids..]
            .par_iter()
            .map(|c| encode::factorize(c, true).map(|mut codes| codes.parts.remove(0)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut order: Vec<usize> = (0..starts.len())
            .filter(|&i| ids[i] != encode::NONE && counts[i] > 0)
            .collect();
        let compare = |&a: &usize, &b: &usize| {
            ids[a]
                .cmp(&ids[b])
                .then_with(|| starts[a].total_cmp(&starts[b]))
        };
        if !order.is_sorted_by(|a, b| !compare(a, b).is_gt()) {
            order.par_sort_unstable_by(compare);
        }
        let mut heads = Vec::new();
        if !order.is_empty() {
            heads.push(0_i64);
        }
        for (i, pair) in order.windows(2).enumerate() {
            let (a, b) = (pair[0], pair[1]);
            if ids[a] == ids[b] {
                let end = starts[a] + counts[a] as f64 * step as f64;
                if starts[b] < end {
                    return Ok(None);
                }
                if starts[b] == end && split.iter().all(|key| key[a] == key[b]) {
                    continue;
                }
            }
            heads.push(i as i64 + 1);
        }
        Ok(Some((order.into_iter().map(|i| i as i64).collect(), heads)))
    };
    let result = py
        .detach(|| with_threads(n_threads, run).and_then(|r| r))
        .map_err(value_error)?;
    Ok(result.map(|(rows, heads)| {
        (
            PyArray1::from_vec(py, rows).unbind(),
            PyArray1::from_vec(py, heads).unbind(),
        )
    }))
}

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
        let (source, part) = parts(start, end, length)?;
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
fn reduce_repeated(
    values: &[f64],
    counts: &[i64],
    offsets: &[usize],
    reducer: &str,
) -> Result<Vec<f64>, String> {
    let segments = offsets.len().saturating_sub(1);
    let rows = |segment: usize| {
        (offsets[segment]..offsets[segment + 1]).filter(|&i| counts[i] > 0 && !values[i].is_nan())
    };
    Ok(match reducer {
        "sum" => map_output(segments, |segment| {
            let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);
            for row in rows(segment) {
                for _ in 0..counts[row] {
                    let y = values[row] - compensation;
                    let t = sum + y;
                    compensation = t - sum - y;
                    if compensation.is_nan() {
                        // An infinity: pandas resets the compensation (GH#50367).
                        compensation = 0.0;
                    }
                    sum = t;
                }
            }
            sum
        }),
        "first" => map_output(segments, |s| rows(s).next().map_or(f64::NAN, |i| values[i])),
        "last" => map_output(segments, |s| {
            rows(s).next_back().map_or(f64::NAN, |i| values[i])
        }),
        "min" => map_output(segments, |s| {
            rows(s)
                .map(|i| values[i])
                .reduce(|a, b| if b < a { b } else { a })
                .unwrap_or(f64::NAN)
        }),
        "max" => map_output(segments, |s| {
            rows(s)
                .map(|i| values[i])
                .reduce(|a, b| if b > a { b } else { a })
                .unwrap_or(f64::NAN)
        }),
        _ => return Err(format!("unknown repeated reducer: {reducer}")),
    })
}

#[test]
fn extrema_skip_virtual_cells() {
    let result = reduce_repeated(&[f64::NAN, 5.0, 4.0], &[1, i64::MAX, 2], &[0, 3], "max").unwrap();
    assert_eq!(result, [5.0]);
}

#[pyfunction]
#[pyo3(signature = (values, counts, offsets, reducers, n_threads = 0))]
pub(crate) fn repeated_reductions<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    counts: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
    reducers: Vec<String>,
    n_threads: usize,
) -> PyResult<Vec<Py<PyArray1<f64>>>> {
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
    let out = py
        .detach(|| {
            with_threads(n_threads, || {
                reducers
                    .iter()
                    .map(|reducer| reduce_repeated(values, counts, &offsets, reducer))
                    .collect::<Result<Vec<_>, _>>()
            })
        })
        .map_err(value_error)?
        .map_err(value_error)?;
    Ok(out
        .into_iter()
        .map(|values| PyArray1::from_vec(py, values).unbind())
        .collect())
}

/// One side of an interval merge: grid cells of each row, keyed for matching.
struct Side {
    key: Vec<u32>,
    start: Vec<i64>,
    /// `secondary start - start` (0 without a secondary measure).
    offset: Vec<i64>,
    cells: Vec<i64>,
    rows: Vec<usize>,
}

impl Side {
    fn new(
        codes: Vec<u32>,
        columns: &[arrow_io::Column],
        rows: Option<Vec<usize>>,
        step: i64,
        with_secondary: bool,
    ) -> Result<Self, String> {
        let start = encode::as_f64(&columns[0])?;
        let end = encode::as_f64(&columns[1])?;
        let secondary = if with_secondary {
            Some(encode::as_f64(&columns[2])?)
        } else {
            None
        };
        let rows = rows.unwrap_or_else(|| (0..start.len()).collect());
        let mut side = Side {
            key: Vec::with_capacity(rows.len()),
            start: Vec::with_capacity(rows.len()),
            offset: Vec::with_capacity(rows.len()),
            cells: Vec::with_capacity(rows.len()),
            rows: Vec::with_capacity(rows.len()),
        };
        for &row in &rows {
            let count = fixed_segment_count(start[row], end[row], step as f64) as i64;
            if codes[row] == encode::NONE || count == 0 {
                continue;
            }
            side.key.push(codes[row]);
            side.start.push(start[row] as i64);
            side.offset.push(
                secondary
                    .as_ref()
                    .map_or(0, |values| values[row] as i64 - start[row] as i64),
            );
            side.cells.push(count);
            side.rows.push(row);
        }
        Ok(side)
    }
}

#[derive(Default)]
struct Pieces {
    left: Vec<i64>,
    right: Vec<i64>,
    first_cell: Vec<i64>,
    cells: Vec<i64>,
}

/// Pieces of each left row where the set of right rows sharing its grid cells
/// is constant: one entry per matching right row (in right row order), or
/// one with right row -1 where none matches. With no right split keys only
/// the first matching row can survive the grid's deduplication.
fn interval_pieces_run(left: &Side, right: &Side, step: i64, first_only: bool) -> (Pieces, bool) {
    // Overlapping left rows interleave in the grid sort. Reject them before
    // allocating the right-hand index or constructing any pieces.
    let mut order: Vec<usize> = (0..left.rows.len()).collect();
    let sort_start = |index: usize| left.start[index] + left.offset[index];
    order.sort_unstable_by_key(|&index| (left.key[index], sort_start(index)));
    if order.windows(2).any(|pair| {
        left.key[pair[0]] == left.key[pair[1]]
            && sort_start(pair[1]) < sort_start(pair[0]) + left.cells[pair[0]] * step
    }) {
        return (Pieces::default(), true);
    }
    drop(order);
    // Right rows that can share cells: same key, same residue of the start
    // modulo the step and the same secondary offset, sorted by start.
    let mut classes: HashMap<(u32, i64, i64), Vec<usize>> = HashMap::new();
    for index in 0..right.rows.len() {
        let class = (
            right.key[index],
            right.start[index].rem_euclid(step),
            right.offset[index],
        );
        classes.entry(class).or_default().push(index);
    }
    let mut prefix_end: HashMap<(u32, i64, i64), Vec<i64>> = HashMap::new();
    for (class, members) in classes.iter_mut() {
        members.sort_by_key(|&index| (right.start[index], index));
        let mut furthest = i64::MIN;
        prefix_end.insert(
            *class,
            members
                .iter()
                .map(|&index| {
                    furthest = furthest.max(right.start[index] + right.cells[index] * step);
                    furthest
                })
                .collect(),
        );
    }
    let piece_of = |index: usize| -> Pieces {
        let mut out = Pieces::default();
        let (start, cells) = (left.start[index], left.cells[index]);
        let end = start + cells * step;
        let class = (left.key[index], start.rem_euclid(step), left.offset[index]);
        let mut matches: Vec<(i64, i64, usize)> = Vec::new();
        if let (Some(members), Some(furthest)) = (classes.get(&class), prefix_end.get(&class)) {
            let first = furthest.partition_point(|&reach| reach <= start);
            let last = members.partition_point(|&member| right.start[member] < end);
            for &member in &members[first..last.max(first)] {
                let member_end = right.start[member] + right.cells[member] * step;
                if member_end > start {
                    let from = (right.start[member].max(start) - start) / step;
                    let to = (member_end.min(end) - start) / step;
                    matches.push((from, to, right.rows[member]));
                }
            }
        }
        let mut emit = |from: i64, to: i64, row: i64| {
            if from < to {
                if first_only && out.right.last() == Some(&row) {
                    *out.cells.last_mut().unwrap() += to - from;
                    return;
                }
                out.left.push(left.rows[index] as i64);
                out.right.push(row);
                out.first_cell.push(from);
                out.cells.push(to - from);
            }
        };
        let mut cursor = 0;
        if matches.windows(2).all(|pair| pair[0].1 <= pair[1].0) {
            for (from, to, row) in matches {
                emit(cursor, from, -1);
                emit(from, to, row as i64);
                cursor = to;
            }
        } else {
            // Emit only active matches, in original right-row order.
            let mut events = Vec::with_capacity(2 * matches.len());
            for (from, to, row) in matches {
                events.push((from, true, row));
                events.push((to, false, row));
            }
            events.sort_unstable();
            let mut active = std::collections::BTreeSet::<usize>::new();
            for (at, entering, row) in events {
                if cursor < at {
                    if first_only {
                        emit(cursor, at, active.first().map_or(-1, |&row| row as i64));
                    } else if active.is_empty() {
                        emit(cursor, at, -1);
                    } else {
                        for &row in &active {
                            emit(cursor, at, row as i64);
                        }
                    }
                    cursor = at;
                }
                if entering {
                    active.insert(row);
                } else {
                    active.remove(&row);
                }
            }
        }
        emit(cursor, cells, -1);
        out
    };
    let mut pieces = Pieces::default();
    for start in (0..left.rows.len()).step_by(16384) {
        let count = (left.rows.len() - start).min(16384);
        for part in map_output(count, |i| piece_of(start + i)) {
            pieces.left.extend(part.left);
            pieces.right.extend(part.right);
            pieces.first_cell.extend(part.first_cell);
            pieces.cells.extend(part.cells);
        }
    }
    (pieces, false)
}

#[test]
fn interval_events_keep_right_row_precedence_and_gaps() {
    let side = |start: Vec<i64>, cells| Side {
        rows: (0..start.len()).collect(),
        key: vec![0; start.len()],
        offset: vec![0; start.len()],
        start,
        cells,
    };
    let left = side(vec![0], vec![8]);
    let right = side(vec![3, 1, 5], vec![2, 4, 1]);
    let (pieces, overlap) = interval_pieces_run(&left, &right, 1, false);
    assert!(!overlap);
    assert_eq!(pieces.right, [-1, 1, 0, 1, 2, -1]);
    assert_eq!(pieces.first_cell, [0, 1, 3, 3, 5, 6]);
    assert_eq!(pieces.cells, [1, 2, 2, 2, 1, 2]);
    assert!(interval_pieces_run(&right, &left, 1, false).1);
    let (first, _) = interval_pieces_run(&left, &right, 1, true);
    assert_eq!(first.right, [-1, 1, 0, 2, -1]);
    assert_eq!(first.cells, [1, 2, 2, 1, 2]);
}

#[test]
fn nested_matches_do_not_expand_the_first_winner() {
    let side = |n: usize| Side {
        rows: (0..n).collect(),
        key: vec![0; n],
        offset: vec![0; n],
        start: (0..n as i64).collect(),
        cells: (0..n as i64).map(|i| 20000 - 2 * i).collect(),
    };
    let (pieces, _) = interval_pieces_run(&side(1), &side(10000), 1, true);
    assert_eq!(pieces.right, [0]);
    assert_eq!(pieces.cells, [20000]);
}

type PiecesResult = (
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    bool,
);

/// The grid-cell overlay of `interval_merge` without making the cells. Each
/// table holds the keys, then the start and end in metres, then (with
/// `with_secondary`) the secondary start in metres; `*_rows` are the rows to
/// use. Returns per piece the left row, the right row (-1 for none), the
/// first cell within the left row and the number of cells, and whether any
/// left rows overlap within a key.
#[pyfunction]
#[pyo3(signature = (left, right, n_keys, step, with_secondary, left_rows, right_rows, n_threads = 0, first_only = false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn interval_pieces<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    n_keys: usize,
    step: i64,
    with_secondary: bool,
    left_rows: Option<PyReadonlyArray1<'py, i64>>,
    right_rows: Option<PyReadonlyArray1<'py, i64>>,
    n_threads: usize,
    first_only: bool,
) -> PyResult<PiecesResult> {
    let left = arrow_io::import_table(left)?;
    let right = arrow_io::import_table(right)?;
    let width = n_keys + 2 + with_secondary as usize;
    if left.len() != width || right.len() != width || step <= 0 {
        return Err(value_error(
            "each table must hold the keys, then the measures; the step must be positive",
        ));
    }
    let (left_rows, right_rows) = (input_rows(left_rows)?, input_rows(right_rows)?);
    let run = || -> Result<(Pieces, bool), String> {
        let keys: Vec<Vec<&arrow_io::Column>> = (0..n_keys)
            .map(|key| vec![&left[key], &right[key]])
            .collect();
        let ranks = crate::segment::key_ranks(&keys)?;
        let (left_codes, right_codes) = if n_keys == 0 {
            (vec![0; left[0].len()], vec![0; right[0].len()])
        } else {
            let stacked: Vec<Vec<u32>> = ranks.iter().map(|ranks| ranks.parts.concat()).collect();
            let codes: Vec<(&[u32], u32)> = stacked
                .iter()
                .zip(&ranks)
                .map(|(codes, ranks)| (codes.as_slice(), ranks.n))
                .collect();
            let (mut all, _) = encode::combine_ranks(&codes, encode::MissingRank::Drop)?;
            let right_codes = all.split_off(left[0].len());
            (all, right_codes)
        };
        let left = Side::new(left_codes, &left[n_keys..], left_rows, step, with_secondary)?;
        let right = Side::new(
            right_codes,
            &right[n_keys..],
            right_rows,
            step,
            with_secondary,
        )?;
        Ok(interval_pieces_run(&left, &right, step, first_only))
    };
    let (pieces, overlap) = py
        .detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, pieces.left).unbind(),
        PyArray1::from_vec(py, pieces.right).unbind(),
        PyArray1::from_vec(py, pieces.first_cell).unbind(),
        PyArray1::from_vec(py, pieces.cells).unbind(),
        overlap,
    ))
}
