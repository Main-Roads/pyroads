//! Segmenter operations as single native calls on Arrow tables: checks, key
//! encoding, event ordering and the sweep run per group in parallel, and the
//! caller gets measures and row positions back.

use numpy::PyArray1;
use pyo3::prelude::*;

use crate::arrow_io::{self, Column};
use crate::checks::{self, Buckets};
use crate::encode::{self, MissingRank, Ranks};
use crate::{
    CrossSectionEvent, CrossSectionRows, OverlayRows, PARALLEL_MIN_ITEMS, collect_indexed,
    cross_sections_group, with_threads,
};

/// A failed check: `(part, measure, check, row)`. `measure` is 0 for the
/// SLK pair, 1 for the true pair (both [`checks::linear_index_failure`]
/// codes) and 2 for the ordered-and-disjoint check on the true pair, whose
/// `row` is the first row of the failing group.
pub(crate) type Failure = (u8, u8, u8, i64);

pub(crate) fn value_error(error: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(error.to_string())
}

/// Sorted codes for key columns that are split over several parts (frames).
pub(crate) fn key_ranks(keys: &[Vec<&Column>]) -> Result<Vec<Ranks>, String> {
    use rayon::prelude::*;
    let rank = |parts: &Vec<&Column>| {
        encode::sorted_codes(parts, true)?
            .ok_or_else(|| "a key column holds text in one frame and numbers in another".into())
    };
    // Cheap category lookups do not warrant retaining a full row buffer
    // in each worker's allocator across repeated calls.
    if keys.len() <= 1
        || keys[0].iter().map(|part| part.len()).sum::<usize>() < PARALLEL_MIN_ITEMS
        || keys
            .iter()
            .flatten()
            .all(|part| matches!(part.data_type, arrow_schema::DataType::Dictionary(..)))
    {
        keys.iter().map(rank).collect()
    } else {
        keys.par_iter().map(rank).collect()
    }
}

struct Measures<'a> {
    slk_from: std::borrow::Cow<'a, [f64]>,
    slk_to: std::borrow::Cow<'a, [f64]>,
    true_from: std::borrow::Cow<'a, [f64]>,
    true_to: std::borrow::Cow<'a, [f64]>,
}

impl<'a> Measures<'a> {
    fn new(columns: &'a [Column]) -> Result<Self, String> {
        Ok(Measures {
            slk_from: encode::as_f64(&columns[0])?,
            slk_to: encode::as_f64(&columns[1])?,
            true_from: encode::as_f64(&columns[2])?,
            true_to: encode::as_f64(&columns[3])?,
        })
    }

    fn linear_failure(&self, part: u8, check_slk: bool) -> Option<Failure> {
        if check_slk && let Some(check) = checks::linear_index_failure(&self.slk_from, &self.slk_to)
        {
            return Some((part, 0, check, -1));
        }
        checks::linear_index_failure(&self.true_from, &self.true_to)
            .map(|check| (part, 1, check, -1))
    }

    fn ordered_failure(&self, part: u8, codes: &[u32], n_groups: usize) -> Option<Failure> {
        let buckets = Buckets::new(codes, n_groups);
        checks::ordered_disjoint_failure(&buckets, &self.true_from, &self.true_to)
            .map(|(check, row)| (part, 2, check, row as i64))
    }
}

fn parallel_groups(groups: usize, rows: usize) -> bool {
    groups > 1 && rows >= PARALLEL_MIN_ITEMS
}

/// Bound intermediate output by input rows rather than the number of groups.
/// Never split a group: its sweep must retain the full event history.
fn batches(buckets: &Buckets) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == buckets.len() {
            return None;
        }
        let limit = buckets.offsets[start] + 65_536;
        let end = start
            + buckets.offsets[start + 1..]
                .partition_point(|&offset| offset <= limit)
                .max(1);
        let batch = start..end;
        start = end;
        Some(batch)
    })
}

// ---------------------------------------------------------------------------
// cross_sections

struct CrossSectionOutput {
    section: Vec<i64>,
    true_from: Vec<f64>,
    true_to: Vec<f64>,
    slk_from: Vec<f64>,
    slk_to: Vec<f64>,
    overlap: Vec<f64>,
    rows: Vec<i64>,
}

/// Sweep the rows of one group: two events per row, ordered by true measure,
/// ends before starts, starts by ascending and ends by descending path, then
/// by row. Sources are numbered by their start events; the returned rows
/// hold row positions in `source`.
fn cross_section_group(
    rows: &[usize],
    measures: &Measures,
    ascending: &[u32],
    descending: &[u32],
    normalised: bool,
) -> Result<(CrossSectionRows, i64), String> {
    let m = rows.len();
    let row = |event: usize| rows[event % m];
    let mut order: Vec<usize> = (0..crate::output_length::<usize>(m, 2)?).collect();
    let measure = |event: usize| {
        if event < m {
            measures.true_from[row(event)]
        } else {
            measures.true_to[row(event)]
        }
    };
    // (is_start, path key): ends sort first, by descending path.
    let tie = |event: usize| {
        if event < m {
            (1_u8, ascending[row(event)])
        } else {
            (0_u8, descending[row(event)])
        }
    };
    order.sort_unstable_by(|&a, &b| {
        measure(a)
            .total_cmp(&measure(b))
            .then(tie(a).cmp(&tie(b)))
            .then(a.cmp(&b))
    });
    let mut source_of = vec![0; m];
    let mut source_rows = Vec::with_capacity(m);
    for &event in &order {
        if event < m {
            source_of[event] = source_rows.len();
            source_rows.push(row(event) as i64);
        }
    }
    let slk = |event: usize| {
        if event < m {
            measures.slk_from[row(event)]
        } else {
            measures.slk_to[row(event)]
        }
    };
    let paths: Vec<_> = source_rows.iter().map(|&i| ascending[i as usize]).collect();
    let events = order.into_iter().map(|event| CrossSectionEvent {
        measure_true: measure(event),
        measure_slk: slk(event),
        start: event < m,
        source: source_of[event % m],
    });
    let mut out = CrossSectionRows {
        normalised,
        ..Default::default()
    };
    let sections = cross_sections_group(events, &paths, &mut out);
    for value in out.source.iter_mut() {
        *value = source_rows[*value as usize];
    }
    Ok((out, sections))
}

fn run_cross_sections(
    columns: &[Column],
    n_group: usize,
    n_cross: usize,
    normalised: bool,
) -> Result<Result<CrossSectionOutput, Failure>, String> {
    let n_keys = n_group + n_cross;
    let measures = Measures::new(&columns[n_keys..])?;
    if let Some(failure) = measures.linear_failure(0, true) {
        return Ok(Err(failure));
    }
    let keys: Vec<Vec<&Column>> = columns[..n_keys]
        .iter()
        .map(|column| vec![column])
        .collect();
    let ranks = key_ranks(&keys)?;
    let codes: Vec<(&[u32], u32)> = ranks
        .iter()
        .map(|ranks| (ranks.parts[0].as_slice(), ranks.n))
        .collect();
    let (all, n_all) = encode::combine_ranks(&codes, MissingRank::Drop)?;
    if let Some(failure) = measures.ordered_failure(0, &all, n_all as usize) {
        return Ok(Err(failure));
    }
    drop(all);
    let rows = measures.true_from.len();
    let (groups, n_groups) = encode::combine_ranks(&codes[..n_group], MissingRank::Drop)?;
    let (ascending, descending) = if n_cross == 0 {
        (vec![0; rows], vec![0; rows])
    } else {
        (
            encode::combine_ranks(&codes[n_group..], MissingRank::Last)?.0,
            encode::combine_ranks(&codes[n_group..], MissingRank::LastDescending)?.0,
        )
    };
    drop(ranks);
    let buckets = Buckets::new(&groups, n_groups as usize);
    drop(groups);
    let total = buckets.rows.len();
    if buckets.len() == 1 {
        let (rows, _) = cross_section_group(
            &buckets.rows,
            &measures,
            &ascending,
            &descending,
            normalised,
        )?;
        return Ok(Ok(CrossSectionOutput {
            section: rows.section,
            true_from: rows.true_from,
            true_to: rows.true_to,
            slk_from: rows.slk_from,
            slk_to: rows.slk_to,
            overlap: rows.overlap,
            rows: rows.source,
        }));
    }
    let measures_capacity = if normalised { buckets.len() } else { total };
    let mut output = CrossSectionOutput {
        section: Vec::with_capacity(total),
        true_from: Vec::with_capacity(measures_capacity),
        true_to: Vec::with_capacity(measures_capacity),
        slk_from: Vec::with_capacity(measures_capacity),
        slk_to: Vec::with_capacity(measures_capacity),
        overlap: Vec::with_capacity(total),
        rows: Vec::with_capacity(total),
    };
    let mut section_offset = 0;
    for batch in batches(&buckets) {
        let results = collect_indexed(batch.len(), parallel_groups(batch.len(), rows), |i| {
            cross_section_group(
                buckets.group(batch.start + i),
                &measures,
                &ascending,
                &descending,
                normalised,
            )
        });
        for result in results {
            let (rows, sections) = result?;
            output.section.extend(
                rows.section
                    .into_iter()
                    .map(|section| section + section_offset),
            );
            output.true_from.extend(rows.true_from);
            output.true_to.extend(rows.true_to);
            output.slk_from.extend(rows.slk_from);
            output.slk_to.extend(rows.slk_to);
            output.overlap.extend(rows.overlap);
            output.rows.extend(rows.source);
            section_offset += sections;
        }
    }
    Ok(Ok(output))
}

type CrossSectionsResult = (
    Option<Failure>,
    Py<PyArray1<i64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
);

/// `cross_sections` in one call. `table` holds the group keys, the
/// cross-section keys, then SLK from/to and true from/to. Returns the first
/// failed check, or `None` and the result columns
/// `(section, true_from, true_to, slk_from, slk_to, overlap, row)`, where
/// `row` is the input row each output row describes.
#[pyfunction]
#[pyo3(signature = (table, n_group, n_cross, n_threads = 0, normalised = false))]
pub(crate) fn cross_sections_frame<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    n_group: usize,
    n_cross: usize,
    n_threads: usize,
    normalised: bool,
) -> PyResult<CrossSectionsResult> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() != n_group + n_cross + 4 {
        return Err(value_error(
            "the table must hold the keys, then SLK and true from/to",
        ));
    }
    let outcome = py
        .detach(|| {
            with_threads(n_threads, || {
                run_cross_sections(&columns, n_group, n_cross, normalised)
            })
            .and_then(|result| result)
        })
        .map_err(value_error)?;
    let (failure, output) = match outcome {
        Ok(output) => (None, output),
        Err(failure) => (
            Some(failure),
            CrossSectionOutput {
                section: Vec::new(),
                true_from: Vec::new(),
                true_to: Vec::new(),
                slk_from: Vec::new(),
                slk_to: Vec::new(),
                overlap: Vec::new(),
                rows: Vec::new(),
            },
        ),
    };
    Ok((
        failure,
        PyArray1::from_vec(py, output.section).unbind(),
        PyArray1::from_vec(py, output.true_from).unbind(),
        PyArray1::from_vec(py, output.true_to).unbind(),
        PyArray1::from_vec(py, output.slk_from).unbind(),
        PyArray1::from_vec(py, output.slk_to).unbind(),
        PyArray1::from_vec(py, output.overlap).unbind(),
        PyArray1::from_vec(py, output.rows).unbind(),
    ))
}

// ---------------------------------------------------------------------------
// split_rows_by_segmentation

/// Sweep the rows of both segmentations in one group. `rows` are positions in
/// the two tables stacked (the first `n_first` belong to the first). Events
/// are ordered by true measure, then row position, then type; at the same
/// position the first segmentation's start comes first and its end last.
fn overlay_group(
    rows: &[usize],
    n_first: usize,
    measures: [&Measures; 2],
    output: &mut OverlayRows,
) {
    // Buckets preserve input order. Validation makes the alternating start
    // and end events on each side an already sorted stream.
    let split = rows.partition_point(|&row| row < n_first);
    let sides = [&rows[..split], &rows[split..]];
    let endpoint = |part: usize, event: usize| {
        let position = sides[part][event / 2] - if part == 0 { 0 } else { n_first };
        let m = measures[part];
        if event.is_multiple_of(2) {
            (
                m.true_from[position],
                (position, 0, part),
                m.slk_from[position],
                position as i64,
            )
        } else {
            (
                m.true_to[position],
                (position, 1, 1 - part),
                m.slk_to[position],
                -1,
            )
        }
    };
    let mut cursor = [0, 0];
    let events = (0..2 * rows.len()).map(|_| {
        let part = if cursor[0] == 2 * sides[0].len() {
            1
        } else if cursor[1] == 2 * sides[1].len() {
            0
        } else {
            let a = endpoint(0, cursor[0]);
            let b = endpoint(1, cursor[1]);
            usize::from(a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).is_gt())
        };
        let (measure, _, slk, position) = endpoint(part, cursor[part]);
        cursor[part] += 1;
        (measure, slk, part, position)
    });
    output.sweep(events);
}

struct OverlayOutput {
    rows: OverlayRows,
    /// For each output row, a stacked row position holding its key values.
    key_row: Vec<i64>,
}

fn run_overlay(
    first: &[Column],
    second: &[Column],
    n_keys: usize,
    relax_slk_checks: bool,
) -> Result<Result<OverlayOutput, Failure>, String> {
    let measures = [
        Measures::new(&first[n_keys..])?,
        Measures::new(&second[n_keys..])?,
    ];
    let keys: Vec<Vec<&Column>> = (0..n_keys)
        .map(|key| vec![&first[key], &second[key]])
        .collect();
    let ranks: Vec<_> = key_ranks(&keys)?
        .into_iter()
        .map(|rank| (rank.parts.concat(), rank.n))
        .collect();
    let n_first = measures[0].true_from.len();
    let codes: Vec<(&[u32], u32)> = ranks
        .iter()
        .map(|(codes, n)| (codes.as_slice(), *n))
        .collect();
    let (groups, n_groups) = encode::combine_ranks(&codes, MissingRank::Drop)?;
    drop(ranks);
    for (part, measures) in measures.iter().enumerate() {
        let part_codes = if part == 0 {
            &groups[..n_first]
        } else {
            &groups[n_first..]
        };
        if let Some(failure) = measures.linear_failure(part as u8, part == 0 || !relax_slk_checks) {
            return Ok(Err(failure));
        }
        if let Some(failure) = measures.ordered_failure(part as u8, part_codes, n_groups as usize) {
            return Ok(Err(failure));
        }
    }
    let buckets = Buckets::new(&groups, n_groups as usize);
    drop(groups);
    let total = buckets.rows.len();
    // A gap in either input can introduce an extra boundary. Reserve for
    // distinct endpoints on each side, without doubling all seven columns
    // when the output just exceeds the number of input rows.
    let mut capacity = total;
    for group in 0..buckets.len() {
        let rows = buckets.group(group);
        let split = rows.partition_point(|&row| row < n_first);
        for (side, offset, m) in [
            (&rows[..split], 0, &measures[0]),
            (&rows[split..], n_first, &measures[1]),
        ] {
            capacity += side
                .windows(2)
                .filter(|pair| m.true_to[pair[0] - offset] != m.true_from[pair[1] - offset])
                .count();
        }
        capacity += usize::from(split > 0 && split < rows.len());
    }
    crate::output_length::<f64>(capacity, 1)?;
    let mut output = OverlayOutput {
        rows: OverlayRows {
            true_from: Vec::with_capacity(capacity),
            true_to: Vec::with_capacity(capacity),
            slk_from: Vec::with_capacity(capacity),
            slk_to: Vec::with_capacity(capacity),
            original_index: Vec::with_capacity(capacity),
            additional_index: Vec::with_capacity(capacity),
        },
        key_row: Vec::with_capacity(capacity),
    };
    for group in 0..buckets.len() {
        let rows = buckets.group(group);
        overlay_group(
            rows,
            n_first,
            [&measures[0], &measures[1]],
            &mut output.rows,
        );
        output.key_row.resize(
            output.rows.true_from.len(),
            rows.first().copied().unwrap_or(0) as i64,
        );
    }
    Ok(Ok(output))
}

type OverlayResult = (
    Option<Failure>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
);

/// `split_rows_by_segmentation` in one call. Each table holds the keys, then
/// SLK from/to and true from/to. Returns the first failed check (part 0 or
/// 1), or `None` and `(true_from, true_to, slk_from, slk_to, original,
/// additional, key_row)`: row positions in each table (NaN for none), and a
/// stacked row position (first table, then second) with the row's keys.
#[pyfunction]
#[pyo3(signature = (first, second, n_keys, relax_slk_checks, n_threads = 0))]
pub(crate) fn overlay_frames<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    n_keys: usize,
    relax_slk_checks: bool,
    n_threads: usize,
) -> PyResult<OverlayResult> {
    let first = arrow_io::import_table(first)?;
    let second = arrow_io::import_table(second)?;
    if first.len() != n_keys + 4 || second.len() != n_keys + 4 {
        return Err(value_error(
            "each table must hold the keys, then SLK and true from/to",
        ));
    }
    let outcome = py
        .detach(|| {
            with_threads(n_threads, || {
                run_overlay(&first, &second, n_keys, relax_slk_checks)
            })
            .and_then(|result| result)
        })
        .map_err(value_error)?;
    let (failure, output) = match outcome {
        Ok(output) => (None, output),
        Err(failure) => (
            Some(failure),
            OverlayOutput {
                rows: OverlayRows::default(),
                key_row: Vec::new(),
            },
        ),
    };
    let rows = output.rows;
    Ok((
        failure,
        PyArray1::from_vec(py, rows.true_from).unbind(),
        PyArray1::from_vec(py, rows.true_to).unbind(),
        PyArray1::from_vec(py, rows.slk_from).unbind(),
        PyArray1::from_vec(py, rows.slk_to).unbind(),
        PyArray1::from_vec(py, rows.original_index).unbind(),
        PyArray1::from_vec(py, rows.additional_index).unbind(),
        PyArray1::from_vec(py, output.key_row).unbind(),
    ))
}

// ---------------------------------------------------------------------------
// checks

/// The public segmentation checks. `table` holds `n_keys` key columns, then
/// a from and a to column. `mode` 0 gives the `check_linear_index` failure
/// as `(code, -1)`; 1 the first `check_linear_index_is_ordered_and_disjoint`
/// failure as `(check, first row of the group)`; 2 the first row that starts
/// before the previous row of its group ends (or before 0) as `(0, row)`.
#[pyfunction]
#[pyo3(signature = (table, n_keys, mode, n_threads = 0))]
pub(crate) fn check_measure<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    n_keys: usize,
    mode: u8,
    n_threads: usize,
) -> PyResult<Option<(u8, i64)>> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() != n_keys + 2 {
        return Err(value_error(
            "the table must hold the keys, then from and to",
        ));
    }
    let run = || -> Result<Option<(u8, i64)>, String> {
        let from = encode::as_f64(&columns[n_keys])?;
        let to = encode::as_f64(&columns[n_keys + 1])?;
        if mode == 0 {
            return Ok(checks::linear_index_failure(&from, &to).map(|code| (code, -1)));
        }
        let keys: Vec<Vec<&Column>> = columns[..n_keys]
            .iter()
            .map(|column| vec![column])
            .collect();
        let ranks = key_ranks(&keys)?;
        let codes: Vec<(&[u32], u32)> = ranks
            .iter()
            .map(|ranks| (ranks.parts[0].as_slice(), ranks.n))
            .collect();
        let (groups, n_groups) = if codes.is_empty() {
            (vec![0; from.len()], 1)
        } else {
            encode::combine_ranks(&codes, MissingRank::Drop)?
        };
        let buckets = Buckets::new(&groups, n_groups as usize);
        let failure = if mode == 1 {
            checks::ordered_disjoint_failure(&buckets, &from, &to)
        } else {
            checks::overlapping_row(&buckets, &from, &to).map(|row| (0, row))
        };
        Ok(failure.map(|(check, row)| (check, row as i64)))
    };
    py.detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(value_error)
}

// ---------------------------------------------------------------------------
// segment ids by discontinuity

/// Compare measures with NaN after every number, as `sort_values` does.
fn nan_last(left: f64, right: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (left.is_nan(), right.is_nan()) {
        (false, false) => left.partial_cmp(&right).unwrap_or(Ordering::Equal),
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
    }
}

/// Rows sorted for segmenting, with their segment ids.
struct SortedSegments {
    /// Segment ids in sorted row order.
    ids: Vec<u64>,
    /// Sorted row order; empty when the rows were already sorted.
    order: Vec<usize>,
    /// Rows with a missing key, by input row.
    missing: Vec<bool>,
}

impl SortedSegments {
    fn row(&self, position: usize) -> usize {
        if self.order.is_empty() {
            position
        } else {
            self.order[position]
        }
    }
}

fn sorted_segments(
    columns: &[Column],
    n_keys: usize,
    with_true: bool,
) -> Result<SortedSegments, String> {
    let slk_from = encode::as_f64(&columns[n_keys])?;
    let slk_to = encode::as_f64(&columns[n_keys + 1])?;
    let true_measures = if with_true {
        Some((
            encode::as_f64(&columns[n_keys + 2])?,
            encode::as_f64(&columns[n_keys + 3])?,
        ))
    } else {
        None
    };
    let measure: &[f64] = match &true_measures {
        Some((from, _)) => from,
        None => &slk_from,
    };
    let rows = measure.len();
    let keys: Vec<Vec<&Column>> = columns[..n_keys]
        .iter()
        .map(|column| vec![column])
        .collect();
    let ranks = key_ranks(&keys)?;
    let mut missing = vec![false; rows];
    for ranks in &ranks {
        for (missing, &code) in missing.iter_mut().zip(&ranks.parts[0]) {
            *missing |= code == encode::NONE;
        }
    }
    let codes: Vec<(&[u32], u32)> = ranks
        .iter()
        .map(|ranks| (ranks.parts[0].as_slice(), ranks.n))
        .collect();
    let (key, n_keys_seen) = if codes.is_empty() {
        (vec![0; rows], 1)
    } else {
        encode::combine_ranks(&codes, MissingRank::Last)?
    };
    drop(ranks);
    let in_order = |a: usize, b: usize| {
        key[a] < key[b] || (key[a] == key[b] && nan_last(measure[a], measure[b]).is_le())
    };
    let sorted = (1..rows).all(|row| in_order(row - 1, row));
    let order: Vec<usize> = if sorted {
        Vec::new()
    } else {
        let mut buckets = Buckets::new(&key, n_keys_seen as usize);
        let mut groups: Vec<&mut [usize]> = Vec::with_capacity(buckets.len());
        let mut rest = buckets.rows.as_mut_slice();
        for window in buckets.offsets.windows(2) {
            let (head, tail) = rest.split_at_mut(window[1] - window[0]);
            groups.push(head);
            rest = tail;
        }
        let sort = |rows: &mut [usize]| rows.sort_by(|&a, &b| nan_last(measure[a], measure[b]));
        if rows >= PARALLEL_MIN_ITEMS {
            use rayon::prelude::*;
            groups.into_par_iter().for_each(sort);
        } else {
            groups.into_iter().for_each(sort);
        }
        buckets.rows
    };
    let at = |position: usize| if sorted { position } else { order[position] };
    let rounded = crate::rounded_thousand;
    let mut ids = Vec::with_capacity(rows);
    let mut id = 0_u64;
    for position in 0..rows {
        let row = at(position);
        if position > 0 {
            let previous = at(position - 1);
            let new_segment = key[row] != key[previous]
                || missing[row]
                || missing[previous]
                || rounded(slk_to[previous]) != rounded(slk_from[row])
                || true_measures
                    .as_ref()
                    .is_some_and(|(from, to)| rounded(to[previous]) != rounded(from[row]));
            id += new_segment as u64;
        }
        ids.push(id);
    }
    Ok(SortedSegments {
        ids,
        order,
        missing,
    })
}

type SegmentIdsResult = (Py<PyArray1<u64>>, Py<PyArray1<i64>>);

/// `segment_by_categories_and_slk[_true]_discontinuities` in one call.
/// `table` holds the keys, then SLK from/to, then (with `with_true`) true
/// from/to. Rows are sorted by the keys (missing last, in sorted value
/// order) and then by the true (or SLK) start, NaN last. Returns the segment
/// ids in that order and the order itself, empty if the rows were sorted.
#[pyfunction]
#[pyo3(signature = (table, n_keys, with_true, n_threads = 0))]
pub(crate) fn segment_ids_frame<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    n_keys: usize,
    with_true: bool,
    n_threads: usize,
) -> PyResult<SegmentIdsResult> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() != n_keys + if with_true { 4 } else { 2 } {
        return Err(value_error(
            "the table must hold the keys, then the measures",
        ));
    }
    let result = py
        .detach(|| {
            with_threads(n_threads, || sorted_segments(&columns, n_keys, with_true))
                .and_then(|result| result)
        })
        .map_err(value_error)?;
    let order = result.order.into_iter().map(|row| row as i64).collect();
    Ok((
        PyArray1::from_vec(py, result.ids).unbind(),
        PyArray1::from_vec(py, order).unbind(),
    ))
}

// ---------------------------------------------------------------------------
// split_rows_by_category_to_max_segment_length

/// `numpy.round(value, 3)`: scale, round half to even, scale back.
fn round3(value: f64) -> f64 {
    (value * 1000.0).round_ties_even() / 1000.0
}

/// Smallest and largest non-NaN values, or NaN if there are none, like
/// pandas' `min` and `max`.
fn min_max(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values
        .filter(|value| !value.is_nan())
        .fold((f64::NAN, f64::NAN), |(low, high), value| {
            (
                if low.is_nan() || value < low {
                    value
                } else {
                    low
                },
                if high.is_nan() || value > high {
                    value
                } else {
                    high
                },
            )
        })
}

#[derive(Default)]
struct MaxLengthRows {
    slk_from: Vec<f64>,
    slk_to: Vec<f64>,
    true_from: Vec<f64>,
    true_to: Vec<f64>,
    source: Vec<i64>,
}

fn segment_bounds(
    positions: (usize, usize),
    segments: &SortedSegments,
    measures: &Measures,
) -> [f64; 4] {
    let (start, end) = positions;
    let rows = || (start..end).map(|position| segments.row(position));
    let (slk_from, _) = min_max(rows().map(|row| measures.slk_from[row]));
    let (_, slk_to) = min_max(rows().map(|row| measures.slk_to[row]));
    let (true_from, _) = min_max(rows().map(|row| measures.true_from[row]));
    let (_, true_to) = min_max(rows().map(|row| measures.true_to[row]));
    [slk_from, slk_to, true_from, true_to]
}

fn segment_steps(
    [slk_from, slk_to, true_from, true_to]: [f64; 4],
    lengths: (f64, f64),
    emit: impl FnMut(f64),
) -> Result<bool, String> {
    // If the SLK spacing is the same as the true spacing, the SLKs land on
    // round multiples of the length; otherwise the true measures do.
    let use_slk = (slk_from - slk_to) == (true_from - true_to);
    let (from, to) = if use_slk {
        (slk_from, slk_to)
    } else {
        (true_from, true_to)
    };
    if from > to {
        return Err("measure from must be less than measure to".into());
    }
    crate::linspace_steps_emit(from, to, lengths.0, lengths.1, emit);
    Ok(use_slk)
}

/// One segment cut at multiples of `max_length`, each part matched to
/// the source row it overlaps most.
fn max_length_segment(
    positions: (usize, usize),
    segments: &SortedSegments,
    measures: &Measures,
    lengths: (f64, f64),
) -> Result<MaxLengthRows, String> {
    let bounds = segment_bounds(positions, segments, measures);
    let [slk_from, slk_to, true_from, true_to] = bounds;
    let mut steps = Vec::new();
    let use_slk = segment_steps(bounds, lengths, |step| steps.push(step))?;
    let rescale = |step: f64, from_a: f64, to_a: f64, from_b: f64, to_b: f64| {
        round3((step - from_a) / (to_a - from_a) * (to_b - from_b) + from_b)
    };
    let mut out = MaxLengthRows::default();
    for pair in steps.windows(2) {
        for (step, slk, true_measure) in [
            (pair[0], &mut out.slk_from, &mut out.true_from),
            (pair[1], &mut out.slk_to, &mut out.true_to),
        ] {
            if use_slk {
                slk.push(step);
                true_measure.push(rescale(step, slk_from, slk_to, true_from, true_to));
            } else {
                slk.push(rescale(step, true_from, true_to, slk_from, slk_to));
                true_measure.push(step);
            }
        }
    }
    // Sources keep their input order within the segment, as a stable sort by
    // (keys, segment) leaves them.
    let mut sources: Vec<usize> = (positions.0..positions.1)
        .map(|i| segments.row(i))
        .collect();
    sources.sort_unstable();
    let source_from: Vec<f64> = sources.iter().map(|&row| measures.true_from[row]).collect();
    let source_to: Vec<f64> = sources.iter().map(|&row| measures.true_to[row]).collect();
    out.source = crate::longest_overlap_positions_impl(
        &out.true_from,
        &out.true_to,
        &source_from,
        &source_to,
    )
    .into_iter()
    .map(|position| {
        if position < 0 {
            -1
        } else {
            sources[position as usize] as i64
        }
    })
    .collect();
    Ok(out)
}

struct MaxLengthOutput {
    /// Per segment: an input row holding its keys, its id and its row count.
    segment_row: Vec<i64>,
    segment_id: Vec<u64>,
    counts: Vec<i64>,
    rows: MaxLengthRows,
}

fn run_max_length(
    columns: &[Column],
    n_keys: usize,
    lengths: (f64, f64),
) -> Result<MaxLengthOutput, String> {
    let segments = sorted_segments(columns, n_keys, true)?;
    let measures = Measures::new(&columns[n_keys..])?;
    // Segments as runs of equal ids; rows with a missing key are dropped,
    // as `groupby` drops them.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for position in 1..=segments.ids.len() {
        if position == segments.ids.len() || segments.ids[position] != segments.ids[start] {
            if !segments.missing[segments.row(start)] {
                runs.push((start, position));
            }
            start = position;
        }
    }
    // Count the exact grid intervals, including partial first/last steps,
    // so growing one column never duplicates an entire expanded buffer.
    let mut total = 0_usize;
    for &run in &runs {
        let mut steps = 0_usize;
        segment_steps(segment_bounds(run, &segments, &measures), lengths, |_| {
            steps += 1
        })?;
        total = total
            .checked_add(steps.saturating_sub(1))
            .ok_or("output row count overflow")?;
    }
    crate::output_length::<f64>(total, 1)?;
    let mut output = MaxLengthOutput {
        segment_row: Vec::with_capacity(runs.len()),
        segment_id: Vec::with_capacity(runs.len()),
        counts: Vec::with_capacity(runs.len()),
        rows: MaxLengthRows {
            slk_from: Vec::with_capacity(total),
            slk_to: Vec::with_capacity(total),
            true_from: Vec::with_capacity(total),
            true_to: Vec::with_capacity(total),
            source: Vec::with_capacity(total),
        },
    };
    // Release each batch of expanded segments before computing the next.
    let parallel = parallel_groups(runs.len(), segments.ids.len());
    for batch in runs.chunks(1024) {
        let results = collect_indexed(batch.len(), parallel, |run| {
            max_length_segment(batch[run], &segments, &measures, lengths)
        });
        for (&(start, _), result) in batch.iter().zip(results) {
            let rows = result?;
            output.segment_row.push(segments.row(start) as i64);
            output.segment_id.push(segments.ids[start]);
            output.counts.push(rows.source.len() as i64);
            output.rows.slk_from.extend(rows.slk_from);
            output.rows.slk_to.extend(rows.slk_to);
            output.rows.true_from.extend(rows.true_from);
            output.rows.true_to.extend(rows.true_to);
            output.rows.source.extend(rows.source);
        }
    }
    Ok(output)
}

type MaxLengthResult = (
    Py<PyArray1<i64>>,
    Py<PyArray1<u64>>,
    Py<PyArray1<i64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
);

/// `split_rows_by_category_to_max_segment_length` in one call. `table` holds
/// the keys, then SLK from/to and true from/to. Returns, per segment, an
/// input row holding its keys, its id and its number of output rows; then
/// per output row the SLK and true from/to and the input row it overlaps
/// most (-1 for none).
#[pyfunction]
#[pyo3(signature = (table, n_keys, max_length, min_length, n_threads = 0))]
pub(crate) fn max_length_frame<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    n_keys: usize,
    max_length: f64,
    min_length: f64,
    n_threads: usize,
) -> PyResult<MaxLengthResult> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() != n_keys + 4 {
        return Err(value_error(
            "the table must hold the keys, then SLK and true from/to",
        ));
    }
    let output = py
        .detach(|| {
            with_threads(n_threads, || {
                run_max_length(&columns, n_keys, (max_length, min_length))
            })
            .and_then(|result| result)
        })
        .map_err(value_error)?;
    let rows = output.rows;
    Ok((
        PyArray1::from_vec(py, output.segment_row).unbind(),
        PyArray1::from_vec(py, output.segment_id).unbind(),
        PyArray1::from_vec(py, output.counts).unbind(),
        PyArray1::from_vec(py, rows.slk_from).unbind(),
        PyArray1::from_vec(py, rows.slk_to).unbind(),
        PyArray1::from_vec(py, rows.true_from).unbind(),
        PyArray1::from_vec(py, rows.true_to).unbind(),
        PyArray1::from_vec(py, rows.source).unbind(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_sections_emit_sources_in_path_order() {
        let measures = Measures {
            slk_from: vec![5., 0., 0.].into(),
            slk_to: vec![15., 1., 10.].into(),
            true_from: vec![5., 0., 0.].into(),
            true_to: vec![15., 1., 10.].into(),
        };
        for normalised in [false, true] {
            let (rows, sections) =
                cross_section_group(&[0, 2], &measures, &[3, 0, 7], &[7, 0, 3], normalised)
                    .unwrap();
            assert_eq!(sections, 3);
            assert_eq!(rows.section, [0, 1, 1, 2]);
            assert_eq!(rows.source, [2, 2, 0, 0]);
            assert_eq!(rows.overlap, [5.; 4]);
            if normalised {
                assert_eq!(rows.true_from, [0., 5., 10.]);
                assert_eq!(rows.true_to, [5., 10., 15.]);
            } else {
                assert_eq!(rows.true_from, [0., 5., 5., 10.]);
                assert_eq!(rows.true_to, [5., 10., 10., 15.]);
            }
        }
    }

    #[test]
    fn cross_sections_recover_sparse_input_rows_with_tied_starts() {
        let measures = Measures {
            slk_from: vec![0.; 6].into(),
            slk_to: vec![1.; 6].into(),
            true_from: vec![0.; 6].into(),
            true_to: vec![1.; 6].into(),
        };
        let (rows, _) = cross_section_group(
            &[0, 5],
            &measures,
            &[1, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 1],
            true,
        )
        .unwrap();
        assert_eq!(rows.source, [5, 0]);
        assert_eq!(rows.section, [0, 0]);
    }

    #[test]
    fn round3_matches_numpy() {
        // numpy.round(x, 3) for these values.
        assert_eq!(round3(0.0005), 0.0);
        assert_eq!(round3(0.0015), 0.002);
        assert_eq!(round3(1.23456), 1.235);
        assert_eq!(round3(-2.0005), -2.001);
    }

    #[test]
    fn min_max_skips_nan() {
        assert_eq!(min_max([2.0, f64::NAN, 1.0].into_iter()), (1.0, 2.0));
        assert!(min_max([f64::NAN].into_iter()).0.is_nan());
    }
}
