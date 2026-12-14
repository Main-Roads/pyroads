use std::cmp::Ordering;
use std::collections::HashMap;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{
    IdPair, PARALLEL_MIN_ELEMENTS, PARALLEL_MIN_ITEMS, arrow_io, check_offsets, encode,
    output_length, split_by_offsets, with_threads,
};

#[cfg(test)]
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
const AGG_KEEP_LONGEST: i64 = 2;

/// The result of an aggregation with nothing to aggregate. It is a NaN, so
/// pandas sees a missing value, but its payload (1954, as in R's `NA_real_`)
/// tells it apart from a NaN that arithmetic produced, so Polars results can
/// mark it null.
const MISSING: f64 = f64::from_bits(0x7FF8_0000_0000_07A2);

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
        return MISSING;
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
                MISSING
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
            if weight == 0.0 { MISSING } else { sum / weight }
        }
        AGG_LENGTH_WEIGHTED_PERCENTILE => weighted_percentile(values, overlaps, percentile),
        AGG_FIRST => values
            .iter()
            .zip(original_indices)
            .filter(|(value, _)| !value.is_nan())
            .min_by_key(|(_, index)| *index)
            .map(|(value, _)| *value)
            .unwrap_or(MISSING),
        AGG_SUM => {
            let mut sum = 0.0;
            let mut found = false;
            for &value in values {
                if !value.is_nan() {
                    sum += value;
                    found = true;
                }
            }
            if found { sum } else { MISSING }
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
            if found { sum } else { MISSING }
        }
        AGG_SUM_PROPORTION_OF_TARGET => {
            if target_length <= 0.0 {
                return MISSING;
            }
            let mut sum = 0.0;
            let mut found = false;
            for (&value, &overlap) in values.iter().zip(overlaps) {
                if !value.is_nan() {
                    sum += value * overlap;
                    found = true;
                }
            }
            if found { sum / target_length } else { MISSING }
        }
        AGG_MAX | AGG_INDEX_OF_MAX => {
            let mut best_value = f64::NEG_INFINITY;
            let mut best_index = -1;
            for (row, &value) in values.iter().enumerate() {
                if !value.is_nan() && value > best_value {
                    best_value = value;
                    best_index = row as i64;
                }
            }
            if best_index < 0 {
                MISSING
            } else if agg_type == AGG_MAX {
                best_value
            } else {
                original_indices[best_index as usize] as f64
            }
        }
        AGG_MIN | AGG_INDEX_OF_MIN => {
            let mut best_value = f64::INFINITY;
            let mut best_index = -1;
            for (row, &value) in values.iter().enumerate() {
                if !value.is_nan() && value < best_value {
                    best_value = value;
                    best_index = row as i64;
                }
            }
            if best_index < 0 {
                MISSING
            } else if agg_type == AGG_MIN {
                best_value
            } else {
                original_indices[best_index as usize] as f64
            }
        }
        AGG_KEEP_LONGEST => {
            let mut totals = OverlapTotals::new();
            for (order, (&value, &overlap)) in values.iter().zip(overlaps).enumerate() {
                if !value.is_nan() {
                    // Adding 0.0 maps -0.0 to 0.0, which compare equal.
                    totals.add((value + 0.0).to_bits(), value, overlap, order);
                }
            }
            totals.best().unwrap_or(MISSING)
        }
        _ => MISSING,
    }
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
/// order and each target's pairs in order of data end (tests only).
#[cfg(test)]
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
/// A category code as the kernel reports it: -1 for a missing value.
fn category_code(code: u32) -> i64 {
    if code == encode::NONE {
        -1
    } else {
        code as i64
    }
}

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

/// The labels `First` and `IndexOf*` use for data rows in input order.
#[derive(Clone, Copy)]
enum Labels<'a> {
    Values(&'a [i64]),
    Rows(usize),
}

impl Labels<'_> {
    fn get(&self, row: usize) -> i64 {
        match self {
            Labels::Values(values) => values[row],
            Labels::Rows(_) => row as i64,
        }
    }

    fn len(&self) -> usize {
        match self {
            Labels::Values(values) => values.len(),
            Labels::Rows(count) => *count,
        }
    }
}

/// Only the measures are sorted. Use the shared permutation to read values
/// and labels for actual matches, without copying entire feature columns.
struct GroupedMerge<'a> {
    target_starts: &'a [f64],
    target_ends: &'a [f64],
    target_offsets: &'a [usize],
    data_starts: &'a [f64],
    data_ends: &'a [f64],
    data_offsets: &'a [usize],
    data_order: Option<&'a [usize]>,
    original_indices: Labels<'a>,
    numeric_columns: Vec<&'a [f64]>,
    agg_types: &'a [i64],
    percentiles: &'a [f64],
    category_columns: Vec<&'a [u32]>,
}

impl GroupedMerge<'_> {
    fn validate(&self) -> Result<(), String> {
        let n_targets = self.target_starts.len();
        let n_data = self.data_starts.len();
        let n_numeric = self.agg_types.len();
        if self.target_ends.len() != n_targets {
            return Err("target start and end arrays must have matching lengths".into());
        }
        let n_values = self.original_indices.len();
        if self.data_ends.len() != n_data
            || self.data_order.map_or(n_values, <[usize]>::len) != n_data
        {
            return Err("data interval and index arrays must have matching lengths".into());
        }
        if self.percentiles.len() != n_numeric
            || self.numeric_columns.len() != n_numeric
            || self
                .numeric_columns
                .iter()
                .any(|column| column.len() != n_values)
        {
            return Err("numeric action arrays have inconsistent shapes".into());
        }
        if self
            .category_columns
            .iter()
            .any(|column| column.len() != n_values)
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
        let mut numeric = vec![MISSING; n_targets * n_numeric];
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
        let need_lengths = self.agg_types.contains(&AGG_SUM_PROPORTION_OF_DATA);
        let need_labels = self
            .agg_types
            .iter()
            .any(|&agg| matches!(agg, AGG_FIRST | AGG_INDEX_OF_MIN | AGG_INDEX_OF_MAX));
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
                if need_lengths {
                    data_lengths.clear();
                    data_lengths.extend(
                        rows.iter()
                            .map(|&row| self.data_ends[row] - self.data_starts[row]),
                    );
                }
                if let Some(order) = self.data_order {
                    for row in &mut rows {
                        *row = order[*row];
                    }
                }
                if need_labels {
                    original.clear();
                    original.extend(rows.iter().map(|&row| self.original_indices.get(row)));
                }
                let target_length = target_ends[target] - target_starts[target];
                let local = target - block_first;
                for action in 0..n_numeric {
                    let column = self.numeric_columns[action];
                    if action == 0 || !std::ptr::eq(column, self.numeric_columns[action - 1]) {
                        values.clear();
                        values.extend(rows.iter().map(|&row| column[row]));
                    }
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
                            .map(|(&row, &overlap)| (category_code(column[row]), overlap)),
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

/// Flat merge inputs: rows in group order (`None` when already grouped),
/// group offsets, measures and values in input order.
struct MergeInputs<'a> {
    n_targets: usize,
    n_data: usize,
    target_order: Option<Vec<usize>>,
    target_offsets: Vec<usize>,
    data_order: Option<Vec<usize>>,
    data_offsets: Vec<usize>,
    target_starts: &'a [f64],
    target_ends: &'a [f64],
    data_starts: &'a [f64],
    data_ends: &'a [f64],
    /// Labels whose order `First` follows; row positions when absent.
    original_indices: Option<&'a [i64]>,
    numeric: Vec<&'a [f64]>,
    agg_types: &'a [i64],
    percentiles: &'a [f64],
    categories: Vec<&'a [u32]>,
}

impl MergeInputs<'_> {
    /// Check lengths before reordering, since gathering indexes every array by row.
    fn check(&self) -> Result<(), &'static str> {
        let (n_targets, n_data) = (self.n_targets, self.n_data);
        if self.target_starts.len() != n_targets || self.target_ends.len() != n_targets {
            return Err("target id and interval arrays must have matching lengths");
        }
        if self.data_starts.len() != n_data
            || self.data_ends.len() != n_data
            || self
                .original_indices
                .is_some_and(|indices| indices.len() != n_data)
            || self.numeric.iter().any(|column| column.len() != n_data)
            || self.categories.iter().any(|column| column.len() != n_data)
        {
            return Err("data id, interval, index and value arrays must have matching lengths");
        }
        if self.numeric.len() != self.agg_types.len()
            || self.percentiles.len() != self.agg_types.len()
        {
            return Err("numeric values, agg_types and percentiles must have one entry per action");
        }
        Ok(())
    }

    /// Return row-major results in target order.
    fn run(self) -> Result<(Vec<f64>, Vec<i64>), String> {
        output_length::<f64>(self.n_targets, self.agg_types.len())?;
        output_length::<i64>(self.n_targets, self.categories.len())?;
        let target_order = self.target_order.as_deref();
        let data_order = self.data_order.as_deref();
        let sorted_target_starts = gather(self.target_starts, target_order);
        let sorted_target_ends = gather(self.target_ends, target_order);
        let sorted_data_starts = gather(self.data_starts, data_order);
        let sorted_data_ends = gather(self.data_ends, data_order);
        let merge = GroupedMerge {
            target_starts: sorted_target_starts
                .as_deref()
                .unwrap_or(self.target_starts),
            target_ends: sorted_target_ends.as_deref().unwrap_or(self.target_ends),
            target_offsets: &self.target_offsets,
            data_starts: sorted_data_starts.as_deref().unwrap_or(self.data_starts),
            data_ends: sorted_data_ends.as_deref().unwrap_or(self.data_ends),
            data_offsets: &self.data_offsets,
            data_order,
            original_indices: self
                .original_indices
                .map_or(Labels::Rows(self.n_data), Labels::Values),
            numeric_columns: self.numeric,
            agg_types: self.agg_types,
            percentiles: self.percentiles,
            category_columns: self.categories,
        };
        merge.validate()?;
        let (mut numeric, mut categorical) = merge.run();
        if let Some(mut order) = self.target_order {
            let (num, cat) = (self.agg_types.len(), merge.category_columns.len());
            numeric.resize(self.n_targets * num, MISSING);
            categorical.resize(self.n_targets * cat, -1);
            restore_order(&mut order, |a, b| {
                for column in 0..num {
                    numeric.swap(a * num + column, b * num + column);
                }
                for column in 0..cat {
                    categorical.swap(a * cat + column, b * cat + column);
                }
            });
        }
        Ok((numeric, categorical))
    }
}

type MergeOutputs = (Vec<f64>, Vec<i64>, Vec<Vec<i64>>, usize);

type MergeFramesResult = (
    Py<PyArray1<f64>>,
    Py<PyArray1<i64>>,
    Vec<Py<PyArray1<i64>>>,
    usize,
);

/// Shared group ids for the rows of two tables of key columns (-1 where a key
/// is missing); used to test the encoder against pandas.
#[pyfunction]
pub(crate) fn group_ids<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    nan_key_is_missing: bool,
) -> PyResult<IdPair> {
    let target = arrow_io::import_table(target)?;
    let data = arrow_io::import_table(data)?;
    if target.len() != data.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "both tables must hold the same key columns",
        ));
    }
    let (target_ids, data_ids, _) = py
        .detach(|| {
            with_threads(0, || encode::group_ids(&target, &data, nan_key_is_missing))
                .and_then(|ids| ids)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        PyArray1::from_vec(py, target_ids).unbind(),
        PyArray1::from_vec(py, data_ids).unbind(),
    ))
}

/// Merge two tables in one call. ``target`` holds the key columns, then the
/// interval start and end; ``data`` the same, then value columns.
/// ``numeric_columns`` and ``category_columns`` give, per action, the
/// position of its column among the value columns. Returns the numeric
/// results ``(n_targets, n_numeric)``, the category codes
/// ``(n_targets, n_categorical)`` (-1 for none), and for each categorical
/// action the data row where each code first appears, and the number of groups.
#[pyfunction]
#[pyo3(signature = (
    target, data, n_keys, numeric_columns, agg_types, percentiles, category_columns,
    original_indices, nan_key_is_missing, n_threads = 0
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_frames<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    n_keys: usize,
    numeric_columns: Vec<usize>,
    agg_types: PyReadonlyArray1<'py, i64>,
    percentiles: PyReadonlyArray1<'py, f64>,
    category_columns: Vec<usize>,
    original_indices: Option<PyReadonlyArray1<'py, i64>>,
    nan_key_is_missing: bool,
    n_threads: usize,
) -> PyResult<MergeFramesResult> {
    let target = arrow_io::import_table(target)?;
    let data = arrow_io::import_table(data)?;
    if target.len() != n_keys + 2 || data.len() < n_keys + 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tables must hold the keys, then the interval start and end",
        ));
    }
    let n_values = data.len() - n_keys - 2;
    if numeric_columns
        .iter()
        .chain(&category_columns)
        .any(|&column| column >= n_values)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "an action refers to a value column that was not passed",
        ));
    }
    let original_indices = match &original_indices {
        Some(indices) => Some(indices.as_slice()?),
        None => None,
    };
    let agg_types = agg_types.as_slice()?;
    let percentiles = percentiles.as_slice()?;

    let run = || -> Result<MergeOutputs, String> {
        let (target_ids, data_ids, n_groups) =
            encode::group_ids(&target[..n_keys], &data[..n_keys], nan_key_is_missing)?;
        let (n_targets, n_data) = (target_ids.len(), data_ids.len());
        let (target_order, target_offsets) = group_order("target_ids", &target_ids, n_groups)?;
        let (data_order, data_offsets) = group_order("data_ids", &data_ids, n_groups)?;
        // Only the orders are needed from here on.
        drop((target_ids, data_ids));
        let target_starts = encode::as_f64(&target[n_keys])?;
        let target_ends = encode::as_f64(&target[n_keys + 1])?;
        let data_starts = encode::as_f64(&data[n_keys])?;
        let data_ends = encode::as_f64(&data[n_keys + 1])?;
        let values = &data[n_keys + 2..];
        // Convert each value column once, however many actions use it.
        let mut floats: HashMap<usize, std::borrow::Cow<[f64]>> = HashMap::new();
        for &column in &numeric_columns {
            if let std::collections::hash_map::Entry::Vacant(entry) = floats.entry(column) {
                entry.insert(encode::as_f64(&values[column])?);
            }
        }
        let mut categories: HashMap<usize, (Vec<u32>, Vec<i64>)> = HashMap::new();
        for &column in &category_columns {
            if categories.contains_key(&column) {
                continue;
            }
            let mut codes = encode::factorize(&values[column], true)?;
            let rows = codes
                .first_seen
                .iter()
                .map(|&(_, row)| row as i64)
                .collect();
            let codes = std::mem::take(&mut codes.parts[0]);
            categories.insert(column, (codes, rows));
        }
        let inputs = MergeInputs {
            n_targets,
            n_data,
            target_order,
            target_offsets,
            data_order,
            data_offsets,
            target_starts: &target_starts,
            target_ends: &target_ends,
            data_starts: &data_starts,
            data_ends: &data_ends,
            original_indices,
            numeric: numeric_columns
                .iter()
                .map(|column| floats[column].as_ref())
                .collect(),
            agg_types,
            percentiles,
            categories: category_columns
                .iter()
                .map(|column| categories[column].0.as_slice())
                .collect(),
        };
        inputs.check()?;
        let (numeric, categorical) = inputs.run()?;
        let first_rows = category_columns
            .iter()
            .map(|column| categories[column].1.clone())
            .collect();
        Ok((numeric, categorical, first_rows, n_groups))
    };
    let (numeric, categorical, first_rows, n_groups) = py
        .detach(|| with_threads(n_threads, run).and_then(|result| result))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        PyArray1::from_vec(py, numeric).unbind(),
        PyArray1::from_vec(py, categorical).unbind(),
        first_rows
            .into_iter()
            .map(|rows| PyArray1::from_vec(py, rows).unbind())
            .collect(),
        n_groups,
    ))
}

/// Follow each permutation cycle using its first row as scratch. A chain
/// ending in the padded tail brings a missing row back to its starting slot.
fn restore_order(order: &mut [usize], mut swap: impl FnMut(usize, usize)) {
    for start in 0..order.len() {
        let mut row = start;
        while row < order.len() && order[row] != usize::MAX {
            row = std::mem::replace(&mut order[row], usize::MAX);
            if row == start {
                break;
            }
            swap(start, row);
        }
    }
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
        category_codes: Vec<u32>,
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
                data_order: None,
                original_indices: Labels::Values(&self.original_indices),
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
        case.category_codes = (0..data_count as u32).map(|row| row % 40).collect();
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
        let mut rows = [1, 2, 3, -1];
        restore_order(&mut [3, 0, 2], |a, b| rows.swap(a, b));
        assert_eq!(rows, [2, -1, 3, 1]);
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
                case.category_codes.push((next() * 4.0) as u32);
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
