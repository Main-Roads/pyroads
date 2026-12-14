//! Validation of linear measures, shared by the segmenter operations.

use rayon::prelude::*;

use crate::PARALLEL_MIN_ITEMS;
use crate::encode::NONE;

/// Why `check_linear_index` rejects a measure, in the order it checks.
pub(crate) const MISSING_VALUE: u8 = 1;
pub(crate) const REVERSED: u8 = 2;
pub(crate) const ZERO_LENGTH: u8 = 3;

/// The first failing check of a from/to measure: a missing value anywhere,
/// then a reversed row anywhere, then a zero-length row anywhere.
pub(crate) fn linear_index_failure(from: &[f64], to: &[f64]) -> Option<u8> {
    let pairs = || {
        from.par_iter()
            .zip(to.par_iter())
            .with_min_len(PARALLEL_MIN_ITEMS)
    };
    if pairs().any(|(a, b)| a.is_nan() || b.is_nan()) {
        return Some(MISSING_VALUE);
    }
    if pairs().any(|(a, b)| a > b) {
        return Some(REVERSED);
    }
    if pairs().any(|(a, b)| a == b) {
        return Some(ZERO_LENGTH);
    }
    None
}

/// Rows grouped by code, each group in row order: the rows of group `g` are
/// `rows[offsets[g]..offsets[g + 1]]`. Rows coded [`NONE`] are left out.
pub(crate) struct Buckets {
    pub offsets: Vec<usize>,
    pub rows: Vec<usize>,
}

impl Buckets {
    pub fn new(codes: &[u32], n_groups: usize) -> Self {
        let mut offsets = vec![0_usize; n_groups + 1];
        for &code in codes {
            if code != NONE {
                offsets[code as usize + 1] += 1;
            }
        }
        for index in 1..offsets.len() {
            offsets[index] += offsets[index - 1];
        }
        let mut next = offsets.clone();
        let mut rows = vec![0_usize; offsets[n_groups]];
        for (row, &code) in codes.iter().enumerate() {
            if code != NONE {
                let slot = &mut next[code as usize];
                rows[*slot] = row;
                *slot += 1;
            }
        }
        Buckets { offsets, rows }
    }

    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn group(&self, group: usize) -> &[usize] {
        &self.rows[self.offsets[group]..self.offsets[group + 1]]
    }
}

/// `left >= right`, false when either is NaN.
fn at_least(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    )
}

/// The first group (in code order) whose consecutive rows are not ordered
/// and disjoint, as `(check, first row of the group)`. The checks are 0:
/// starts not increasing, 1: ends not increasing, 2: overlapping rows. A NaN
/// fails.
pub(crate) fn ordered_disjoint_failure(
    buckets: &Buckets,
    from: &[f64],
    to: &[f64],
) -> Option<(u8, usize)> {
    let failing = |group: usize| -> Option<(u8, usize)> {
        let rows = buckets.group(group);
        let mut failed = [false; 3];
        for pair in rows.windows(2) {
            let (previous, current) = (pair[0], pair[1]);
            failed[0] |= !at_least(from[current], from[previous]);
            failed[1] |= !at_least(to[current], to[previous]);
            failed[2] |= !at_least(from[current], to[previous]);
        }
        let check = failed.iter().position(|&failed| failed)?;
        Some((check as u8, rows[0]))
    };
    if buckets.rows.len() >= PARALLEL_MIN_ITEMS {
        (0..buckets.len()).into_par_iter().find_map_first(failing)
    } else {
        (0..buckets.len()).find_map(failing)
    }
}

/// The first row (by group, then row) that starts before the previous row
/// of its group ends; the first row of a group must not start below 0. A NaN
/// fails.
pub(crate) fn overlapping_row(buckets: &Buckets, from: &[f64], to: &[f64]) -> Option<usize> {
    let failing = |group: usize| -> Option<usize> {
        let mut previous_to = 0.0;
        for &row in buckets.group(group) {
            if !at_least(from[row], previous_to) {
                return Some(row);
            }
            previous_to = to[row];
        }
        None
    };
    if buckets.rows.len() >= PARALLEL_MIN_ITEMS {
        (0..buckets.len()).into_par_iter().find_map_first(failing)
    } else {
        (0..buckets.len()).find_map(failing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_checks_report_in_order() {
        assert_eq!(linear_index_failure(&[0.0, 2.0], &[1.0, 3.0]), None);
        assert_eq!(
            linear_index_failure(&[2.0, 1.0], &[1.0, f64::NAN]),
            Some(MISSING_VALUE)
        );
        assert_eq!(
            linear_index_failure(&[1.0, 2.0], &[1.0, 1.0]),
            Some(REVERSED)
        );
        assert_eq!(linear_index_failure(&[1.0], &[1.0]), Some(ZERO_LENGTH));
    }

    #[test]
    fn ordered_disjoint_reports_the_lowest_failing_group() {
        // Group 1 overlaps (row 1 then row 3); group 0 is reversed in order (rows 2, 4).
        let codes = [1, 1, 0, 1, 0, NONE];
        let from = [0.0, 5.0, 3.0, 4.0, 1.0, 0.0];
        let to = [1.0, 6.0, 4.0, 5.5, 2.0, 0.0];
        let buckets = Buckets::new(&codes, 2);
        assert_eq!(buckets.group(1), &[0, 1, 3]);
        assert_eq!(ordered_disjoint_failure(&buckets, &from, &to), Some((0, 2)));
    }
}
