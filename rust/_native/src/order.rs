//! Orderings that replace multi-key `np.lexsort` calls on large inputs.

use rayon::prelude::*;

use crate::PARALLEL_MIN_ITEMS;

/// The order of rows by `(group, measure, tie, position)`, like
/// `np.lexsort((tie, measure, group))`. Groups are `0..n_groups`; rows with a
/// negative group are left out. Measures must not be NaN.
pub(crate) fn order_by_group_measure_tie(
    group: &[i64],
    measure: &[f64],
    tie: &[i64],
    n_groups: usize,
) -> Result<Vec<i64>, String> {
    if measure.len() != group.len() || tie.len() != group.len() {
        return Err("group, measure and tie arrays must have matching lengths".into());
    }
    let mut counts = vec![0_usize; n_groups + 1];
    for &id in group {
        if id >= 0 {
            let id = id as usize;
            if id >= n_groups {
                return Err(format!("group id {id} is not below n_groups ({n_groups})"));
            }
            counts[id + 1] += 1;
        }
    }
    for index in 1..counts.len() {
        counts[index] += counts[index - 1];
    }
    let offsets = counts.clone();
    let mut order = vec![0_i64; offsets[n_groups]];
    let mut next = counts;
    for (row, &id) in group.iter().enumerate() {
        if id >= 0 {
            let slot = &mut next[id as usize];
            order[*slot] = row as i64;
            *slot += 1;
        }
    }
    let sort_group = |rows: &mut [i64]| {
        rows.sort_unstable_by(|&left, &right| {
            let (left, right) = (left as usize, right as usize);
            measure[left]
                .total_cmp(&measure[right])
                .then(tie[left].cmp(&tie[right]))
                .then(left.cmp(&right))
        })
    };
    let mut groups: Vec<&mut [i64]> = Vec::with_capacity(n_groups);
    let mut rest = order.as_mut_slice();
    for window in offsets.windows(2) {
        let (head, tail) = rest.split_at_mut(window[1] - window[0]);
        groups.push(head);
        rest = tail;
    }
    if group.len() >= PARALLEL_MIN_ITEMS {
        groups.into_par_iter().for_each(|rows| sort_group(rows));
    } else {
        groups.into_iter().for_each(|rows| sort_group(rows));
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_like_a_stable_lexsort_and_skips_negative_groups() {
        let group = [1, 0, 1, -1, 0, 1];
        let measure = [2.0, 1.0, 2.0, 0.0, 1.0, 1.0];
        let tie = [0, 1, 0, 0, 0, 5];
        let order = order_by_group_measure_tie(&group, &measure, &tie, 2).unwrap();
        // Group 0: rows 4 (tie 0) then 1 (tie 1); group 1: row 5 (1.0), then
        // rows 0 and 2, equal in every key, in their original order.
        assert_eq!(order, vec![4, 1, 5, 0, 2]);
    }

    #[test]
    fn rejects_ids_outside_the_group_range() {
        assert!(order_by_group_measure_tie(&[3], &[0.0], &[0], 2).is_err());
    }
}
