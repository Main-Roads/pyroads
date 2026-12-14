//! Rows prepared for homogeneous segmentation (MCV and SHS).

use numpy::PyArray1;
use pyo3::prelude::*;

use crate::arrow_io;
use crate::encode;
use crate::segment::value_error;
use crate::{HomogeneousSplitter, with_threads};

/// `numpy.round(value, 10)`.
fn round10(value: f64) -> f64 {
    (value * 1e10).round_ties_even() / 1e10
}

/// The rows of a frame without missing variables, sorted by measure start,
/// with their lengths and variables gathered once.
#[pyclass(frozen, module = "pyroads._native")]
pub(crate) struct HomogeneousRows {
    /// `(n_variables, n_rows)`, row-major.
    variables: Vec<f64>,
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
pub(crate) fn homogeneous_rows<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
) -> PyResult<HomogeneousRows> {
    let columns = arrow_io::import_table(table)?;
    if columns.len() < 2 {
        return Err(value_error(
            "the table must hold the measure start and end, then variables",
        ));
    }
    py.detach(|| -> Result<HomogeneousRows, String> {
        let start = encode::as_f64(&columns[0])?;
        let end = encode::as_f64(&columns[1])?;
        let variables = columns[2..]
            .iter()
            .map(encode::as_f64)
            .collect::<Result<Vec<_>, _>>()?;
        let n_input = start.len();
        let mut order: Vec<usize> = (0..n_input)
            .filter(|&row| variables.iter().all(|values| !values[row].is_nan()))
            .collect();
        order.sort_by(|&a, &b| match (start[a].is_nan(), start[b].is_nan()) {
            (false, false) => start[a].total_cmp(&start[b]),
            (left, right) => left.cmp(&right),
        });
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
        let mut gathered = Vec::with_capacity(variables.len() * order.len());
        for values in &variables {
            gathered.extend(order.iter().map(|&row| values[row]));
        }
        Ok(HomogeneousRows {
            variables: gathered,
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
            (Some(length_units), true) => {
                let splitter = HomogeneousSplitter {
                    variables: &self.variables,
                    lengths: &self.lengths,
                    length_units,
                    minimum_segment_length,
                    maximum_segment_length,
                    q_statistic: statistic == 1,
                    maximize: goal != 0,
                };
                py.detach(|| {
                    with_threads(n_threads, || {
                        let mut splits = Vec::new();
                        splitter.split(0, n_rows, &mut splits);
                        splits.sort_unstable();
                        splits
                    })
                })
                .map_err(value_error)?
            }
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
