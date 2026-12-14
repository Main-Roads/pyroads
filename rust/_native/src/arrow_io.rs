//! Reading Python tables through the Arrow PyCapsule stream interface.

use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{ArrayRef, RecordBatchReader};
use arrow_schema::DataType;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

/// One column of an imported table, as the chunks it arrived in.
pub(crate) struct Column {
    pub data_type: DataType,
    pub chunks: Vec<ArrayRef>,
}

impl Column {
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.len()).sum()
    }
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(error.to_string())
}

/// Import every column of an object with `__arrow_c_stream__` (a pyarrow
/// Table, a Polars DataFrame, ...). The arrays are owned by the result, so
/// the Python object may be released and the GIL dropped afterwards.
pub(crate) fn import_table(table: &Bound<'_, PyAny>) -> PyResult<Vec<Column>> {
    // Early Polars releases require the (optional) schema argument.
    let capsule = table.call_method1("__arrow_c_stream__", (table.py().None(),))?;
    let capsule = capsule.cast::<PyCapsule>().map_err(PyErr::from)?;
    let pointer = capsule
        .pointer_checked(Some(c"arrow_array_stream"))?
        .cast::<FFI_ArrowArrayStream>()
        .as_ptr();
    // Moves the stream out of the capsule and leaves a released stream in its
    // place, so the capsule's destructor does not release it a second time.
    let stream = unsafe { FFI_ArrowArrayStream::from_raw(pointer) };
    let reader = RecordBatchStreamReader::try_new(stream).map_err(value_error)?;
    let mut columns: Vec<Column> = reader
        .schema()
        .fields()
        .iter()
        .map(|field| Column {
            data_type: field.data_type().clone(),
            chunks: Vec::new(),
        })
        .collect();
    for batch in reader {
        let batch = batch.map_err(value_error)?;
        for (column, array) in columns.iter_mut().zip(batch.columns()) {
            if !array.is_empty() {
                column.chunks.push(array.clone());
            }
        }
    }
    Ok(columns)
}
