//! Dense integer codes for key and category columns, and float views of
//! numeric columns, straight from Arrow buffers.

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrowPrimitiveType};
use arrow_schema::DataType;
use hashbrown::HashMap;
use std::borrow::Cow;

use crate::arrow_io::Column;

/// The code of a missing value.
pub(crate) const NONE: u32 = u32::MAX;

/// How the values of a column compare.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Text,
    Integer,
    Float,
}

fn kind_of(data_type: &DataType) -> Result<Kind, String> {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(Kind::Text),
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Ok(Kind::Integer),
        DataType::Float32 | DataType::Float64 => Ok(Kind::Float),
        DataType::Dictionary(_, values) => kind_of(values),
        // A column of nulls only compares like anything else.
        DataType::Null => Ok(Kind::Integer),
        other => Err(format!("cannot encode a column of type {other}")),
    }
}

fn visit_text<'a>(array: &'a dyn Array, f: &mut dyn FnMut(Option<&'a str>)) {
    match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().iter().for_each(f),
        DataType::LargeUtf8 => array.as_string::<i64>().iter().for_each(f),
        DataType::Utf8View => array.as_string_view().iter().for_each(f),
        DataType::Dictionary(..) => {
            let dictionary = array.as_any_dictionary();
            let mut values = Vec::with_capacity(dictionary.values().len());
            visit_text(dictionary.values().as_ref(), &mut |value| {
                values.push(value)
            });
            for (row, key) in dictionary.normalized_keys().into_iter().enumerate() {
                f(if array.is_null(row) {
                    None
                } else {
                    values[key]
                });
            }
        }
        DataType::Null => (0..array.len()).for_each(|_| f(None)),
        other => unreachable!("not a text column: {other}"),
    }
}

/// The bit pattern numbers are compared by: integers as themselves, floats
/// (and integers compared with floats) as normalised f64 bits.
fn float_key(value: f64, nan_is_missing: bool) -> Option<u64> {
    if value.is_nan() {
        return if nan_is_missing {
            None
        } else {
            Some(f64::NAN.to_bits())
        };
    }
    // Adding 0.0 maps -0.0 to 0.0, which compare equal.
    Some((value + 0.0).to_bits())
}

fn visit_primitive<T: ArrowPrimitiveType>(
    array: &dyn Array,
    convert: impl Fn(T::Native) -> Option<u64>,
    f: &mut dyn FnMut(Option<u64>),
) {
    array
        .as_primitive::<T>()
        .iter()
        .for_each(|value| f(value.and_then(&convert)));
}

fn visit_numbers(
    array: &dyn Array,
    as_float: bool,
    nan_is_missing: bool,
    f: &mut dyn FnMut(Option<u64>),
) {
    macro_rules! integers {
        ($type:ty) => {
            visit_primitive::<$type>(
                array,
                |value| {
                    if as_float {
                        float_key(value as f64, nan_is_missing)
                    } else {
                        // Values above i64::MAX wrap; they never meet negative keys in practice.
                        Some(value as i64 as u64)
                    }
                },
                f,
            )
        };
    }
    match array.data_type() {
        DataType::Int8 => integers!(Int8Type),
        DataType::Int16 => integers!(Int16Type),
        DataType::Int32 => integers!(Int32Type),
        DataType::Int64 => integers!(Int64Type),
        DataType::UInt8 => integers!(UInt8Type),
        DataType::UInt16 => integers!(UInt16Type),
        DataType::UInt32 => integers!(UInt32Type),
        DataType::UInt64 => integers!(UInt64Type),
        DataType::Float32 => visit_primitive::<Float32Type>(
            array,
            |value| float_key(value as f64, nan_is_missing),
            f,
        ),
        DataType::Float64 => {
            visit_primitive::<Float64Type>(array, |value| float_key(value, nan_is_missing), f)
        }
        DataType::Boolean => array.as_boolean().iter().for_each(|value| {
            f(value.and_then(|value| {
                if as_float {
                    float_key(value as u8 as f64, nan_is_missing)
                } else {
                    Some(value as u64)
                }
            }))
        }),
        DataType::Dictionary(..) => {
            let dictionary = array.as_any_dictionary();
            let mut values = Vec::with_capacity(dictionary.values().len());
            visit_numbers(
                dictionary.values().as_ref(),
                as_float,
                nan_is_missing,
                &mut |value| values.push(value),
            );
            for (row, key) in dictionary.normalized_keys().into_iter().enumerate() {
                f(if array.is_null(row) {
                    None
                } else {
                    values[key]
                });
            }
        }
        DataType::Null => (0..array.len()).for_each(|_| f(None)),
        other => unreachable!("not a numeric column: {other}"),
    }
}

/// Codes for the rows of several columns that share one set of values,
/// numbered in order of first appearance across the parts in turn.
pub(crate) struct Codes {
    /// One code per row of each part; [`NONE`] for a missing value.
    pub parts: Vec<Vec<u32>>,
    /// For each code, the part and row where it first appears.
    pub first_seen: Vec<(usize, usize)>,
}

fn encode_parts(parts: &[&Column], nan_is_missing: bool) -> Result<Option<Codes>, String> {
    let kinds = parts
        .iter()
        .map(|part| kind_of(&part.data_type))
        .collect::<Result<Vec<_>, _>>()?;
    let text = kinds.contains(&Kind::Text);
    let typed: Vec<Kind> = parts
        .iter()
        .zip(&kinds)
        .filter(|(part, _)| part.data_type != DataType::Null)
        .map(|(_, kind)| *kind)
        .collect();
    if text && typed.iter().any(|kind| *kind != Kind::Text) {
        // Text never equals a number.
        return Ok(None);
    }
    let mut codes = Codes {
        parts: Vec::with_capacity(parts.len()),
        first_seen: Vec::new(),
    };
    if text {
        let mut map: HashMap<&str, u32> = HashMap::new();
        for (index, part) in parts.iter().enumerate() {
            let mut out = Vec::with_capacity(part.len());
            for chunk in &part.chunks {
                visit_text(chunk.as_ref(), &mut |value| {
                    let row = out.len();
                    out.push(match value {
                        None => NONE,
                        Some(value) => {
                            let next = map.len() as u32;
                            *map.entry(value).or_insert_with(|| {
                                codes.first_seen.push((index, row));
                                next
                            })
                        }
                    })
                });
            }
            codes.parts.push(out);
        }
    } else {
        let as_float = typed.contains(&Kind::Float);
        let mut map: HashMap<u64, u32> = HashMap::new();
        for (index, part) in parts.iter().enumerate() {
            let mut out = Vec::with_capacity(part.len());
            for chunk in &part.chunks {
                visit_numbers(chunk.as_ref(), as_float, nan_is_missing, &mut |value| {
                    let row = out.len();
                    out.push(match value {
                        None => NONE,
                        Some(value) => {
                            let next = map.len() as u32;
                            *map.entry(value).or_insert_with(|| {
                                codes.first_seen.push((index, row));
                                next
                            })
                        }
                    })
                });
            }
            codes.parts.push(out);
        }
    }
    Ok(Some(codes))
}

/// Codes for one column, numbered in order of first appearance.
pub(crate) fn factorize(column: &Column, nan_is_missing: bool) -> Result<Codes, String> {
    Ok(encode_parts(&[column], nan_is_missing)?.expect("one part is always comparable"))
}

/// Codes of one key column across the target and data rows; values that
/// cannot be equal (text and numbers) get distinct codes.
fn key_codes(
    target: &Column,
    data: &Column,
    nan_is_missing: bool,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    if let Some(mut codes) = encode_parts(&[target, data], nan_is_missing)? {
        let data_codes = codes.parts.pop().unwrap_or_default();
        let target_codes = codes.parts.pop().unwrap_or_default();
        return Ok((target_codes, data_codes));
    }
    let target_codes = factorize(target, nan_is_missing)?;
    let offset = target_codes.first_seen.len() as u32;
    let mut data_codes = factorize(data, nan_is_missing)?;
    let data_codes = std::mem::take(&mut data_codes.parts[0])
        .into_iter()
        .map(|code| if code == NONE { NONE } else { code + offset })
        .collect();
    Ok((
        target_codes.parts.into_iter().next().unwrap_or_default(),
        data_codes,
    ))
}

/// Group ids shared by target and data rows: rows with equal values in every
/// key column share an id, and a missing value in any key gives -1.
pub(crate) fn group_ids(
    target_keys: &[Column],
    data_keys: &[Column],
    nan_is_missing: bool,
) -> Result<(Vec<i64>, Vec<i64>, usize), String> {
    use rayon::prelude::*;

    let per_key = target_keys
        .par_iter()
        .zip(data_keys.par_iter())
        .map(|(target, data)| key_codes(target, data, nan_is_missing))
        .collect::<Result<Vec<_>, _>>()?;
    let n_target = target_keys.first().map_or(0, Column::len);
    let mut combined: Vec<u32> = Vec::new();
    for (index, (target, data)) in per_key.into_iter().enumerate() {
        let column = target.into_iter().chain(data);
        if index == 0 {
            combined = column.collect();
            continue;
        }
        let mut map: HashMap<u64, u32> = HashMap::new();
        for (current, code) in combined.iter_mut().zip(column) {
            *current = if *current == NONE || code == NONE {
                NONE
            } else {
                let next = map.len() as u32;
                *map.entry(((*current as u64) << 32) | code as u64)
                    .or_insert(next)
            };
        }
    }
    let n_groups = combined
        .iter()
        .filter(|&&code| code != NONE)
        .map(|&code| code as usize + 1)
        .max()
        .unwrap_or(0);
    let mut ids: Vec<i64> = combined
        .into_iter()
        .map(|code| if code == NONE { -1 } else { code as i64 })
        .collect();
    let data_ids = ids.split_off(n_target);
    Ok((ids, data_ids, n_groups))
}

/// The column's values as f64, with NaN for missing values; a single
/// float64 chunk without nulls is borrowed rather than copied.
pub(crate) fn as_f64(column: &Column) -> Result<Cow<'_, [f64]>, String> {
    if let [chunk] = column.chunks.as_slice()
        && chunk.data_type() == &DataType::Float64
        && chunk.null_count() == 0
    {
        return Ok(Cow::Borrowed(chunk.as_primitive::<Float64Type>().values()));
    }
    to_f64(column).map(Cow::Owned)
}

/// The column's values as f64, with NaN for missing values.
pub(crate) fn to_f64(column: &Column) -> Result<Vec<f64>, String> {
    if matches!(kind_of(&column.data_type)?, Kind::Text)
        || matches!(column.data_type, DataType::Dictionary(..))
    {
        return Err(format!(
            "expected a numeric column, got {}",
            column.data_type
        ));
    }
    let mut out = Vec::with_capacity(column.len());
    for chunk in &column.chunks {
        let array = chunk.as_ref();
        macro_rules! numbers {
            ($type:ty) => {
                out.extend(
                    array
                        .as_primitive::<$type>()
                        .iter()
                        .map(|value| value.map_or(f64::NAN, |value| value as f64)),
                )
            };
        }
        match array.data_type() {
            DataType::Float64 if array.null_count() == 0 => {
                out.extend_from_slice(array.as_primitive::<Float64Type>().values())
            }
            DataType::Float64 => numbers!(Float64Type),
            DataType::Float32 => numbers!(Float32Type),
            DataType::Int8 => numbers!(Int8Type),
            DataType::Int16 => numbers!(Int16Type),
            DataType::Int32 => numbers!(Int32Type),
            DataType::Int64 => numbers!(Int64Type),
            DataType::UInt8 => numbers!(UInt8Type),
            DataType::UInt16 => numbers!(UInt16Type),
            DataType::UInt32 => numbers!(UInt32Type),
            DataType::UInt64 => numbers!(UInt64Type),
            DataType::Boolean => out.extend(
                array
                    .as_boolean()
                    .iter()
                    .map(|value| value.map_or(f64::NAN, |value| value as u8 as f64)),
            ),
            DataType::Null => out.extend(std::iter::repeat_n(f64::NAN, array.len())),
            other => return Err(format!("expected a numeric column, got {other}")),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        ArrayRef, DictionaryArray, Float64Array, Int64Array, StringArray, StringViewArray,
    };
    use std::sync::Arc;

    fn column(chunks: Vec<ArrayRef>) -> Column {
        Column {
            data_type: chunks[0].data_type().clone(),
            chunks,
        }
    }

    #[test]
    fn text_keys_match_across_string_layouts_and_chunks() {
        let target = column(vec![
            Arc::new(StringArray::from(vec![Some("a"), None])),
            Arc::new(StringArray::from(vec![Some("b")])),
        ]);
        let data = column(vec![Arc::new(StringViewArray::from(vec![
            Some("b"),
            Some("c"),
            Some("a"),
        ]))]);
        let (target_ids, data_ids, n_groups) = group_ids(&[target], &[data], true).unwrap();
        assert_eq!(target_ids, vec![0, -1, 1]);
        assert_eq!(data_ids, vec![1, 2, 0]);
        assert_eq!(n_groups, 3);
    }

    #[test]
    fn dictionary_keys_use_their_values() {
        let dictionary: DictionaryArray<arrow_array::types::Int8Type> =
            vec![Some("y"), Some("x"), None].into_iter().collect();
        let target = column(vec![Arc::new(dictionary)]);
        let data = column(vec![Arc::new(StringArray::from(vec!["x", "y"]))]);
        let (target_ids, data_ids, _) = group_ids(&[target], &[data], true).unwrap();
        assert_eq!(target_ids, vec![0, 1, -1]);
        assert_eq!(data_ids, vec![1, 0]);
    }

    #[test]
    fn integers_match_floats_and_nan_follows_the_flag() {
        let target = || column(vec![Arc::new(Int64Array::from(vec![1, 2]))]);
        let data = || {
            column(vec![Arc::new(Float64Array::from(vec![
                2.0,
                f64::NAN,
                1.0,
                -0.0,
            ]))])
        };
        let (_, data_ids, _) = group_ids(&[target()], &[data()], true).unwrap();
        assert_eq!(data_ids, vec![1, -1, 0, 2]);
        let (_, data_ids, _) = group_ids(&[target()], &[data()], false).unwrap();
        assert_eq!(data_ids, vec![1, 2, 0, 3]);
    }

    #[test]
    fn text_never_matches_numbers() {
        let target = column(vec![Arc::new(StringArray::from(vec!["1"]))]);
        let data = column(vec![Arc::new(Int64Array::from(vec![1]))]);
        let (target_ids, data_ids, n_groups) = group_ids(&[target], &[data], true).unwrap();
        assert_ne!(target_ids[0], data_ids[0]);
        assert_eq!(n_groups, 2);
    }

    #[test]
    fn composite_keys_need_every_column_to_match() {
        let road = |values: Vec<&str>| column(vec![Arc::new(StringArray::from(values))]);
        let side = |values: Vec<Option<&str>>| column(vec![Arc::new(StringArray::from(values))]);
        let (target_ids, data_ids, n_groups) = group_ids(
            &[
                road(vec!["A", "A", "B"]),
                side(vec![Some("L"), Some("R"), Some("L")]),
            ],
            &[
                road(vec!["B", "A", "A"]),
                side(vec![Some("L"), None, Some("R")]),
            ],
            true,
        )
        .unwrap();
        assert_eq!(target_ids, vec![0, 1, 2]);
        assert_eq!(data_ids, vec![2, -1, 1]);
        assert_eq!(n_groups, 3);
    }

    #[test]
    fn factorize_reports_where_each_code_first_appears() {
        let values = column(vec![
            Arc::new(StringArray::from(vec![Some("b"), None])),
            Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
        ]);
        let codes = factorize(&values, true).unwrap();
        assert_eq!(codes.parts[0], vec![0, NONE, 1, 0]);
        assert_eq!(codes.first_seen, vec![(0, 0), (0, 2)]);
    }

    #[test]
    fn numbers_convert_with_nan_for_missing() {
        let values = column(vec![Arc::new(Int64Array::from(vec![Some(3), None]))]);
        let converted = to_f64(&values).unwrap();
        assert_eq!(converted[0], 3.0);
        assert!(converted[1].is_nan());
    }
}
