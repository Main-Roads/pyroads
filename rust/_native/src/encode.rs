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

fn cardinality(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| "too many distinct keys for 32-bit group codes".to_owned())
}

fn unsigned(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, values) => unsigned(values),
        DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Boolean
        | DataType::Null => true,
        _ => false,
    }
}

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
            visit_numbers(dictionary.keys(), false, false, &mut |key| {
                f(key.and_then(|key| values[key as usize]));
            });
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
                        Some(value as u64)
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
            visit_numbers(dictionary.keys(), false, false, &mut |key| {
                f(key.and_then(|key| values[key as usize]));
            });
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
    Ok(encode_parts_with_uniques(parts, nan_is_missing)?.map(|(codes, _)| codes))
}

/// The distinct values behind the codes of [`encode_parts`], indexed by code.
enum Uniques<'a> {
    Text(Vec<&'a str>),
    Numbers { keys: Vec<u64>, as_float: bool },
}

fn encode_parts_with_uniques<'a>(
    parts: &[&'a Column],
    nan_is_missing: bool,
) -> Result<Option<(Codes, Uniques<'a>)>, String> {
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
    let uniques = if text {
        let mut map: HashMap<&str, u32> = HashMap::new();
        let mut uniques = Vec::new();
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
                                uniques.push(value);
                                next
                            })
                        }
                    })
                });
            }
            codes.parts.push(out);
        }
        cardinality(map.len())?;
        Uniques::Text(uniques)
    } else {
        let as_float = typed.contains(&Kind::Float);
        let mixed = !as_float && parts.iter().any(|part| !unsigned(&part.data_type));
        let mut map: HashMap<u64, u32> = HashMap::new();
        let mut keys = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            let mut out = Vec::with_capacity(part.len());
            let check_range = mixed && unsigned(&part.data_type);
            let mut overflow = false;
            for chunk in &part.chunks {
                visit_numbers(chunk.as_ref(), as_float, nan_is_missing, &mut |value| {
                    let row = out.len();
                    out.push(match value {
                        None => NONE,
                        Some(value) => {
                            overflow |= check_range && value > i64::MAX as u64;
                            let next = map.len() as u32;
                            *map.entry(value).or_insert_with(|| {
                                codes.first_seen.push((index, row));
                                keys.push(value);
                                next
                            })
                        }
                    })
                });
                if overflow {
                    return Err("cannot mix signed keys with UInt64 values above i64::MAX".into());
                }
            }
            codes.parts.push(out);
        }
        cardinality(map.len())?;
        Uniques::Numbers { keys, as_float }
    };
    Ok(Some((codes, uniques)))
}

/// Codes numbered in sorted value order, shared by several parts.
pub(crate) struct Ranks {
    /// One code per row of each part; [`NONE`] for a missing value.
    pub parts: Vec<Vec<u32>>,
    /// The number of distinct values.
    pub n: u32,
}

/// The dictionary positions of a column's values when every part is
/// dictionary encoded with the same dictionary (pandas `category`, Polars
/// `Categorical`): such columns sort by category order, not by value.
fn dictionary_order(parts: &[&Column]) -> Option<Vec<arrow_array::ArrayRef>> {
    let mut dictionaries: Vec<arrow_array::ArrayRef> = Vec::new();
    for part in parts {
        if !matches!(part.data_type, DataType::Dictionary(..)) {
            return None;
        }
        for chunk in &part.chunks {
            let values = chunk.as_any_dictionary().values().clone();
            match dictionaries.first() {
                Some(first) if first.as_ref() != values.as_ref() => return None,
                Some(_) => {}
                None => dictionaries.push(values),
            }
        }
    }
    Some(dictionaries)
}

/// A single dictionary is already in category order. Hash its values once,
/// not once per row, then compact away unused categories.
fn dictionary_ranks(array: &dyn Array, nan_is_missing: bool) -> Result<Ranks, String> {
    let dictionary = array.as_any_dictionary();
    let values = Column {
        data_type: dictionary.values().data_type().clone(),
        chunks: vec![dictionary.values().clone()],
    };
    let codes = factorize(&values, nan_is_missing)?;
    let mut ranks = vec![NONE; codes.first_seen.len()];
    let mut rows = Vec::with_capacity(array.len());
    visit_numbers(dictionary.keys(), false, false, &mut |key| {
        let code = key.map_or(NONE, |key| codes.parts[0][key as usize]);
        if code != NONE {
            ranks[code as usize] = 0;
        }
        rows.push(code);
    });
    let mut n = 0;
    for rank in &mut ranks {
        if *rank != NONE {
            *rank = n;
            n += 1;
        }
    }
    for code in &mut rows {
        if *code != NONE {
            *code = ranks[*code as usize];
        }
    }
    Ok(Ranks {
        parts: vec![rows],
        n,
    })
}

/// Codes of one column, split over several parts, numbered in the order
/// `pandas.factorize(sort=True)` and `groupby(sort=True)` use: text by code
/// point, numbers by value, categories by category order. Returns `None`
/// when text and numbers are mixed, which do not compare.
pub(crate) fn sorted_codes(
    parts: &[&Column],
    nan_is_missing: bool,
) -> Result<Option<Ranks>, String> {
    if let [part] = parts
        && let [chunk] = part.chunks.as_slice()
        && matches!(part.data_type, DataType::Dictionary(..))
        && chunk.as_any_dictionary().values().len() <= chunk.len()
    {
        return dictionary_ranks(chunk.as_ref(), nan_is_missing).map(Some);
    }
    let Some((codes, uniques)) = encode_parts_with_uniques(parts, nan_is_missing)? else {
        return Ok(None);
    };
    let n = codes.first_seen.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    if let Some(dictionaries) = dictionary_order(parts) {
        // Rank each value by its position in the shared dictionary.
        let mut position: Vec<usize> = vec![usize::MAX; n];
        if let Some(values) = dictionaries.first() {
            let mut lookup = |code: Option<u32>, at: usize| {
                if let Some(code) = code
                    && position[code as usize] == usize::MAX
                {
                    position[code as usize] = at;
                }
            };
            match &uniques {
                Uniques::Text(texts) => {
                    let index: HashMap<&str, u32> = texts
                        .iter()
                        .enumerate()
                        .map(|(c, &t)| (t, c as u32))
                        .collect();
                    let mut at = 0;
                    visit_text(values.as_ref(), &mut |value| {
                        lookup(value.and_then(|value| index.get(value).copied()), at);
                        at += 1;
                    });
                }
                Uniques::Numbers { keys, as_float } => {
                    let index: HashMap<u64, u32> = keys
                        .iter()
                        .enumerate()
                        .map(|(c, &k)| (k, c as u32))
                        .collect();
                    let mut at = 0;
                    visit_numbers(values.as_ref(), *as_float, nan_is_missing, &mut |value| {
                        lookup(value.and_then(|value| index.get(&value).copied()), at);
                        at += 1;
                    });
                }
            }
        }
        order.sort_unstable_by_key(|&code| position[code as usize]);
    } else {
        match &uniques {
            Uniques::Text(texts) => {
                order.sort_unstable_by(|&a, &b| texts[a as usize].cmp(texts[b as usize]))
            }
            Uniques::Numbers {
                keys,
                as_float: true,
            } => order.sort_unstable_by(|&a, &b| {
                f64::from_bits(keys[a as usize]).total_cmp(&f64::from_bits(keys[b as usize]))
            }),
            Uniques::Numbers {
                keys,
                as_float: false,
            } if parts.iter().all(|part| unsigned(&part.data_type)) => {
                order.sort_unstable_by_key(|&code| keys[code as usize])
            }
            Uniques::Numbers {
                keys,
                as_float: false,
            } => order.sort_unstable_by_key(|&code| keys[code as usize] as i64),
        }
    }
    let mut rank = vec![0_u32; n];
    for (position, &code) in order.iter().enumerate() {
        rank[code as usize] = position as u32;
    }
    let parts = codes
        .parts
        .into_iter()
        .map(|part| {
            part.into_iter()
                .map(|code| {
                    if code == NONE {
                        NONE
                    } else {
                        rank[code as usize]
                    }
                })
                .collect()
        })
        .collect();
    Ok(Some(Ranks { parts, n: n as u32 }))
}

/// How [`combine_ranks`] treats a missing value in one column.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingRank {
    /// The combined code is missing ([`NONE`]), as `groupby` drops the row.
    Drop,
    /// The value sorts after every other, as `sort_values` puts NaN last.
    Last,
    /// Like `Last`, with the other values in descending order.
    LastDescending,
}

/// Codes of the rows ordered lexicographically by several columns' sorted
/// codes (first column most significant), and an upper bound on them. With
/// more than one column the codes are dense.
pub(crate) fn combine_ranks(
    columns: &[(&[u32], u32)],
    missing: MissingRank,
) -> Result<(Vec<u32>, u32), String> {
    if missing != MissingRank::Drop && columns.iter().any(|&(_, n)| n == NONE) {
        return Err("too many distinct keys to reserve a missing rank".into());
    }
    let rows = columns.first().map_or(0, |(codes, _)| codes.len());
    let mapped = |codes: &[u32], n: u32| -> (Vec<u32>, u64) {
        let values = codes
            .iter()
            .map(|&code| match (code == NONE, missing) {
                (true, MissingRank::Drop) => NONE,
                (true, _) => n,
                (false, MissingRank::LastDescending) => n - 1 - code,
                (false, _) => code,
            })
            .collect();
        let width = if missing == MissingRank::Drop {
            n
        } else {
            n + 1
        };
        (values, width as u64)
    };
    let Some(((first, n_first), rest)) = columns.split_first() else {
        return Ok((Vec::new(), 0));
    };
    let (mut combined, mut n) = mapped(first, *n_first);
    for (codes, n_codes) in rest {
        let (next, width) = if missing == MissingRank::Drop {
            (Cow::Borrowed(*codes), *n_codes as u64)
        } else {
            let (values, width) = mapped(codes, *n_codes);
            (Cow::Owned(values), width)
        };
        let compound = |current: u32, value: u32| -> Option<u64> {
            (current != NONE && value != NONE).then(|| current as u64 * width + value as u64)
        };
        let span = n * width;
        if span <= (4 * rows as u64).max(1 << 20) && span <= u32::MAX as u64 {
            // Few possible combinations: mark the ones present, then number them.
            let mut dense = vec![u32::MAX; span as usize];
            for (&current, &value) in combined.iter().zip(next.iter()) {
                if let Some(key) = compound(current, value) {
                    dense[key as usize] = 0;
                }
            }
            let mut count = 0_u32;
            for slot in dense.iter_mut() {
                if *slot == 0 {
                    *slot = count;
                    count += 1;
                }
            }
            for (current, &value) in combined.iter_mut().zip(next.iter()) {
                *current = compound(*current, value).map_or(NONE, |key| dense[key as usize]);
            }
            n = count as u64;
        } else {
            let mut keys: Vec<u64> = combined
                .iter()
                .zip(next.iter())
                .filter_map(|(&current, &value)| compound(current, value))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            cardinality(keys.len())?;
            for (current, &value) in combined.iter_mut().zip(next.iter()) {
                *current = compound(*current, value).map_or(NONE, |key| {
                    keys.binary_search(&key).expect("every key was collected") as u32
                });
            }
            n = keys.len() as u64;
        }
    }
    Ok((combined, n as u32))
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
    cardinality(target_codes.first_seen.len() + data_codes.first_seen.len())?;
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
        cardinality(map.len())?;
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
    fn sorted_codes_follow_value_order_across_parts() {
        let first = column(vec![Arc::new(StringArray::from(vec![
            Some("b"),
            None,
            Some("a"),
        ]))]);
        let second = column(vec![Arc::new(StringViewArray::from(vec!["c", "a"]))]);
        let ranks = sorted_codes(&[&first, &second], true).unwrap().unwrap();
        assert_eq!(ranks.parts, vec![vec![1, NONE, 0], vec![2, 0]]);
        let numbers = column(vec![Arc::new(Float64Array::from(vec![
            2.5,
            -1.0,
            f64::NAN,
            10.0,
        ]))]);
        let ranks = sorted_codes(&[&numbers], true).unwrap().unwrap();
        assert_eq!(ranks.parts[0], vec![1, 0, NONE, 2]);
    }

    #[test]
    fn unsigned_keys_preserve_their_high_bit() {
        let values = column(vec![Arc::new(arrow_array::UInt64Array::from(vec![
            u64::MAX,
            0,
            1 << 63,
        ]))]);
        let ranks = sorted_codes(&[&values], true).unwrap().unwrap();
        assert_eq!(ranks.parts[0], vec![2, 0, 1]);
        let signed = column(vec![Arc::new(Int64Array::from(vec![-1]))]);
        assert!(group_ids(&[values], &[signed], true).is_err());
    }

    #[test]
    fn rank_capacity_is_checked_without_allocating_billions_of_rows() {
        assert!(cardinality(u32::MAX as usize + 1).is_err());
        let columns = [(&[NONE][..], u32::MAX)];
        assert!(combine_ranks(&columns, MissingRank::Last).is_err());
        assert_eq!(
            combine_ranks(&columns, MissingRank::Drop).unwrap().0,
            [NONE]
        );
    }

    #[test]
    fn categories_sort_by_category_order() {
        let keys = arrow_array::Int8Array::from(vec![0, 1, 0]);
        let values = Arc::new(StringArray::from(vec!["z", "a"]));
        let dictionary = DictionaryArray::try_new(keys, values).unwrap();
        let ranks = sorted_codes(&[&column(vec![Arc::new(dictionary)])], true)
            .unwrap()
            .unwrap();
        assert_eq!(ranks.parts[0], vec![0, 1, 0]);
    }

    #[test]
    fn combined_ranks_are_lexicographic_with_missing_dropped_or_last() {
        let road = [1, 0, 1, 0];
        let side = [0, 1, NONE, 0];
        let columns = [(&road[..], 2), (&side[..], 2)];
        assert_eq!(
            combine_ranks(&columns, MissingRank::Drop).unwrap().0,
            vec![2, 1, NONE, 0]
        );
        assert_eq!(
            combine_ranks(&columns, MissingRank::Last).unwrap().0,
            vec![2, 1, 3, 0]
        );
        let (descending, _) = combine_ranks(&columns, MissingRank::LastDescending).unwrap();
        // Road 0 (descending 1) sorts after road 1 (descending 0).
        assert_eq!(descending, vec![0, 2, 1, 3]);
    }

    #[test]
    fn numbers_convert_with_nan_for_missing() {
        let values = column(vec![Arc::new(Int64Array::from(vec![Some(3), None]))]);
        let converted = to_f64(&values).unwrap();
        assert_eq!(converted[0], 3.0);
        assert!(converted[1].is_nan());
    }
}
