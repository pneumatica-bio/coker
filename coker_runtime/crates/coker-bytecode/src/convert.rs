#![cfg_attr(not(feature = "std"), allow(dead_code))]

use super::*;

pub(crate) fn validate_embedded_qp_settings(
    settings: &EmbeddedQpSettings,
) -> Result<(), BytecodeError> {
    let positive = [
        ("termination_tolerance", settings.termination_tolerance),
        ("pmm_delta", settings.pmm_delta),
        ("pmm_rho", settings.pmm_rho),
        ("pmm_delta_min", settings.pmm_delta_min),
        ("pmm_rho_min", settings.pmm_rho_min),
        ("ldl_pivot_tolerance", settings.ldl_pivot_tolerance),
    ];
    let max_f32 = f64::from(f32::MAX);
    for (name, value) in positive {
        if !value.is_finite() || value <= 0.0 || value > max_f32 || value as f32 <= 0.0 {
            return Err(BytecodeError::Decode(format!(
                "embedded QP setting {name} must be finite and strictly positive as both f64 and f32"
            )));
        }
    }
    if settings.max_iterations == 0 {
        return Err(BytecodeError::Decode(
            "embedded QP max_iterations must allow at least one iteration".into(),
        ));
    }
    if settings.pmm_delta_min > settings.pmm_delta || settings.pmm_rho_min > settings.pmm_rho {
        return Err(BytecodeError::Decode(
            "embedded QP PMM minimums must not exceed initial values".into(),
        ));
    }
    Ok(())
}
pub(crate) fn validate_embedded_csc_pattern(
    nrows: u32,
    ncols: u32,
    indptr: &[u32],
    indices: &[u32],
    field: &'static str,
) -> Result<(), BytecodeError> {
    let nrows = usize::try_from(nrows)
        .map_err(|_| BytecodeError::Decode(format!("{field} row count exceeds usize")))?;
    let ncols = usize::try_from(ncols)
        .map_err(|_| BytecodeError::Decode(format!("{field} column count exceeds usize")))?;
    if indptr.len() != ncols + 1 {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr length must be column_count + 1"
        )));
    }
    if indptr.first().copied().unwrap_or(0) != 0 {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr must start at zero"
        )));
    }
    if indptr.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr must be nondecreasing"
        )));
    }
    if usize::try_from(*indptr.last().unwrap_or(&0))
        .map_err(|_| BytecodeError::Decode(format!("{field} terminal indptr exceeds usize")))?
        != indices.len()
    {
        return Err(BytecodeError::Decode(format!(
            "{field} terminal indptr must match the number of indices"
        )));
    }
    for col in 0..ncols {
        let start = usize::try_from(indptr[col])
            .map_err(|_| BytecodeError::Decode(format!("{field} indptr exceeds usize")))?;
        let end = usize::try_from(indptr[col + 1])
            .map_err(|_| BytecodeError::Decode(format!("{field} indptr exceeds usize")))?;
        let mut previous_row = None;
        for &row in &indices[start..end] {
            let row = usize::try_from(row)
                .map_err(|_| BytecodeError::Decode(format!("{field} row index exceeds usize")))?;
            if row >= nrows {
                return Err(BytecodeError::Decode(format!(
                    "{field} row index out of bounds"
                )));
            }
            if let Some(previous_row) = previous_row {
                if row <= previous_row {
                    return Err(BytecodeError::Decode(format!(
                        "{field} row indices must be strictly increasing within each column"
                    )));
                }
            }
            previous_row = Some(row);
        }
    }
    Ok(())
}

pub(crate) fn validate_index_entries_in_range(
    values: &[u32],
    limit: usize,
    field: &'static str,
) -> Result<(), BytecodeError> {
    for (idx, &value) in values.iter().enumerate() {
        let value = usize::try_from(value).map_err(|_| {
            BytecodeError::Decode(format!("{field} entry at index {idx} exceeds usize"))
        })?;
        if value >= limit {
            return Err(BytecodeError::Decode(format!(
                "{field} entry at index {idx} is out of bounds"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_upper_triangular_pattern(
    indptr: &[u32],
    indices: &[u32],
    field: &'static str,
) -> Result<(), BytecodeError> {
    for col in 0..indptr.len().saturating_sub(1) {
        let start = usize::try_from(indptr[col])
            .map_err(|_| BytecodeError::Decode(format!("{field} indptr exceeds usize")))?;
        let end = usize::try_from(indptr[col + 1])
            .map_err(|_| BytecodeError::Decode(format!("{field} indptr exceeds usize")))?;
        for &row in &indices[start..end] {
            let row = usize::try_from(row)
                .map_err(|_| BytecodeError::Decode(format!("{field} row index exceeds usize")))?;
            if row > col {
                return Err(BytecodeError::Decode(format!(
                    "{field} entries must be upper triangular"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_p_to_kkt_exact(
    p_cols: usize,
    p_indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    p_index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    p_to_kkt_len: usize,
    p_to_kkt_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    kkt_indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    kkt_index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
) -> Result<(), BytecodeError> {
    if p_to_kkt_len != p_indptr_at(p_cols)? {
        return Err(BytecodeError::Decode(
            "ldl_plan.p_to_kkt length must match the P sparsity pattern".to_string(),
        ));
    }
    for col in 0..p_cols {
        let p_start = p_indptr_at(col)?;
        let p_end = p_indptr_at(col + 1)?;
        let kkt_start = kkt_indptr_at(col)?;
        let kkt_end = kkt_indptr_at(col + 1)?;
        for entry in p_start..p_end {
            let mapped = p_to_kkt_at(entry)?;
            if mapped < kkt_start || mapped >= kkt_end {
                return Err(BytecodeError::Decode(
                    "ldl_plan.p_to_kkt must map each P entry into the matching KKT column"
                        .to_string(),
                ));
            }
            if kkt_index_at(mapped)? != p_index_at(entry)? {
                return Err(BytecodeError::Decode(
                    "ldl_plan.p_to_kkt must reference the matching KKT row for each P entry"
                        .to_string(),
                ));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_matrix_to_kkt_exact(
    p_cols: usize,
    row_offset: usize,
    matrix_cols: usize,
    matrix_indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    matrix_index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    mapping_len: usize,
    mapping_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    kkt_indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    kkt_index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
) -> Result<(), BytecodeError> {
    if mapping_len != matrix_indptr_at(matrix_cols)? {
        return Err(BytecodeError::Decode(
            "LDL matrix mapping length must match its sparsity pattern".to_string(),
        ));
    }
    for col in 0..matrix_cols {
        let start = matrix_indptr_at(col)?;
        let end = matrix_indptr_at(col + 1)?;
        for entry in start..end {
            let row = matrix_index_at(entry);
            let row = row?;
            let kkt_col = p_cols
                .checked_add(row_offset)
                .and_then(|v| v.checked_add(row))
                .ok_or_else(|| {
                    BytecodeError::Decode("LDL matrix KKT column exceeds usize".to_string())
                })?;
            let kkt_start = kkt_indptr_at(kkt_col)?;
            let kkt_end = kkt_indptr_at(kkt_col + 1)?;
            let mapped = mapping_at(entry)?;
            if mapped < kkt_start || mapped >= kkt_end || kkt_index_at(mapped)? != col {
                return Err(BytecodeError::Decode(
                    "LDL matrix mapping does not reference its matching KKT entry".to_string(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_rho_to_kkt_exact(
    p_cols: usize,
    a_rows: usize,
    kkt_indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    kkt_index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    rho_to_kkt_len: usize,
    rho_to_kkt_at: impl Fn(usize) -> Result<usize, BytecodeError>,
) -> Result<(), BytecodeError> {
    if rho_to_kkt_len != a_rows {
        return Err(BytecodeError::Decode(
            "ldl_plan.rho_to_kkt length must match the number of constraints".to_string(),
        ));
    }
    for row in 0..a_rows {
        let column = p_cols + row;
        let start = kkt_indptr_at(column)?;
        let end = kkt_indptr_at(column + 1)?;
        if start >= end || kkt_index_at(end - 1)? != column {
            return Err(BytecodeError::Decode(
                "ldl_plan.kkt_pattern must contain each lower KKT diagonal entry at the end of its constraint column"
                    .to_string(),
            ));
        }
        if rho_to_kkt_at(row)? != end - 1 {
            return Err(BytecodeError::Decode(
                "ldl_plan.rho_to_kkt must reference the lower KKT diagonal entries".to_string(),
            ));
        }
    }
    Ok(())
}
