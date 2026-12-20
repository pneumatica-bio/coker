#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_embedded_qp_plan_dimensions_impl(
    p_nrows: u32,
    p_ncols: u32,
    p_indptr: &[u32],
    p_indices: &[u32],
    e_nrows: u32,
    e_ncols: u32,
    e_indptr: &[u32],
    e_indices: &[u32],
    g_nrows: u32,
    g_ncols: u32,
    g_indptr: &[u32],
    g_indices: &[u32],
    kkt_nrows: u32,
    kkt_ncols: u32,
    kkt_indptr: &[u32],
    kkt_indices: &[u32],
    p_to_kkt: &[u32],
    e_to_kkt: &[u32],
    g_to_kkt: &[u32],
    rho_to_kkt: &[u32],
) -> Result<(), BytecodeError> {
    validate_embedded_csc_pattern(
        p_nrows,
        p_ncols,
        p_indptr,
        p_indices,
        "ldl_plan.p_pattern",
    )?;
    validate_embedded_csc_pattern(
        e_nrows,
        e_ncols,
        e_indptr,
        e_indices,
        "ldl_plan.e_pattern",
    )?;
    validate_embedded_csc_pattern(
        g_nrows,
        g_ncols,
        g_indptr,
        g_indices,
        "ldl_plan.g_pattern",
    )?;
    validate_embedded_csc_pattern(
        kkt_nrows,
        kkt_ncols,
        kkt_indptr,
        kkt_indices,
        "ldl_plan.kkt_pattern",
    )?;
    validate_upper_triangular_pattern(p_indptr, p_indices, "ldl_plan.p_pattern")?;
    validate_upper_triangular_pattern(kkt_indptr, kkt_indices, "ldl_plan.kkt_pattern")?;

    let p_rows = usize::try_from(p_nrows).map_err(|_| {
        BytecodeError::Decode("ldl_plan.p_pattern row count exceeds usize".to_string())
    })?;
    let p_cols = usize::try_from(p_ncols).map_err(|_| {
        BytecodeError::Decode("ldl_plan.p_pattern column count exceeds usize".to_string())
    })?;
    let e_rows = usize::try_from(e_nrows).map_err(|_| {
        BytecodeError::Decode("ldl_plan.e_pattern row count exceeds usize".to_string())
    })?;
    let e_cols = usize::try_from(e_ncols).map_err(|_| {
        BytecodeError::Decode("ldl_plan.e_pattern column count exceeds usize".to_string())
    })?;
    let g_rows = usize::try_from(g_nrows).map_err(|_| {
        BytecodeError::Decode("ldl_plan.g_pattern row count exceeds usize".to_string())
    })?;
    let g_cols = usize::try_from(g_ncols).map_err(|_| {
        BytecodeError::Decode("ldl_plan.g_pattern column count exceeds usize".to_string())
    })?;
    let kkt_rows = usize::try_from(kkt_nrows).map_err(|_| {
        BytecodeError::Decode("ldl_plan.kkt_pattern row count exceeds usize".to_string())
    })?;
    let kkt_cols = usize::try_from(kkt_ncols).map_err(|_| {
        BytecodeError::Decode("ldl_plan.kkt_pattern column count exceeds usize".to_string())
    })?;

    if p_rows != p_cols {
        return Err(BytecodeError::Decode(
            "p_pattern must be square for embedded LDL".to_string(),
        ));
    }
    if e_cols != p_cols || g_cols != p_cols {
        return Err(BytecodeError::Decode(
            "E and G patterns must have the same column count as P".to_string(),
        ));
    }
    let constraint_rows = e_rows
        .checked_add(g_rows)
        .ok_or_else(|| BytecodeError::Decode("constraint dimensions overflow".to_string()))?;
    if kkt_rows != p_rows + constraint_rows || kkt_cols != p_rows + constraint_rows {
        return Err(BytecodeError::Decode(
            "kkt_pattern dimensions must match canonical E/G dimensions".to_string(),
        ));
    }

    let p_nnz = p_indices.len();
    let e_nnz = e_indices.len();
    let g_nnz = g_indices.len();
    let kkt_nnz = kkt_indices.len();
    let mut p_diagonal_count = 0usize;
    for column in 0..p_cols {
        let start = usize::try_from(p_indptr[column]).map_err(|_| BytecodeError::Decode("ldl_plan.p_pattern indptr exceeds usize".to_string()))?;
        let end = usize::try_from(p_indptr[column + 1]).map_err(|_| BytecodeError::Decode("ldl_plan.p_pattern indptr exceeds usize".to_string()))?;
        if !p_indices[start..end].iter().any(|&row| row as usize == column) {
            return Err(BytecodeError::Decode("ldl_plan.p_pattern must contain every diagonal entry".to_string()));
        }
        p_diagonal_count += 1;
    }
    let expected_kkt_nnz = p_nnz
        .checked_add(p_cols - p_diagonal_count)
        .and_then(|value| value.checked_add(e_nnz))
        .and_then(|value| value.checked_add(g_nnz))
        .and_then(|value| value.checked_add(constraint_rows))
        .ok_or_else(|| BytecodeError::Decode("ldl_plan.kkt_pattern nnz exceeds usize".to_string()))?;
    if kkt_nnz != expected_kkt_nnz {
        return Err(BytecodeError::Decode(
            "ldl_plan.kkt_pattern nnz does not match P, E, and G".to_string(),
        ));
    }
    validate_index_entries_in_range(rho_to_kkt, kkt_nnz, "ldl_plan.rho_to_kkt")?;

    validate_p_to_kkt_exact(
        p_cols,
        |index| {
            usize::try_from(p_indptr[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.p_pattern indptr exceeds usize".to_string())
            })
        },
        |index| {
            usize::try_from(p_indices[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.p_pattern indices exceed usize".to_string())
            })
        },
        p_to_kkt.len(),
        |index| {
            usize::try_from(p_to_kkt[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.p_to_kkt entry exceeds usize".to_string())
            })
        },
        |index| {
            usize::try_from(kkt_indptr[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.kkt_pattern indptr exceeds usize".to_string())
            })
        },
        |index| {
            usize::try_from(kkt_indices[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.kkt_pattern indices exceed usize".to_string())
            })
        },
    )?;
    validate_matrix_to_kkt_exact(
        p_cols,
        0,
        e_cols,
        |index| usize::try_from(e_indptr[index]).map_err(|_| BytecodeError::Decode("E indptr exceeds usize".into())),
        |index| usize::try_from(e_indices[index]).map_err(|_| BytecodeError::Decode("E indices exceed usize".into())),
        e_to_kkt.len(),
        |index| usize::try_from(e_to_kkt[index]).map_err(|_| BytecodeError::Decode("E mapping exceeds usize".into())),
        |index| usize::try_from(kkt_indptr[index]).map_err(|_| BytecodeError::Decode("KKT indptr exceeds usize".into())),
        |index| usize::try_from(kkt_indices[index]).map_err(|_| BytecodeError::Decode("KKT indices exceed usize".into())),
    )?;
    validate_matrix_to_kkt_exact(
        p_cols,
        e_rows,
        g_cols,
        |index| usize::try_from(g_indptr[index]).map_err(|_| BytecodeError::Decode("G indptr exceeds usize".into())),
        |index| usize::try_from(g_indices[index]).map_err(|_| BytecodeError::Decode("G indices exceed usize".into())),
        g_to_kkt.len(),
        |index| usize::try_from(g_to_kkt[index]).map_err(|_| BytecodeError::Decode("G mapping exceeds usize".into())),
        |index| usize::try_from(kkt_indptr[index]).map_err(|_| BytecodeError::Decode("KKT indptr exceeds usize".into())),
        |index| usize::try_from(kkt_indices[index]).map_err(|_| BytecodeError::Decode("KKT indices exceed usize".into())),
    )?;
    validate_rho_to_kkt_exact(
        p_cols,
        e_rows.checked_add(g_rows).ok_or_else(|| {
            BytecodeError::Decode("canonical constraint count exceeds usize".to_string())
        })?,
        |index| {
            usize::try_from(kkt_indptr[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.kkt_pattern indptr exceeds usize".to_string())
            })
        },
        |index| {
            usize::try_from(kkt_indices[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.kkt_pattern indices exceed usize".to_string())
            })
        },
        rho_to_kkt.len(),
        |index| {
            usize::try_from(rho_to_kkt[index]).map_err(|_| {
                BytecodeError::Decode("ldl_plan.rho_to_kkt entry exceeds usize".to_string())
            })
        },
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_csc_structure(
    indptr_len: usize,
    indices_len: usize,
    indptr_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    index_at: impl Fn(usize) -> Result<usize, BytecodeError>,
    nrows: usize,
    ncols: usize,
    upper_triangular: bool,
    field: &'static str,
) -> Result<(), BytecodeError> {
    if indptr_len != ncols + 1 {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr length must equal columns + 1"
        )));
    }
    if indptr_at(0)? != 0 {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr must start at zero"
        )));
    }
    if indptr_at(ncols)? != indices_len {
        return Err(BytecodeError::Decode(format!(
            "{field} indptr terminal offset must match index count"
        )));
    }
    for col in 0..ncols {
        let start = indptr_at(col)?;
        let end = indptr_at(col + 1)?;
        if start > end || end > indices_len {
            return Err(BytecodeError::Decode(format!(
                "{field} indptr entries must stay in bounds"
            )));
        }
        let mut previous_row = None;
        for index in start..end {
            let row = index_at(index)?;
            if row >= nrows {
                return Err(BytecodeError::Decode(format!(
                    "{field} row index out of bounds"
                )));
            }
            if upper_triangular && row > col {
                return Err(BytecodeError::Decode(format!(
                    "{field} entries must be upper triangular"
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

pub(crate) fn validate_ldl_symbolic_l(
    symbolic_l: &LdlSymbolicL,
    kkt_pattern: &EmbeddedCscPattern,
) -> Result<(), BytecodeError> {
    symbolic_l
        .l_pattern
        .validate("ldl_plan.symbolic_l.l_pattern")?;
    let kkt_nrows = usize::try_from(kkt_pattern.nrows).map_err(|_| {
        BytecodeError::Decode("ldl_plan.kkt_pattern row count exceeds usize".to_string())
    })?;
    let kkt_ncols = usize::try_from(kkt_pattern.ncols).map_err(|_| {
        BytecodeError::Decode("ldl_plan.kkt_pattern column count exceeds usize".to_string())
    })?;
    if symbolic_l.l_pattern.nrows != kkt_pattern.nrows
        || symbolic_l.l_pattern.ncols != kkt_pattern.ncols
    {
        return Err(BytecodeError::Decode(
            "ldl_plan.symbolic_l.l_pattern dimensions must match the KKT pattern".to_string(),
        ));
    }
    if symbolic_l.etree.len() != kkt_ncols {
        return Err(BytecodeError::Decode(
            "ldl_plan.symbolic_l.etree length must match the KKT column count".to_string(),
        ));
    }
    validate_csc_structure(
        symbolic_l.l_pattern.indptr.len(),
        symbolic_l.l_pattern.indices.len(),
        |index| {
            usize::try_from(symbolic_l.l_pattern.indptr[index]).map_err(|_| {
                BytecodeError::Decode(
                    "ldl_plan.symbolic_l.l_pattern indptr exceeds usize".to_string(),
                )
            })
        },
        |index| {
            usize::try_from(symbolic_l.l_pattern.indices[index]).map_err(|_| {
                BytecodeError::Decode(
                    "ldl_plan.symbolic_l.l_pattern indices exceed usize".to_string(),
                )
            })
        },
        kkt_nrows,
        kkt_ncols,
        false,
        "ldl_plan.symbolic_l.l_pattern",
    )?;
    for col in 0..kkt_ncols {
        let start = usize::try_from(symbolic_l.l_pattern.indptr[col]).map_err(|_| {
            BytecodeError::Decode(
                "ldl_plan.symbolic_l.l_pattern indptr exceeds usize".to_string(),
            )
        })?;
        let end = usize::try_from(symbolic_l.l_pattern.indptr[col + 1]).map_err(|_| {
            BytecodeError::Decode(
                "ldl_plan.symbolic_l.l_pattern indptr exceeds usize".to_string(),
            )
        })?;
        for row in &symbolic_l.l_pattern.indices[start..end] {
            let row = usize::try_from(*row).map_err(|_| {
                BytecodeError::Decode(
                    "ldl_plan.symbolic_l.l_pattern indices exceed usize".to_string(),
                )
            })?;
            if row <= col {
                return Err(BytecodeError::Decode(
                    "ldl_plan.symbolic_l.l_pattern must store strictly lower-triangular rows"
                        .to_string(),
                ));
            }
        }
        let parent = symbolic_l.etree[col];
        if parent != u32::MAX {
            let parent = usize::try_from(parent).map_err(|_| {
                BytecodeError::Decode("ldl_plan.symbolic_l.etree entry exceeds usize".to_string())
            })?;
            if parent >= kkt_ncols || parent <= col {
                return Err(BytecodeError::Decode(
                    "ldl_plan.symbolic_l.etree parents must point to a later KKT column or u32::MAX"
                        .to_string(),
                ));
            }
        }
    }
    for col in 0..kkt_ncols {
        let mut cursor = symbolic_l.etree[col];
        let mut steps = 0usize;
        while cursor != u32::MAX {
            let parent = usize::try_from(cursor).map_err(|_| {
                BytecodeError::Decode("ldl_plan.symbolic_l.etree entry exceeds usize".to_string())
            })?;
            steps += 1;
            if steps > kkt_ncols {
                return Err(BytecodeError::Decode(
                    "ldl_plan.symbolic_l.etree must be acyclic".to_string(),
                ));
            }
            cursor = symbolic_l.etree[parent];
        }
    }
    Ok(())
}


pub(crate) fn validate_qp_ldl_plan(
    plan: &QpLdlPlan,
) -> Result<(), BytecodeError> {
    plan.p_pattern.validate("ldl_plan.p_pattern")?;
    plan.e_pattern.validate("ldl_plan.e_pattern")?;
    plan.g_pattern.validate("ldl_plan.g_pattern")?;
    validate_embedded_qp_plan_dimensions_impl(
        plan.p_pattern.nrows,
        plan.p_pattern.ncols,
        &plan.p_pattern.indptr,
        &plan.p_pattern.indices,
        plan.e_pattern.nrows,
        plan.e_pattern.ncols,
        &plan.e_pattern.indptr,
        &plan.e_pattern.indices,
        plan.g_pattern.nrows,
        plan.g_pattern.ncols,
        &plan.g_pattern.indptr,
        &plan.g_pattern.indices,
        plan.kkt_pattern.nrows,
        plan.kkt_pattern.ncols,
        &plan.kkt_pattern.indptr,
        &plan.kkt_pattern.indices,
        &plan.p_to_kkt,
        &plan.e_to_kkt,
        &plan.g_to_kkt,
        &plan.rho_to_kkt,
    )?;
    plan.symbolic_l.validate(&plan.kkt_pattern)
}

