//! Direct QP layer planning.

use crate::symbolic_qp::{SymbolicQpDeclaration, SymbolicQpLowering};
use crate::{typed_dag, CompileError};
use coker_bytecode::{
    EmbeddedCscPattern, EmbeddedQpSettings, LdlSymbolicL, QpCanonicalUpdate, QpCanonicalUpdates,
    QpCoefficientTarget, QpCoefficients, QpLayer, QpLdlPlan, QpSolverPlan, QpWorkspaceRegion,
};
use core::mem::{align_of, size_of};

/// A descriptor whose source input is resolved against serialized program inputs
/// once ordinary emission has assigned workspace offsets.
///
/// `source_workspace_offset` is materialized later as a byte offset in the
/// program frame, matching the canonical wide bytecode descriptor. Compact
/// archives perform their scalar-unit conversion at finalization.
#[derive(Debug, Clone)]
pub(crate) struct PendingQpDescriptor {
    pub target: QpCoefficientTarget,
    pub source_input: u32,
    pub source_start: u32,
    pub destinations: Vec<u32>,
    pub scale: f32,
    pub sign: i8,
    pub accumulate: bool,
}
/// Builds the private direct-QP planning record and turns it into a layer.
///
/// Coefficient values are populated by the ordinary layers at the output
/// workspace offsets associated with the six declaration labels.  The layer
/// therefore contains only immutable defaults plus target-tagged descriptors;
/// no evaluator executable or call indirection is retained.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_symbolic_qp_layer(
    program: &coker_bytecode::Program,
    dag: &typed_dag::TypedDag,
    declaration: &SymbolicQpDeclaration,
    lowering: &SymbolicQpLowering,
    settings: EmbeddedQpSettings,
    pending: Vec<PendingQpDescriptor>,
    bases: [Vec<f64>; 6],
    r_base: f64,
) -> Result<QpLayer, CompileError> {
    let equality_count = declaration.equality_count;
    let inequality_count = declaration.inequality_count;
    let input_offsets = dag
        .inputs
        .iter()
        .zip(program.input_specs.iter())
        .map(|(input, spec)| (input.node, spec.workspace_offset.checked_mul(4)))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mutable = Vec::new();
    let mut coefficient_end = 0u32;
    for spec in program.output_specs.iter() {
        let offset = spec
            .workspace_offset
            .checked_mul(4)
            .ok_or(CompileError::InvalidField {
                field: "outputs",
                reason: "workspace offset overflows",
            })?;
        let bytes = u32::from(spec.length)
            .checked_mul(4)
            .ok_or(CompileError::InvalidField {
                field: "outputs",
                reason: "workspace length overflows",
            })?;
        coefficient_end = coefficient_end.max(offset.checked_add(bytes).ok_or(
            CompileError::InvalidField {
                field: "outputs",
                reason: "workspace region overflows",
            },
        )?);
    }
    let mut by_label = std::collections::BTreeMap::new();
    for (node, spec) in dag.outputs.iter().zip(program.output_specs.iter()) {
        if by_label.insert(node.label.as_str(), spec).is_some() {
            return Err(CompileError::InvalidField {
                field: "outputs",
                reason: "coefficient evaluator output labels must be unique",
            });
        }
    }
    let mut lowered = Vec::new();
    for descriptor in pending {
        for (offset, &destination) in descriptor.destinations.iter().enumerate() {
            lowered.push(PendingQpDescriptor {
                target: descriptor.target,
                source_input: descriptor.source_input,
                source_start: descriptor.source_start + offset as u32,
                destinations: vec![destination],
                scale: descriptor.scale,
                sign: descriptor.sign,
                accumulate: descriptor.accumulate,
            });
        }
    }
    for (output, target) in lowering.outputs.iter().zip([
        QpCoefficientTarget::P,
        QpCoefficientTarget::E,
        QpCoefficientTarget::G,
        QpCoefficientTarget::Q,
        QpCoefficientTarget::D,
        QpCoefficientTarget::H,
        QpCoefficientTarget::R,
    ]) {
        if output.length == 0 || !output.emitted {
            continue;
        }
        let Some(spec) = by_label.get(output.label.as_str()) else {
            continue;
        };
        let source_workspace_offset =
            spec.workspace_offset
                .checked_mul(4)
                .ok_or(CompileError::InvalidField {
                    field: "outputs",
                    reason: "workspace offset overflows",
                })?;
        lowered.push(PendingQpDescriptor {
            target,
            source_input: u32::MAX,
            source_start: source_workspace_offset,
            destinations: (0..output.length).collect(),
            scale: 1.0,
            sign: 1,
            accumulate: false,
        });
    }
    let mut updates = QpCanonicalUpdates {
        p: Vec::new(),
        e: Vec::new(),
        g: Vec::new(),
        q: Vec::new(),
        d: Vec::new(),
        h: Vec::new(),
        r: Vec::new(),
    };
    for descriptor in lowered {
        let source_workspace_offset = if descriptor.source_input == u32::MAX {
            descriptor.source_start
        } else {
            input_offsets
                .get(&descriptor.source_input)
                .and_then(|offset| *offset)
                .ok_or(CompileError::InvalidField {
                    field: "canonical_updates",
                    reason: "source input is not present in serialized evaluator inputs",
                })?
        };
        let update = QpCanonicalUpdate {
            source_workspace_offset,
            source_start: if descriptor.source_input == u32::MAX {
                0
            } else {
                descriptor.source_start
            },
            destinations: descriptor.destinations,
            scale: descriptor.scale,
            sign: descriptor.sign,
            accumulate: descriptor.accumulate,
        };
        match descriptor.target {
            QpCoefficientTarget::P => updates.p.push(update),
            QpCoefficientTarget::E => updates.e.push(update),
            QpCoefficientTarget::G => updates.g.push(update),
            QpCoefficientTarget::Q => updates.q.push(update),
            QpCoefficientTarget::D => updates.d.push(update),
            QpCoefficientTarget::H => updates.h.push(update),
            QpCoefficientTarget::R => updates.r.push(update),
        }
    }
    let kkt = lowering.kkt_pattern.clone();
    let p_to_kkt = lowering.p_to_kkt.clone();
    let e_to_kkt = lowering.e_to_kkt.clone();
    let g_to_kkt = lowering.g_to_kkt.clone();
    let n = declaration.n as usize;
    let k = n + equality_count as usize + inequality_count as usize;
    let rho_to_kkt = (n..k)
        .map(|column| {
            lowering.kkt_pattern.indices[lowering.kkt_pattern.indptr[column] as usize
                ..lowering.kkt_pattern.indptr[column + 1] as usize]
                .iter()
                .position(|&row| row as usize == column)
                .map(|offset| lowering.kkt_pattern.indptr[column] + offset as u32)
                .ok_or(CompileError::InvalidField {
                    field: "kkt_pattern",
                    reason: "every canonical constraint must have a KKT diagonal",
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let kkt_pattern = coker_qp::CscPattern::new(
        k,
        k,
        &lowering.kkt_pattern.indptr,
        &lowering.kkt_pattern.indices,
    );
    let (amd_permutation, amd_inverse) = amd_ordering(kkt_pattern)?;
    let (ordered_indptr, ordered_indices, ordered_source_slots) =
        permute_upper_pattern(kkt_pattern, &amd_inverse)?;
    let ordered_kkt_pattern = coker_qp::CscPattern::new(k, k, &ordered_indptr, &ordered_indices);
    let mut etree = vec![u32::MAX; k];
    let mut l_indptr = vec![0u32; k + 1];
    let mut flags = vec![0u32; k];
    coker_qp::analyze_upper(ordered_kkt_pattern, &mut etree, &mut l_indptr, &mut flags).map_err(
        |_| CompileError::InvalidField {
            field: "embedded_plan",
            reason: "KKT symbolic analysis failed",
        },
    )?;
    let l_nnz = *l_indptr.last().unwrap_or(&0) as usize;
    let mut l_indices = vec![0u32; l_nnz];
    let mut l_values = vec![0.0f32; l_nnz];
    // This identity-valued skeleton discovers L's row indices only, not the
    // numerical Hessian. Source extraction retains exact-zero P diagonals for
    // unused declared coordinates so their structural planning is nonsingular.
    let mut kkt_values = vec![0.0f32; lowering.kkt_pattern.indices.len()];
    for col in 0..k {
        let start = lowering.kkt_pattern.indptr[col] as usize;
        for (offset, &row) in lowering.kkt_pattern.indices
            [start..lowering.kkt_pattern.indptr[col + 1] as usize]
            .iter()
            .enumerate()
        {
            if row as usize == col {
                kkt_values[start + offset] = 1.0;
            }
        }
    }
    let mut d = vec![0.0f32; k];
    let mut work = vec![0.0f32; k];
    let mut pattern = vec![0u32; k];
    let mut factor_flags = vec![0u32; k];
    let mut column_counts = vec![0u32; k];
    coker_qp::factor_upper(
        coker_qp::CscMatrix::new(kkt_pattern, &kkt_values),
        coker_qp::LdlSymbolic::with_permutation(&etree, &l_indptr, &amd_permutation, &amd_inverse),
        &mut coker_qp::LdlNumeric {
            l_row_indices: &mut l_indices,
            l_values: &mut l_values,
            d: &mut d,
            work: &mut work,
            pattern: &mut pattern,
            flag: &mut factor_flags,
            column_counts: &mut column_counts,
        },
        1.0e-6,
    )
    .map_err(|_| CompileError::InvalidField {
        field: "embedded_plan",
        reason: "KKT symbolic factorization failed",
    })?;
    let symbolic_l = LdlSymbolicL {
        l_pattern: EmbeddedCscPattern {
            nrows: k as u32,
            ncols: k as u32,
            nnz: l_indices.len() as u32,
            indptr: l_indptr,
            indices: l_indices,
        },
        etree,
    };
    let ldl_plan = QpLdlPlan {
        e_pattern: lowering.e_pattern.clone(),
        g_pattern: lowering.g_pattern.clone(),
        p_pattern: lowering.p_pattern.clone(),
        kkt_pattern: kkt,
        p_to_kkt,
        e_to_kkt,
        g_to_kkt,
        rho_to_kkt,
        ordered_kkt_pattern: EmbeddedCscPattern {
            nrows: k as u32,
            ncols: k as u32,
            nnz: ordered_indices.len() as u32,
            indptr: ordered_indptr,
            indices: ordered_indices,
        },
        ordered_kkt_source_slots: ordered_source_slots,
        symbolic_l,
    };
    let solver_plan = compute_qp_program_workspace(
        &lowering.p_pattern,
        &ldl_plan.e_pattern,
        &ldl_plan.g_pattern,
        &ldl_plan,
        equality_count as usize,
        inequality_count as usize,
        &settings,
        amd_permutation,
        amd_inverse,
    )?;
    let output_len = checked_qp_u32((n + 1) * 4, "output_region")?;
    let state_base = coefficient_end
        .checked_add(output_len)
        .ok_or(CompileError::InvalidField {
            field: "state_region",
            reason: "state base overflows",
        })?;
    let solver_base = align_up_checked(
        state_base as usize + 1,
        solver_plan.workspace_alignment as usize,
        "solver_region",
    )?;
    let solver_base = checked_qp_u32(solver_base, "solver_region")?;
    let canonical_e_pattern = solver_plan.ldl_plan.e_pattern.clone();
    let canonical_g_pattern = solver_plan.ldl_plan.g_pattern.clone();
    let solver_len = solver_plan.total_bytes;
    let [p_base, e_base, g_base, q_base, d_base, h_base] = bases;
    Ok(QpLayer::new(
        declaration.n,
        equality_count + inequality_count,
        lowering.p_pattern.clone(),
        canonical_e_pattern,
        canonical_g_pattern,
        settings,
        solver_plan,
        QpCoefficients {
            p: p_base,
            q: q_base,
            e: e_base,
            g: g_base,
            d: d_base,
            h: h_base,
            r: r_base,
            mutable,
            updates,
        },
        QpWorkspaceRegion {
            byte_offset: 0,
            byte_len: coefficient_end,
        },
        QpWorkspaceRegion {
            byte_offset: coefficient_end,
            byte_len: output_len,
        },
        QpWorkspaceRegion {
            byte_offset: state_base,
            byte_len: 1,
        },
        QpWorkspaceRegion {
            byte_offset: solver_base,
            byte_len: solver_len,
        },
    ))
}

fn amd_ordering(pattern: coker_qp::CscPattern<'_>) -> Result<(Vec<u32>, Vec<u32>), CompileError> {
    let n = pattern.columns();
    let edge_capacity = n
        .checked_mul(n.saturating_sub(1))
        .ok_or(CompileError::InvalidField {
            field: "kkt_pattern",
            reason: "AMD ordering workspace overflows",
        })?;
    let mut permutation = vec![0; n];
    let mut inverse = vec![0; n];
    let mut head = vec![0; n];
    let mut edge_to = vec![0; edge_capacity];
    let mut edge_next = vec![0; edge_capacity];
    let mut degree = vec![0; n];
    let mut marker = vec![0; n];
    let mut neighbors = vec![0; n];
    coker_qp::amd_order(
        pattern,
        &mut permutation,
        &mut inverse,
        &mut head,
        &mut edge_to,
        &mut edge_next,
        &mut degree,
        &mut marker,
        &mut neighbors,
    )
    .map_err(|_| CompileError::InvalidField {
        field: "kkt_pattern",
        reason: "AMD ordering failed",
    })?;
    Ok((permutation, inverse))
}

type OrderedKktPattern = (Vec<u32>, Vec<u32>, Vec<u32>);

fn permute_upper_pattern(
    pattern: coker_qp::CscPattern<'_>,
    inverse: &[u32],
) -> Result<OrderedKktPattern, CompileError> {
    let n = pattern.columns();
    if inverse.len() != n {
        return Err(CompileError::InvalidField {
            field: "kkt_pattern",
            reason: "AMD inverse permutation dimension mismatch",
        });
    }
    let mut columns = vec![Vec::new(); n];
    for column in 0..n {
        let permuted_column = inverse[column] as usize;
        for slot in pattern
            .column_range(column)
            .map_err(|_| CompileError::InvalidField {
                field: "kkt_pattern",
                reason: "invalid KKT CSC structure",
            })?
        {
            let row = pattern.row_indices()[slot] as usize;
            let permuted_row = inverse
                .get(row)
                .copied()
                .ok_or(CompileError::InvalidField {
                    field: "kkt_pattern",
                    reason: "AMD inverse permutation index out of bounds",
                })? as usize;
            let (target_row, target_column) = if permuted_row <= permuted_column {
                (permuted_row, permuted_column)
            } else {
                (permuted_column, permuted_row)
            };
            columns[target_column].push((target_row as u32, slot as u32));
        }
    }
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(pattern.nnz());
    let mut source_slots = Vec::with_capacity(pattern.nnz());
    indptr.push(0);
    for rows in &mut columns {
        rows.sort_unstable_by_key(|&(row, _)| row);
        for &(row, source_slot) in rows.iter() {
            indices.push(row);
            source_slots.push(source_slot);
        }
        indptr.push(
            u32::try_from(indices.len()).map_err(|_| CompileError::InvalidField {
                field: "kkt_pattern",
                reason: "permuted KKT nonzero count overflows",
            })?,
        );
    }
    Ok((indptr, indices, source_slots))
}
#[allow(clippy::too_many_arguments)]
fn compute_qp_program_workspace(
    p_pattern: &EmbeddedCscPattern,
    e_pattern: &EmbeddedCscPattern,
    g_pattern: &EmbeddedCscPattern,
    ldl_plan: &QpLdlPlan,
    p: usize,
    mi: usize,
    settings: &coker_bytecode::EmbeddedQpSettings,
    amd_permutation: Vec<u32>,
    amd_inverse: Vec<u32>,
) -> Result<QpSolverPlan, CompileError> {
    let n = p_pattern.ncols as usize;
    let m = e_pattern.nrows as usize + g_pattern.nrows as usize;
    let k = n
        .checked_add(p)
        .and_then(|v| v.checked_add(mi))
        .ok_or(CompileError::InvalidField {
            field: "embedded_plan.arena",
            reason: "dimensions overflow usize",
        })?;
    if e_pattern.nrows as usize != p || g_pattern.nrows as usize != mi {
        return Err(CompileError::InvalidField {
            field: "embedded_plan.arena",
            reason: "E/G dimensions mismatch",
        });
    }
    let nnz = ldl_plan.kkt_pattern.indices.len();
    let l_nnz = ldl_plan.symbolic_l.l_pattern.indices.len();
    let mut offset = 0usize;
    let mut workspace_alignment = 1usize;
    macro_rules! region {
        ($name:literal, $ty:ty, $count:expr) => {
            push_qp_solver_region::<$ty>(&mut offset, &mut workspace_alignment, $count, $name)?
        };
    }
    let primal = region!("embedded_plan.arena.primal", f32, n);
    let dual = region!("embedded_plan.arena.dual", f32, m);
    let kkt_values = region!("embedded_plan.arena.kkt_values", f32, nnz);
    let rhs = region!("embedded_plan.arena.rhs", f32, k);
    let ldl_scratch = region!("embedded_plan.arena.ldl_scratch", f32, k);
    let ldl_d = region!("embedded_plan.arena.ldl_d", f32, k);
    let ldl_work = region!("embedded_plan.arena.ldl_work", f32, k);
    let ldl_pattern = region!("embedded_plan.arena.ldl_pattern", u32, k);
    let ldl_flag = region!("embedded_plan.arena.ldl_flag", u32, k);
    let ldl_column_counts = region!("embedded_plan.arena.ldl_column_counts", u32, k);
    let ldl_row_indices = region!("embedded_plan.arena.ldl_row_indices", u32, l_nnz);
    let ldl_values = region!("embedded_plan.arena.ldl_values", f32, l_nnz);
    let p_values = region!("embedded_plan.arena.p_values", f32, p_pattern.indices.len());
    let e_values = region!("embedded_plan.arena.e_values", f32, e_pattern.indices.len());
    let g_values = region!("embedded_plan.arena.g_values", f32, g_pattern.indices.len());
    let linear = region!("embedded_plan.arena.linear", f32, n);
    let equality_rhs = region!("embedded_plan.arena.equality_rhs", f32, p);
    let inequality_rhs = region!("embedded_plan.arena.inequality_rhs", f32, mi);
    let equality_scratch = region!("embedded_plan.arena.equality_scratch", f32, p);
    let inequality_scratch = region!("embedded_plan.arena.inequality_scratch", f32, mi);
    let x = region!("embedded_plan.arena.x", f32, n);
    let y = region!("embedded_plan.arena.y", f32, m);
    let z = region!("embedded_plan.arena.z", f32, mi);
    let s = region!("embedded_plan.arena.s", f32, mi);
    let dz = region!("embedded_plan.arena.dz", f32, mi);
    let ds = region!("embedded_plan.arena.ds", f32, mi);
    let corrector = region!("embedded_plan.arena.corrector", f32, mi);
    let dy = region!("embedded_plan.arena.dy", f32, p);
    let predictor = region!("embedded_plan.arena.predictor", f32, k);
    let primal_residual = region!("embedded_plan.arena.primal_residual", f32, p + mi);
    let dual_residual = region!("embedded_plan.arena.dual_residual", f32, n);

    let total_bytes = align_up_checked(
        offset,
        workspace_alignment,
        "embedded_plan.arena.total_bytes",
    )?;
    Ok(QpSolverPlan {
        abi_version: QpSolverPlan::ABI_VERSION,
        profile: QpSolverPlan::PROFILE,
        version: QpSolverPlan::VERSION,
        parameters: settings.clone(),
        total_bytes: checked_qp_u32(total_bytes, "embedded_plan.total_bytes")?,
        workspace_alignment: checked_qp_u32(
            workspace_alignment,
            "embedded_plan.workspace_alignment",
        )?,
        p_values_offset: p_values.0,
        p_values_len: p_values.1,
        e_values_offset: e_values.0,
        e_values_len: e_values.1,
        retained: None,
        g_values_offset: g_values.0,
        g_values_len: g_values.1,
        linear_offset: linear.0,
        linear_len: linear.1,
        equality_rhs_offset: equality_rhs.0,
        equality_rhs_len: equality_rhs.1,
        inequality_rhs_offset: inequality_rhs.0,
        inequality_rhs_len: inequality_rhs.1,
        equality_scratch_offset: equality_scratch.0,
        equality_scratch_len: equality_scratch.1,
        inequality_scratch_offset: inequality_scratch.0,
        inequality_scratch_len: inequality_scratch.1,
        primal_offset: primal.0,
        primal_len: primal.1,
        dual_offset: dual.0,
        dual_len: dual.1,
        kkt_values_offset: kkt_values.0,
        kkt_values_len: kkt_values.1,
        rhs_offset: rhs.0,
        rhs_len: rhs.1,
        ldl_scratch_offset: ldl_scratch.0,
        ldl_scratch_len: ldl_scratch.1,
        ldl_d_offset: ldl_d.0,
        ldl_d_len: ldl_d.1,
        ldl_work_offset: ldl_work.0,
        ldl_work_len: ldl_work.1,
        ldl_pattern_offset: ldl_pattern.0,
        ldl_pattern_len: ldl_pattern.1,
        ldl_flag_offset: ldl_flag.0,
        ldl_flag_len: ldl_flag.1,
        ldl_column_counts_offset: ldl_column_counts.0,
        ldl_column_counts_len: ldl_column_counts.1,
        ldl_row_indices_offset: ldl_row_indices.0,
        ldl_row_indices_len: ldl_row_indices.1,
        ldl_values_offset: ldl_values.0,
        ldl_values_len: ldl_values.1,
        x_offset: x.0,
        x_len: x.1,
        y_offset: y.0,
        y_len: y.1,
        z_offset: z.0,
        z_len: z.1,
        s_offset: s.0,
        s_len: s.1,
        dz_offset: dz.0,
        dz_len: dz.1,
        ds_offset: ds.0,
        ds_len: ds.1,
        corrector_offset: corrector.0,
        corrector_len: corrector.1,
        dy_offset: dy.0,
        dy_len: dy.1,
        predictor_offset: predictor.0,
        predictor_len: predictor.1,
        primal_residual_offset: primal_residual.0,
        primal_residual_len: primal_residual.1,
        dual_residual_offset: dual_residual.0,
        dual_residual_len: dual_residual.1,
        ldl_plan: ldl_plan.clone(),
        equality_count: p as u32,
        inequality_count: mi as u32,
        amd_permutation,
        amd_inverse,
    })
}

fn push_qp_solver_region<T>(
    offset: &mut usize,
    workspace_alignment: &mut usize,
    count: usize,
    field: &'static str,
) -> Result<(u32, u32), CompileError> {
    let alignment = align_of::<T>();
    let byte_len = count
        .checked_mul(size_of::<T>())
        .ok_or(CompileError::InvalidField {
            field,
            reason: "arena region length overflow",
        })?;
    *workspace_alignment = (*workspace_alignment).max(alignment);
    let byte_offset = align_up_checked(*offset, alignment, field)?;
    *offset = byte_offset
        .checked_add(byte_len)
        .ok_or(CompileError::InvalidField {
            field,
            reason: "arena region end overflow",
        })?;
    Ok((
        checked_qp_u32(byte_offset, field)?,
        checked_qp_u32(byte_len, field)?,
    ))
}

fn align_up_checked(
    value: usize,
    alignment: usize,
    field: &'static str,
) -> Result<usize, CompileError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CompileError::InvalidField {
            field,
            reason: "alignment must be a nonzero power of two",
        });
    }
    value
        .checked_add(alignment - 1)
        .map(|aligned| aligned & !(alignment - 1))
        .ok_or(CompileError::InvalidField {
            field,
            reason: "arena layout overflow",
        })
}
fn checked_qp_u32(value: usize, field: &'static str) -> Result<u32, CompileError> {
    u32::try_from(value).map_err(|_| CompileError::InvalidField {
        field,
        reason: "value exceeds u32",
    })
}
