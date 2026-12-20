//! Ordinary/private-QP composition, workspace planning, and archive finalization.

mod outputs;

use crate::{
    align_up_workspace, diagnostics, elapsed_ns, emitter, typed_dag, CompileError,
    CompiledArtifact, DirectQpBuild, ModuleComposition, PrivateQpProgram,
};
use coker_bytecode::EmbeddedQpSettings;
use core::mem::size_of;
use outputs::{attach_qp_outputs, qp_output_layout, qp_postsolve_dag};

/// Compiles ordinary programs and private QP programs into one standard module.
pub fn compile_module_composition(
    composition: &ModuleComposition,
    settings: coker_bytecode::EmbeddedQpSettings,
) -> Result<CompiledArtifact, CompileError> {
    compile_module_composition_with_profile(
        composition,
        settings,
        coker_bytecode::BytecodeProfile::Standard,
    )
}

/// Compiles a module with an explicit bytecode profile. Autodiff profiles are
/// checked and serialized as caller-owned memory maps before archive binding.
pub fn compile_module_composition_with_profile(
    composition: &ModuleComposition,
    settings: coker_bytecode::EmbeddedQpSettings,
    profile: coker_bytecode::BytecodeProfile,
) -> Result<CompiledArtifact, CompileError> {
    compile_module_composition_profiled(composition, settings, profile)
        .map(|(artifact, _)| artifact)
}

/// Compiles a composition once and returns source, emitted-table and measured
/// lowering diagnostics for the selected archive profile.
pub fn compile_module_composition_profiled(
    composition: &ModuleComposition,
    settings: coker_bytecode::EmbeddedQpSettings,
    profile: coker_bytecode::BytecodeProfile,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    compile_qp_composition(
        &composition.ordinary_programs,
        &composition.qp_programs,
        settings,
        profile,
        false,
        false,
    )
}

/// Compiles a standalone QP's complete requested numeric output ABI.
/// Ordinary callee references use indices into `ordinary_callees`.
pub fn compile_qp_program_profiled(
    qp: &PrivateQpProgram,
    ordinary_callees: &[typed_dag::TypedDag],
    fallback_settings: EmbeddedQpSettings,
    profile: coker_bytecode::BytecodeProfile,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    compile_qp_composition(
        ordinary_callees,
        std::slice::from_ref(qp),
        fallback_settings,
        profile,
        true,
        false,
    )
}

/// Compiles requested outputs with a deliberate per-object settings override.
pub fn compile_qp_program_with_settings_profiled(
    qp: &PrivateQpProgram,
    ordinary_callees: &[typed_dag::TypedDag],
    settings: EmbeddedQpSettings,
    profile: coker_bytecode::BytecodeProfile,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    compile_qp_composition(
        ordinary_callees,
        std::slice::from_ref(qp),
        settings,
        profile,
        true,
        true,
    )
}

fn compile_qp_composition(
    ordinary_programs: &[typed_dag::TypedDag],
    qp_programs: &[PrivateQpProgram],
    settings: EmbeddedQpSettings,
    profile: coker_bytecode::BytecodeProfile,
    standalone: bool,
    override_settings: bool,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    if override_settings
        || qp_programs.is_empty()
        || qp_programs.iter().any(|qp| qp.settings.is_none())
    {
        settings.validate()?;
    }
    let source_ordinary_count = ordinary_programs.len();
    if !standalone
        && qp_programs
            .iter()
            .any(|qp| qp.direct_output_nodes.is_empty())
    {
        return Err(CompileError::InvalidQpSource {
            context: "composed QP requested outputs".into(),
            reason: "empty requested outputs cannot preserve a composed solve call".into(),
        });
    }
    if source_ordinary_count == 0 && !standalone {
        return Err(CompileError::InvalidField {
            field: "ordinary_programs",
            reason: "expected public entry program",
        });
    }
    let total =
        source_ordinary_count
            .checked_add(qp_programs.len())
            .ok_or(CompileError::InvalidField {
                field: "programs",
                reason: "executable count overflow",
            })?;
    validate_composition_references(ordinary_programs, qp_programs, source_ordinary_count, total)?;
    let dag_nodes = ordinary_programs
        .iter()
        .map(|dag| dag.operations.len())
        .chain(qp_programs.iter().map(|qp| qp.dag.operations.len()))
        .sum();
    let mut ordinary_dags = std::borrow::Cow::Borrowed(ordinary_programs);
    let mut output_plans = Vec::with_capacity(qp_programs.len());
    for qp in qp_programs {
        let layout = qp_output_layout(qp)?;
        let postsolve_id = if qp
            .direct_output_nodes
            .iter()
            .all(|node| layout.iter().any(|span| span.node == *node))
        {
            None
        } else {
            let id = ordinary_dags.len();
            ordinary_dags.to_mut().push(qp_postsolve_dag(qp, &layout)?);
            Some(id)
        };
        output_plans.push((layout, postsolve_id));
    }
    let ordinary_count = ordinary_dags.len();
    let added = ordinary_count - source_ordinary_count;
    if added != 0 {
        for dag in &mut ordinary_dags.to_mut()[..source_ordinary_count] {
            for target in &mut dag.function_references {
                if *target != u32::MAX && (*target as usize) >= source_ordinary_count {
                    *target = target
                        .checked_add(u32::try_from(added).map_err(|_| {
                            CompileError::InvalidField {
                                field: "programs",
                                reason: "executable count exceeds u32",
                            }
                        })?)
                        .ok_or(CompileError::InvalidField {
                            field: "programs",
                            reason: "executable reference overflow",
                        })?;
                }
            }
        }
    }
    let mut measurements = diagnostics::CompilerDiagnostics::default();
    let mut private_programs = Vec::with_capacity(qp_programs.len());
    let mut private_io = Vec::with_capacity(qp_programs.len());
    let retain_qp_coefficients = matches!(profile, coker_bytecode::BytecodeProfile::Autodiff);
    for (qp, (layout, postsolve_id)) in qp_programs.iter().zip(output_plans) {
        let (mut program, qp_diagnostics) = compile_private_qp_program(
            qp,
            if override_settings {
                settings.clone()
            } else {
                qp.settings.clone().unwrap_or_else(|| settings.clone())
            },
            retain_qp_coefficients,
        )?;
        attach_qp_outputs(qp, &layout, &mut program, postsolve_id)?;
        measurements.accumulate_lowering_measurements(&qp_diagnostics);
        let input_widths = program
            .input_specs
            .iter()
            .map(|spec| usize::from(spec.length))
            .collect();
        let output_widths = program
            .output_specs
            .iter()
            .map(|spec| usize::from(spec.length))
            .collect();
        private_io.push((input_widths, output_widths));
        private_programs.push(program);
    }
    let ordinary_emission_started = std::time::Instant::now();
    let mut module = if ordinary_dags.is_empty() {
        coker_bytecode::BytecodeModule {
            workspace: coker_bytecode::WorkspaceRequirements {
                byte_len: 0,
                alignment: 4,
            },
            constants: Vec::new(),
            executables: Vec::new(),
        }
    } else {
        emitter::emit_canonical_module_with_appended_io(&ordinary_dags, &private_io)?
    };
    let ordinary_emission_ns = elapsed_ns(ordinary_emission_started);
    measurements.ordinary_emission_ns = measurements
        .ordinary_emission_ns
        .saturating_add(ordinary_emission_ns);
    measurements.emission_ns = measurements
        .emission_ns
        .saturating_add(ordinary_emission_ns);
    let workspace_started = std::time::Instant::now();
    // Ordinary emission reserves the sum of ordinary local frames. Include all
    // private frames before placing any persistent QP arena: a later, larger
    // callee must not extend the live call stack into an earlier QP's storage.
    for program in &private_programs {
        let frame_bytes = program
            .local_scalar_slots
            .checked_mul(core::mem::size_of::<f32>() as u32)
            .ok_or(CompileError::InvalidField {
                field: "workspace",
                reason: "private QP frame byte length overflow",
            })?;
        module.workspace.byte_len = module.workspace.byte_len.checked_add(frame_bytes).ok_or(
            CompileError::InvalidField {
                field: "workspace",
                reason: "composed call frame byte length overflow",
            },
        )?;
    }
    for (index, program) in private_programs.drain(..).enumerate() {
        compile_and_rebase_private_qp(program, ordinary_count, index, &mut module)?;
    }
    if standalone {
        let entry = module.executables.pop().expect("standalone QP executable");
        module.executables.insert(0, entry);
        // The old final private ID becomes zero; every ordinary ID shifts by one.
        let old_entry = module.executables.len() - 1;
        for executable in &mut module.executables {
            let coker_bytecode::Executable::Program(program) = executable;
            for layer in &mut program.intermediate_layers {
                if let coker_bytecode::Layer::Evaluate(call) = layer {
                    let target = usize::from(call.callee_function_id);
                    call.callee_function_id =
                        u16::try_from(if target == old_entry { 0 } else { target + 1 }).map_err(
                            |_| CompileError::InvalidField {
                                field: "programs",
                                reason: "executable ID exceeds u16",
                            },
                        )?;
                }
            }
        }
    }
    let workspace_ns = elapsed_ns(workspace_started);
    if !qp_programs.is_empty() {
        measurements.qp_workspace_planning_ns = measurements
            .qp_workspace_planning_ns
            .saturating_add(workspace_ns);
        measurements.workspace_plan_ns =
            measurements.workspace_plan_ns.saturating_add(workspace_ns);
    }
    module.validate_semantics()?;
    let layout = match profile {
        coker_bytecode::BytecodeProfile::Standard => None,
        coker_bytecode::BytecodeProfile::Autodiff => {
            let planning_started = std::time::Instant::now();
            let layout = plan_autodiff_layout(&mut module)?;
            measurements.workspace_plan_ns = measurements
                .workspace_plan_ns
                .saturating_add(elapsed_ns(planning_started));
            Some(layout)
        }
    };
    let mut diagnostics = diagnostics::CompilerDiagnostics::from_module(&module, dag_nodes, 0);
    diagnostics.accumulate_lowering_measurements(&measurements);
    if let Some(layout) = &layout {
        diagnostics.workspace_span = layout.byte_len as usize / size_of::<f32>();
        if diagnostics.qp_layers != 0 {
            diagnostics.qp_workspace_bytes = layout.byte_len as usize;
        }
    }
    let finalization_started = std::time::Instant::now();
    let finalized = match layout {
        None => CompiledArtifact::finalize(module),
        Some(layout) => {
            CompiledArtifact::finalize_autodiff(coker_bytecode::AutodiffBytecodeModule {
                module,
                layout,
            })
        }
    };
    let finalization_ns = elapsed_ns(finalization_started);
    diagnostics.archive_finalization_ns = finalization_ns;
    diagnostics.finalization_ns = finalization_ns;
    let artifact = finalized.map_err(|error| CompileError::Finalization {
        diagnostics: Box::new(diagnostics),
        error: Box::new(CompileError::Bytecode(error)),
    })?;
    diagnostics.archive_bytes = artifact.as_bytes().len();
    Ok((artifact, diagnostics))
}

const DEFAULT_QP_DERIVATIVE_ACTIVE_TOLERANCE: f32 = 1.0e-6;
const DEFAULT_QP_DERIVATIVE_PIVOT_TOLERANCE: f32 = 1.0e-7;
const F32_BYTES: u64 = size_of::<f32>() as u64;

fn plan_autodiff_layout(
    module: &mut coker_bytecode::BytecodeModule,
) -> Result<coker_bytecode::AutodiffLayout, CompileError> {
    let invalid = |field, reason| CompileError::InvalidField { field, reason };
    use coker_bytecode::{
        AutodiffMemoryRegion as Region, QpDerivativeLayout, QpDerivativePlan,
        QpDerivativeScratchLayout,
    };
    let align = module.workspace.alignment;
    let align_up = |value: u32| {
        value
            .checked_add(u32::from(align) - 1)
            .map(|value| value / u32::from(align) * u32::from(align))
            .ok_or_else(|| invalid("autodiff", "layout overflow"))
    };
    let bytes = |elements: u64, element_size: u64| {
        elements
            .checked_mul(element_size)
            .ok_or_else(|| invalid("autodiff", "scratch exceeds u64"))
    };
    let primal_len = module.workspace.byte_len;
    let reverse_tape_len = coker_bytecode::required_reverse_tape_bytes(module)?;
    let reverse_tape_offset = align_up(primal_len)?;
    let tangent_offset = align_up(
        reverse_tape_offset
            .checked_add(reverse_tape_len)
            .ok_or_else(|| invalid("autodiff", "layout overflow"))?,
    )?;
    let primal = Region {
        byte_offset: 0,
        byte_len: primal_len,
        alignment: align,
    };
    let reverse_tape = Region {
        byte_offset: reverse_tape_offset,
        byte_len: reverse_tape_len,
        alignment: align,
    };
    let tangent = Region {
        byte_offset: tangent_offset,
        byte_len: primal_len,
        alignment: align,
    };
    let mut lengths = [0u64; 13];
    let mut qp_plans = Vec::new();
    for (executable_id, executable) in module.executables.iter_mut().enumerate() {
        let coker_bytecode::Executable::Program(program) = executable;
        for (layer_index, layer) in program.intermediate_layers.iter_mut().enumerate() {
            let coker_bytecode::Layer::Qp(qp) = layer else {
                continue;
            };
            let dim = u64::from(qp.n)
                .checked_add(u64::from(qp.m))
                .ok_or_else(|| invalid("autodiff", "QP dimension overflow"))?;
            lengths[0] = lengths[0].max(bytes(bytes(dim, dim)?, F32_BYTES)?);
            lengths[1] = lengths[1].max(bytes(dim, F32_BYTES)?);
            lengths[2] = lengths[2].max(bytes(u64::from(qp.m), size_of::<usize>() as u64)?);
            lengths[3] = lengths[3].max(bytes(u64::from(qp.m), size_of::<usize>() as u64)?);
            lengths[4] = lengths[4].max(bytes(u64::from(qp.m), F32_BYTES)?);
            lengths[5] = lengths[5].max(bytes(u64::from(qp.n), F32_BYTES)?);
            lengths[6] = lengths[6].max(bytes(qp.coefficients.p.len() as u64, F32_BYTES)?);
            lengths[7] = lengths[7].max(bytes(u64::from(qp.n), F32_BYTES)?);
            lengths[8] = lengths[8].max(bytes(qp.coefficients.e.len() as u64, F32_BYTES)?);
            lengths[9] = lengths[9].max(bytes(qp.coefficients.g.len() as u64, F32_BYTES)?);
            lengths[10] = lengths[10].max(bytes(u64::from(qp.e_pattern.nrows), F32_BYTES)?);
            lengths[11] = lengths[11].max(bytes(u64::from(qp.g_pattern.nrows), F32_BYTES)?);
            lengths[12] = lengths[12].max(F32_BYTES);
            let plan_index = u16::try_from(qp_plans.len())
                .map_err(|_| invalid("autodiff", "QP plan count exceeds u16"))?;
            qp.derivative_plan_index = Some(plan_index);
            qp_plans.push(QpDerivativePlan {
                executable_id: u16::try_from(executable_id)
                    .map_err(|_| invalid("autodiff", "executable id exceeds u16"))?,
                layer_index: u16::try_from(layer_index)
                    .map_err(|_| invalid("autodiff", "layer index exceeds u16"))?,
                active_tolerance: DEFAULT_QP_DERIVATIVE_ACTIVE_TOLERANCE,
                pivot_tolerance: DEFAULT_QP_DERIVATIVE_PIVOT_TOLERANCE,
            });
        }
    }
    let mut cursor = tangent_offset
        .checked_add(primal_len)
        .ok_or_else(|| invalid("autodiff", "layout overflow"))?;
    let mut allocate = |len: u64| -> Result<Region, CompileError> {
        let offset = align_up(cursor)?;
        let byte_len =
            u32::try_from(len).map_err(|_| invalid("autodiff", "scratch exceeds u32"))?;
        cursor = offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid("autodiff", "layout exceeds u32"))?;
        Ok(Region {
            byte_offset: offset,
            byte_len,
            alignment: align,
        })
    };
    let qp = if qp_plans.is_empty() {
        None
    } else {
        Some(QpDerivativeLayout {
            scratch: QpDerivativeScratchLayout {
                kkt_matrix: allocate(lengths[0])?,
                rhs: allocate(lengths[1])?,
                active_rows: allocate(lengths[2])?,
                active_index: allocate(lengths[3])?,
                ax: allocate(lengths[4])?,
                px: allocate(lengths[5])?,
                dp: allocate(lengths[6])?,
                dq: allocate(lengths[7])?,
                de: allocate(lengths[8])?,
                dg: allocate(lengths[9])?,
                dd: allocate(lengths[10])?,
                dh: allocate(lengths[11])?,
                dr: allocate(lengths[12])?,
            },
            plans: qp_plans,
        })
    };
    Ok(coker_bytecode::AutodiffLayout {
        primal,
        reverse_tape,
        tangent,
        qp,
        // QP state raises alignment above f32; the final scalar scratch region
        // need not end on that boundary, but the complete layout must.
        byte_len: align_up(cursor)?,
        alignment: align,
    })
}
fn compile_and_rebase_private_qp(
    mut program: coker_bytecode::Program,
    ordinary_count: usize,
    index: usize,
    module: &mut coker_bytecode::BytecodeModule,
) -> Result<(), CompileError> {
    let qp_id = ordinary_count + index;
    let state_alignment = coker_runtime::direct_qp_state_layout().1;
    let module_alignment = module.workspace.alignment as usize;
    let base_workspace_bytes = module.workspace.byte_len as usize;
    let (end, qp_alignment) = {
        let layer = private_qp_layer(&mut program)?;
        let qp_alignment = state_alignment
            .max(layer.solver_plan.workspace_alignment as usize)
            .max(module_alignment);
        let base = align_up_workspace(base_workspace_bytes, qp_alignment)?;
        let base_u32 = u32::try_from(base).map_err(|_| CompileError::InvalidField {
            field: "workspace",
            reason: "QP base exceeds u32",
        })?;
        for region in [
            &mut layer.coefficient_region,
            &mut layer.output_region,
            &mut layer.state_region,
            &mut layer.solver_region,
        ] {
            region.byte_offset =
                region
                    .byte_offset
                    .checked_add(base_u32)
                    .ok_or(CompileError::InvalidField {
                        field: "workspace",
                        reason: "QP region offset overflow",
                    })?;
        }
        let end = layer
            .solver_region
            .byte_offset
            .checked_add(layer.solver_region.byte_len)
            .ok_or(CompileError::InvalidField {
                field: "workspace",
                reason: "QP workspace overflow",
            })?;
        (end, qp_alignment)
    };
    module.workspace.byte_len = module.workspace.byte_len.max(end);
    module.workspace.alignment =
        module
            .workspace
            .alignment
            .max(
                u16::try_from(qp_alignment).map_err(|_| CompileError::InvalidField {
                    field: "workspace",
                    reason: "QP alignment exceeds u16",
                })?,
            );
    if qp_id != module.executables.len() {
        return Err(CompileError::InvalidField {
            field: "qp_programs",
            reason: "QP executable ordering is not contiguous",
        });
    }
    module
        .executables
        .push(coker_bytecode::Executable::Program(program));
    Ok(())
}

fn compile_private_qp_program(
    qp: &PrivateQpProgram,
    settings: coker_bytecode::EmbeddedQpSettings,
    retain_coefficients: bool,
) -> Result<(coker_bytecode::Program, diagnostics::CompilerDiagnostics), CompileError> {
    let DirectQpBuild {
        module,
        mut diagnostics,
    } = qp
        .declaration
        .symbolic_module(&qp.dag)?
        .compile_lowered(settings)?;
    let Some(coker_bytecode::Executable::Program(mut program)) =
        module.executables.into_iter().next()
    else {
        return Err(CompileError::InvalidField {
            field: "module",
            reason: "direct QP lowering produced no program",
        });
    };
    if retain_coefficients {
        let workspace_started = std::time::Instant::now();
        let layer = private_qp_layer(&mut program)?;
        let plan = &mut layer.solver_plan;
        let mut cursor = plan.total_bytes;
        let mut reserve = |len: u32| -> Result<(u32, u32), CompileError> {
            let offset = cursor;
            cursor = cursor.checked_add(len).ok_or(CompileError::InvalidField {
                field: "embedded_plan.arena",
                reason: "retained QP coefficients overflow",
            })?;
            Ok((offset, len))
        };
        let p = reserve(plan.p_values_len)?;
        let e = reserve(plan.e_values_len)?;
        let g = reserve(plan.g_values_len)?;
        let linear = reserve(plan.linear_len)?;
        let equality_rhs = reserve(plan.equality_rhs_len)?;
        let inequality_rhs = reserve(plan.inequality_rhs_len)?;
        let r = reserve(4)?;
        plan.retained = Some(coker_bytecode::QpRetainedCoefficients {
            p_offset: p.0,
            p_len: p.1,
            e_offset: e.0,
            e_len: e.1,
            g_offset: g.0,
            g_len: g.1,
            linear_offset: linear.0,
            linear_len: linear.1,
            equality_rhs_offset: equality_rhs.0,
            equality_rhs_len: equality_rhs.1,
            inequality_rhs_offset: inequality_rhs.0,
            inequality_rhs_len: inequality_rhs.1,
            r_offset: r.0,
            r_len: r.1,
        });
        plan.total_bytes = cursor;
        layer.solver_region.byte_len = cursor;
        let workspace_ns = elapsed_ns(workspace_started);
        diagnostics.qp_workspace_planning_ns = diagnostics
            .qp_workspace_planning_ns
            .saturating_add(workspace_ns);
        diagnostics.workspace_plan_ns = diagnostics.workspace_plan_ns.saturating_add(workspace_ns);
    }
    Ok((program, diagnostics))
}

fn private_qp_layer(
    program: &mut coker_bytecode::Program,
) -> Result<&mut coker_bytecode::QpLayer, CompileError> {
    program
        .intermediate_layers
        .iter_mut()
        .find_map(|layer| match layer {
            coker_bytecode::Layer::Qp(layer) => Some(layer),
            _ => None,
        })
        .ok_or(CompileError::InvalidField {
            field: "qp_programs",
            reason: "QP compilation produced no QP layer",
        })
}
fn validate_composition_references(
    ordinary_programs: &[typed_dag::TypedDag],
    qp_programs: &[PrivateQpProgram],
    ordinary_count: usize,
    total: usize,
) -> Result<(), CompileError> {
    let mut edges = vec![Vec::new(); ordinary_count];
    for (source, dag) in ordinary_programs.iter().enumerate() {
        for (node, operation) in dag.operations.iter().enumerate() {
            if *operation != typed_dag::OperationTag::Evaluate {
                continue;
            }
            let target = *dag
                .function_references
                .get(node)
                .ok_or(CompileError::InvalidField {
                    field: "function_reference",
                    reason: "missing Evaluate reference",
                })?;
            if target == u32::MAX || target as usize >= total {
                return Err(CompileError::InvalidField {
                    field: "function_reference",
                    reason: "Evaluate target is outside composition",
                });
            }
            if (target as usize) < ordinary_count {
                edges[source].push(target as usize);
            }
        }
    }
    for dag in qp_programs {
        for (node, operation) in dag.dag.operations.iter().enumerate() {
            if *operation == typed_dag::OperationTag::Evaluate {
                let target = *dag.dag.function_references.get(node).unwrap_or(&u32::MAX);
                if target == u32::MAX || target as usize >= ordinary_count {
                    return Err(CompileError::InvalidField {
                        field: "function_reference",
                        reason: "QP evaluator may only target ordinary programs",
                    });
                }
            }
        }
    }
    fn visit(node: usize, edges: &[Vec<usize>], marks: &mut [u8]) -> bool {
        if marks[node] == 1 {
            return false;
        }
        if marks[node] == 2 {
            return true;
        }
        marks[node] = 1;
        if edges[node]
            .iter()
            .copied()
            .all(|next| visit(next, edges, marks))
        {
            marks[node] = 2;
            true
        } else {
            false
        }
    }
    let mut marks = vec![0; ordinary_count];
    if (0..ordinary_count).all(|node| visit(node, &edges, &mut marks)) {
        Ok(())
    } else {
        Err(CompileError::InvalidField {
            field: "function_reference",
            reason: "ordinary Evaluate cycle",
        })
    }
}
