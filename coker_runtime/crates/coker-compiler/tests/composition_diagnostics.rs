use coker_bytecode::{BytecodeModule, BytecodeProfile, CompiledArtifact, Executable, Layer};
use coker_compiler::diagnostics::CompilerDiagnostics;
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag, TypedDag};
use coker_compiler::{
    compile_mathematical_program_profiled, compile_module_composition_profiled,
    ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration, ModuleComposition,
    PrivateQpProgram,
};
#[path = "support/artifact.rs"]
mod artifact_support;
#[path = "support/qp.rs"]
mod qp_support;
use qp_support::{entry_calls, settings};

fn ordinary() -> TypedDag {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 2,
        operands: 1,
        constants: 0,
        scalars: 2,
        inputs: 1,
        outputs: 1,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], &[1], None, None)
        .unwrap();
    builder.push_input("target".into(), 0).unwrap();
    builder
        .push_node(1, OperationTag::Sin as u8, &[0], &[1], None, None)
        .unwrap();
    builder.push_output("sin_target".into(), 1).unwrap();
    builder.finish_tape().unwrap()
}

fn qp(constrained: bool) -> PrivateQpProgram {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 5,
        operands: 5,
        constants: 0,
        scalars: 4,
        inputs: 2,
        outputs: if constrained { 2 } else { 1 },
        calls: 0,
    });
    for (node, label) in [(0, "target"), (1, "decision")] {
        builder
            .push_node(node, OperationTag::Value as u8, &[], &[1], None, None)
            .unwrap();
        builder.push_input(label.into(), node).unwrap();
    }
    builder
        .push_node(2, OperationTag::Sub as u8, &[1, 0], &[1], None, None)
        .unwrap();
    builder
        .push_node(3, OperationTag::Dot as u8, &[2, 2], &[], None, None)
        .unwrap();
    // This unused source node distinguishes source size from extraction reachability.
    builder
        .push_node(4, OperationTag::Sin as u8, &[0], &[1], None, None)
        .unwrap();
    builder.push_output("cost".into(), 3).unwrap();
    let constraint_metadata = if constrained {
        builder.push_output("upper".into(), 1).unwrap();
        vec![ConstraintOutputMetadata {
            label: "upper".into(),
            constraint_index: 0,
            row: 0,
            side: ConstraintSide::Upper,
        }]
    } else {
        vec![]
    };
    PrivateQpProgram {
        dag: builder.finish_tape().unwrap(),
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata,
        },
        direct_output_nodes: vec![3, 1],
        settings: None,
    }
}

fn composed() -> ModuleComposition {
    let entry = entry_calls(&[(1, 1), (2, 2), (3, 2), (2, 2)]);
    ModuleComposition {
        ordinary_programs: vec![entry, ordinary()],
        qp_programs: vec![qp(false), qp(true)],
    }
}

// Inspect the actual archive independently of the compiler's diagnostic collector.
fn assert_archive_counters(artifact: &CompiledArtifact, diagnostics: &CompilerDiagnostics) {
    let validated = artifact.validated();
    let module =
        rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(validated.module()).unwrap();
    let mut phases = [0; 7];
    let mut terms = 0;
    let mut rows = 0;
    let mut gathers = 0;
    let mut qp_totals = [0; 8];
    let mut qp_alignment = 0;
    let mut output_start = usize::MAX;
    let mut output_end = 0;
    for executable in &module.executables {
        let Executable::Program(program) = executable;
        for output in &program.output_specs {
            let start = output.workspace_offset as usize;
            output_start = output_start.min(start);
            output_end = output_end.max(start + output.length as usize);
        }
        for layer in &program.intermediate_layers {
            match layer {
                Layer::Bilinear(layer) => {
                    phases[0] += 1;
                    terms += layer.terms.coefficient.len();
                }
                Layer::ResidualBilinear(layer) => {
                    phases[1] += 1;
                    terms += layer.terms.coefficient.len();
                }
                Layer::Gather(layer) => {
                    phases[2] += 1;
                    gathers += layer.source_offsets.len();
                }
                Layer::Generic(layer) => {
                    phases[3] += 1;
                    rows += layer.ops.len();
                }
                Layer::Case(_) => phases[4] += 1,
                Layer::Evaluate(_) => phases[5] += 1,
                Layer::Qp(layer) => {
                    phases[6] += 1;
                    for (total, value) in qp_totals.iter_mut().zip([
                        layer.n as usize,
                        layer.m as usize,
                        layer.p_pattern.indices.len(),
                        layer.e_pattern.indices.len(),
                        layer.g_pattern.indices.len(),
                        layer.solver_plan.ldl_plan.kkt_pattern.indices.len(),
                        layer.solver_region.byte_len as usize,
                        layer.state_region.byte_len as usize,
                    ]) {
                        *total += value;
                    }
                    qp_alignment = qp_alignment.max(layer.solver_plan.workspace_alignment as usize);
                }
            }
        }
    }
    assert_eq!(
        phases,
        [
            diagnostics.b_phases,
            diagnostics.residual_phases,
            diagnostics.gather_phases,
            diagnostics.n_phases,
            diagnostics.case_phases,
            diagnostics.call_phases,
            diagnostics.qp_layers,
        ]
    );
    assert_eq!(
        (terms, rows, gathers),
        (diagnostics.b_terms, diagnostics.n_rows, diagnostics.gathers)
    );
    assert_eq!(
        qp_totals,
        [
            diagnostics.qp_variables,
            diagnostics.qp_constraints,
            diagnostics.qp_p_nnz,
            diagnostics.qp_e_nnz,
            diagnostics.qp_g_nnz,
            diagnostics.qp_kkt_nnz,
            diagnostics.qp_arena_bytes,
            diagnostics.qp_state_bytes,
        ]
    );
    assert_eq!(diagnostics.qp_workspace_alignment, qp_alignment);
    let requirements = validated.workspace_requirements();
    assert_eq!(
        diagnostics.workspace_span,
        requirements.byte_len as usize / 4
    );
    assert_eq!(
        diagnostics.qp_workspace_bytes,
        if phases[6] == 0 {
            0
        } else {
            requirements.byte_len as usize
        }
    );
    assert_eq!(diagnostics.archive_bytes, artifact.as_bytes().len());
    let output_region = if output_start == usize::MAX {
        (0, 0)
    } else {
        (output_start, output_end - output_start)
    };
    assert_eq!(diagnostics.evaluator_output_region, output_region);
}

fn execute(artifact: &CompiledArtifact, output_len: usize) -> Vec<f32> {
    artifact_support::execute(artifact, &[2.0], output_len)
}

#[test]
fn ordinary_diagnostics_match_archive_and_existing_emission_route() {
    let source = ordinary();
    let composition = ModuleComposition {
        ordinary_programs: vec![source.clone()],
        qp_programs: vec![],
    };
    let (artifact, diagnostics) =
        compile_module_composition_profiled(&composition, settings(), BytecodeProfile::Standard)
            .unwrap();
    assert_archive_counters(&artifact, &diagnostics);
    assert_eq!(diagnostics.dag_nodes, 2);
    assert_eq!(
        (
            diagnostics.n_phases,
            diagnostics.n_rows,
            diagnostics.qp_layers
        ),
        (1, 1, 0)
    );
    let emitted = coker_compiler::emitter::emit_bilinear_module_profiled(&[source]).unwrap();
    let (ordinary_artifact, ordinary_diagnostics) =
        coker_compiler::finalize_emitted_model(emitted).unwrap();
    assert_archive_counters(&ordinary_artifact, &ordinary_diagnostics);
    assert_eq!(artifact.as_bytes(), ordinary_artifact.as_bytes());
    assert!((execute(&artifact, 1)[0] - 2.0_f32.sin()).abs() < 1e-6);
}

#[test]
fn direct_qp_retains_original_source_size_and_real_extraction_counters() {
    let qp = qp(true);
    let (artifact, diagnostics) =
        compile_mathematical_program_profiled(&qp.dag, &qp.declaration, settings()).unwrap();
    assert_archive_counters(&artifact, &diagnostics);
    assert_eq!(diagnostics.dag_nodes, 5);
    assert_eq!(diagnostics.extraction_source_nodes, 4);
    assert_eq!(
        (
            diagnostics.qp_layers,
            diagnostics.qp_variables,
            diagnostics.qp_constraints
        ),
        (1, 1, 1)
    );
    let result = execute(&artifact, 2);
    assert!((result[0] - 4.0).abs() < 1e-3);
    assert!(result[1].abs() < 1e-3);
}

fn assert_composed(profile: BytecodeProfile) -> (CompiledArtifact, CompilerDiagnostics) {
    let composition = composed();
    let (artifact, diagnostics) =
        compile_module_composition_profiled(&composition, settings(), profile).unwrap();
    assert_archive_counters(&artifact, &diagnostics);
    assert_eq!(diagnostics.dag_nodes, 17);
    assert_eq!(diagnostics.extraction_source_nodes, 8);
    assert_eq!(
        (
            diagnostics.call_phases,
            diagnostics.qp_layers,
            diagnostics.qp_variables,
            diagnostics.qp_constraints
        ),
        (4, 2, 2, 1)
    );
    assert_eq!(artifact.validated().qp_execution_capacity(), 3);
    let standalone: Vec<_> = composition
        .qp_programs
        .iter()
        .map(|qp| {
            compile_mathematical_program_profiled(&qp.dag, &qp.declaration, settings())
                .unwrap()
                .1
        })
        .collect();
    assert_eq!(
        diagnostics.qp_coefficient_evaluator_nodes,
        standalone
            .iter()
            .map(|d| d.qp_coefficient_evaluator_nodes)
            .sum::<usize>()
    );
    assert_eq!(
        diagnostics.extraction_synthesized_nodes,
        standalone
            .iter()
            .map(|d| d.extraction_synthesized_nodes)
            .sum::<usize>()
    );
    for category in 0..7 {
        assert_eq!(
            diagnostics.extraction_category_elements[category],
            standalone
                .iter()
                .map(|d| d.extraction_category_elements[category])
                .sum::<usize>()
        );
    }
    macro_rules! assert_extraction_sum {
        ($($field:ident),+ $(,)?) => {
            $(assert_eq!(
                diagnostics.$field,
                standalone.iter().map(|d| d.$field).sum::<usize>(),
            );)+
        };
    }
    assert_extraction_sum!(
        extraction_literal_constant_elements,
        extraction_parameter_elements,
        extraction_scalar_operations,
        extraction_scalar_cache_hits,
        extraction_discarded_zero_terms,
        static_mapping_index_allocations,
    );
    for category in 0..3 {
        assert_eq!(
            diagnostics.extraction_scalar_operation_categories[category],
            standalone
                .iter()
                .map(|d| d.extraction_scalar_operation_categories[category])
                .sum::<usize>(),
        );
    }
    let output = execute(&artifact, 7);
    for (value, expected) in output
        .iter()
        .zip([2.0_f32.sin(), 0.0, 2.0, 4.0, 0.0, 0.0, 2.0])
    {
        assert!((*value - expected).abs() < 1e-3);
    }
    (artifact, diagnostics)
}

#[test]
fn composed_qps_aggregate_physical_programs_not_call_multiplicity() {
    assert_composed(BytecodeProfile::Standard);
}

#[cfg(feature = "autodiff")]
#[test]
fn autodiff_reports_selected_archive_and_retained_qp_resources() {
    let (standard, standard_diagnostics) = assert_composed(BytecodeProfile::Standard);
    let (autodiff, autodiff_diagnostics) = assert_composed(BytecodeProfile::Autodiff);
    assert_ne!(standard.as_bytes(), autodiff.as_bytes());
    assert!(autodiff_diagnostics.workspace_span > standard_diagnostics.workspace_span);
    assert!(autodiff_diagnostics.qp_arena_bytes > standard_diagnostics.qp_arena_bytes);
    assert_eq!(
        autodiff_diagnostics.dag_nodes,
        standard_diagnostics.dag_nodes
    );
    assert_eq!(
        autodiff_diagnostics.extraction_category_elements,
        standard_diagnostics.extraction_category_elements
    );
    let archive = autodiff.view_autodiff().unwrap();
    assert_eq!(
        archive.layout.qp.as_ref().unwrap().plans.len(),
        autodiff_diagnostics.qp_layers
    );
}

#[cfg(feature = "autodiff")]
#[test]
fn ordinary_autodiff_uses_real_selected_profile_workspace() {
    let composition = ModuleComposition {
        ordinary_programs: vec![ordinary()],
        qp_programs: vec![],
    };
    let (artifact, diagnostics) =
        compile_module_composition_profiled(&composition, settings(), BytecodeProfile::Autodiff)
            .unwrap();
    assert_archive_counters(&artifact, &diagnostics);
    assert_eq!(
        (
            diagnostics.dag_nodes,
            diagnostics.n_rows,
            diagnostics.qp_layers
        ),
        (2, 1, 0)
    );
    assert!(artifact.view_autodiff().unwrap().layout.qp.is_none());
    assert!((execute(&artifact, 1)[0] - 2.0_f32.sin()).abs() < 1e-6);
}
