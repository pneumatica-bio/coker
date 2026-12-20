#![allow(clippy::needless_range_loop)]

//! Generate a deterministic, repository-local large direct-QP artifact.
//!
//! Usage: cargo run -p coker-compiler --example synthetic_large_qp -- <output-dir>
//! The output directory receives `synthetic_large_qp.coker`, `inputs.json`, and
//! `compiler-diagnostics.txt`; the latter is suitable for archival benchmark reports.

use std::{collections::BTreeSet, env, fs, path::PathBuf};

use coker_bytecode::EmbeddedQpSettings;
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag};
use coker_compiler::{
    compile_mathematical_program_profiled, ConstraintOutputMetadata, ConstraintSide,
    MathematicalProgramDeclaration,
};

const DECISIONS: usize = 24;
const CONSTRAINTS: usize = 66;
const STREAM_LENGTHS: [usize; 5] = [366, 78, 414, 66, 66];

fn settings() -> EmbeddedQpSettings {
    EmbeddedQpSettings {
        max_iterations: 4_000,
        ..EmbeddedQpSettings::default()
    }
}

fn build() -> (
    coker_compiler::typed_dag::TypedDag,
    MathematicalProgramDeclaration,
) {
    let [p_data_len, q_r_len, a_data_len, lower_len, upper_len] = STREAM_LENGTHS;
    let parameter_streams = [p_data_len, q_r_len, a_data_len, lower_len, upper_len];
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 2_794,
        operands: 4_528,
        constants: 0,
        scalars: 2_794,
        inputs: DECISIONS + parameter_streams.len(),
        outputs: CONSTRAINTS + 1,
        calls: 0,
    });
    let mut next = 0u32;
    let mut decision_inputs = Vec::with_capacity(DECISIONS);
    for index in 0..DECISIONS {
        let node = next;
        next += 1;
        builder
            .push_node(node, OperationTag::Value as u8, &[], &[1], None, None)
            .expect("decision node");
        builder
            .push_input(format!("x{index}"), node)
            .expect("input capacity");
        decision_inputs.push(node);
    }

    let stream = |builder: &mut Builder, next: &mut u32, name: &str, len: usize| {
        let node = *next;
        *next += 1;
        builder
            .push_node(
                node,
                OperationTag::Value as u8,
                &[],
                &[len as u32],
                None,
                None,
            )
            .expect("parameter stream");
        builder
            .push_input(name.into(), node)
            .expect("input capacity");
        node
    };
    let p_data = stream(&mut builder, &mut next, "p_data", p_data_len);
    let q_r_data = stream(&mut builder, &mut next, "q_r_data", q_r_len);
    let a_data = stream(&mut builder, &mut next, "a_data", a_data_len);
    let lower = stream(&mut builder, &mut next, "lower", lower_len);
    let upper = stream(&mut builder, &mut next, "upper", upper_len);

    let scalar = |builder: &mut Builder, next: &mut u32, source: u32, index: usize| {
        let node = *next;
        *next += 1;
        builder
            .push_node(node, OperationTag::Neg as u8, &[source], &[1], None, None)
            .expect("packed scalar");
        builder
            .push_mapping(
                node,
                coker_compiler::typed_dag::StaticMapping::Slice {
                    starts: vec![index as u32],
                    limits: vec![index as u32 + 1],
                    steps: vec![1],
                },
            )
            .expect("packed scalar mapping");
        node
    };
    let add = |builder: &mut Builder, next: &mut u32, terms: &[u32]| {
        debug_assert!(terms.len() >= 2);
        let mut result = terms[0];
        for &term in &terms[1..] {
            let node = *next;
            *next += 1;
            builder
                .push_node(
                    node,
                    OperationTag::Add as u8,
                    &[result, term],
                    &[1],
                    None,
                    None,
                )
                .expect("sum node");
            result = node;
        }
        result
    };

    // Each packed P entry contributes to one of the 24 diagonal quadratic
    // terms.  No structurally zero matrix entries are represented.
    let mut squares = Vec::with_capacity(DECISIONS);
    for &input in &decision_inputs {
        let node = next;
        next += 1;
        builder
            .push_node(
                node,
                OperationTag::Mul as u8,
                &[input, input],
                &[1],
                None,
                None,
            )
            .expect("square node");
        squares.push(node);
    }
    let mut p_terms = vec![Vec::new(); DECISIONS];
    for index in 0..p_data_len {
        let coefficient = scalar(&mut builder, &mut next, p_data, index);
        let product = next;
        next += 1;
        builder
            .push_node(
                product,
                OperationTag::Mul as u8,
                &[coefficient, squares[index % DECISIONS]],
                &[1],
                None,
                None,
            )
            .expect("quadratic term");
        p_terms[index % DECISIONS].push(product);
    }
    let mut objective_terms = Vec::with_capacity(DECISIONS + 1);
    for terms in p_terms {
        objective_terms.push(add(&mut builder, &mut next, &terms));
    }
    for index in 0..DECISIONS {
        let coefficient = scalar(&mut builder, &mut next, q_r_data, index);
        let product = next;
        next += 1;
        builder
            .push_node(
                product,
                OperationTag::Mul as u8,
                &[coefficient, decision_inputs[index]],
                &[1],
                None,
                None,
            )
            .expect("linear term");
        objective_terms.push(product);
    }
    let objective = add(&mut builder, &mut next, &objective_terms);
    builder
        .push_output("objective".into(), objective)
        .expect("objective output");

    // The 414 packed A entries form a deterministic six/seven-term sparse
    // row pattern. The remaining q/r entries provide row offsets.
    let mut rows = vec![Vec::new(); CONSTRAINTS];
    for index in 0..a_data_len {
        let row = if index < 6 * CONSTRAINTS {
            index / 6
        } else {
            index - 6 * CONSTRAINTS
        };
        let extra = index >= 6 * CONSTRAINTS;
        let term = if extra { 6 } else { index % 6 };
        let column = (row * 6 + term) % DECISIONS;
        let coefficient = scalar(&mut builder, &mut next, a_data, index);
        let product = next;
        next += 1;
        builder
            .push_node(
                product,
                OperationTag::Mul as u8,
                &[coefficient, decision_inputs[column]],
                &[1],
                None,
                None,
            )
            .expect("sparse constraint term");
        rows[row].push(product);
    }
    let pairs = (0..a_data_len)
        .map(|index| {
            let row = if index < 6 * CONSTRAINTS {
                index / 6
            } else {
                index - 6 * CONSTRAINTS
            };
            let term = if index < 6 * CONSTRAINTS {
                index % 6
            } else {
                6
            };
            (row, (row * 6 + term) % DECISIONS)
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(pairs.len(), a_data_len);
    for row in 0..CONSTRAINTS {
        let lower_term = scalar(&mut builder, &mut next, lower, row);
        let upper_term = scalar(&mut builder, &mut next, upper, row);
        rows[row].push(add(&mut builder, &mut next, &[lower_term, upper_term]));
        let q_r_index = DECISIONS + (row % (q_r_len - DECISIONS));
        rows[row].push(scalar(&mut builder, &mut next, q_r_data, q_r_index));
    }
    let mut constraint_metadata = Vec::with_capacity(CONSTRAINTS);
    for row in 0..CONSTRAINTS {
        let node = add(&mut builder, &mut next, &rows[row]);
        builder
            .push_output(format!("c{row}"), node)
            .expect("constraint output");
        constraint_metadata.push(ConstraintOutputMetadata {
            label: format!("c{row}"),
            constraint_index: row as u32,
            row: row as u32,
            side: if row % 2 == 0 {
                ConstraintSide::Equality
            } else {
                ConstraintSide::Upper
            },
        });
    }
    let dag = builder.finish_tape().expect("complete fixture");
    let declaration = MathematicalProgramDeclaration {
        decision_inputs,
        parameter_inputs: vec![p_data, q_r_data, a_data, lower, upper],
        cost_output: "objective".into(),
        constraint_metadata,
    };
    (dag, declaration)
}
const MAX_SYNTHESIZED_NODES: usize = 1_650;
// Packed QP coefficient descriptors resolve directly to the five input streams;
// no ordinary Gather mapping is needed for this fixture.
const MAX_GATHERS: usize = 0;
const MAX_GATHER_PHASES: usize = 0;
const MAX_ARCHIVE_BYTES: usize = 3_325_608;
const MAX_SOURCE_NODES: usize = 2_800;

fn main() {
    let output = PathBuf::from(env::args().nth(1).expect("missing output directory"));
    fs::create_dir_all(&output).expect("create output directory");
    let (dag, declaration) = build();
    assert!(dag.operations.len() > DECISIONS + STREAM_LENGTHS.len());
    assert_eq!(dag.inputs.len(), DECISIONS + STREAM_LENGTHS.len());
    assert_eq!(declaration.decision_inputs.len(), DECISIONS);
    assert_eq!(declaration.parameter_inputs.len(), STREAM_LENGTHS.len());
    assert_eq!(declaration.constraint_metadata.len(), CONSTRAINTS);
    for (input, expected) in declaration.parameter_inputs.iter().zip(STREAM_LENGTHS) {
        let dimension = dag.dimensions[*input as usize];
        let width = (0..dimension.rank as usize)
            .map(|offset| dag.shape_scalars[(dimension.start as usize) + offset] as usize)
            .product::<usize>();
        assert_eq!(width, expected);
    }
    let (artifact, diagnostics) =
        compile_mathematical_program_profiled(&dag, &declaration, settings())
            .expect("compile synthetic QP");
    let (repeat_artifact, repeat_diagnostics) =
        compile_mathematical_program_profiled(&dag, &declaration, settings())
            .expect("repeat compile synthetic QP");
    assert_eq!(artifact.as_bytes(), repeat_artifact.as_bytes());
    assert_eq!(
        diagnostics.extraction_synthesized_nodes,
        repeat_diagnostics.extraction_synthesized_nodes
    );
    assert_eq!(diagnostics.gathers, repeat_diagnostics.gathers);
    assert_eq!(diagnostics.gather_phases, repeat_diagnostics.gather_phases);
    assert_eq!(diagnostics.qp_variables, DECISIONS);
    assert_eq!(diagnostics.qp_constraints, CONSTRAINTS);
    assert!(diagnostics.extraction_source_nodes <= MAX_SOURCE_NODES);
    assert_eq!(diagnostics.extraction_source_nodes, dag.operations.len());
    assert!(diagnostics.extraction_synthesized_nodes <= MAX_SYNTHESIZED_NODES);
    assert_eq!(diagnostics.gathers, MAX_GATHERS);
    assert_eq!(diagnostics.gather_phases, MAX_GATHER_PHASES);
    assert_eq!(diagnostics.qp_g_nnz, 414);
    assert_eq!(diagnostics.extraction_category_elements[2], 414);
    assert_eq!(diagnostics.qp_p_nnz, repeat_diagnostics.qp_p_nnz);
    assert_eq!(diagnostics.qp_g_nnz, repeat_diagnostics.qp_g_nnz);
    assert_eq!(diagnostics.qp_kkt_nnz, repeat_diagnostics.qp_kkt_nnz);
    let archive_bytes = artifact.as_bytes().len();
    assert!(artifact.as_bytes().len() <= MAX_ARCHIVE_BYTES);
    fs::write(output.join("synthetic_large_qp.coker"), artifact.as_bytes())
        .expect("write artifact");
    let inputs = "[]";
    fs::write(output.join("inputs.json"), inputs).expect("write inputs");
    let report = format!(
        "fixture=synthetic_fusion_qp\ndecisions={DECISIONS}\nconstraints={CONSTRAINTS}\ndag_nodes={}\narchive_bytes={archive_bytes}\ndirect_qp_gathers={}\ndirect_qp_gather_phases={}\n{diagnostics:#?}\n",
        dag.operations.len(),
        diagnostics.gathers,
        diagnostics.gather_phases
    );
    fs::write(output.join("compiler-diagnostics.txt"), report).expect("write diagnostics");
    if env::var_os("COKER_FUSION_PROFILE").is_some() {
        println!(
            "fusion_profile wall_ns={} synthesized_nodes={} gathers={} gather_phases={} archive_bytes={archive_bytes}",
            diagnostics.symbolic_validation_ns
                + diagnostics.coefficient_traversal_ns
                + diagnostics.scalar_synthesis_ns
                + diagnostics.ordinary_emission_ns
                + diagnostics.qp_pattern_planning_ns
                + diagnostics.qp_workspace_planning_ns
                + diagnostics.archive_finalization_ns,
            diagnostics.extraction_synthesized_nodes,
            diagnostics.gathers,
            diagnostics.gather_phases
        );
    }
    println!("wrote {}", output.display());
}
