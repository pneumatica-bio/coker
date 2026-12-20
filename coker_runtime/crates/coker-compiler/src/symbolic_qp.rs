//! Rust-owned symbolic quadratic-program declarations and sparsity lowering.

use crate::CompileError;

/// A labelled contiguous region in the coefficient evaluator output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicQpOutput {
    /// One of `P`, `E`, `G`, `q`, `d`, `h`, or `r` (case-sensitive).
    pub label: String,
    /// Offset into the flattened evaluator output.
    pub start: u32,
    /// Number of scalar values in this region.
    pub length: u32,
    /// Whether this region has an evaluator node, rather than a static default.
    pub emitted: bool,
}

/// Declarative QP structure. Entries are `(row, column)` coordinates; P must
/// contain upper-triangular coordinates, with constraints partitioned into E/G.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicQpDeclaration {
    /// Number of decision variables.
    pub n: u32,
    /// Legacy total row count; equal to `equality_count + inequality_count`.
    pub m: u32,
    /// Number of equality rows in `E x = d`.
    pub equality_count: u32,
    /// Number of upper-inequality rows in `G x <= h`.
    pub inequality_count: u32,
    /// Structural nonzeros of the upper-triangular P matrix.
    pub p_entries: Vec<(u32, u32)>,
    /// Structural nonzeros of the canonical E matrix.
    pub e_entries: Vec<(u32, u32)>,
    /// Structural nonzeros of the canonical G matrix.
    pub g_entries: Vec<(u32, u32)>,
    /// Labelled evaluator output regions.
    pub outputs: Vec<SymbolicQpOutput>,
}

mod declaration;
pub(crate) mod extract;
mod mathematical_program;
mod pattern;
mod support;

pub use mathematical_program::{
    ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration, SymbolicModule,
    SymbolicOutputRole,
};
pub use pattern::*;

pub(crate) fn invalid(field: &'static str, reason: &'static str) -> CompileError {
    CompileError::InvalidField { field, reason }
}

#[cfg(test)]
mod tests {
    use super::mathematical_program::SymbolicOutput;
    use super::*;
    use crate::tests::{dag_fixture, dag_with_constants};
    use crate::typed_dag::{OperationTag, StaticMapping, TypedDag};

    fn extract_fixture(
        mut dag: TypedDag,
        decisions: &[u32],
        cost: Option<u32>,
        residuals: &[u32],
    ) -> extract::DirectQpCoefficients {
        let cost = cost.unwrap_or_else(|| dag.append_scalar_constant(0.0));
        let mut outputs = vec![SymbolicOutput {
            label: "cost".into(),
            node: cost,
            role: SymbolicOutputRole::Cost,
        }];
        outputs.extend(
            residuals
                .iter()
                .enumerate()
                .map(|(row, &node)| SymbolicOutput {
                    label: format!("constraint_{row}"),
                    node,
                    role: SymbolicOutputRole::Constraint {
                        constraint_index: row as u32,
                        row: 0,
                        side: ConstraintSide::Upper,
                    },
                }),
        );
        let rows = residuals
            .iter()
            .map(|&node| dag.shape_checked(node).unwrap().iter().product::<u32>())
            .sum();
        let zeros = decisions
            .iter()
            .map(|&node| {
                let width = dag.shape_checked(node).unwrap().iter().product::<u32>();
                (node, vec![0.0; width as usize])
            })
            .collect::<Vec<_>>();
        let replacements = zeros
            .iter()
            .map(|(node, values)| (*node, values.as_slice()))
            .collect::<Vec<_>>();
        let mut specialized = dag.specialize_inputs(&replacements).unwrap();
        let module = SymbolicModule {
            dag,
            decision_inputs: decisions.to_vec(),
            parameter_inputs: Vec::new(),
            outputs,
        };
        extract::extract_direct_qp_coefficients(&mut specialized, &module.dag, &module, 0, rows)
            .unwrap()
    }

    fn evaluator() -> TypedDag {
        dag_fixture(
            &[(OperationTag::Value, &[] as &[u32], &[] as &[u32]); 7],
            &[],
            &[
                (0, "P"),
                (1, "E"),
                (2, "G"),
                (3, "q"),
                (4, "d"),
                (5, "h"),
                (6, "r"),
            ],
        )
    }
    fn sparse_support_fixture() -> TypedDag {
        let mut dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[2]),
                (OperationTag::Dot, &[0, 0], &[]),
                (OperationTag::Neg, &[0], &[1]),
                (OperationTag::Neg, &[0], &[1]),
            ],
            &[(0, "x")],
            &[],
        );
        for (node, start) in [(2, 0), (3, 1)] {
            dag.mappings[node] = Some(StaticMapping::Slice {
                starts: vec![start],
                limits: vec![start + 1],
                steps: vec![1],
            });
        }
        dag
    }

    #[test]
    fn recursive_support_is_diagonal_and_csc_ordered() {
        let coefficients = extract_fixture(sparse_support_fixture(), &[0], Some(1), &[2, 3]);
        assert_eq!(coefficients.p_entries, vec![(0, 0), (1, 1)]);
        assert_eq!(coefficients.p_base, vec![2.0, 2.0]);
        assert_eq!(coefficients.g_entries, vec![(0, 0), (1, 1)]);
        assert_eq!(coefficients.g_base, vec![1.0, 1.0]);
    }

    fn comparison_fixture(reachable: bool) -> SymbolicModule {
        let dag = dag_fixture(
            &[
                (OperationTag::Value, &[] as &[u32], &[] as &[u32]),
                (OperationTag::Value, &[], &[]),
                (OperationTag::LessEqual, &[0, 1], &[]),
                (OperationTag::Value, &[], &[]),
            ][..if reachable { 3 } else { 4 }],
            &[(0, "x")],
            &[],
        );
        SymbolicModule {
            dag,
            decision_inputs: vec![0],
            parameter_inputs: vec![],
            outputs: vec![SymbolicOutput {
                label: "cost".into(),
                node: if reachable { 2 } else { 1 },
                role: SymbolicOutputRole::Cost,
            }],
        }
    }

    #[test]
    fn dead_decision_comparison_is_ignored() {
        assert!(comparison_fixture(false).validate_decision_degree().is_ok());
    }

    #[test]
    fn matmul_product_support_is_off_diagonal_only() {
        let dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Value, &[], &[1, 1]),
                (OperationTag::MatMul, &[0, 1], &[1]),
            ],
            &[(0, "x"), (1, "y")],
            &[],
        );
        let coefficients = extract_fixture(dag, &[0, 1], Some(2), &[]);
        // Live extraction reserves zero diagonal slots for PMM regularization;
        // the only nonzero Hessian coefficient is still the off-diagonal product.
        assert_eq!(coefficients.p_entries, vec![(0, 0), (0, 1), (1, 1)]);
        assert_eq!(coefficients.p_base, vec![0.0, 1.0, 0.0]);
    }
    #[test]
    fn sparse_matrix_vector_support_skips_structural_zero_columns() {
        let dag = dag_with_constants(
            &[
                (OperationTag::Value, &[], &[2, 3]),
                (OperationTag::Value, &[], &[3]),
                (OperationTag::MatMul, &[0, 1], &[2]),
            ],
            &[(0, "x")],
            &[],
            &[(1, &[1.0, 0.0, 2.0], &[3])],
        );
        let coefficients = extract_fixture(dag, &[0], None, &[2]);
        assert_eq!(coefficients.g_entries, vec![(0, 0), (0, 2), (1, 3), (1, 5)]);
        assert_eq!(coefficients.g_base, vec![1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn reachable_decision_comparison_is_rejected() {
        assert!(comparison_fixture(true).validate_decision_degree().is_err());
    }

    #[test]
    fn transpose_non_square_mapping_preserves_csc_coefficients() {
        let mut dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[2, 3]),
                (OperationTag::Transpose, &[0], &[3, 2]),
            ],
            &[(0, "x")],
            &[],
        );
        dag.mappings[1] = Some(StaticMapping::Permutation { axes: vec![1, 0] });
        let coefficients = extract_fixture(dag, &[0], None, &[1]);
        assert_eq!(
            coefficients.g_entries,
            vec![(0, 0), (2, 1), (4, 2), (1, 3), (3, 4), (5, 5)]
        );
        assert_eq!(coefficients.g_base, vec![1.0; 6]);
    }
    #[test]
    fn declarations_derive_csc_and_kkt_maps() {
        let declaration = SymbolicQpDeclaration {
            n: 2,
            m: 1,
            equality_count: 1,
            inequality_count: 0,
            p_entries: vec![(0, 0), (0, 1), (1, 1)],
            e_entries: vec![(0, 0), (0, 1)],
            g_entries: vec![],
            outputs: [
                ("P", 0, 3),
                ("E", 3, 2),
                ("G", 5, 0),
                ("q", 5, 2),
                ("d", 7, 1),
                ("h", 8, 0),
                ("r", 8, 1),
            ]
            .into_iter()
            .map(|(label, start, length)| SymbolicQpOutput {
                label: label.into(),
                start,
                length,
                emitted: true,
            })
            .collect(),
        };
        let lowered = declaration.lower(&evaluator()).unwrap();
        assert_eq!(lowered.p_pattern.indptr, vec![0, 1, 3]);
        assert_eq!(lowered.e_pattern.indptr, vec![0, 1, 2]);
        assert_eq!(lowered.kkt_pattern.nrows, 3);
        assert_eq!(lowered.rho_to_kkt.len(), 1);
        assert_eq!(lowered.outputs[0].label, "P");
    }
    #[test]
    fn structural_zero_product_does_not_add_qp_support() {
        let dag = dag_with_constants(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::Value, &[], &[]),
                (OperationTag::Mul, &[0, 0], &[]),
                (OperationTag::Value, &[], &[]),
                (OperationTag::Mul, &[0, 3], &[]),
                (OperationTag::Add, &[2, 4], &[]),
            ],
            &[(0, "x")],
            &[],
            &[(3, &[0.0], &[])],
        );
        let coefficients = extract_fixture(dag, &[0], Some(5), &[4]);
        assert_eq!(coefficients.p_entries, vec![(0, 0)]);
        assert_eq!(coefficients.p_base, vec![2.0]);
        assert!(coefficients.g_entries.is_empty());
        assert!(coefficients.g_base.is_empty());
        assert_eq!(coefficients.h_base, vec![0.0]);
    }
}
