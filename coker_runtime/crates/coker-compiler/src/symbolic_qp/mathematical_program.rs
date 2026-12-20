//! Metadata-driven extraction from one ordinary symbolic module.

use super::invalid;
use crate::{typed_dag::TypedDag, CompileError};
use std::collections::{BTreeMap, BTreeSet};

/// Semantic metadata for an ordinary module whose outputs are one cost followed
/// by normalized scalar half-space constraints.
///
/// The underlying [`TypedDag`] remains the single source graph.  This metadata
/// only classifies its public inputs and outputs; it never duplicates nodes or
/// builds a parallel QP tape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathematicalProgramDeclaration {
    /// Input nodes flattened into the decision vector, in public-vector order.
    pub decision_inputs: Vec<u32>,
    /// Input nodes retained as runtime parameters, in public-input order.
    pub parameter_inputs: Vec<u32>,
    /// Label of the scalar objective output.
    pub cost_output: String,
    /// Structured provenance for each normalized scalar constraint output.
    pub constraint_metadata: Vec<ConstraintOutputMetadata>,
}

/// Semantic role of one public symbolic-module output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolicOutputRole {
    Cost,
    Constraint {
        constraint_index: u32,
        row: u32,
        side: ConstraintSide,
    },
}

/// Origin of one canonical equality or upper-inequality row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintSide {
    /// Row in `E x = d`.
    Equality,
    /// Row in `G x <= h`.
    Upper,
}

/// One ordinary graph plus the optimisation metadata required for symbolic QP
/// extraction. This is the production boundary between ingestion and QP
/// coefficient extraction.
#[derive(Debug, Clone)]
pub struct SymbolicModule {
    pub dag: TypedDag,
    pub decision_inputs: Vec<u32>,
    pub parameter_inputs: Vec<u32>,
    pub outputs: Vec<SymbolicOutput>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicOutput {
    pub label: String,
    pub node: u32,
    pub role: SymbolicOutputRole,
}

/// Structured provenance for one normalized constraint output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstraintOutputMetadata {
    pub label: String,
    pub constraint_index: u32,
    pub row: u32,
    pub side: ConstraintSide,
}

impl MathematicalProgramDeclaration {
    /// Resolves one joint ordinary graph into the symbolic-module boundary.
    pub fn symbolic_module(&self, dag: &TypedDag) -> Result<SymbolicModule, CompileError> {
        let outputs: BTreeMap<&str, u32> = dag
            .outputs
            .iter()
            .map(|output| (output.label.as_str(), output.node))
            .collect();
        if outputs.len() != dag.outputs.len() {
            return Err(invalid(
                "outputs",
                "ordinary module output labels must be unique",
            ));
        }
        let cost_node = *outputs
            .get(self.cost_output.as_str())
            .ok_or_else(|| invalid("cost_output", "label is not an ordinary module output"))?;
        if width(dag, cost_node)? != 1 {
            return Err(invalid("cost_output", "cost output must be scalar"));
        }
        let decisions: BTreeSet<u32> = self.decision_inputs.iter().copied().collect();
        let parameters: BTreeSet<u32> = self.parameter_inputs.iter().copied().collect();
        let source_inputs: BTreeSet<u32> = dag.inputs.iter().map(|input| input.node).collect();
        if decisions.len() != self.decision_inputs.len()
            || parameters.len() != self.parameter_inputs.len()
            || decisions.is_empty()
            || !decisions.is_disjoint(&parameters)
            || decisions
                .union(&parameters)
                .copied()
                .collect::<BTreeSet<_>>()
                != source_inputs
        {
            return Err(invalid(
                "inputs",
                "ordinary module inputs must be uniquely classified as decisions or parameters",
            ));
        }
        let mut metadata_labels = BTreeSet::new();
        for metadata in &self.constraint_metadata {
            if metadata.label == self.cost_output
                || !metadata_labels.insert(metadata.label.as_str())
            {
                return Err(invalid(
                    "constraint_metadata",
                    "constraint output labels must be unique and distinct from cost_output",
                ));
            }
        }
        let mut metadata = self.constraint_metadata.iter().collect::<Vec<_>>();
        // Stable role partition: normalization already defines source/side/row
        // order, including all lower rows before all upper rows of one source.
        metadata.sort_by_key(|item| matches!(item.side, ConstraintSide::Upper));
        let mut symbolic_outputs = vec![SymbolicOutput {
            label: self.cost_output.clone(),
            node: cost_node,
            role: SymbolicOutputRole::Cost,
        }];
        for metadata in metadata {
            let node = *outputs.get(metadata.label.as_str()).ok_or_else(|| {
                invalid(
                    "constraint_metadata",
                    "label is not an ordinary module output",
                )
            })?;
            if width(dag, node)? != 1 {
                return Err(invalid(
                    "constraint_metadata",
                    "normalized constraints must be scalar",
                ));
            }
            symbolic_outputs.push(SymbolicOutput {
                label: metadata.label.clone(),
                node,
                role: SymbolicOutputRole::Constraint {
                    constraint_index: metadata.constraint_index,
                    row: metadata.row,
                    side: metadata.side,
                },
            });
        }
        Ok(SymbolicModule {
            dag: dag.clone(),
            decision_inputs: self.decision_inputs.clone(),
            parameter_inputs: self.parameter_inputs.clone(),
            outputs: symbolic_outputs,
        })
    }
}

fn width(source: &TypedDag, node: u32) -> Result<usize, CompileError> {
    source
        .shape_checked(node)
        .map_err(|_| invalid("source", "output node shape"))?
        .iter()
        .try_fold(1usize, |width, &extent| {
            width
                .checked_mul(extent as usize)
                .ok_or_else(|| invalid("source", "shape overflow"))
        })
}
