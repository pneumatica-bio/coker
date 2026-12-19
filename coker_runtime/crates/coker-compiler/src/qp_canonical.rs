//! Source-owned QP constraint normalization on the ordinary typed DAG.

use crate::symbolic_qp::{
    ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration,
};
use crate::typed_dag::{LabelledNode, OperationTag, StaticMapping, TypedDag};
use crate::CompileError;
use std::collections::BTreeSet;

/// A bound expression or flattened numeric literal (never a node-ID heuristic).
#[derive(Debug, Clone, PartialEq)]
pub enum QpBoundSource {
    Node(u32),
    Literal(Vec<f64>),
}

/// One unexpanded source constraint.
#[derive(Debug, Clone, PartialEq)]
pub enum QpConstraintSource {
    Comparison {
        lhs: u32,
        rhs: u32,
        equality: bool,
        strict: bool,
    },
    Bounded {
        residual: u32,
        lower: QpBoundSource,
        upper: QpBoundSource,
    },
}

/// Source side, distinct from the normalized solver row's inequality role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintSourceSide {
    Equality,
    Lower,
    Upper,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalRowProvenance {
    pub constraint_index: u32,
    pub row: u32,
    pub side: ConstraintSourceSide,
    pub node: u32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct CanonicalQp {
    pub dag: TypedDag,
    pub declaration: MathematicalProgramDeclaration,
    pub rows: Vec<CanonicalRowProvenance>,
    pub constraint_row_offsets: Vec<u32>,
}

fn invalid(context: impl Into<String>, reason: impl Into<String>) -> CompileError {
    CompileError::InvalidQpSource {
        context: context.into(),
        reason: reason.into(),
    }
}

fn width(dag: &TypedDag, node: u32, context: &str) -> Result<usize, CompileError> {
    if node as usize >= dag.operations.len() {
        return Err(invalid(
            context,
            format!("node {node} is outside the source tape"),
        ));
    }
    let shape = dag
        .shape_checked(node)
        .map_err(|error| invalid(context, error.to_string()))?;
    if shape.contains(&0) {
        return Err(invalid(
            context,
            format!("node {node} has a zero shape extent"),
        ));
    }
    let width = shape
        .iter()
        .try_fold(1usize, |value, &extent| value.checked_mul(extent as usize))
        .filter(|&value| value <= u32::MAX as usize)
        .ok_or_else(|| {
            invalid(
                context,
                format!("node {node} shape exceeds the row-index range"),
            )
        })?;
    Ok(width)
}

// Validate packed storage before any compiler pass indexes it, and determine
// structural decision dependence before bound subtraction can cancel it.
fn validate_source(
    dag: &TypedDag,
    decisions: &[u32],
    parameters: &[u32],
) -> Result<Vec<bool>, CompileError> {
    let count = dag.operations.len();
    if [
        dag.operand_starts.len(),
        dag.operand_counts.len(),
        dag.dimensions.len(),
        dag.mappings.len(),
        dag.constant_references.len(),
        dag.function_references.len(),
    ]
    .iter()
    .any(|&length| length != count)
        || dag.constant_starts.len() != dag.constant_lengths.len()
        || dag.constant_starts.len() != dag.constant_dimensions.len()
    {
        return Err(invalid(
            "source",
            "inconsistent packed node or constant tables",
        ));
    }
    let decision_set: BTreeSet<_> = decisions.iter().copied().collect();
    let parameter_set: BTreeSet<_> = parameters.iter().copied().collect();
    let inputs: BTreeSet<_> = dag.inputs.iter().map(|input| input.node).collect();
    if decisions.is_empty()
        || decision_set.len() != decisions.len()
        || parameter_set.len() != parameters.len()
        || inputs.len() != dag.inputs.len()
        || !decision_set.is_disjoint(&parameter_set)
        || decision_set.union(&parameter_set).ne(inputs.iter())
    {
        return Err(invalid("inputs", "all declared inputs must be uniquely classified as decisions or parameters, with at least one decision"));
    }
    for input in &dag.inputs {
        let context = format!("input {} (node {})", input.label, input.node);
        width(dag, input.node, &context)?;
        if dag.operations[input.node as usize] != OperationTag::Value
            || dag.constant_references[input.node as usize] != u32::MAX
            || dag.operand_counts[input.node as usize] != 0
        {
            return Err(invalid(
                context,
                "declared input must be an unbound Value node",
            ));
        }
    }
    for (class, nodes) in [("decisions", decisions), ("parameters", parameters)] {
        let mut total = 0u32;
        for &node in nodes {
            let node_width = width(dag, node, class)? as u32;
            total = total.checked_add(node_width).ok_or_else(|| {
                invalid(
                    class,
                    format!("flattened input width overflows at node {node}"),
                )
            })?;
        }
    }
    for (&start, &length) in dag.constant_starts.iter().zip(&dag.constant_lengths) {
        if (start as usize)
            .checked_add(length as usize)
            .is_none_or(|end| end > dag.constant_scalars.len())
        {
            return Err(invalid(
                "source constants",
                "constant value range is outside packed storage",
            ));
        }
    }
    let mut dependent = vec![false; count];
    for node in 0..count {
        let context = format!("source node {node}");
        let node_width = width(dag, node as u32, &context)?;
        let start = dag.operand_starts[node] as usize;
        let end = start
            .checked_add(dag.operand_counts[node] as usize)
            .ok_or_else(|| invalid(&context, "operand range overflow"))?;
        let operands = dag
            .operand_indices
            .get(start..end)
            .ok_or_else(|| invalid(&context, "operand range is outside packed storage"))?;
        if operands.iter().any(|&operand| operand as usize >= node) {
            return Err(invalid(
                context,
                "operand must refer to an earlier source node",
            ));
        }
        if let Some(mapping) = &dag.mappings[node] {
            let shapes = operands
                .iter()
                .map(|&operand| dag.shape_checked(operand))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| invalid(&context, error.to_string()))?;
            crate::typed_dag::visit_mapping_indices(
                mapping,
                &shapes,
                dag.shape_checked(node as u32)
                    .map_err(|error| invalid(&context, error.to_string()))?,
                |_, _| Ok(()),
            )
            .map_err(|error| invalid(&context, error))?;
        } else {
            let arity = match dag.operations[node] {
                OperationTag::Value => Some(0),
                OperationTag::Add
                | OperationTag::Sub
                | OperationTag::Mul
                | OperationTag::Div
                | OperationTag::MatMul
                | OperationTag::Power
                | OperationTag::Dot
                | OperationTag::Cross
                | OperationTag::Equal
                | OperationTag::ArcTan2
                | OperationTag::LessThan
                | OperationTag::LessEqual => Some(2),
                OperationTag::Case => Some(3),
                OperationTag::Evaluate => None,
                _ => Some(1),
            };
            if arity.is_some_and(|expected| operands.len() != expected) {
                return Err(invalid(&context, "operation operand count is invalid"));
            }
        }
        let reference = dag.constant_references[node];
        if reference != u32::MAX && reference as usize >= dag.constant_starts.len() {
            return Err(invalid(context, "constant index is outside packed storage"));
        }
        if dag.operations[node] == OperationTag::Value
            && reference == u32::MAX
            && !inputs.contains(&(node as u32))
        {
            return Err(invalid(
                context,
                "unbound Value node is not a declared input",
            ));
        }
        if dag.operations[node] == OperationTag::Value
            && reference != u32::MAX
            && dag.constant_lengths[reference as usize] as usize != node_width
        {
            return Err(invalid(
                context,
                "constant length does not match node shape",
            ));
        }
        dependent[node] = decision_set.contains(&(node as u32))
            || operands.iter().any(|&operand| dependent[operand as usize]);
    }
    Ok(dependent)
}

fn literal_at(dag: &TypedDag, node: u32, row: usize, node_width: usize) -> Option<f64> {
    if dag.operations[node as usize] != OperationTag::Value {
        return None;
    }
    let reference = dag.constant_references[node as usize];
    if reference == u32::MAX {
        return None;
    }
    let index =
        dag.constant_starts[reference as usize] as usize + if node_width == 1 { 0 } else { row };
    Some(dag.constant_scalars[index])
}

fn select(
    dag: &mut TypedDag,
    node: u32,
    row: usize,
    node_width: usize,
) -> Result<u32, CompileError> {
    if node_width == 1 && dag.shape_checked(node).is_ok_and(|shape| shape.is_empty()) {
        return Ok(node);
    }
    let selected = dag
        .append_shaped_operation(OperationTag::Neg, &[node], &[])
        .map_err(|error| invalid("canonical selector", error.to_string()))?;
    dag.mappings[selected as usize] = Some(StaticMapping::Select {
        indices: vec![if node_width == 1 { 0 } else { row as u32 }],
    });
    Ok(selected)
}

fn subtract(dag: &mut TypedDag, lhs: u32, rhs: u32) -> Result<u32, CompileError> {
    dag.append_scalar_operation(OperationTag::Sub, &[lhs, rhs])
        .map_err(|error| invalid("canonical residual", error.to_string()))
}

fn validate_bound(value: f64, lower: bool, context: &str) -> Result<(), CompileError> {
    if value.is_nan() || (lower && value == f64::INFINITY) || (!lower && value == f64::NEG_INFINITY)
    {
        return Err(invalid(
            context,
            if value.is_nan() {
                "bound is NaN"
            } else {
                "bound infinity has the wrong direction"
            },
        ));
    }
    Ok(())
}

fn bound_width(
    dag: &TypedDag,
    bound: &QpBoundSource,
    residual_width: usize,
    dependent: &[bool],
    context: &str,
) -> Result<usize, CompileError> {
    let bound_width = match bound {
        QpBoundSource::Node(node) => {
            let result = width(dag, *node, context)?;
            if dependent[*node as usize] {
                return Err(invalid(
                    context,
                    format!("bound node {node} is decision-dependent"),
                ));
            }
            result
        }
        QpBoundSource::Literal(values) => values.len(),
    };
    if bound_width != 1 && bound_width != residual_width {
        return Err(invalid(
            context,
            format!("bound width {bound_width} must be scalar or residual width {residual_width}"),
        ));
    }
    Ok(bound_width)
}

fn bound_value(
    dag: &TypedDag,
    bound: &QpBoundSource,
    row: usize,
    bound_width: usize,
) -> Option<f64> {
    match bound {
        QpBoundSource::Literal(values) => Some(values[if bound_width == 1 { 0 } else { row }]),
        QpBoundSource::Node(node) => literal_at(dag, *node, row, bound_width),
    }
}

fn bound_node(
    dag: &mut TypedDag,
    bound: &QpBoundSource,
    row: usize,
    bound_width: usize,
) -> Result<u32, CompileError> {
    match bound {
        QpBoundSource::Node(node) => select(dag, *node, row, bound_width),
        QpBoundSource::Literal(values) => {
            Ok(dag.append_scalar_constant(values[if bound_width == 1 { 0 } else { row }]))
        }
    }
}

fn add_row(
    dag: &mut TypedDag,
    rows: &mut Vec<CanonicalRowProvenance>,
    metadata: &mut Vec<ConstraintOutputMetadata>,
    constraint_index: u32,
    row: usize,
    side: ConstraintSourceSide,
    node: u32,
) {
    let side_name = match side {
        ConstraintSourceSide::Equality => "equality",
        ConstraintSourceSide::Lower => "lower",
        ConstraintSourceSide::Upper => "upper",
    };
    let label = format!("constraint[{constraint_index}].{side_name}[{row}]");
    dag.outputs.push(LabelledNode {
        label: label.clone(),
        node,
    });
    metadata.push(ConstraintOutputMetadata {
        label: label.clone(),
        constraint_index,
        row: row as u32,
        side: if side == ConstraintSourceSide::Equality {
            ConstraintSide::Equality
        } else {
            ConstraintSide::Upper
        },
    });
    rows.push(CanonicalRowProvenance {
        constraint_index,
        row: row as u32,
        side,
        node,
        label,
    });
}

/// Normalize source constraints without rewriting any original tape node.
///
/// The output boundary becomes cost plus canonical scalar residuals. Appended
/// selectors use flattened C-order, independent of source tensor rank.
pub fn canonicalise_qp(
    mut dag: TypedDag,
    decision_inputs: Vec<u32>,
    parameter_inputs: Vec<u32>,
    cost_node: u32,
    constraints: Vec<QpConstraintSource>,
) -> Result<CanonicalQp, CompileError> {
    let dependent = validate_source(&dag, &decision_inputs, &parameter_inputs)?;
    if width(&dag, cost_node, "cost")? != 1 {
        return Err(invalid("cost", "objective must be scalar"));
    }
    // Source IDs must be checked before appending anything: otherwise an invalid
    // ID could accidentally name a freshly synthesized cost/constraint node.
    for (index, constraint) in constraints.iter().enumerate() {
        let check = |node: u32, role: &str| {
            if node as usize >= dag.operations.len() {
                Err(invalid(
                    format!("constraint {index} {role}"),
                    format!("node {node} is outside the source tape"),
                ))
            } else {
                Ok(())
            }
        };
        match constraint {
            QpConstraintSource::Comparison { lhs, rhs, .. } => {
                check(*lhs, "lhs")?;
                check(*rhs, "rhs")?;
            }
            QpConstraintSource::Bounded {
                residual,
                lower,
                upper,
            } => {
                check(*residual, "residual")?;
                if let QpBoundSource::Node(node) = lower {
                    check(*node, "lower")?;
                }
                if let QpBoundSource::Node(node) = upper {
                    check(*node, "upper")?;
                }
            }
        }
    }
    if literal_at(&dag, cost_node, 0, 1).is_some_and(|value| !value.is_finite()) {
        return Err(invalid(
            format!("cost node {cost_node}"),
            "literal objective is nonfinite",
        ));
    }
    let cost = select(&mut dag, cost_node, 0, 1)?;
    dag.outputs = vec![LabelledNode {
        label: "cost".into(),
        node: cost,
    }];
    let mut rows = Vec::new();
    let mut metadata = Vec::new();
    let mut offsets = vec![0];
    for (index, constraint) in constraints.iter().enumerate() {
        let index = u32::try_from(index)
            .map_err(|_| invalid("constraints", "source constraint count exceeds u32"))?;
        let context = format!("constraint {index}");
        match constraint {
            QpConstraintSource::Comparison {
                lhs,
                rhs,
                equality,
                strict,
            } => {
                if *equality && *strict {
                    return Err(invalid(&context, "equality cannot be strict"));
                }
                let lhs_width = width(&dag, *lhs, &format!("{context} lhs"))?;
                let rhs_width = width(&dag, *rhs, &format!("{context} rhs"))?;
                if lhs_width != rhs_width && lhs_width != 1 && rhs_width != 1 {
                    return Err(invalid(
                        &context,
                        "comparison operands must have equal flattened width or be scalar",
                    ));
                }
                for row in 0..lhs_width.max(rhs_width) {
                    let row_context = format!("{context} row {row}");
                    let lower = literal_at(&dag, *lhs, row, lhs_width);
                    let upper = literal_at(&dag, *rhs, row, rhs_width);
                    if *equality {
                        if lower
                            .into_iter()
                            .chain(upper)
                            .any(|value| !value.is_finite())
                        {
                            return Err(invalid(row_context, "equality operand is nonfinite"));
                        }
                    } else {
                        if let Some(value) = lower {
                            validate_bound(value, true, &format!("{row_context} lhs lower"))?;
                        }
                        if let Some(value) = upper {
                            validate_bound(value, false, &format!("{row_context} rhs upper"))?;
                        }
                        if lower == Some(f64::NEG_INFINITY) || upper == Some(f64::INFINITY) {
                            continue;
                        }
                    }
                    let lhs = select(&mut dag, *lhs, row, lhs_width)?;
                    let rhs = select(&mut dag, *rhs, row, rhs_width)?;
                    // Coker comparisons carry rhs-lhs >= 0 (strict) or >= -eps.
                    // Normalizing its lower side gives lhs-rhs-eps <= 0.
                    let mut node = if *equality {
                        subtract(&mut dag, rhs, lhs)?
                    } else {
                        subtract(&mut dag, lhs, rhs)?
                    };
                    if !*equality && !*strict {
                        let epsilon = dag.append_scalar_constant(1e-9);
                        node = subtract(&mut dag, node, epsilon)?;
                    }
                    add_row(
                        &mut dag,
                        &mut rows,
                        &mut metadata,
                        index,
                        row,
                        if *equality {
                            ConstraintSourceSide::Equality
                        } else {
                            ConstraintSourceSide::Lower
                        },
                        node,
                    );
                }
            }
            QpConstraintSource::Bounded {
                residual,
                lower,
                upper,
            } => {
                let residual_width = width(&dag, *residual, &format!("{context} residual"))?;
                let lower_width = bound_width(
                    &dag,
                    lower,
                    residual_width,
                    &dependent,
                    &format!("{context} lower"),
                )?;
                let upper_width = bound_width(
                    &dag,
                    upper,
                    residual_width,
                    &dependent,
                    &format!("{context} upper"),
                )?;
                let same_node = matches!((lower, upper), (QpBoundSource::Node(a), QpBoundSource::Node(b)) if a == b);
                let mut equality = vec![false; residual_width];
                for (row, is_equality) in equality.iter_mut().enumerate() {
                    let row_context = format!("{context} row {row}");
                    let lower_value = bound_value(&dag, lower, row, lower_width);
                    let upper_value = bound_value(&dag, upper, row, upper_width);
                    if let Some(value) = lower_value {
                        validate_bound(value, true, &format!("{row_context} lower"))?;
                    }
                    if let Some(value) = upper_value {
                        validate_bound(value, false, &format!("{row_context} upper"))?;
                    }
                    if let (Some(a), Some(b)) = (lower_value, upper_value) {
                        if a.is_finite() && b.is_finite() && a > b {
                            return Err(invalid(
                                row_context,
                                "finite lower bound exceeds upper bound",
                            ));
                        }
                    }
                    *is_equality = same_node
                        || matches!(
                            (lower, upper),
                            (QpBoundSource::Literal(_), QpBoundSource::Literal(_))
                        ) && matches!((lower_value, upper_value), (Some(a), Some(b)) if a.is_finite() && a == b);
                }
                for side in [
                    ConstraintSourceSide::Equality,
                    ConstraintSourceSide::Lower,
                    ConstraintSourceSide::Upper,
                ] {
                    for (row, &is_equality) in equality.iter().enumerate() {
                        if (side == ConstraintSourceSide::Equality) != is_equality {
                            continue;
                        }
                        let (bound, bound_width) = if side == ConstraintSourceSide::Upper {
                            (upper, upper_width)
                        } else {
                            (lower, lower_width)
                        };
                        let value = bound_value(&dag, bound, row, bound_width);
                        if side == ConstraintSourceSide::Lower && value == Some(f64::NEG_INFINITY)
                            || side == ConstraintSourceSide::Upper && value == Some(f64::INFINITY)
                        {
                            continue;
                        }
                        let residual = select(&mut dag, *residual, row, residual_width)?;
                        let bound = bound_node(&mut dag, bound, row, bound_width)?;
                        let node = if side == ConstraintSourceSide::Lower {
                            subtract(&mut dag, bound, residual)?
                        } else {
                            subtract(&mut dag, residual, bound)?
                        };
                        add_row(&mut dag, &mut rows, &mut metadata, index, row, side, node);
                    }
                }
            }
        }
        offsets.push(
            u32::try_from(rows.len())
                .map_err(|_| invalid(&context, "canonical row count exceeds u32"))?,
        );
    }
    let declaration = MathematicalProgramDeclaration {
        decision_inputs,
        parameter_inputs,
        cost_output: "cost".into(),
        constraint_metadata: metadata,
    };
    declaration
        .symbolic_module(&dag)?
        .validate_decision_degree()
        .map_err(|error| invalid("cost or canonical constraint", error.to_string()))?;
    Ok(CanonicalQp {
        dag,
        declaration,
        rows,
        constraint_row_offsets: offsets,
    })
}
