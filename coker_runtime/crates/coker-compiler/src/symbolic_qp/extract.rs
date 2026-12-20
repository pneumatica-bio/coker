mod assembly;

pub(crate) use assembly::extract_direct_qp_coefficients;

use std::collections::HashMap;

use super::support::reachable_nodes;
use super::{SymbolicModule, SymbolicOutputRole};
use crate::typed_dag::{mapping_for_node, OperationTag, StaticMapping, TypedDag};
use crate::CompileError;

/// Affine provenance for one synthesized scalar: a fixed literal base plus
/// bounded parameter contributions.
#[derive(Debug, Clone)]
pub(crate) struct PackedQpProvenance {
    pub constant: f64,
    pub terms: Vec<PackedQpSource>,
}

/// One source contribution in an affine packed coefficient expression.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedQpSource {
    pub source_input: u32,
    pub source_index: u32,
    pub sign: i8,
    pub scale: f64,
}

const MAX_PACKED_AFFINE_TERMS: usize = 16;

fn append_provenance(
    mut left: PackedQpProvenance,
    right: PackedQpProvenance,
) -> Option<PackedQpProvenance> {
    left.constant += right.constant;
    left.terms.extend(right.terms);
    (left.terms.len() <= MAX_PACKED_AFFINE_TERMS && left.constant.is_finite()).then_some(left)
}

fn scale_provenance(
    mut source: PackedQpProvenance,
    factor: f64,
    negate: bool,
) -> Option<PackedQpProvenance> {
    source.constant *= factor;
    if negate {
        source.constant = -source.constant;
    }
    for term in &mut source.terms {
        term.scale *= factor;
        if negate {
            term.sign = -term.sign;
        }
        if !term.scale.is_finite() {
            return None;
        }
    }
    source.constant.is_finite().then_some(source)
}

fn affine_provenance(
    operation: OperationTag,
    operands: &[u32],
    sources: &HashMap<u32, PackedQpProvenance>,
    literals: &HashMap<u32, f64>,
) -> Option<PackedQpProvenance> {
    let operand = |index| {
        sources.get(&operands[index]).cloned().or_else(|| {
            literals
                .get(&operands[index])
                .copied()
                .map(|constant| PackedQpProvenance {
                    constant,
                    terms: Vec::new(),
                })
        })
    };
    match operation {
        OperationTag::Neg => operand(0).and_then(|source| scale_provenance(source, 1.0, true)),
        OperationTag::Add | OperationTag::Sub => {
            let left = operand(0)?;
            let mut right = operand(1)?;
            if operation == OperationTag::Sub {
                right = scale_provenance(right, 1.0, true)?;
            }
            append_provenance(left, right)
        }
        OperationTag::Mul | OperationTag::Div => {
            let left = sources.get(&operands[0]).cloned();
            let right = sources.get(&operands[1]).cloned();
            match (left, right) {
                (Some(source), None) => literals.get(&operands[1]).copied().and_then(|value| {
                    (operation != OperationTag::Div || value != 0.0)
                        .then(|| {
                            if operation == OperationTag::Div {
                                1.0 / value
                            } else {
                                value
                            }
                        })
                        .and_then(|factor| scale_provenance(source, factor, false))
                }),
                (None, Some(source)) if operation == OperationTag::Mul => literals
                    .get(&operands[0])
                    .copied()
                    .and_then(|value| scale_provenance(source, value, false)),
                _ => None,
            }
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DirectQpCoefficients {
    pub p_entries: Vec<(u32, u32)>,
    pub p: Vec<u32>,
    pub p_sources: Vec<Option<PackedQpProvenance>>,
    pub p_base: Vec<f64>,
    pub e_entries: Vec<(u32, u32)>,
    pub e: Vec<u32>,
    pub e_sources: Vec<Option<PackedQpProvenance>>,
    pub e_base: Vec<f64>,
    pub g_entries: Vec<(u32, u32)>,
    pub g: Vec<u32>,
    pub g_sources: Vec<Option<PackedQpProvenance>>,
    pub g_base: Vec<f64>,
    pub q: Vec<u32>,
    pub q_sources: Vec<Option<PackedQpProvenance>>,
    pub q_base: Vec<f64>,
    pub d: Vec<u32>,
    pub d_sources: Vec<Option<PackedQpProvenance>>,
    pub d_base: Vec<f64>,
    pub h: Vec<u32>,
    pub h_sources: Vec<Option<PackedQpProvenance>>,
    pub h_base: Vec<f64>,
    pub r: u32,
    pub r_source: Option<PackedQpProvenance>,
    pub r_base: f64,
    /// Time spent traversing the source DAG and assembling coefficient expressions,
    /// excluding calls that create scalar nodes through `ScalarSynth`.
    pub coefficient_traversal_ns: u64,
    /// Time spent in `ScalarSynth` while creating interned scalar DAG nodes.
    pub scalar_synthesis_ns: u64,
    /// Number of source nodes reachable from the declared QP outputs.
    pub source_dag_nodes: usize,
    /// Number of DAG nodes appended while extracting coefficients.
    pub synthesized_dag_nodes: usize,
    /// Coefficient element counts in deterministic P,E,G,q,d,h,r order.
    pub coefficient_elements: [usize; 7],
    /// Literal coefficient elements and parameter-backed element operations.
    pub literal_constant_elements: usize,
    pub parameter_elements: usize,
    /// Cache misses and hits in scalar extraction interning.
    pub scalar_operation_count: usize,
    /// Cache misses and hits in scalar extraction interning.
    pub scalar_operation_categories: [usize; 3],
    pub scalar_cache_hits: usize,
    /// Structurally absent coefficient terms elided before descriptor planning.
    pub discarded_zero_terms: usize,
}

#[derive(Clone)]
struct Poly {
    terms: Vec<Option<u32>>,
}

/// Interns scalar glue expressions while preserving first-use node ordering.
/// `synthesis_ns` measures only successful scalar-node append calls; cache hits
/// intentionally contribute no synthesis time.
struct ScalarSynth<'a> {
    builder: &'a mut TypedDag,
    // Scalar glue operations are unary or binary; cache keys need no heap storage.
    operations: HashMap<(u8, u32, Option<u32>), u32>,
    constants: HashMap<u64, u32>,
    literal_by_node: HashMap<u32, f64>,
    /// Ordered bounded affine source terms for synthesized scalar nodes.
    source_by_node: HashMap<u32, PackedQpProvenance>,
    synthesis_ns: u64,
    operation_count: usize,
    operation_categories: [usize; 3],
    cache_hits: usize,
}

impl<'a> ScalarSynth<'a> {
    fn new(builder: &'a mut TypedDag) -> Self {
        Self {
            builder,
            operations: HashMap::new(),
            source_by_node: HashMap::new(),
            constants: HashMap::new(),
            literal_by_node: HashMap::new(),
            synthesis_ns: 0,
            operation_count: 0,
            operation_categories: [0; 3],
            cache_hits: 0,
        }
    }
    fn constant(&mut self, value: f64) -> u32 {
        let key = value.to_bits();
        if let Some(&node) = self.constants.get(&key) {
            self.cache_hits += 1;
            return node;
        }
        let started = std::time::Instant::now();
        let node = self.builder.append_scalar_constant(value);
        self.synthesis_ns = self.synthesis_ns.saturating_add(crate::elapsed_ns(started));
        self.constants.insert(key, node);
        self.literal_by_node.insert(node, value);
        node
    }

    fn operation(
        &mut self,
        operation: OperationTag,
        operands: &[u32],
    ) -> Result<u32, CompileError> {
        let key = (operation as u8, operands[0], operands.get(1).copied());
        if let Some(&node) = self.operations.get(&key) {
            self.cache_hits += 1;
            return Ok(node);
        }
        self.operation_count += 1;
        let category = match operation {
            OperationTag::Add => 0,
            OperationTag::Mul => 1,
            _ => 2,
        };
        self.operation_categories[category] += 1;
        let started = std::time::Instant::now();
        let node = self
            .builder
            .append_scalar_operation(operation, operands)
            .map_err(builder_error)?;
        self.synthesis_ns = self.synthesis_ns.saturating_add(crate::elapsed_ns(started));
        self.operations.insert(key, node);
        if let Some(provenance) = affine_provenance(
            operation,
            operands,
            &self.source_by_node,
            &self.literal_by_node,
        ) {
            if !provenance.terms.is_empty() || provenance.constant != 0.0 {
                self.source_by_node.insert(node, provenance);
            }
        }
        Ok(node)
    }
}

fn operation_arity(node: u32, operation: OperationTag) -> CompileError {
    CompileError::NotImplemented(format!(
        "source node {node} operation {operation:?}: operation arity"
    ))
}
fn unsupported(reason: &'static str) -> CompileError {
    CompileError::InvalidField {
        field: "source",
        reason,
    }
}
fn builder_error(error: impl ToString) -> CompileError {
    CompileError::NotImplemented(error.to_string())
}

fn literal_scalar(source: &TypedDag, node: u32, element: usize) -> Option<f64> {
    let reference = *source.constant_references.get(node as usize)?;
    if reference == u32::MAX {
        return None;
    }
    let start = *source.constant_starts.get(reference as usize)? as usize;
    let length = *source.constant_lengths.get(reference as usize)? as usize;
    source
        .constant_scalars
        .get(start..start + length)?
        .get(element)
        .copied()
}
fn scalar(
    synth: &mut ScalarSynth<'_>,
    operation: OperationTag,
    operands: &[u32],
) -> Result<u32, CompileError> {
    let literal = |index| synth.literal_by_node.get(&operands[index]).copied();
    let folded = match operation {
        OperationTag::Add => literal(0).zip(literal(1)).map(|(left, right)| left + right),
        OperationTag::Sub => literal(0).zip(literal(1)).map(|(left, right)| left - right),
        OperationTag::Mul => literal(0).zip(literal(1)).map(|(left, right)| left * right),
        OperationTag::Neg => literal(0).map(|value| -value),
        _ => None,
    };
    if let Some(value) = folded {
        return Ok(synth.constant(value));
    }
    if operation == OperationTag::Add {
        if synth.literal_by_node.get(&operands[0]) == Some(&0.0) {
            return Ok(operands[1]);
        }
        if synth.literal_by_node.get(&operands[1]) == Some(&0.0) {
            return Ok(operands[0]);
        }
    }
    if operation == OperationTag::Mul {
        if synth.literal_by_node.get(&operands[0]) == Some(&0.0)
            || synth.literal_by_node.get(&operands[1]) == Some(&0.0)
        {
            return Ok(synth.constant(0.0));
        }
        if synth.literal_by_node.get(&operands[0]) == Some(&1.0) {
            return Ok(operands[1]);
        }
        if synth.literal_by_node.get(&operands[1]) == Some(&1.0) {
            return Ok(operands[0]);
        }
    }
    synth.operation(operation, operands)
}

fn affine_source(synth: &ScalarSynth<'_>, node: &u32) -> Option<PackedQpProvenance> {
    synth.source_by_node.get(node).cloned().or_else(|| {
        synth
            .literal_by_node
            .get(node)
            .copied()
            .map(|constant| PackedQpProvenance {
                constant,
                terms: Vec::new(),
            })
    })
}

fn is_literal_zero(synth: &ScalarSynth<'_>, node: u32) -> bool {
    synth.literal_by_node.get(&node) == Some(&0.0)
}
/// Returns whether `node` is the synthesized negation of `operand`.
///
/// Keeping this check local to the scalar synthesizer lets polynomial assembly
/// discard exact additive inverses before asking the builder for an `Add` node.
/// This is deliberately structural: approximate floating-point cancellation is
/// not safe during symbolic extraction.
fn is_negation_of(synth: &ScalarSynth<'_>, node: u32, operand: u32) -> bool {
    let index = node as usize;
    synth.builder.operations.get(index).copied() == Some(OperationTag::Neg)
        && synth
            .builder
            .operand_starts
            .get(index)
            .and_then(|&start| synth.builder.operand_indices.get(start as usize))
            .copied()
            == Some(operand)
}

fn add(
    synth: &mut ScalarSynth<'_>,
    left: Option<u32>,
    right: Option<u32>,
) -> Result<Option<u32>, CompileError> {
    let left = left.filter(|&node| !is_literal_zero(synth, node));
    let right = right.filter(|&node| !is_literal_zero(synth, node));
    match (left, right) {
        (None, value) | (value, None) => Ok(value),
        (Some(left), Some(right))
            if is_negation_of(synth, left, right) || is_negation_of(synth, right, left) =>
        {
            Ok(None)
        }
        (Some(left), Some(right)) => {
            let node = scalar(synth, OperationTag::Add, &[left, right])?;
            Ok((!is_literal_zero(synth, node)).then_some(node))
        }
    }
}
fn negate(synth: &mut ScalarSynth<'_>, value: Option<u32>) -> Result<Option<u32>, CompileError> {
    match value {
        None => Ok(None),
        Some(value) if is_literal_zero(synth, value) => Ok(None),
        Some(value) => scalar(synth, OperationTag::Neg, &[value]).map(Some),
    }
}
fn term_count(n: usize) -> usize {
    1 + n + n * (n + 1) / 2
}
fn quadratic_index(i: usize, j: usize, n: usize) -> usize {
    let (row, column) = if i <= j { (i, j) } else { (j, i) };
    1 + n + row * (2 * n - row + 1) / 2 + column - row
}
fn multiply(
    synth: &mut ScalarSynth<'_>,
    left: &Poly,
    right: &Poly,
    n: usize,
) -> Result<Poly, CompileError> {
    let mut terms = vec![None; term_count(n)];
    for (i, left) in left.terms.iter().enumerate() {
        let Some(left) = left else { continue };
        if is_literal_zero(synth, *left) {
            continue;
        }
        for (j, right) in right.terms.iter().enumerate() {
            let Some(right) = right else { continue };
            if is_literal_zero(synth, *right) {
                continue;
            }
            let index = match (i, j) {
                (0, index) | (index, 0) => index,
                _ if i <= n && j <= n => quadratic_index(i - 1, j - 1, n),
                _ => return Err(unsupported("decision-dependent nonlinear operation")),
            };
            let product = Some(scalar(synth, OperationTag::Mul, &[*left, *right])?);
            terms[index] = add(synth, terms[index], product)?;
        }
    }
    Ok(Poly { terms })
}
fn width(dag: &TypedDag, node: u32) -> Result<usize, CompileError> {
    dag.shape_checked(node)
        .map_err(builder_error)?
        .iter()
        .try_fold(1usize, |width, &extent| width.checked_mul(extent as usize))
        .ok_or_else(|| unsupported("shape overflow"))
}
fn operands(dag: &TypedDag, node: u32) -> Result<&[u32], CompileError> {
    let node = node as usize;
    let start = *dag
        .operand_starts
        .get(node)
        .ok_or_else(|| unsupported("operand bounds"))? as usize;
    let end = start + dag.operand_counts[node] as usize;
    dag.operand_indices
        .get(start..end)
        .ok_or_else(|| unsupported("operand bounds"))
}
fn decision_offset(
    decisions: &[u32],
    node: u32,
    dag: &TypedDag,
    element: usize,
) -> Result<usize, CompileError> {
    let mut offset = 0;
    for &decision in decisions {
        if decision == node {
            return Ok(offset + element);
        }
        offset += width(dag, decision)?;
    }
    Err(CompileError::InvalidField {
        field: "decision_inputs",
        reason: "missing decision",
    })
}

fn unravel(mut index: usize, shape: &[u32]) -> Vec<usize> {
    let mut coordinates = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        let extent = shape[axis] as usize;
        coordinates[axis] = index % extent;
        index /= extent;
    }
    coordinates
}
fn ravel(coordinates: &[usize], shape: &[u32]) -> usize {
    coordinates
        .iter()
        .zip(shape)
        .fold(0, |index, (&coordinate, &extent)| {
            index * extent as usize + coordinate
        })
}

/// Returns the source element used by an output element under a static mapping.
/// The caller validates mapping arity once before walking output elements.
fn mapped_index(
    dag: &TypedDag,
    node: u32,
    operand: u32,
    output: usize,
) -> Result<usize, CompileError> {
    let source_shape = dag.shape_checked(operand).map_err(builder_error)?;
    let output_shape = dag.shape_checked(node).map_err(builder_error)?;
    let mapping = mapping_for_node(dag, node).map_err(builder_error)?;
    if let Some(StaticMapping::Select { indices }) = mapping {
        if indices.len() != width(dag, node)? {
            return Err(unsupported("selection dimensions"));
        }
        let index = indices
            .get(output)
            .copied()
            .ok_or_else(|| unsupported("selection output index"))? as usize;
        if index >= width(dag, operand)? {
            return Err(unsupported("selection source index"));
        }
        return Ok(index);
    }
    if width(dag, operand)? == 1 {
        return Ok(0);
    }
    let Some(mapping) = mapping else {
        return Ok(output.min(width(dag, operand)? - 1));
    };
    let out = unravel(output, output_shape);
    let source = match mapping {
        StaticMapping::Select { .. } => unreachable!("selection handled before scalar fast path"),
        StaticMapping::Reshape { .. } => unravel(output, source_shape),
        StaticMapping::Permutation { axes } => {
            let mut coordinates = vec![0; source_shape.len()];
            for (target_axis, &source_axis) in axes.iter().enumerate() {
                coordinates[source_axis as usize] = out[target_axis];
            }
            coordinates
        }
        StaticMapping::Broadcast { .. } => {
            let rank_delta = output_shape.len() - source_shape.len();
            source_shape
                .iter()
                .enumerate()
                .map(|(axis, &extent)| {
                    if extent == 1 {
                        0
                    } else {
                        out[axis + rank_delta]
                    }
                })
                .collect()
        }
        StaticMapping::Concatenate { axis, input_shapes } => {
            let mut selected = None;
            let mut coordinate = out.clone();
            let mut position = out[*axis as usize];
            for (operand_index, shape) in input_shapes.iter().enumerate() {
                if position < shape[*axis as usize] as usize {
                    selected = Some(operand_index);
                    coordinate[*axis as usize] = position;
                    break;
                }
                position -= shape[*axis as usize] as usize;
            }
            if selected
                != Some(
                    operands(dag, node)?
                        .iter()
                        .position(|&value| value == operand)
                        .ok_or_else(|| unsupported("concatenate operand"))?,
                )
            {
                return Err(unsupported("concatenate operand"));
            }
            coordinate
        }
        StaticMapping::Slice { starts, steps, .. } => out
            .iter()
            .enumerate()
            .map(|(axis, &value)| starts[axis] as usize + value * steps[axis] as usize)
            .collect(),
        StaticMapping::Repeat { axis, repeats } => {
            let mut coordinate = out;
            coordinate[*axis as usize] /= *repeats as usize;
            coordinate
        }
    };
    Ok(ravel(&source, source_shape))
}
fn apply_nonlinear(
    synth: &mut ScalarSynth<'_>,
    operation: OperationTag,
    left: &Poly,
    right: Option<&Poly>,
) -> Result<Poly, CompileError> {
    if std::iter::once(left)
        .chain(right)
        .any(|value| value.terms.iter().skip(1).any(Option::is_some))
    {
        return Err(unsupported("decision-dependent nonlinear operation"));
    }
    let mut result = Poly {
        terms: vec![None; left.terms.len()],
    };
    let left = left.terms[0].ok_or_else(|| unsupported("nonlinear expression"))?;
    let value = if let Some(right) = right {
        let right = right.terms[0].ok_or_else(|| unsupported("nonlinear expression"))?;
        scalar(synth, operation, &[left, right])?
    } else {
        scalar(synth, operation, &[left])?
    };
    result.terms[0] = Some(value);
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::dag_fixture;

    fn empty_dag() -> TypedDag {
        dag_fixture(&[], &[], &[])
    }

    #[test]
    fn affine_source_preserves_nonzero_constant_and_signed_parameter() {
        let mut builder = empty_dag();
        let mut synth = ScalarSynth::new(&mut builder);
        let parameter = synth.builder.append_scalar_constant(0.0);
        synth.source_by_node.insert(
            parameter,
            PackedQpProvenance {
                constant: 1.25,
                terms: vec![PackedQpSource {
                    source_input: 7,
                    source_index: 3,
                    sign: -1,
                    scale: 2.5,
                }],
            },
        );
        let literal = synth.constant(3.0);
        let affine = scalar(&mut synth, OperationTag::Add, &[parameter, literal]).unwrap();
        let provenance = affine_source(&synth, &affine).expect("affine provenance");
        assert_eq!(provenance.constant, 4.25);
        assert_eq!(provenance.terms.len(), 1);
        assert_eq!(provenance.terms[0].sign, -1);
        assert_eq!(provenance.terms[0].scale, 2.5);
        let negated = scalar(&mut synth, OperationTag::Neg, &[affine]).unwrap();
        let negated = affine_source(&synth, &negated).expect("negated affine provenance");
        assert_eq!(negated.constant, -4.25);
        assert_eq!(negated.terms[0].sign, 1);
        let subtracted = scalar(&mut synth, OperationTag::Sub, &[parameter, literal]).unwrap();
        let subtracted = affine_source(&synth, &subtracted).expect("subtracted affine provenance");
        assert_eq!(subtracted.constant, -1.75);
        assert_eq!(subtracted.terms[0].sign, -1);
    }

    #[test]
    fn repeated_scalar_expression_reuses_synthesized_node() {
        let mut builder = empty_dag();
        let mut synth = ScalarSynth::new(&mut builder);
        let left = synth.constant(3.0);
        let right = synth.constant(4.0);
        let first = synth.operation(OperationTag::Mul, &[left, right]).unwrap();
        let operation_count = synth.builder.operations.len();
        let second = synth.operation(OperationTag::Mul, &[left, right]).unwrap();

        assert_eq!(first, second);
        assert_eq!(synth.builder.operations.len(), operation_count);
    }

    #[test]
    fn structural_zero_does_not_synthesize_product() {
        let mut builder = empty_dag();
        let mut synth = ScalarSynth::new(&mut builder);
        let zero = synth.constant(0.0);
        let right_value = synth.constant(2.0);
        let left = Poly {
            terms: vec![Some(zero), None],
        };
        let right = Poly {
            terms: vec![Some(right_value), None],
        };
        let product = multiply(&mut synth, &left, &right, 1).unwrap();
        assert!(product.terms.iter().all(Option::is_none));
        assert_eq!(synth.operation_count, 0);
        assert_eq!(synth.builder.operations.len(), 2);
    }

    #[test]
    fn algebraic_zero_regressions_do_not_append_scalar_operations() {
        let mut builder = empty_dag();
        let mut synth = ScalarSynth::new(&mut builder);
        let zero = synth.constant(0.0);
        let negative_zero = synth.constant(-0.0);
        let two = synth.constant(2.0);
        let negative_two = synth.constant(-2.0);

        assert_eq!(add(&mut synth, Some(two), Some(zero)).unwrap(), Some(two));
        assert_eq!(add(&mut synth, Some(zero), Some(two)).unwrap(), Some(two));
        assert_eq!(
            add(&mut synth, Some(negative_zero), Some(two)).unwrap(),
            Some(two)
        );
        assert_eq!(
            add(&mut synth, Some(two), Some(negative_two)).unwrap(),
            None
        );
        assert_eq!(synth.operation_count, 0);
        assert_eq!(synth.builder.operations.len(), 4);
    }

    #[test]
    fn symbolic_additive_inverse_is_elided_before_add_node() {
        let mut builder = empty_dag();
        let mut synth = ScalarSynth::new(&mut builder);
        let literal = synth.constant(2.0);
        // Exp prevents literal folding and stands in for a parameter-backed
        // scalar without constructing a complete source DAG in this unit test.
        let value = synth.operation(OperationTag::Exp, &[literal]).unwrap();
        let inverse = negate(&mut synth, Some(value)).unwrap();
        let operations_before_add = synth.operation_count;
        assert_eq!(add(&mut synth, Some(value), inverse).unwrap(), None);
        assert_eq!(synth.operation_count, operations_before_add);
        assert_eq!(
            synth
                .builder
                .operations
                .iter()
                .filter(|&&operation| operation == OperationTag::Add)
                .count(),
            0
        );
    }

    #[test]
    fn reachable_parameter_only_call_reports_coefficient_source_context() {
        use crate::symbolic_qp::mathematical_program::SymbolicOutput;
        use crate::typed_dag::{Builder, BuilderCapacities};

        let mut builder = Builder::new(BuilderCapacities {
            nodes: 3,
            operands: 1,
            constants: 0,
            scalars: 0,
            inputs: 2,
            outputs: 1,
            calls: 1,
        });
        builder
            .push_node(0, OperationTag::Value as u8, &[], &[], None, None)
            .unwrap();
        builder.push_input("parameter".into(), 0).unwrap();
        builder
            .push_node(1, OperationTag::Value as u8, &[], &[], None, None)
            .unwrap();
        builder.push_input("unused_decision".into(), 1).unwrap();
        builder
            .push_node(2, OperationTag::Evaluate as u8, &[0], &[], None, Some(0))
            .unwrap();
        builder.push_output("cost".into(), 2).unwrap();
        let source = builder.finish_tape().unwrap();
        let module = SymbolicModule {
            dag: source.clone(),
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            outputs: vec![SymbolicOutput {
                label: "cost".into(),
                node: 2,
                role: SymbolicOutputRole::Cost,
            }],
        };
        let error = extract_direct_qp_coefficients(&mut source.clone(), &source, &module, 0, 0)
            .unwrap_err();
        assert!(
            matches!(error, CompileError::InvalidQpSource { context, reason }
            if context.contains("node 2 operation Evaluate")
                && reason.contains("only in requested postsolve outputs"))
        );
    }
}
