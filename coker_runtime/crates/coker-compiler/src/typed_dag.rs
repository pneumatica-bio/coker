//! Capacity-checked, index-based tape ingestion.
//!
//! This module deliberately contains no lowering or bytecode emission.  It is
//! the ownership boundary between native Coker-object import or manual tape
//! ingestion and pure Rust compiler passes.

const NO_REFERENCE: u32 = u32::MAX;

/// An SDK-owned semantic operation tag accepted by compiler ingestion.
///
/// The native Coker frontend maps operation names explicitly. These values are
/// not Coker's private Python enum ABI, and the IR retains no Python objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OperationTag {
    Value = 0,
    Add = 1,
    Sub = 2,
    Mul = 3,
    Div = 4,
    MatMul = 5,
    IntPower = 6,
    Power = 7,
    Exp = 8,
    Sin = 9,
    Cos = 10,
    Tan = 11,
    ArcSin = 12,
    ArcCos = 13,
    ArcTan = 14,
    Sqrt = 15,
    Dot = 16,
    Cross = 17,
    Transpose = 18,
    Neg = 19,
    Abs = 20,
    Case = 21,
    Equal = 22,
    ArcTan2 = 23,
    LessThan = 24,
    LessEqual = 25,
    Evaluate = 26,
    Log = 27,
}

impl TryFrom<u8> for OperationTag {
    type Error = BuilderError;

    fn try_from(tag: u8) -> Result<Self, Self::Error> {
        let operation = match tag {
            0 => Self::Value,
            1 => Self::Add,
            2 => Self::Sub,
            3 => Self::Mul,
            4 => Self::Div,
            5 => Self::MatMul,
            6 => Self::IntPower,
            7 => Self::Power,
            8 => Self::Exp,
            9 => Self::Sin,
            10 => Self::Cos,
            11 => Self::Tan,
            12 => Self::ArcSin,
            13 => Self::ArcCos,
            14 => Self::ArcTan,
            15 => Self::Sqrt,
            16 => Self::Dot,
            17 => Self::Cross,
            18 => Self::Transpose,
            19 => Self::Neg,
            20 => Self::Abs,
            21 => Self::Case,
            22 => Self::Equal,
            23 => Self::ArcTan2,
            24 => Self::LessThan,
            25 => Self::LessEqual,
            26 => Self::Evaluate,
            27 => Self::Log,
            _ => return Err(BuilderError::UnsupportedOperation { tag }),
        };
        Ok(operation)
    }
}

/// Static index mapping attached to a node whose layout is not a direct view.
///
/// Parameters are retained verbatim from tape ingestion so lowering can compose
/// mappings against source polynomials without consulting Python or guessing
/// from shapes.  Descriptors stay compact until a consumer needs their
/// row-major indices; this avoids eager flattening and preserves parameter
/// `ValueId`s for zero-copy scalar extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaticMapping {
    /// Arbitrary row-major positions in one source, including repeated positions.
    Select { indices: Vec<u32> },
    /// Flattened row-major reshape.
    Reshape {
        source_shape: Vec<u32>,
        target_shape: Vec<u32>,
    },
    /// Axis permutation; `axes[i]` is the source axis for target axis `i`.
    Permutation { axes: Vec<u16> },
    /// Concatenation along `axis`, with each operand shape retained.
    Concatenate {
        axis: u16,
        input_shapes: Vec<Vec<u32>>,
    },
    /// Strided slice, using half-open limits.
    Slice {
        starts: Vec<u32>,
        limits: Vec<u32>,
        steps: Vec<u32>,
    },
    /// Repetition along `axis`.
    Repeat { axis: u16, repeats: u32 },
    /// NumPy-style singleton expansion.
    Broadcast {
        source_shape: Vec<u32>,
        target_shape: Vec<u32>,
    },
}

impl StaticMapping {
    fn validate(&self, output_shape: &[u32]) -> Result<(), BuilderError> {
        let product = |shape: &[u32]| -> Option<usize> {
            if shape.contains(&0) {
                return None;
            }
            shape
                .iter()
                .try_fold(1usize, |p, &x| p.checked_mul(x as usize))
        };
        if output_shape.contains(&0) {
            return Err(BuilderError::InvalidMapping("zero output extent"));
        }
        match self {
            Self::Select { indices } => {
                if product(output_shape) != Some(indices.len()) {
                    return Err(BuilderError::InvalidMapping("selection dimensions"));
                }
            }
            Self::Reshape {
                source_shape,
                target_shape,
            } => {
                if target_shape != output_shape || product(source_shape) != product(target_shape) {
                    return Err(BuilderError::InvalidMapping("reshape dimensions"));
                }
            }
            Self::Permutation { axes } => {
                let rank = output_shape.len();
                if axes.len() != rank || {
                    let mut sorted = axes.clone();
                    sorted.sort_unstable();
                    sorted != (0..rank as u16).collect::<Vec<_>>()
                } {
                    return Err(BuilderError::InvalidMapping("permutation axes"));
                }
            }
            Self::Concatenate { axis, input_shapes } => {
                let axis = *axis as usize;
                if input_shapes.is_empty()
                    || axis >= output_shape.len()
                    || input_shapes.iter().any(|s| s.contains(&0))
                    || input_shapes.iter().any(|s| {
                        s.len() != output_shape.len()
                            || s.iter()
                                .enumerate()
                                .any(|(i, &x)| i != axis && x != output_shape[i])
                    })
                    || input_shapes.iter().map(|s| s[axis] as usize).sum::<usize>()
                        != output_shape[axis] as usize
                {
                    return Err(BuilderError::InvalidMapping("concatenate dimensions"));
                }
            }
            Self::Slice {
                starts,
                limits,
                steps,
            } => {
                if starts.len() != output_shape.len()
                    || limits.len() != starts.len()
                    || steps.len() != starts.len()
                    || steps.contains(&0)
                    || starts.iter().zip(limits).zip(output_shape).zip(steps).any(
                        |(((&a, &b), &extent), &step)| a >= b || (b - a).div_ceil(step) != extent,
                    )
                {
                    return Err(BuilderError::InvalidMapping("slice dimensions"));
                }
            }
            Self::Repeat { axis, repeats } => {
                if *repeats == 0 || (*axis as usize) >= output_shape.len() {
                    return Err(BuilderError::InvalidMapping("repeat parameters"));
                }
            }
            Self::Broadcast {
                source_shape,
                target_shape,
            } => {
                if target_shape != output_shape
                    || source_shape.len() > target_shape.len()
                    || source_shape
                        .iter()
                        .rev()
                        .zip(target_shape.iter().rev())
                        .any(|(&a, &b)| a != 1 && a != b)
                {
                    return Err(BuilderError::InvalidMapping("broadcast dimensions"));
                }
            }
        }
        Ok(())
    }
}

/// Returns a node's static mapping, if one was supplied during ingestion.
pub fn mapping_for_node(dag: &TypedDag, node: u32) -> Result<Option<&StaticMapping>, BuilderError> {
    dag.mappings
        .get(node as usize)
        .ok_or(BuilderError::InvalidMapping("node index"))
        .map(|mapping| mapping.as_ref())
}
/// Maps every flattened output element to `(source operand, source flat index)`.
///
/// `source_shapes` contains one shape per operand. Concatenation therefore
/// returns the operand selected by each output coordinate; all other mappings
/// return operand zero.
pub fn mapping_indices(
    mapping: &StaticMapping,
    source_shapes: &[Vec<u32>],
    target_shape: &[u32],
) -> Result<Vec<(usize, usize)>, &'static str> {
    let source_slices = source_shapes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mut result = Vec::new();
    visit_mapping_indices(mapping, &source_slices, target_shape, |operand, index| {
        result.push((operand, index));
        Ok(())
    })?;
    Ok(result)
}

pub(crate) fn visit_mapping_indices<F>(
    mapping: &StaticMapping,
    source_shapes: &[&[u32]],
    target_shape: &[u32],
    mut visit: F,
) -> Result<(), &'static str>
where
    F: FnMut(usize, usize) -> Result<(), &'static str>,
{
    if source_shapes.is_empty() || target_shape.contains(&0) {
        return Err("mapping dimensions");
    }
    let product = |shape: &[u32]| {
        shape
            .iter()
            .try_fold(1usize, |p, &x| p.checked_mul(x as usize))
    };
    let strides = |shape: &[u32]| {
        let mut out = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            out[i] = out[i + 1] * shape[i + 1] as usize;
        }
        out
    };
    let target_len = product(target_shape).ok_or("mapping dimensions")?;
    if let StaticMapping::Select { indices } = mapping {
        if source_shapes.len() != 1 || source_shapes[0].contains(&0) || indices.len() != target_len
        {
            return Err("selection dimensions");
        }
        let source_len = product(source_shapes[0]).ok_or("selection dimensions")?;
        if indices.iter().any(|&index| index as usize >= source_len) {
            return Err("selection index out of bounds");
        }
        for &index in indices {
            visit(0, index as usize)?;
        }
        return Ok(());
    }
    let target_strides = strides(target_shape);
    let source_strides = source_shapes
        .iter()
        .map(|shape| strides(shape))
        .collect::<Vec<_>>();
    let source_lengths = source_shapes
        .iter()
        .map(|shape| product(shape).ok_or("mapping dimensions"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut coordinate = vec![0usize; target_shape.len()];
    for flat in 0..target_len {
        let mut remainder = flat;
        for (axis, &stride) in target_strides.iter().enumerate() {
            coordinate[axis] = remainder / stride;
            remainder %= stride;
        }
        let (operand, source_flat) = match mapping {
            StaticMapping::Select { .. } => {
                unreachable!("selection handled before coordinate walk")
            }
            StaticMapping::Reshape {
                source_shape,
                target_shape: mapped,
            } => {
                if source_shapes.len() != 1
                    || mapped != target_shape
                    || product(source_shape) != Some(target_len)
                    || source_shapes[0] != source_shape.as_slice()
                {
                    return Err("reshape dimensions");
                }
                (0, flat)
            }
            StaticMapping::Permutation { axes } => {
                if source_shapes.len() != 1
                    || axes.len() != target_shape.len()
                    || source_shapes[0].len() != axes.len()
                {
                    return Err("permutation dimensions");
                }
                let mut source_flat = 0;
                for (target_axis, &source_axis) in axes.iter().enumerate() {
                    let source_axis = source_axis as usize;
                    if source_axis >= source_shapes[0].len()
                        || target_shape[target_axis] != source_shapes[0][source_axis]
                    {
                        return Err("permutation axes");
                    }
                    source_flat += coordinate[target_axis] * source_strides[0][source_axis];
                }
                (0, source_flat)
            }
            StaticMapping::Broadcast {
                source_shape,
                target_shape: mapped,
            } => {
                if source_shapes.len() != 1
                    || mapped != target_shape
                    || source_shapes[0] != source_shape.as_slice()
                    || source_shape.len() > target_shape.len()
                {
                    return Err("broadcast dimensions");
                }
                let shift = target_shape.len() - source_shape.len();
                let mut source_flat = 0;
                for (axis, &extent) in source_shape.iter().enumerate() {
                    if extent != 1 && extent > target_shape[axis + shift] {
                        return Err("broadcast dimensions");
                    }
                    if extent != 1 {
                        source_flat += coordinate[axis + shift] * source_strides[0][axis];
                    }
                }
                (0, source_flat)
            }
            StaticMapping::Slice {
                starts,
                limits,
                steps,
            } => {
                if source_shapes.len() != 1
                    || starts.len() != target_shape.len()
                    || limits.len() != starts.len()
                    || steps.len() != starts.len()
                    || steps.contains(&0)
                {
                    return Err("slice dimensions");
                }
                let mut source_flat = 0;
                for axis in 0..coordinate.len() {
                    let position = starts[axis] as usize + coordinate[axis] * steps[axis] as usize;
                    if position >= limits[axis] as usize
                        || position >= source_shapes[0][axis] as usize
                    {
                        return Err("slice dimensions");
                    }
                    source_flat += position * source_strides[0][axis];
                }
                (0, source_flat)
            }
            StaticMapping::Repeat { axis, repeats } => {
                let axis = *axis as usize;
                if source_shapes.len() != 1
                    || *repeats == 0
                    || axis >= target_shape.len()
                    || !target_shape[axis].is_multiple_of(*repeats)
                    || source_shapes[0].len() != target_shape.len()
                    || source_shapes[0][axis] != target_shape[axis] / repeats
                {
                    return Err("repeat dimensions");
                }
                let source_flat = coordinate
                    .iter()
                    .enumerate()
                    .map(|(i, &value)| {
                        let value = if i == axis {
                            value / *repeats as usize
                        } else {
                            value
                        };
                        value * source_strides[0][i]
                    })
                    .sum();
                (0, source_flat)
            }
            StaticMapping::Concatenate { axis, input_shapes } => {
                let axis = *axis as usize;
                if source_shapes.len() != input_shapes.len()
                    || input_shapes.is_empty()
                    || axis >= target_shape.len()
                    || source_shapes
                        .iter()
                        .zip(input_shapes)
                        .any(|(actual, expected)| *actual != expected.as_slice())
                {
                    return Err("concatenate dimensions");
                }
                let mut position = coordinate[axis];
                let mut operand = None;
                for (index, shape) in source_shapes.iter().enumerate() {
                    if position < shape[axis] as usize {
                        operand = Some(index);
                        break;
                    }
                    position -= shape[axis] as usize;
                }
                let operand = operand.ok_or("concatenate dimensions")?;
                let source_flat = coordinate
                    .iter()
                    .enumerate()
                    .map(|(i, &value)| {
                        let value = if i == axis { position } else { value };
                        value * source_strides[operand][i]
                    })
                    .sum();
                (operand, source_flat)
            }
        };
        if source_flat >= source_lengths[operand] {
            return Err("mapping dimensions");
        }
        visit(operand, source_flat)?;
    }
    Ok(())
}

/// A compact view of one node's shape inside [`TypedDag::shape_scalars`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimension {
    /// Offset of the first extent in [`TypedDag::shape_scalars`].
    pub start: u32,
    /// Number of extents.  Zero denotes a scalar.
    pub rank: u16,
}

/// A labelled boundary value in source order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelledNode {
    /// Copied source label; it never borrows Python storage.
    pub label: String,
    /// Source-order node index.
    pub node: u32,
}

/// Index-based, struct-of-arrays representation of one extracted tape.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedDag {
    /// Operation for each source-order node.
    pub operations: Vec<OperationTag>,
    /// Start offset in [`Self::operand_indices`] for each node.
    pub operand_starts: Vec<u32>,
    /// Operand count for each node.
    pub operand_counts: Vec<u16>,
    /// Flattened operand node indices.
    pub operand_indices: Vec<u32>,
    /// Shape descriptor for each node.
    pub dimensions: Vec<Dimension>,
    /// Optional explicit gather mapping for each node.
    pub mappings: Vec<Option<StaticMapping>>,
    /// Constant index for each node, or `u32::MAX` when absent.
    pub constant_references: Vec<u32>,
    /// Nested-function reference for each node, or `u32::MAX` when absent.
    pub function_references: Vec<u32>,
    /// Constant value offsets in [`Self::constant_scalars`].
    pub constant_starts: Vec<u32>,
    /// Constant value lengths.
    pub constant_lengths: Vec<u32>,
    /// Constant dimensions.
    pub constant_dimensions: Vec<Dimension>,
    /// Flattened constant values followed by shape extents.
    pub constant_scalars: Vec<f64>,
    /// Flattened node and constant shape extents.
    pub shape_scalars: Vec<u32>,
    /// Labelled inputs in declared executable ABI order.
    pub inputs: Vec<LabelledNode>,
    /// Labelled tape outputs in source order.
    pub outputs: Vec<LabelledNode>,
}

impl TypedDag {
    /// Returns a node shape without allocating, checking both node and scalar
    /// extent bounds before borrowing the packed shape storage.
    pub(crate) fn shape_checked(&self, node: u32) -> Result<&[u32], BuilderError> {
        let index =
            usize::try_from(node).map_err(|_| BuilderError::InvalidMapping("node index"))?;
        let dimension = self
            .dimensions
            .get(index)
            .ok_or(BuilderError::InvalidMapping("node index"))?;
        let start = usize::try_from(dimension.start)
            .map_err(|_| BuilderError::InvalidMapping("shape start"))?;
        let end = start
            .checked_add(dimension.rank as usize)
            .ok_or(BuilderError::InvalidMapping("shape bounds"))?;
        self.shape_scalars
            .get(start..end)
            .ok_or(BuilderError::InvalidMapping("shape bounds"))
    }
}

mod ingest;
mod synthesize;

pub use ingest::{Builder, BuilderCapacities, BuilderError};
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::dag_fixture;

    fn parameter_fixture() -> TypedDag {
        dag_fixture(&[(OperationTag::Value, &[], &[])], &[(0, "p")], &[])
    }

    fn difference_fixture() -> TypedDag {
        dag_fixture(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::Value, &[], &[]),
                (OperationTag::Sub, &[0, 1], &[]),
            ],
            &[(0, "x"), (1, "p")],
            &[(2, "f")],
        )
    }

    fn capacities() -> BuilderCapacities {
        BuilderCapacities {
            nodes: 2,
            operands: 1,
            constants: 1,
            scalars: 3,
            inputs: 1,
            outputs: 1,
            calls: 0,
        }
    }

    fn build_fixture() -> TypedDag {
        let mut builder = Builder::new(capacities());
        assert_eq!(builder.push_constant(&[2.0], &[1]), Ok(0));
        assert_eq!(
            builder.push_node(0, OperationTag::Value as u8, &[], &[], Some(0), None),
            Ok(())
        );
        assert_eq!(
            builder.push_node(1, OperationTag::Neg as u8, &[0], &[1], None, None),
            Ok(())
        );
        assert_eq!(builder.push_input("x".into(), 0), Ok(()));
        assert_eq!(builder.push_output("y".into(), 1), Ok(()));
        builder.finish_tape().unwrap()
    }

    #[test]
    fn builder_preserves_source_order_in_archive_storage() {
        let dag = build_fixture();
        assert_eq!(dag.operations, vec![OperationTag::Value, OperationTag::Neg]);
        assert_eq!(dag.operand_starts, vec![0, 0]);
        assert_eq!(dag.operand_counts, vec![0, 1]);
        assert_eq!(dag.operand_indices, vec![0]);
        assert_eq!(dag.constant_scalars, vec![2.0]);
        assert_eq!(dag.shape_scalars, vec![1, 1]);
        assert_eq!(
            dag.inputs,
            vec![LabelledNode {
                label: "x".into(),
                node: 0
            }]
        );
        assert_eq!(
            dag.outputs,
            vec![LabelledNode {
                label: "y".into(),
                node: 1
            }]
        );
    }

    #[test]
    fn builder_rejects_first_invalid_push() {
        let mut builder = Builder::new(capacities());
        assert_eq!(builder.push_constant(&[2.0], &[1]), Ok(0));
        assert_eq!(
            builder.push_node(1, OperationTag::Value as u8, &[], &[], Some(0), None),
            Err(BuilderError::NodeOutOfOrder {
                expected: 0,
                actual: 1,
            })
        );
        assert_eq!(
            builder.push_node(0, OperationTag::Value as u8, &[0], &[], Some(0), None),
            Err(BuilderError::ForwardReference {
                node: 0,
                operand_position: 0,
                operand: 0,
            })
        );
    }

    #[test]
    fn finish_rejects_missing_declared_data() {
        let builder = Builder::new(capacities());
        assert_eq!(
            builder.finish_tape(),
            Err(BuilderError::Incomplete {
                field: "nodes",
                declared: 2,
                received: 0,
            })
        );
    }

    fn mapping_builder(shape: &[u32]) -> Builder {
        let mut builder = Builder::new(BuilderCapacities {
            nodes: 1,
            operands: 0,
            constants: 0,
            scalars: shape.len(),
            inputs: 0,
            outputs: 0,
            calls: 0,
        });
        builder
            .push_node(0, OperationTag::Value as u8, &[], shape, None, None)
            .unwrap();
        builder
    }

    #[test]
    fn mapping_parameters_survive_ingestion_and_query() {
        let mut builder = mapping_builder(&[2, 2]);
        let mapping = StaticMapping::Reshape {
            source_shape: vec![1, 4],
            target_shape: vec![2, 2],
        };
        builder.push_mapping(0, mapping.clone()).unwrap();
        let dag = builder.finish_tape().unwrap();
        assert_eq!(mapping_for_node(&dag, 0).unwrap(), Some(&mapping));
    }

    #[test]
    fn invalid_mapping_is_rejected_before_finish() {
        let mut builder = mapping_builder(&[2, 2]);
        assert_eq!(
            builder.push_mapping(0, StaticMapping::Permutation { axes: vec![0, 0] }),
            Err(BuilderError::InvalidMapping("permutation axes"))
        );
    }
    #[test]
    fn slice_mapping_allows_offset_source_for_scalar_output() {
        let mut builder = mapping_builder(&[1]);
        builder
            .push_mapping(
                0,
                StaticMapping::Slice {
                    starts: vec![3],
                    limits: vec![4],
                    steps: vec![1],
                },
            )
            .unwrap();
    }

    #[test]
    fn specialization_replaces_input_with_constant_and_preserves_parameters() {
        let specialized = difference_fixture()
            .specialize_inputs(&[(0, &[1.0])])
            .unwrap();
        assert_eq!(
            specialized.inputs,
            vec![LabelledNode {
                label: "p".into(),
                node: 1
            }]
        );
        assert_eq!(specialized.constant_scalars, vec![1.0]);
        assert_eq!(specialized.constant_references[0], 0);
        assert_eq!(specialized.outputs[0].label, "f");
    }

    #[test]
    fn synthesis_appends_scalar_output_expression() {
        let mut dag = parameter_fixture();
        let two = dag.append_scalar_constant(2.0);
        let product = dag
            .append_scalar_operation(OperationTag::Mul, &[two, 0])
            .unwrap();
        dag.append_output("double_p".into(), product).unwrap();
        assert_eq!(
            dag.outputs,
            vec![LabelledNode {
                label: "double_p".into(),
                node: product
            }]
        );
        assert_eq!(dag.constant_scalars, vec![2.0]);
        assert_eq!(dag.operand_indices, vec![two, 0]);
    }
    #[test]
    fn append_clone_reuses_parameter_and_specializes_decision() {
        let source = difference_fixture();
        let mut destination = parameter_fixture();
        let remap = destination
            .append_clone(&source, &[(0, &[1.0])], &[(1, 0)])
            .unwrap();
        assert_eq!(remap.len(), 3);
        assert_eq!(remap[1], 0);
        assert_eq!(destination.inputs.len(), 1);
        assert_eq!(destination.constant_scalars, vec![1.0]);
        assert_eq!(
            &destination.operand_indices[destination.operand_starts[remap[2] as usize] as usize..],
            &[remap[0], 0]
        );
    }
}
#[cfg(test)]
mod mapping_tests {
    use super::*;

    fn flat(mapping: StaticMapping, source: Vec<u32>, target: Vec<u32>) -> Vec<(usize, usize)> {
        mapping_indices(&mapping, &[source], &target).unwrap()
    }

    #[test]
    fn all_single_operand_mappings() {
        assert_eq!(
            flat(
                StaticMapping::Reshape {
                    source_shape: vec![2, 2],
                    target_shape: vec![4]
                },
                vec![2, 2],
                vec![4]
            ),
            vec![(0, 0), (0, 1), (0, 2), (0, 3)]
        );
        assert_eq!(
            flat(
                StaticMapping::Permutation { axes: vec![1, 0] },
                vec![2, 3],
                vec![3, 2]
            ),
            vec![(0, 0), (0, 3), (0, 1), (0, 4), (0, 2), (0, 5)]
        );
        assert_eq!(
            flat(
                StaticMapping::Broadcast {
                    source_shape: vec![1, 2],
                    target_shape: vec![3, 2]
                },
                vec![1, 2],
                vec![3, 2]
            ),
            vec![(0, 0), (0, 1), (0, 0), (0, 1), (0, 0), (0, 1)]
        );
        assert_eq!(
            flat(
                StaticMapping::Slice {
                    starts: vec![1],
                    limits: vec![3],
                    steps: vec![1]
                },
                vec![4],
                vec![2]
            ),
            vec![(0, 1), (0, 2)]
        );
        assert_eq!(
            flat(
                StaticMapping::Repeat {
                    axis: 0,
                    repeats: 2
                },
                vec![2],
                vec![4]
            ),
            vec![(0, 0), (0, 0), (0, 1), (0, 1)]
        );
    }

    #[test]
    fn concatenate_selects_operand() {
        let mapping = StaticMapping::Concatenate {
            axis: 0,
            input_shapes: vec![vec![2], vec![1]],
        };
        assert_eq!(
            mapping_indices(&mapping, &[vec![2], vec![1]], &[3]).unwrap(),
            vec![(0, 0), (0, 1), (1, 0)]
        );
    }
}
