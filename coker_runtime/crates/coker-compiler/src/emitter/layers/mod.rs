//! Canonical lowering for the supported degree-two algebraic subset.

use super::planner;
use crate::reducer::{analyze_residual, select_residual, LoweringPolicy, SparseCoefficient};
use crate::typed_dag::{visit_mapping_indices, OperationTag, TypedDag};
mod algebra;
mod generic;
mod serialization;
mod workspace;
use crate::CompileError;
use algebra::*;
use coker_bytecode::{
    BilinearLayer, BilinearTerms, BytecodeModule, CaseLayer, CaseOp, CaseRow, EvaluateInputBinding,
    EvaluateLayer, EvaluateOutputBinding, Executable, GatherLayer, GenericLayer, InputSpec, Layer,
    NonlinearOp, OutputSpec, Program, ResidualBilinearLayer, RowOp, WorkspaceRequirements,
};
pub use serialization::emit_canonical_module;
pub(crate) use serialization::emit_canonical_module_with_appended_io;

const H: u16 = u16::MAX;
const ABSENT_SLOT: u32 = u32::MAX;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ValueId {
    /// Source operation that owns this scalar in the planned graph.
    vector: u32,
    /// Row within the owning planned vector.
    row: u32,
}
type Monomial = Vec<ValueId>;
type Poly = Vec<(Monomial, f64)>;

pub(crate) struct LayerBuilder<'a> {
    dag: &'a TypedDag,
    function_count: usize,
    function_io: &'a [(Vec<usize>, Vec<usize>)],
    constants: &'a mut Vec<f32>,
    polys: Vec<Option<Vec<Poly>>>,
    widths: Vec<usize>,
    input_offsets: Vec<u32>,
    consumers: Vec<usize>,
    remaining_consumers: Vec<usize>,
    outputs: Vec<bool>,
    boundaries: Vec<bool>,
    /// Counts why adjacent ordinary bilinear layers could not be fused.
    pub(crate) merge_barriers: [usize; 5],
    materialized: Vec<Option<u32>>,
    allocations: Vec<Option<(u32, usize)>>,
    aliased: Vec<bool>,
    free_ranges: Vec<(u32, usize)>,
    frame_batches: Vec<planner::FrameBatch>,
    direct_batch: Vec<Option<usize>>,
    direct_offsets: Vec<Option<u32>>,
    reserved_frames: Vec<Option<(u32, usize)>>,
    inputs: Vec<InputSpec>,
    layers: Vec<Layer>,
    cursor: usize,
}

impl<'a> LayerBuilder<'a> {
    pub(crate) fn new(
        dag: &'a TypedDag,
        function_count: usize,
        function_io: &'a [(Vec<usize>, Vec<usize>)],
        constants: &'a mut Vec<f32>,
    ) -> Result<Self, CompileError> {
        let mut cursor: usize = 0;
        let mut offs = vec![u32::MAX; dag.operations.len()];
        let mut inputs = Vec::new();
        for input in &dag.inputs {
            let w = flat_width(dag, input.node)?;
            let o = u32::try_from(cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
            offs[input.node as usize] = o;
            inputs.push(InputSpec {
                workspace_offset: o,
                length: u16::try_from(w).map_err(|_| invalid("input", "length exceeds u16"))?,
            });
            cursor = cursor
                .checked_add(w)
                .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        }
        Ok(Self {
            dag,
            function_count,
            function_io,
            constants,
            polys: vec![None; dag.operations.len()],
            widths: vec![0; dag.operations.len()],
            input_offsets: offs,
            consumers: vec![0; dag.operations.len()],
            remaining_consumers: vec![0; dag.operations.len()],
            outputs: vec![false; dag.operations.len()],
            boundaries: vec![false; dag.operations.len()],
            materialized: vec![None; dag.operations.len()],
            allocations: vec![None; dag.operations.len()],
            aliased: vec![false; dag.operations.len()],
            free_ranges: Vec::new(),
            frame_batches: Vec::new(),
            direct_batch: vec![None; dag.operations.len()],
            direct_offsets: vec![None; dag.operations.len()],
            reserved_frames: Vec::new(),
            inputs,
            merge_barriers: [0; 5],
            layers: Vec::new(),
            cursor,
        })
    }
    /// Identifies a scalar by its planned vector and row, never by workspace.
    fn value(&self, vector: u32, row: usize) -> ValueId {
        ValueId {
            vector,
            row: row as u32,
        }
    }
    fn resolve_value(&self, value: ValueId) -> Result<u32, CompileError> {
        let base = self
            .materialized
            .get(value.vector as usize)
            .copied()
            .flatten()
            .or_else(|| {
                self.input_offsets
                    .get(value.vector as usize)
                    .copied()
                    .filter(|&x| x != u32::MAX)
            })
            .ok_or_else(|| contextual(value.vector, "planned vector was not materialized"))?;
        base.checked_add(value.row)
            .ok_or_else(|| invalid("workspace", "offset overflow"))
    }
    fn plan_materializations(&mut self) -> Result<(), CompileError> {
        let planned = planner::plan(self.dag)?;
        self.boundaries = planned.boundaries;
        self.consumers = planned.consumers;
        self.outputs = planned.outputs;
        self.remaining_consumers.clone_from(&self.consumers);
        self.frame_batches = planned.frame_batches;
        for (batch_index, batch) in self.frame_batches.iter().enumerate() {
            for &producer in &batch.producers {
                self.direct_batch[producer as usize] = Some(batch_index);
            }
        }
        for n in 0..self.dag.operations.len() {
            if self.boundaries[n] {
                let value = self.eval(n as u32)?;
                if self.materialized[n].is_none() {
                    self.materialize(n as u32, value)?;
                }
            }
        }
        Ok(())
    }
}
impl<'a> LayerBuilder<'a> {
    fn width(&mut self, node: u32) -> Result<usize, CompileError> {
        let n = node as usize;
        if self.widths[n] != 0 {
            return Ok(self.widths[n]);
        }
        let s = self
            .dag
            .shape_checked(node)
            .map_err(|_| invalid("shape", "invalid node shape"))?;
        let w = s
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b as usize))
            .ok_or_else(|| invalid("shape", "width overflow"))?;
        self.widths[n] = w;
        Ok(w)
    }
    fn eval(&mut self, node: u32) -> Result<Vec<Poly>, CompileError> {
        let n = node as usize;
        if n >= self.dag.operations.len() {
            return Err(contextual(node, "unknown node"));
        }
        if self.materialized[n].is_some() {
            let w = self.width(node)?;
            return Ok((0..w)
                .map(|i| vec![(vec![self.value(node, i)], 1.0)])
                .collect());
        }
        if let Some(v) = self.polys[n].clone() {
            return Ok(v);
        }
        if self.input_offsets[n] != u32::MAX {
            let w = self.width(node)?;
            let v: Vec<Poly> = (0..w)
                .map(|i| vec![(vec![self.value(node, i)], 1.0)])
                .collect();
            self.polys[n] = Some(v.clone());
            return Ok(v);
        }
        let op = self.dag.operations[n];
        let args = operands(self.dag, n)?.to_vec();
        // Materialization boundaries are the escape hatch from the polynomial
        // representation.  Lower their operands before composing the current
        // operation, otherwise a legal parameter-only chain (for example
        // `(a * b) * c`) is expanded to degree three before the planned
        // bilinear boundary can be applied.
        for &arg in &args {
            if self.boundaries[arg as usize]
                && self.materialized[arg as usize].is_none()
                && self.input_offsets[arg as usize] == u32::MAX
            {
                let value = self.eval(arg)?;
                self.materialize(arg, value)?;
            }
        }
        if let Some(mapping) = self.dag.mappings.get(n).and_then(Option::as_ref).cloned() {
            let values = args
                .iter()
                .map(|&arg| self.eval(arg))
                .collect::<Result<Vec<_>, _>>()?;
            let source_shapes = args
                .iter()
                .map(|&arg| {
                    self.dag
                        .shape_checked(arg)
                        .map(|shape| shape.to_vec())
                        .map_err(|_| contextual(node, "invalid mapping source shape"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let target_shape = self
                .dag
                .shape_checked(node)
                .map_err(|_| contextual(node, "invalid mapping target shape"))?;
            let mut out = Vec::new();
            visit_mapping_indices(
                &mapping,
                &source_shapes.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                target_shape,
                |operand, index| {
                    let value = values
                        .get(operand)
                        .and_then(|polys| polys.get(index))
                        .ok_or("mapping source index")?;
                    out.push(value.clone());
                    Ok(())
                },
            )
            .map_err(|message| contextual(node, message))?;
            self.polys[n] = Some(out.clone());
            return Ok(out);
        }
        let out = match op {
            OperationTag::Value => self.constant(node)?,
            OperationTag::Add | OperationTag::Sub => {
                if args.len() != 2 {
                    return Err(contextual(node, "Add/Sub arity"));
                }
                elementwise(
                    self.eval(args[0])?,
                    self.eval(args[1])?,
                    op == OperationTag::Sub,
                    node,
                )?
            }
            OperationTag::Neg => {
                if args.len() != 1 {
                    return Err(contextual(node, "Neg arity"));
                }
                self.eval(args[0])?.into_iter().map(neg).collect()
            }
            OperationTag::Mul => {
                if args.len() != 2 {
                    return Err(contextual(node, "Mul arity"));
                }
                let mut values = vec![self.eval(args[0])?, self.eval(args[1])?];
                self.materialize_bilinear_operands(&[args[0], args[1]], &mut values)?;
                elementwise_mul(values.remove(0), values.remove(0), node)?
            }
            OperationTag::Evaluate => self.emit_evaluate(node, &args)?,
            OperationTag::Dot => {
                if args.len() != 2 {
                    return Err(contextual(node, "Dot arity"));
                }
                let mut values = vec![self.eval(args[0])?, self.eval(args[1])?];
                self.materialize_bilinear_operands(&[args[0], args[1]], &mut values)?;
                let a = values.remove(0);
                let b = values.remove(0);
                if a.len() != b.len() {
                    return Err(contextual(node, "Dot dimensions"));
                }
                vec![a
                    .into_iter()
                    .zip(b)
                    .flat_map(|(x, y)| multiply(x, y))
                    .collect()]
            }
            OperationTag::Cross => cross(self, node, &args)?,
            OperationTag::Transpose => transpose(self, node, &args)?,
            OperationTag::MatMul => matmul(self, node, &args)?,
            OperationTag::Div
            | OperationTag::IntPower
            | OperationTag::Power
            | OperationTag::Exp
            | OperationTag::Sin
            | OperationTag::Cos
            | OperationTag::Tan
            | OperationTag::ArcSin
            | OperationTag::ArcCos
            | OperationTag::ArcTan
            | OperationTag::Sqrt
            | OperationTag::Abs
            | OperationTag::ArcTan2
            | OperationTag::Log => self.nonlinear(node, op, &args)?,
            OperationTag::Equal | OperationTag::LessThan | OperationTag::LessEqual => {
                return Err(contextual(node, "comparison must be consumed by Case"))
            }
            OperationTag::Case => self.emit_case(node, &args)?,
        };

        if out.iter().any(|p| max_degree(p) > 2) {
            return Err(contextual(node, "degree exceeds bilinear lowering"));
        }
        self.polys[n] = Some(out.clone());
        Ok(out)
    }
    fn constant(&mut self, node: u32) -> Result<Vec<Poly>, CompileError> {
        let n = node as usize;
        let r = *self
            .dag
            .constant_references
            .get(n)
            .ok_or_else(|| contextual(node, "missing constant reference"))?;
        if r == u32::MAX {
            return Err(contextual(node, "Value without literal"));
        }
        let st = self
            .dag
            .constant_starts
            .get(r as usize)
            .copied()
            .ok_or_else(|| contextual(node, "missing constant start"))? as usize;
        let le = self
            .dag
            .constant_lengths
            .get(r as usize)
            .copied()
            .ok_or_else(|| contextual(node, "missing constant length"))? as usize;
        let v = self
            .dag
            .constant_scalars
            .get(st..st + le)
            .ok_or_else(|| contextual(node, "invalid constant range"))?;
        Ok(v.iter().map(|&x| vec![(Vec::new(), x)]).collect())
    }
}

fn canonical_absolute_bilinear_terms(terms: &[(u16, u32, u32, f64)]) -> Vec<(u16, u32, u32, f32)> {
    use std::collections::BTreeMap;

    let mut merged = BTreeMap::<(u16, u32, u32), f64>::new();
    for &(row, left, right, coefficient) in terms {
        let (left, right) = if left == ABSENT_SLOT || right == ABSENT_SLOT {
            (left, right)
        } else {
            crate::quadratic::canonical_pair(left, right)
        };
        *merged.entry((row, left, right)).or_default() += coefficient;
    }
    merged
        .into_iter()
        .filter_map(|((row, left, right), coefficient)| {
            (coefficient != 0.0).then_some((row, left, right, coefficient as f32))
        })
        .collect()
}
fn contextual(node: u32, what: &str) -> CompileError {
    CompileError::NotImplemented(format!("canonical node {node}: {what}"))
}
fn invalid(field: &'static str, reason: &'static str) -> CompileError {
    CompileError::InvalidField { field, reason }
}

#[cfg(test)]
mod tests;
