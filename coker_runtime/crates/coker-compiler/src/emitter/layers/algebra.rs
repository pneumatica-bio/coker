//! Algebraic polynomial operations and shape-aware lowering.

use super::*;

impl LayerBuilder<'_> {
    /// Materialize operand polynomials when their product would exceed the
    /// degree-two representation. Materialization replaces the operand with
    /// workspace-backed leaf values, so recursive bilinear chains remain legal.
    pub(super) fn materialize_bilinear_operands(
        &mut self,
        nodes: &[u32],
        values: &mut [Vec<Poly>],
    ) -> Result<(), CompileError> {
        debug_assert_eq!(nodes.len(), values.len());
        for i in 0..values.len() {
            let degree = values[i].iter().map(max_degree).max().unwrap_or(0);
            let other_degree = values
                .iter()
                .enumerate()
                .filter_map(|(j, value)| {
                    (i != j).then_some(value.iter().map(max_degree).max().unwrap_or(0))
                })
                .max()
                .unwrap_or(0);
            if degree + other_degree > 2 && degree > 0 {
                let node = nodes[i];
                self.materialize(node, values[i].clone())?;
                values[i] = self.eval(node)?;
            }
        }
        Ok(())
    }
}

pub(super) fn scalar_poly(p: &Poly) -> Option<f64> {
    (p.len() == 1 && p[0].0.is_empty()).then_some(p[0].1)
}
pub(super) fn flat_width(dag: &TypedDag, node: u32) -> Result<usize, CompileError> {
    dag.shape_checked(node)
        .map_err(|_| invalid("shape", "invalid node shape"))?
        .iter()
        .try_fold(1usize, |width, &extent| width.checked_mul(extent as usize))
        .ok_or_else(|| invalid("shape", "width overflow"))
}

pub(super) fn operands(d: &TypedDag, n: usize) -> Result<&[u32], CompileError> {
    let s = *d
        .operand_starts
        .get(n)
        .ok_or_else(|| invalid("node", "missing operand start"))? as usize;
    let c = *d
        .operand_counts
        .get(n)
        .ok_or_else(|| invalid("node", "missing operand count"))? as usize;
    d.operand_indices
        .get(s..s + c)
        .ok_or_else(|| invalid("node", "operand range"))
}
pub(super) fn elementwise(
    a: Vec<Poly>,
    b: Vec<Poly>,
    sub: bool,
    n: u32,
) -> Result<Vec<Poly>, CompileError> {
    let width = broadcast_width(a.len(), b.len(), n, "Add/Sub")?;
    Ok((0..width)
        .map(|index| {
            let mut out = a[index % a.len()].clone();
            out.extend(
                b[index % b.len()]
                    .iter()
                    .map(|(m, c)| (m.clone(), if sub { -*c } else { *c })),
            );
            combine_terms(out)
        })
        .collect())
}

pub(super) fn combine_terms(terms: Poly) -> Poly {
    use std::collections::BTreeMap;
    let mut combined = BTreeMap::<Monomial, f64>::new();
    for (monomial, coefficient) in terms {
        *combined.entry(monomial).or_default() += coefficient;
    }
    combined
        .into_iter()
        .filter(|(_, coefficient)| *coefficient != 0.0)
        .collect()
}

pub(super) fn multiply(a: Poly, b: Poly) -> Poly {
    combine_terms(
        a.into_iter()
            .flat_map(|(left, coefficient)| {
                b.iter().map(move |(right, factor)| {
                    let mut monomial = left.clone();
                    monomial.extend(right.iter().copied());
                    (monomial, coefficient * factor)
                })
            })
            .collect(),
    )
}

pub(super) fn elementwise_mul(
    a: Vec<Poly>,
    b: Vec<Poly>,
    n: u32,
) -> Result<Vec<Poly>, CompileError> {
    let width = broadcast_width(a.len(), b.len(), n, "Mul")?;
    Ok((0..width)
        .map(|index| multiply(a[index % a.len()].clone(), b[index % b.len()].clone()))
        .collect())
}

pub(super) fn broadcast_width(
    left: usize,
    right: usize,
    node: u32,
    operation: &str,
) -> Result<usize, CompileError> {
    if left == right || left == 1 || right == 1 {
        Ok(left.max(right))
    } else {
        Err(contextual(node, &format!("{operation} dimensions")))
    }
}
pub(super) fn neg(p: Poly) -> Poly {
    p.into_iter().map(|(x, c)| (x, -c)).collect()
}
pub(super) fn max_degree(p: &Poly) -> usize {
    p.iter().map(|(x, _)| x.len()).max().unwrap_or(0)
}
pub(super) fn matmul(
    s: &mut LayerBuilder<'_>,
    n: u32,
    a: &[u32],
) -> Result<Vec<Poly>, CompileError> {
    if a.len() != 2 {
        return Err(contextual(n, "MatMul arity"));
    }
    let mut values = vec![s.eval(a[0])?, s.eval(a[1])?];
    s.materialize_bilinear_operands(a, &mut values)?;
    let x = values.remove(0);
    let y = values.remove(0);
    let sx = s
        .dag
        .shape_checked(a[0])
        .map_err(|_| contextual(n, "MatMul shape"))?;
    let sy = s
        .dag
        .shape_checked(a[1])
        .map_err(|_| contextual(n, "MatMul shape"))?;
    let so = s
        .dag
        .shape_checked(n)
        .map_err(|_| contextual(n, "MatMul shape"))?;
    let (reduction_width, left_stride, right_stride) = match (sx, sy, so) {
        (left, [right_width], output)
            if left.len() >= 2
                && output.len() + 1 == left.len()
                && left[left.len() - 1] == *right_width
                && left[..left.len() - 1] == output[..] =>
        {
            (*right_width as usize, 1, 1)
        }
        ([left_width], [right_width, columns], [output_width])
            if left_width == right_width && columns == output_width =>
        {
            (*left_width as usize, 1, *columns as usize)
        }
        ([rows, left_width], [right_width, columns], [output_rows, output_columns])
            if left_width == right_width && rows == output_rows && columns == output_columns =>
        {
            (*left_width as usize, 1, *columns as usize)
        }
        _ => return Err(contextual(n, "MatMul dimensions")),
    };
    let output_width = flat_width(s.dag, n)?;
    Ok((0..output_width)
        .map(|output_index| {
            let (left_base, right_base) = match (sx.len(), sy.len()) {
                (_, 1) => (output_index * reduction_width, 0),
                (1, 2) => (0, output_index),
                (2, 2) => {
                    let columns = sy[1] as usize;
                    (
                        (output_index / columns) * reduction_width,
                        output_index % columns,
                    )
                }
                _ => unreachable!("validated MatMul shape"),
            };
            (0..reduction_width)
                .flat_map(|index| {
                    multiply(
                        x[left_base + index * left_stride].clone(),
                        y[right_base + index * right_stride].clone(),
                    )
                })
                .collect()
        })
        .collect())
}
pub(super) fn transpose(
    s: &mut LayerBuilder<'_>,
    n: u32,
    a: &[u32],
) -> Result<Vec<Poly>, CompileError> {
    if a.len() != 1 {
        return Err(contextual(n, "Transpose arity"));
    }
    let x = s.eval(a[0])?;
    let sh = s
        .dag
        .shape_checked(a[0])
        .map_err(|_| contextual(n, "Transpose shape"))?;
    if sh.len() != 2 {
        return Err(contextual(n, "Transpose dimensions"));
    }
    let (r, c) = (sh[0] as usize, sh[1] as usize);
    let mut out = Vec::with_capacity(x.len());
    for j in 0..c {
        for i in 0..r {
            out.push(x[i * c + j].clone())
        }
    }
    Ok(out)
}
pub(super) fn cross(
    s: &mut LayerBuilder<'_>,
    n: u32,
    a: &[u32],
) -> Result<Vec<Poly>, CompileError> {
    if a.len() != 2 {
        return Err(contextual(n, "Cross arity"));
    }
    let mut values = vec![s.eval(a[0])?, s.eval(a[1])?];
    s.materialize_bilinear_operands(a, &mut values)?;
    let x = values.remove(0);
    let y = values.remove(0);
    if x.len() != 3 || y.len() != 3 {
        return Err(contextual(n, "Cross dimensions"));
    }
    Ok(vec![
        multiply(x[1].clone(), y[2].clone())
            .into_iter()
            .chain(neg(multiply(x[2].clone(), y[1].clone())))
            .collect(),
        multiply(x[2].clone(), y[0].clone())
            .into_iter()
            .chain(neg(multiply(x[0].clone(), y[2].clone())))
            .collect(),
        multiply(x[0].clone(), y[1].clone())
            .into_iter()
            .chain(neg(multiply(x[1].clone(), y[0].clone())))
            .collect(),
    ])
}
