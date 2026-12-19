//! Generic nonlinear operation lowering.

use super::*;

impl LayerBuilder<'_> {
    pub(super) fn nonlinear(
        &mut self,
        node: u32,
        operation: OperationTag,
        args: &[u32],
    ) -> Result<Vec<Poly>, CompileError> {
        let unary = !matches!(
            operation,
            OperationTag::Div | OperationTag::Power | OperationTag::ArcTan2
        );
        if args.len() != if unary { 1 } else { 2 } {
            return Err(contextual(node, "nonlinear operation arity"));
        }
        let mut values = args
            .iter()
            .map(|&a| self.eval(a))
            .collect::<Result<Vec<_>, _>>()?;
        if operation == OperationTag::IntPower {
            let e = self
                .constant_scalar(node)?
                .ok_or_else(|| contextual(node, "IntPower requires a scalar literal exponent"))?;
            let input = values.remove(0);
            if e == 0.0 {
                return Ok(vec![vec![(Vec::new(), 1.0)]; input.len()]);
            }
            if e == 1.0 {
                return Ok(input);
            }
            if e == 2.0 {
                return elementwise_mul(input.clone(), input, node);
            }
            values.push(vec![vec![(Vec::new(), e)]]);
        }
        if operation == OperationTag::Div {
            if let Some(d) = scalar_poly(&values[1][0]) {
                if d == 0.0 {
                    return Err(contextual(node, "division by zero"));
                }
                return Ok(values[0]
                    .iter()
                    .map(|p| p.iter().map(|(m, c)| (m.clone(), c / d)).collect())
                    .collect());
            }
        }
        if values
            .iter()
            .all(|v| v.iter().all(|p| scalar_poly(p).is_some()))
        {
            let width = values.iter().map(Vec::len).max().unwrap_or(0);
            return Ok((0..width)
                .map(|i| {
                    let x = scalar_poly(&values[0][i % values[0].len()]).unwrap();
                    let y = (values.len() > 1)
                        .then(|| scalar_poly(&values[1][i % values[1].len()]).unwrap());
                    let z = match (operation, y) {
                        (OperationTag::Div, Some(y)) => x / y,
                        (OperationTag::Power, Some(y)) => x.powf(y),
                        (OperationTag::ArcTan2, Some(y)) => x.atan2(y),
                        (OperationTag::Exp, _) => x.exp(),
                        (OperationTag::Sin, _) => x.sin(),
                        (OperationTag::Cos, _) => x.cos(),
                        (OperationTag::Tan, _) => x.tan(),
                        (OperationTag::ArcSin, _) => x.asin(),
                        (OperationTag::ArcCos, _) => x.acos(),
                        (OperationTag::ArcTan, _) => x.atan(),
                        (OperationTag::Sqrt, _) => x.sqrt(),
                        (OperationTag::Abs, _) => x.abs(),
                        (OperationTag::Log, _) => x.ln(),
                        _ => return vec![(Vec::new(), f64::NAN)],
                    };
                    vec![(Vec::new(), z)]
                })
                .collect());
        }
        self.emit_generic(node, operation, values)
    }
    fn constant_scalar(&self, node: u32) -> Result<Option<f64>, CompileError> {
        let r = *self
            .dag
            .constant_references
            .get(node as usize)
            .ok_or_else(|| contextual(node, "missing constant reference"))?;
        if r == u32::MAX {
            return Ok(None);
        }
        let r = r as usize;
        let start = self.dag.constant_starts[r] as usize;
        if self.dag.constant_lengths[r] != 1 {
            return Err(contextual(node, "expected scalar literal"));
        }
        Ok(self.dag.constant_scalars.get(start).copied())
    }
    fn emit_generic(
        &mut self,
        node: u32,
        operation: OperationTag,
        values: Vec<Vec<Poly>>,
    ) -> Result<Vec<Poly>, CompileError> {
        let width = values.iter().map(Vec::len).max().unwrap_or(0);
        let op = match operation {
            OperationTag::Div => NonlinearOp::Div,
            OperationTag::IntPower => NonlinearOp::IntPow,
            OperationTag::Power => NonlinearOp::Pow,
            OperationTag::Exp => NonlinearOp::Exp,
            OperationTag::Sin => NonlinearOp::Sin,
            OperationTag::Cos => NonlinearOp::Cos,
            OperationTag::Tan => NonlinearOp::Tan,
            OperationTag::ArcSin => NonlinearOp::ArcSin,
            OperationTag::ArcCos => NonlinearOp::ArcCos,
            OperationTag::ArcTan => NonlinearOp::ArcTan,
            OperationTag::Sqrt => NonlinearOp::Sqrt,
            OperationTag::Abs => NonlinearOp::Abs,
            OperationTag::ArcTan2 => NonlinearOp::Atan2,
            OperationTag::Log => NonlinearOp::Log,
            _ => return Err(contextual(node, "unsupported generic operation")),
        };
        let mut literals = Vec::<f32>::new();
        let mut refs = Vec::new();
        let mut first = u32::MAX;
        let mut last = 0;
        for value in values {
            let mut row = Vec::new();
            for i in 0..width {
                let p = value[i % value.len()].clone();
                if p.len() == 1 && p[0].0.len() == 1 && p[0].1 == 1.0 {
                    let slot = self.resolve_value(p[0].0[0])?;
                    first = first.min(slot);
                    last = last.max(slot);
                    row.push(slot);
                } else if let Some(c) = scalar_poly(&p) {
                    let ix = literals
                        .iter()
                        .position(|&x| x as f64 == c)
                        .unwrap_or_else(|| {
                            literals.push(c as f32);
                            literals.len() - 1
                        });
                    row.push(
                        u32::from(
                            u16::try_from(ix)
                                .map_err(|_| invalid("literals", "index exceeds u15"))?,
                        ) + 0x8000,
                    );
                } else {
                    let off = self.materialize(node, vec![p])?;
                    first = first.min(off);
                    last = last.max(off);
                    row.push(off);
                }
            }
            refs.push(row);
        }
        let out =
            u32::try_from(self.cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
        let base = if first == u32::MAX { 0 } else { first };
        let encode_workspace = |slot: u32| -> Result<u16, CompileError> {
            let relative = slot
                .checked_sub(base)
                .ok_or_else(|| invalid("workspace", "invalid input span"))?;
            if relative > 0x7fff {
                return Err(invalid("workspace", "tagged index exceeds u15"));
            }
            Ok(relative as u16)
        };
        let encode = |value: u32| -> Result<u16, CompileError> {
            if value >= 0x8000 {
                u16::try_from(value).map_err(|_| invalid("literals", "tagged index exceeds u16"))
            } else {
                encode_workspace(value)
            }
        };
        let ops: Vec<RowOp> = (0..width)
            .map(|i| -> Result<RowOp, CompileError> {
                Ok(RowOp {
                    first: encode(refs[0][i])?,
                    second: if refs.len() == 1 {
                        H
                    } else {
                        encode(refs[1][i])?
                    },
                    op,
                })
            })
            .collect::<Result<_, _>>()?;
        self.layers.push(Layer::Generic(GenericLayer {
            in_offset: base,
            out_offset: out,
            in_length: u16::try_from(if first == u32::MAX {
                0
            } else {
                last - first + 1
            })
            .map_err(|_| invalid("workspace", "input span exceeds u16"))?,
            out_length: u16::try_from(width)
                .map_err(|_| invalid("workspace", "output length exceeds u16"))?,
            ops,
            literals,
        }));
        self.cursor = self
            .cursor
            .checked_add(width)
            .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        self.materialized[node as usize] = Some(out);
        Ok((0..width)
            .map(|i| vec![(vec![self.value(node, i)], 1.0)])
            .collect())
    }
}
