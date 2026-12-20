//! Reachable polynomial traversal and canonical coefficient assembly.

use super::*;

// Extraction returns traversal/coefficient assembly and interned scalar-node
// creation timings separately; output-vector assembly is timed by the caller.
pub(crate) fn extract_direct_qp_coefficients(
    builder: &mut TypedDag,
    source: &TypedDag,
    module: &SymbolicModule,
    equality_count: u32,
    constraint_count: u32,
) -> Result<DirectQpCoefficients, CompileError> {
    let extraction_started = std::time::Instant::now();
    let decisions = &module.decision_inputs;
    let n = decisions.iter().try_fold(0usize, |total, &node| {
        total
            .checked_add(width(source, node)?)
            .ok_or_else(|| unsupported("decision width overflow"))
    })?;
    let initial_builder_nodes = builder.operations.len();
    let terms = term_count(n);
    let cost_node = module
        .outputs
        .iter()
        .find_map(|output| matches!(output.role, SymbolicOutputRole::Cost).then_some(output.node))
        .ok_or_else(|| unsupported("missing cost output"))?;
    let residuals = module
        .outputs
        .iter()
        .filter_map(|output| {
            matches!(output.role, SymbolicOutputRole::Constraint { .. }).then_some(output.node)
        })
        .collect::<Vec<_>>();
    let reachable = reachable_nodes(source, cost_node, &residuals)?;
    let mut synth = ScalarSynth::new(builder);
    let mut values: Vec<Vec<Poly>> = Vec::with_capacity(source.operations.len());
    for (node_index, &operation) in source.operations.iter().enumerate() {
        if !reachable[node_index] {
            values.push(Vec::new());
            continue;
        }
        let node = node_index as u32;
        if operation == OperationTag::Evaluate {
            return Err(CompileError::InvalidQpSource {
                context: format!("node {node} operation Evaluate in QP cost or constraints"),
                reason: "ordinary function calls are supported only in requested postsolve outputs, not in QP coefficient expressions".into(),
            });
        }
        let output_width = width(source, node)?;
        let input_nodes = operands(source, node)?;
        let mut output = Vec::with_capacity(output_width);
        if let Some(mapping) = mapping_for_node(source, node).map_err(builder_error)? {
            match mapping {
                StaticMapping::Concatenate { axis, input_shapes } => {
                    let axis = *axis as usize;
                    for element in 0..output_width {
                        let coordinates =
                            unravel(element, source.shape_checked(node).map_err(builder_error)?);
                        let mut position = coordinates[axis];
                        let mut selected = None;
                        for (operand_index, shape) in input_shapes.iter().enumerate() {
                            if position < shape[axis] as usize {
                                selected = Some(operand_index);
                                break;
                            }
                            position -= shape[axis] as usize;
                        }
                        let operand_index =
                            selected.ok_or_else(|| unsupported("concatenate operand"))?;
                        let operand = *input_nodes
                            .get(operand_index)
                            .ok_or_else(|| unsupported("concatenate operand"))?;
                        output.push(
                            values[operand as usize][mapped_index(source, node, operand, element)?]
                                .clone(),
                        );
                    }
                }
                _ => {
                    if input_nodes.len() != 1 {
                        return Err(operation_arity(node, operation));
                    }
                    let operand = input_nodes[0];
                    for element in 0..output_width {
                        output.push(
                            values[operand as usize][mapped_index(source, node, operand, element)?]
                                .clone(),
                        );
                    }
                }
            }
            values.push(output);
            continue;
        }
        match operation {
            OperationTag::Value => {
                let flattened = (!decisions.contains(&node)
                    && source
                        .constant_references
                        .get(node as usize)
                        .copied()
                        .unwrap_or(u32::MAX)
                        == u32::MAX)
                    .then(|| synth.builder.append_flatten(node).map_err(builder_error))
                    .transpose()?;
                for element in 0..output_width {
                    let mut terms = vec![None; terms];
                    if decisions.contains(&node) {
                        terms[1 + decision_offset(decisions, node, source, element)?] =
                            Some(synth.constant(1.0));
                    } else if let Some(value) = literal_scalar(source, node, element) {
                        if value != 0.0 {
                            terms[0] = Some(synth.constant(value));
                        }
                    } else {
                        let flattened = flattened.ok_or_else(|| unsupported("literal value"))?;
                        let value = if output_width == 1 {
                            // Preserve the row-major scalar view directly.
                            flattened
                        } else {
                            synth
                                .builder
                                .append_element(flattened, element as u32)
                                .map_err(builder_error)?
                        };
                        if module.parameter_inputs.contains(&node)
                            && source.inputs.iter().any(|input| input.node == node)
                        {
                            synth.source_by_node.insert(
                                value,
                                PackedQpProvenance {
                                    constant: 0.0,
                                    terms: vec![PackedQpSource {
                                        source_input: node,
                                        source_index: element as u32,
                                        sign: 1,
                                        scale: 1.0,
                                    }],
                                },
                            );
                        }
                        terms[0] = Some(value);
                    }
                    output.push(Poly { terms });
                }
            }
            OperationTag::Add | OperationTag::Sub | OperationTag::Neg => {
                if (operation == OperationTag::Neg && input_nodes.is_empty())
                    || (operation != OperationTag::Neg && input_nodes.len() < 2)
                {
                    return Err(operation_arity(node, operation));
                }
                for element in 0..output_width {
                    let left = &values[input_nodes[0] as usize]
                        [mapped_index(source, node, input_nodes[0], element)?];
                    let mut result = vec![None; terms];
                    for (term, slot) in result.iter_mut().enumerate() {
                        *slot = if operation == OperationTag::Neg {
                            negate(&mut synth, left.terms[term])?
                        } else {
                            let right = &values[input_nodes[1] as usize]
                                [mapped_index(source, node, input_nodes[1], element)?];
                            let right = if operation == OperationTag::Sub {
                                negate(&mut synth, right.terms[term])?
                            } else {
                                right.terms[term]
                            };
                            add(&mut synth, left.terms[term], right)?
                        };
                    }
                    output.push(Poly { terms: result });
                }
            }
            OperationTag::Mul => {
                if input_nodes.len() != 2 {
                    return Err(operation_arity(node, operation));
                }
                for element in 0..output_width {
                    let left = &values[input_nodes[0] as usize]
                        [mapped_index(source, node, input_nodes[0], element)?];
                    let right = &values[input_nodes[1] as usize]
                        [mapped_index(source, node, input_nodes[1], element)?];
                    output.push(multiply(&mut synth, left, right, n)?);
                }
            }
            OperationTag::Dot => {
                if input_nodes.len() != 2 {
                    return Err(operation_arity(node, operation));
                }
                let mut result = Poly {
                    terms: vec![None; terms],
                };
                for (left, right) in values[input_nodes[0] as usize]
                    .iter()
                    .zip(values[input_nodes[1] as usize].iter())
                {
                    let product = multiply(&mut synth, left, right, n)?;
                    for (term, value) in product.terms.into_iter().enumerate() {
                        result.terms[term] = add(&mut synth, result.terms[term], value)?;
                    }
                }
                output.push(result);
            }
            OperationTag::MatMul => {
                if input_nodes.len() != 2 {
                    return Err(operation_arity(node, operation));
                }
                let left_shape = source
                    .shape_checked(input_nodes[0])
                    .map_err(builder_error)?;
                let right_shape = source
                    .shape_checked(input_nodes[1])
                    .map_err(builder_error)?;
                let inner = *left_shape.last().unwrap_or(&0) as usize;
                if inner == 0 || right_shape.first().copied().unwrap_or(0) as usize != inner {
                    return Err(CompileError::NotImplemented(format!(
                        "source node {node} operation MatMul: unsupported shapes {left_shape:?} @ {right_shape:?}"
                    )));
                }
                if right_shape.len() == 1 {
                    for element in 0..output_width {
                        let mut result = Poly {
                            terms: vec![None; terms],
                        };
                        for k in 0..inner {
                            let product = multiply(
                                &mut synth,
                                &values[input_nodes[0] as usize][element * inner + k],
                                &values[input_nodes[1] as usize][k],
                                n,
                            )?;
                            for (term, value) in product.terms.into_iter().enumerate() {
                                result.terms[term] = add(&mut synth, result.terms[term], value)?;
                            }
                        }
                        output.push(result);
                    }
                } else if left_shape.len() == 1 && right_shape.len() == 2 {
                    let columns = right_shape[1] as usize;
                    for column in 0..columns {
                        let mut result = Poly {
                            terms: vec![None; terms],
                        };
                        for k in 0..inner {
                            let product = multiply(
                                &mut synth,
                                &values[input_nodes[0] as usize][k],
                                &values[input_nodes[1] as usize][k * columns + column],
                                n,
                            )?;
                            for (term, value) in product.terms.into_iter().enumerate() {
                                result.terms[term] = add(&mut synth, result.terms[term], value)?;
                            }
                        }
                        output.push(result);
                    }
                } else if left_shape.len() == 2 && right_shape.len() == 2 {
                    let columns = right_shape[1] as usize;
                    for element in 0..output_width {
                        let row = element / columns;
                        let column = element % columns;
                        let mut result = Poly {
                            terms: vec![None; terms],
                        };
                        for k in 0..inner {
                            let product = multiply(
                                &mut synth,
                                &values[input_nodes[0] as usize][row * inner + k],
                                &values[input_nodes[1] as usize][k * columns + column],
                                n,
                            )?;
                            for (term, value) in product.terms.into_iter().enumerate() {
                                result.terms[term] = add(&mut synth, result.terms[term], value)?;
                            }
                        }
                        output.push(result);
                    }
                } else {
                    return Err(CompileError::NotImplemented(format!("source node {node} operation MatMul: unsupported shapes {left_shape:?} @ {right_shape:?}")));
                }
            }
            OperationTag::Transpose => {
                if input_nodes.len() != 1 {
                    return Err(operation_arity(node, operation));
                }
                for element in 0..output_width {
                    output.push(
                        values[input_nodes[0] as usize]
                            [mapped_index(source, node, input_nodes[0], element)?]
                        .clone(),
                    );
                }
            }
            OperationTag::Div => {
                if input_nodes.len() != 2 {
                    return Err(operation_arity(node, operation));
                }
                for element in 0..output_width {
                    let left = &values[input_nodes[0] as usize]
                        [mapped_index(source, node, input_nodes[0], element)?];
                    let right = &values[input_nodes[1] as usize]
                        [mapped_index(source, node, input_nodes[1], element)?];
                    if right.terms.iter().skip(1).any(Option::is_some) {
                        return Err(unsupported("decision-dependent division"));
                    }
                    let denominator =
                        right.terms[0].ok_or_else(|| unsupported("division by zero expression"))?;
                    let mut result = Poly {
                        terms: vec![None; terms],
                    };
                    for (term, value) in left.terms.iter().copied().enumerate() {
                        result.terms[term] = value
                            .map(|value| {
                                scalar(&mut synth, OperationTag::Div, &[value, denominator])
                            })
                            .transpose()?;
                    }
                    output.push(result);
                }
            }
            OperationTag::IntPower => {
                if input_nodes.len() != 1 {
                    return Err(operation_arity(node, operation));
                }
                let reference = source.constant_references[node_index];
                if reference == u32::MAX {
                    return Err(unsupported("IntPower requires a scalar literal exponent"));
                }
                let reference = reference as usize;
                let start = source.constant_starts[reference] as usize;
                if source.constant_lengths[reference] != 1 {
                    return Err(unsupported("IntPower requires a scalar literal exponent"));
                }
                let exponent = source.constant_scalars[start];
                for element in 0..output_width {
                    let input = &values[input_nodes[0] as usize]
                        [mapped_index(source, node, input_nodes[0], element)?];
                    match exponent {
                        0.0 => {
                            let one = synth.constant(1.0);
                            let mut constant = Poly {
                                terms: vec![None; terms],
                            };
                            constant.terms[0] = Some(one);
                            output.push(constant);
                        }
                        1.0 => output.push(input.clone()),
                        2.0 => output.push(multiply(&mut synth, input, input, n)?),
                        exponent
                            if input.terms.iter().skip(1).all(Option::is_none)
                                && exponent.is_finite()
                                && exponent >= 0.0
                                && exponent.fract() == 0.0
                                && exponent <= f64::from(u8::MAX) =>
                        {
                            let base = input.terms[0]
                                .ok_or_else(|| unsupported("empty parameter expression"))?;
                            let mut powered = base;
                            for _ in 1..exponent as usize {
                                powered = scalar(&mut synth, OperationTag::Mul, &[powered, base])?;
                            }
                            let mut result = Poly {
                                terms: vec![None; terms],
                            };
                            result.terms[0] = Some(powered);
                            output.push(result);
                        }
                        _ => return Err(unsupported("unsupported integer decision power")),
                    }
                }
            }
            op if matches!(
                op,
                OperationTag::Exp
                    | OperationTag::Sin
                    | OperationTag::Cos
                    | OperationTag::Tan
                    | OperationTag::ArcSin
                    | OperationTag::ArcCos
                    | OperationTag::ArcTan
                    | OperationTag::Sqrt
                    | OperationTag::Power
                    | OperationTag::Abs
                    | OperationTag::Log
                    | OperationTag::ArcTan2
            ) =>
            {
                let expected = if op == OperationTag::ArcTan2 || op == OperationTag::Power {
                    2
                } else {
                    1
                };
                if input_nodes.len() != expected {
                    return Err(operation_arity(node, op));
                }
                for element in 0..output_width {
                    let input = |input: u32| {
                        values[input as usize]
                            .get(mapped_index(source, node, input, element)?)
                            .ok_or_else(|| unsupported("nonlinear operand width"))
                    };
                    let left = input(input_nodes[0])?;
                    let right = input_nodes.get(1).map(|&node| input(node)).transpose()?;
                    output.push(apply_nonlinear(&mut synth, op, left, right)?);
                }
            }
            _ => {
                return Err(unsupported(
                    "unsupported decision-dependent operation in QP",
                ))
            }
        }
        values.push(output);
    }
    let cost = &values[cost_node as usize][0];
    let mut p_entries = Vec::new();
    let mut p = Vec::new();
    for column in 0..n {
        for row in 0..=column {
            if let Some(value) = cost.terms[quadratic_index(row, column, n)] {
                p_entries.push((row as u32, column as u32));
                if row == column {
                    let two = synth.constant(2.0);
                    p.push(scalar(&mut synth, OperationTag::Mul, &[value, two])?);
                } else {
                    p.push(value);
                }
            } else if row == column {
                // Keep an exact structural zero for every declared decision.
                // The solver applies PMM regularization through P's diagonal
                // slots; omitting an unused coordinate would omit that update.
                // Reserve these before provenance and CSC packet numbering so
                // all coefficient destinations retain their canonical slots.
                p_entries.push((row as u32, column as u32));
                p.push(synth.constant(0.0));
            }
        }
    }
    let p_sources: Vec<_> = p.iter().map(|node| affine_source(&synth, node)).collect();
    let q: Vec<u32> = (0..n)
        .map(|i| cost.terms[1 + i].unwrap_or_else(|| synth.constant(0.0)))
        .collect();
    let q_sources: Vec<_> = q.iter().map(|node| affine_source(&synth, node)).collect();
    let residual: Vec<&Poly> = residuals
        .iter()
        .flat_map(|&node| values[node as usize].iter())
        .collect();
    // The caller supplies the total canonical row count, including equalities.
    // Empty E/G coefficient vectors are valid: constant affine rows still
    // retain their RHS and matrix dimensions, and pure equalities have no G.
    if equality_count > constraint_count || residual.len() != constraint_count as usize {
        return Err(unsupported(
            "constraint row dimensions do not match metadata",
        ));
    }
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut offset = 0;
    let mut e_entries = Vec::new();
    let mut e = Vec::new();
    let mut g_entries = Vec::new();
    let mut g = Vec::new();
    // Walk columns first so sparse packets are born in canonical CSC order.
    for column in 0..n {
        for (row, expression) in residual.iter().enumerate() {
            let row = row as u32;
            let (entries, values, output_row) = if row < equality_count {
                (&mut e_entries, &mut e, row)
            } else {
                (&mut g_entries, &mut g, row - equality_count)
            };
            if let Some(value) = expression.terms[1 + column] {
                entries.push((output_row, column as u32));
                values.push(value);
            }
        }
    }
    let e_sources: Vec<_> = e.iter().map(|node| affine_source(&synth, node)).collect();
    let g_sources: Vec<_> = g.iter().map(|node| affine_source(&synth, node)).collect();
    for (residual_index, &residual_node) in residuals.iter().enumerate() {
        let residual_width = width(source, residual_node)?;
        let zero = synth.constant(0.0);
        for i in 0..residual_width {
            let constant = residual[offset + i].terms[0].unwrap_or_else(|| synth.constant(0.0));
            if residual_index < equality_count as usize {
                lower.push(scalar(&mut synth, OperationTag::Sub, &[zero, constant])?);
            } else {
                // Constraint outputs are already canonical upper rows:
                // G*x + constant <= 0.  The canonical RHS is therefore
                // -constant, not an artificial +infinity upper bound.
                upper.push(scalar(&mut synth, OperationTag::Neg, &[constant])?);
            }
        }
        offset += residual_width;
    }
    let d_sources: Vec<_> = lower
        .iter()
        .map(|node| affine_source(&synth, node))
        .collect();
    let h_sources: Vec<_> = upper
        .iter()
        .map(|node| affine_source(&synth, node))
        .collect();
    let r = cost.terms[0].unwrap_or_else(|| synth.constant(0.0));
    let coefficient_vectors: [&[u32]; 7] = [&p, &e, &g, &q, &lower, &upper, &[r]];
    let r_source = affine_source(&synth, &r);
    let coefficient_elements = coefficient_vectors.map(<[u32]>::len);
    let mut literal_constant_elements = 0;
    let mut parameter_elements = 0;
    for vector in coefficient_vectors {
        for &node in vector {
            if synth.literal_by_node.contains_key(&node) {
                literal_constant_elements += 1;
            } else {
                parameter_elements += 1;
            }
        }
    }
    let structural_slots = (n * (n + 1) / 2).saturating_sub(p_entries.len())
        + residual
            .iter()
            .map(|expression| {
                n.saturating_sub(
                    (1..=n)
                        .filter(|&index| expression.terms[index].is_some())
                        .count(),
                )
            })
            .sum::<usize>();
    let base = |node: &u32| {
        synth
            .source_by_node
            .get(node)
            .map(|p| p.constant)
            .or_else(|| synth.literal_by_node.get(node).copied())
            .unwrap_or(0.0)
    };
    let p_base = p.iter().map(base).collect();
    let e_base = e.iter().map(base).collect();
    let g_base: Vec<f64> = g.iter().map(base).collect();
    let q_base = q.iter().map(base).collect();
    let d_base = lower.iter().map(base).collect();
    let h_base = upper.iter().map(base).collect();
    let r_base = base(&r);
    let scalar_synthesis_ns = synth.synthesis_ns;
    let coefficient_traversal_ns =
        crate::elapsed_ns(extraction_started).saturating_sub(scalar_synthesis_ns);
    Ok(DirectQpCoefficients {
        p_entries,
        p,
        p_sources,
        p_base,
        e_entries,
        e,
        e_sources,
        e_base,
        g_entries,
        g,
        g_sources,
        g_base,
        q,
        q_sources,
        q_base,
        d: lower,
        d_sources,
        d_base,
        h: upper,
        h_sources,
        h_base,
        r,
        r_source,
        r_base,
        coefficient_traversal_ns,
        scalar_synthesis_ns,
        source_dag_nodes: reachable.iter().filter(|&&node| node).count(),
        synthesized_dag_nodes: synth
            .builder
            .operations
            .len()
            .saturating_sub(initial_builder_nodes),
        coefficient_elements,
        literal_constant_elements,
        parameter_elements,
        scalar_operation_count: synth.operation_count,
        scalar_operation_categories: synth.operation_categories,
        scalar_cache_hits: synth.cache_hits,
        discarded_zero_terms: structural_slots,
    })
}
