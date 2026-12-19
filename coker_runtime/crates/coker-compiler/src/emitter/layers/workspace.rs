//! Workspace assignment for canonical layer emission.

use super::*;

impl<'a> LayerBuilder<'a> {
    fn allocate(&mut self, width: usize) -> Result<u32, CompileError> {
        for index in 0..self.free_ranges.len() {
            let (offset, available) = self.free_ranges[index];
            if available < width {
                continue;
            }
            if available == width {
                self.free_ranges.remove(index);
            } else {
                self.free_ranges[index] =
                    (
                        offset
                            .checked_add(u32::try_from(width).map_err(|_| {
                                invalid("workspace", "allocation width exceeds u32")
                            })?)
                            .ok_or_else(|| invalid("workspace", "offset overflow"))?,
                        available - width,
                    );
            }
            return Ok(offset);
        }
        let offset =
            u32::try_from(self.cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
        self.cursor = self
            .cursor
            .checked_add(width)
            .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        Ok(offset)
    }

    fn release(&mut self, offset: u32, width: usize) -> Result<(), CompileError> {
        if width == 0 {
            return Ok(());
        }
        let mut index = self
            .free_ranges
            .partition_point(|&(candidate, _)| candidate < offset);
        if index > 0 {
            let (previous, previous_width) = self.free_ranges[index - 1];
            let previous_end = previous
                .checked_add(
                    u32::try_from(previous_width)
                        .map_err(|_| invalid("workspace", "allocation width exceeds u32"))?,
                )
                .ok_or_else(|| invalid("workspace", "offset overflow"))?;
            if previous_end == offset {
                self.free_ranges[index - 1].1 += width;
                index -= 1;
                if index + 1 < self.free_ranges.len()
                    && self.free_ranges[index].0
                        + u32::try_from(self.free_ranges[index].1)
                            .map_err(|_| invalid("workspace", "allocation width exceeds u32"))?
                        == self.free_ranges[index + 1].0
                {
                    let next = self.free_ranges.remove(index + 1);
                    self.free_ranges[index].1 += next.1;
                }
                return Ok(());
            }
        }
        self.free_ranges.insert(index, (offset, width));
        if index + 1 < self.free_ranges.len()
            && offset
                + u32::try_from(width)
                    .map_err(|_| invalid("workspace", "allocation width exceeds u32"))?
                == self.free_ranges[index + 1].0
        {
            let next = self.free_ranges.remove(index + 1);
            self.free_ranges[index].1 += next.1;
        }
        Ok(())
    }
    fn release_consumed_inputs(&mut self, node: u32) -> Result<(), CompileError> {
        for &argument in operands(self.dag, node as usize)? {
            let remaining = &mut self.remaining_consumers[argument as usize];
            *remaining = remaining
                .checked_sub(1)
                .ok_or_else(|| contextual(node, "consumer count underflow"))?;
            if *remaining == 0
                && !self.aliased[argument as usize]
                && !self.outputs[argument as usize]
            {
                if let Some((offset, width)) = self.allocations[argument as usize].take() {
                    self.release(offset, width)?;
                }
            }
        }
        Ok(())
    }
    fn ensure_direct_batch(&mut self, batch_index: usize) -> Result<(), CompileError> {
        if self
            .reserved_frames
            .get(batch_index)
            .and_then(Option::as_ref)
            .is_some()
        {
            return Ok(());
        }
        let producers = self
            .frame_batches
            .get(batch_index)
            .ok_or_else(|| invalid("workspace", "invalid frame batch"))?
            .producers
            .clone();
        let mut widths = Vec::with_capacity(producers.len());
        let mut frame_width = 0usize;
        for producer in producers {
            let width = self.width(producer)?;
            frame_width = frame_width
                .checked_add(width)
                .ok_or_else(|| invalid("workspace", "frame width overflow"))?;
            widths.push((producer, width));
        }
        let frame = self.allocate(frame_width)?;
        let mut offset = frame;
        for (producer, width) in widths {
            self.direct_offsets[producer as usize] = Some(offset);
            offset = offset
                .checked_add(
                    u32::try_from(width)
                        .map_err(|_| invalid("workspace", "frame width exceeds u32"))?,
                )
                .ok_or_else(|| invalid("workspace", "frame offset overflow"))?;
        }
        if self.reserved_frames.len() <= batch_index {
            self.reserved_frames.resize(batch_index + 1, None);
        }
        self.reserved_frames[batch_index] = Some((frame, frame_width));
        Ok(())
    }

    fn finish_direct_batch(&mut self, node: u32) -> Result<(), CompileError> {
        for index in 0..self.frame_batches.len() {
            if !self.frame_batches[index].consumers.contains(&node) {
                continue;
            }
            if let Some((offset, width)) = self.reserved_frames[index].take() {
                self.release(offset, width)?;
                for &producer in &self.frame_batches[index].producers {
                    self.direct_offsets[producer as usize] = None;
                }
            }
        }
        Ok(())
    }

    pub(super) fn materialize(&mut self, node: u32, poly: Vec<Poly>) -> Result<u32, CompileError> {
        // A planned vector has one emission site. Repeated requests from
        // Case/generic operands are idempotent and cannot double-consume inputs.
        if let Some(offset) = self.materialized[node as usize] {
            return Ok(offset);
        }
        if let Some(batch) = self.direct_batch[node as usize] {
            self.ensure_direct_batch(batch)?;
        }
        let w = poly.len();
        let mut forced_offset = self.direct_offsets[node as usize];
        if forced_offset.is_none() {
            if let Some((source, offset, candidate)) = self.residual_alias(node, &poly)? {
                let w = poly.len();
                let mut row_offsets = Vec::with_capacity(w + 1);
                let mut left = Vec::with_capacity(candidate.terms.len());
                let mut right = Vec::with_capacity(candidate.terms.len());
                let mut coefficient = Vec::with_capacity(candidate.terms.len());
                for row in 0..w {
                    row_offsets.push(
                        u32::try_from(left.len())
                            .map_err(|_| invalid("terms", "too many residual terms"))?,
                    );
                    for term in candidate.terms.iter().filter(|term| term.row == row) {
                        left.push(
                            u16::try_from(term.column)
                                .map_err(|_| invalid("workspace", "residual index exceeds u16"))?,
                        );
                        right.push(H);
                        coefficient.push(term.value as f32);
                    }
                }
                row_offsets.push(
                    u32::try_from(left.len())
                        .map_err(|_| invalid("terms", "too many residual terms"))?,
                );
                self.layers
                    .push(Layer::ResidualBilinear(ResidualBilinearLayer {
                        inout_offset: offset,
                        inout_length: u16::try_from(w)
                            .map_err(|_| invalid("workspace", "residual length exceeds u16"))?,
                        terms: BilinearTerms {
                            row_offsets,
                            left,
                            right,
                            coefficient,
                        },
                    }));
                self.materialized[node as usize] = Some(offset);
                self.aliased[source as usize] = true;
                self.allocations[node as usize] = Some((offset, w));
                self.polys[node as usize] = None;
                self.release_consumed_inputs(node)?;
                self.finish_direct_batch(node)?;
                return Ok(offset);
            }
        }
        let mut raw = Vec::new();
        let mut first = u32::MAX;
        let mut last = 0u32;
        for (r, p) in poly.iter().enumerate() {
            for (v, c) in p {
                let (l, rr) = match v.len() {
                    0 => (ABSENT_SLOT, ABSENT_SLOT),
                    1 => (self.resolve_value(v[0])?, ABSENT_SLOT),
                    2 => (self.resolve_value(v[0])?, self.resolve_value(v[1])?),
                    _ => return Err(contextual(node, "non-bilinear producer")),
                };
                for &value in v {
                    let slot = self.resolve_value(value)?;
                    first = first.min(slot);
                    last = last.max(slot);
                }
                raw.push((r as u16, l, rr, *c));
            }
        }
        let (span_offset, span_length) = if first == u32::MAX {
            (0, 0)
        } else {
            (
                first,
                last.checked_sub(first)
                    .and_then(|x| x.checked_add(1))
                    .ok_or_else(|| invalid("workspace", "input span overflow"))?,
            )
        };
        if let Some(offset) = forced_offset {
            let input_end = span_offset
                .checked_add(span_length)
                .ok_or_else(|| invalid("workspace", "input span overflow"))?;
            let output_end = offset
                .checked_add(
                    u32::try_from(w)
                        .map_err(|_| invalid("workspace", "output width exceeds u32"))?,
                )
                .ok_or_else(|| invalid("workspace", "output span overflow"))?;
            if span_offset < output_end && offset < input_end {
                // The pre-reserved slot conflicts with a live source span.
                // Leave the frame reserved for release at the consumer, but
                // lower this producer through the ordinary Gather-capable path.
                forced_offset = None;
                self.direct_offsets[node as usize] = None;
            }
        }
        let canon = canonical_absolute_bilinear_terms(&raw);
        use std::collections::{BTreeMap, BTreeSet};

        let mut sources = BTreeSet::new();
        for &(_, left, right, _) in &canon {
            if left != ABSENT_SLOT {
                sources.insert(left);
            }
            if right != ABSENT_SLOT {
                sources.insert(right);
            }
        }
        let source_offsets: Vec<u32> = sources.into_iter().collect();
        let needs_pack = span_length != source_offsets.len() as u32;
        let (in_offset, in_length, compact_indices, offset, scratch) =
            if let Some(offset) = forced_offset {
                (span_offset, span_length, None, offset, None)
            } else if needs_pack {
                let compact_length = u16::try_from(source_offsets.len())
                    .map_err(|_| invalid("workspace", "compact input count exceeds u16"))?;
                let in_offset = self.allocate(usize::from(compact_length))?;
                let offset = self.allocate(w)?;
                let compact_indices = source_offsets
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(index, source)| (source, index as u16))
                    .collect::<BTreeMap<_, _>>();
                self.layers.push(Layer::Gather(GatherLayer {
                    source_offsets,
                    destination_offset: in_offset,
                }));
                (
                    in_offset,
                    u32::from(compact_length),
                    Some(compact_indices),
                    offset,
                    Some((in_offset, usize::from(compact_length))),
                )
            } else {
                (span_offset, span_length, None, self.allocate(w)?, None)
            };
        let mut rows = Vec::with_capacity(w + 1);
        let mut left = Vec::with_capacity(canon.len());
        let mut right = Vec::with_capacity(canon.len());
        let mut coeff = Vec::with_capacity(canon.len());
        let mut next = 0usize;
        for row in 0..w {
            rows.push(u32::try_from(left.len()).map_err(|_| invalid("terms", "too many terms"))?);
            while next < canon.len() && canon[next].0 as usize == row {
                let (_, l, r, c) = canon[next];
                left.push(if l == ABSENT_SLOT {
                    H
                } else if let Some(indices) = &compact_indices {
                    *indices
                        .get(&l)
                        .ok_or_else(|| invalid("workspace", "missing compact input"))?
                } else {
                    u16::try_from(
                        l.checked_sub(in_offset)
                            .ok_or_else(|| invalid("workspace", "invalid input span"))?,
                    )
                    .map_err(|_| invalid("workspace", "relative index exceeds u16"))?
                });
                right.push(if r == ABSENT_SLOT {
                    H
                } else if let Some(indices) = &compact_indices {
                    *indices
                        .get(&r)
                        .ok_or_else(|| invalid("workspace", "missing compact input"))?
                } else {
                    u16::try_from(
                        r.checked_sub(in_offset)
                            .ok_or_else(|| invalid("workspace", "invalid input span"))?,
                    )
                    .map_err(|_| invalid("workspace", "relative index exceeds u16"))?
                });
                coeff.push(c);
                next += 1;
            }
        }
        rows.push(u32::try_from(left.len()).map_err(|_| invalid("terms", "too many terms"))?);
        let layer = BilinearLayer {
            in_offset,
            out_offset: offset,
            in_length: u16::try_from(in_length)
                .map_err(|_| invalid("workspace", "input span exceeds u16"))?,
            out_length: u16::try_from(w)
                .map_err(|_| invalid("workspace", "output length exceeds u16"))?,
            terms: BilinearTerms {
                row_offsets: rows,
                left,
                right,
                coefficient: coeff,
            },
        };
        let merge_index = self
            .layers
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, previous)| match previous {
                Layer::Bilinear(previous)
                    if previous.in_offset == layer.in_offset
                        && previous.in_length == layer.in_length
                        && previous
                            .out_offset
                            .checked_add(u32::from(previous.out_length))
                            == Some(layer.out_offset)
                        && self.layers[index + 1..].iter().all(|between| {
                            matches!(
                                between,
                                Layer::Gather(gather)
                                    if gather_is_independent(gather, previous, &layer)
                            )
                        }) =>
                {
                    Some(index)
                }
                Layer::Gather(_) => None,
                _ => Some(usize::MAX),
            })
            .filter(|&index| index != usize::MAX);
        if let Some(index) = merge_index {
            let Some(Layer::Bilinear(previous)) = self.layers.get_mut(index) else {
                unreachable!("selected bilinear layer must remain present");
            };
            let term_base = u32::try_from(previous.terms.left.len())
                .map_err(|_| invalid("terms", "too many terms"))?;
            previous.terms.row_offsets.extend(
                layer
                    .terms
                    .row_offsets
                    .into_iter()
                    .skip(1)
                    .map(|row| term_base + row),
            );
            previous.terms.left.extend(layer.terms.left);
            previous.terms.right.extend(layer.terms.right);
            previous.terms.coefficient.extend(layer.terms.coefficient);
            previous.out_length = previous
                .out_length
                .checked_add(layer.out_length)
                .ok_or_else(|| invalid("workspace", "bilinear output exceeds u16"))?;
        } else {
            self.layers.push(Layer::Bilinear(layer));
        }

        if let Some((scratch_offset, scratch_width)) = scratch {
            self.release(scratch_offset, scratch_width)?;
        }
        if forced_offset.is_none() {
            self.allocations[node as usize] = Some((offset, w));
        }
        self.materialized[node as usize] = Some(offset);
        self.polys[node as usize] = None;
        self.release_consumed_inputs(node)?;
        self.finish_direct_batch(node)?;
        Ok(offset)
    }

    /// Reframes profitable independent runs into a single reusable input frame.
    ///
    /// This is a conservative post-layout fallback. Preplanned direct frames
    /// are never rewritten here.
    pub(super) fn batch_contiguous_bilinear_runs(&mut self) -> Result<(), CompileError> {
        use std::collections::BTreeMap;

        let layers = std::mem::take(&mut self.layers);
        let frame_offset =
            u32::try_from(self.cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
        let mut frame_width = 0usize;
        let mut batched = Vec::with_capacity(layers.len());
        let mut index = 0;
        while index < layers.len() {
            let Layer::Bilinear(first) = &layers[index] else {
                batched.push(layers[index].clone());
                index += 1;
                continue;
            };
            if self
                .direct_offsets
                .iter()
                .flatten()
                .any(|&offset| offset == first.out_offset)
            {
                batched.push(layers[index].clone());
                index += 1;
                continue;
            }

            let mut end = index + 1;
            let mut output_end = first
                .out_offset
                .checked_add(u32::from(first.out_length))
                .ok_or_else(|| invalid("workspace", "bilinear output overflow"))?;
            let mut output_length = u32::from(first.out_length);
            let mut sources = bilinear_sources(first)?;
            while let Some(Layer::Bilinear(next)) = layers.get(end) {
                if next.out_offset != output_end {
                    break;
                }
                let next_sources = bilinear_sources(next)?;
                if next_sources
                    .iter()
                    .any(|source| first.out_offset <= *source && *source < output_end)
                {
                    break;
                }
                let next_output_length = output_length
                    .checked_add(u32::from(next.out_length))
                    .ok_or_else(|| invalid("workspace", "bilinear output exceeds u32"))?;
                let mut next_frame = sources.clone();
                next_frame.extend(next_sources);
                if next_output_length > u32::from(u16::MAX)
                    || next_frame.len() > usize::from(u16::MAX)
                {
                    break;
                }
                sources = next_frame;
                output_length = next_output_length;
                output_end = output_end
                    .checked_add(u32::from(next.out_length))
                    .ok_or_else(|| invalid("workspace", "bilinear output overflow"))?;
                end += 1;
            }

            // A three-layer run replaces three dispatches with Gather plus one
            // Bilinear dispatch. Shorter runs cannot repay the Gather.
            if end - index < 3 {
                batched.push(layers[index].clone());
                index += 1;
                continue;
            }

            let source_offsets: Vec<u32> = sources.into_iter().collect();
            frame_width = frame_width.max(source_offsets.len());
            let source_indices: BTreeMap<u32, u16> = source_offsets
                .iter()
                .copied()
                .enumerate()
                .map(|(slot, source)| {
                    Ok((
                        source,
                        u16::try_from(slot)
                            .map_err(|_| invalid("workspace", "shared frame exceeds u16"))?,
                    ))
                })
                .collect::<Result<_, CompileError>>()?;
            let mut merged = first.clone();
            remap_terms(&mut merged.terms, merged.in_offset, &source_indices)?;
            merged.in_offset = frame_offset;
            merged.in_length = u16::try_from(source_offsets.len())
                .map_err(|_| invalid("workspace", "shared frame exceeds u16"))?;
            for layer in &layers[index + 1..end] {
                let Layer::Bilinear(layer) = layer else {
                    unreachable!("contiguous bilinear run must contain only bilinear layers");
                };
                let term_base = u32::try_from(merged.terms.left.len())
                    .map_err(|_| invalid("terms", "too many terms"))?;
                let mut terms = layer.terms.clone();
                remap_terms(&mut terms, layer.in_offset, &source_indices)?;
                merged.terms.row_offsets.extend(
                    terms
                        .row_offsets
                        .into_iter()
                        .skip(1)
                        .map(|row| term_base + row),
                );
                merged.terms.left.extend(terms.left);
                merged.terms.right.extend(terms.right);
                merged.terms.coefficient.extend(terms.coefficient);
                merged.out_length = merged
                    .out_length
                    .checked_add(layer.out_length)
                    .ok_or_else(|| invalid("workspace", "bilinear output exceeds u16"))?;
            }
            batched.push(Layer::Gather(GatherLayer {
                source_offsets,
                destination_offset: frame_offset,
            }));
            batched.push(Layer::Bilinear(merged));
            index = end;
        }
        self.cursor = self
            .cursor
            .checked_add(frame_width)
            .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        self.layers = batched;
        Ok(())
    }

    fn residual_alias(
        &self,
        node: u32,
        poly: &[Poly],
    ) -> Result<Option<(u32, u32, crate::reducer::ResidualCandidate)>, CompileError> {
        let args = operands(self.dag, node as usize)?;
        let policy = LoweringPolicy::default();
        for &source in args {
            if self.consumers[source as usize] != 1
                || self.boundaries[source as usize]
                || self.outputs[source as usize]
            {
                continue;
            }
            let Some(offset) = self.materialized[source as usize].or_else(|| {
                let offset = self.input_offsets[source as usize];
                (offset != u32::MAX).then_some(offset)
            }) else {
                continue;
            };
            let mut entries = Vec::new();
            let mut valid = true;
            for (row, terms) in poly.iter().enumerate() {
                let mut identity = false;
                for (monomial, value) in terms {
                    if monomial.len() != 1 {
                        valid = false;
                        break;
                    }
                    let Some(column) = self
                        .resolve_value(monomial[0])?
                        .checked_sub(offset)
                        .map(|column| column as usize)
                    else {
                        valid = false;
                        break;
                    };
                    if column >= poly.len() || !value.is_finite() {
                        valid = false;
                        break;
                    }
                    identity |= column == row;
                    entries.push(SparseCoefficient {
                        row,
                        column,
                        value: *value,
                    });
                }
                if !identity {
                    valid = false;
                    break;
                }
            }
            if valid {
                if let Some(candidate) = select_residual(
                    entries.len(),
                    analyze_residual(poly.len(), &entries, policy),
                    policy,
                ) {
                    return Ok(Some((source, offset, candidate)));
                }
            }
        }
        Ok(None)
    }
}

fn bilinear_sources(
    layer: &BilinearLayer,
) -> Result<std::collections::BTreeSet<u32>, CompileError> {
    let mut sources = std::collections::BTreeSet::new();
    for &index in layer.terms.left.iter().chain(&layer.terms.right) {
        if index == H {
            continue;
        }
        sources.insert(
            layer
                .in_offset
                .checked_add(u32::from(index))
                .ok_or_else(|| invalid("workspace", "bilinear source overflow"))?,
        );
    }
    Ok(sources)
}

fn remap_terms(
    terms: &mut BilinearTerms,
    source_offset: u32,
    source_indices: &std::collections::BTreeMap<u32, u16>,
) -> Result<(), CompileError> {
    for index in terms.left.iter_mut().chain(terms.right.iter_mut()) {
        if *index == H {
            continue;
        }
        let source = source_offset
            .checked_add(u32::from(*index))
            .ok_or_else(|| invalid("workspace", "bilinear source overflow"))?;
        *index = *source_indices
            .get(&source)
            .ok_or_else(|| invalid("workspace", "missing shared-frame source"))?;
    }
    Ok(())
}

pub(super) fn gather_is_independent(
    gather: &GatherLayer,
    previous: &BilinearLayer,
    current: &BilinearLayer,
) -> bool {
    let input_end = |layer: &BilinearLayer| layer.in_offset.checked_add(u32::from(layer.in_length));
    let output_end =
        |layer: &BilinearLayer| layer.out_offset.checked_add(u32::from(layer.out_length));
    let (
        Some(previous_input_end),
        Some(current_input_end),
        Some(previous_output_end),
        Some(current_output_end),
    ) = (
        input_end(previous),
        input_end(current),
        output_end(previous),
        output_end(current),
    )
    else {
        return false;
    };
    let destination_start = gather.destination_offset;
    let Some(destination_end) = destination_start.checked_add(gather.source_offsets.len() as u32)
    else {
        return false;
    };
    let input_ranges = [
        (previous.in_offset, previous_input_end),
        (current.in_offset, current_input_end),
    ];
    let output_ranges = [
        (previous.out_offset, previous_output_end),
        (current.out_offset, current_output_end),
    ];
    !input_ranges
        .iter()
        .any(|&(start, end)| destination_start < end && start < destination_end)
        && !output_ranges.iter().any(|&(start, end)| {
            destination_start < end && start < destination_end
                || gather
                    .source_offsets
                    .iter()
                    .any(|&source| start <= source && source < end)
        })
}
