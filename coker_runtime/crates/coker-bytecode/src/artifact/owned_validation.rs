use super::*;
use alloc::format;

impl OwnedModel {
    /// Validates all header spans, table columns, indices, targets, and ranges.
    pub fn validate(&self) -> Result<(), BytecodeError> {
        let m = self.module_header;
        if self.program_headers.is_empty()
            || self.program_headers.len() > ARCHIVE_MAX_FUNCTIONS
            || self.function_headers.is_empty()
            || self.function_headers.len() > ARCHIVE_MAX_FUNCTIONS
            || self.phase_headers.len() > ARCHIVE_MAX_PHASES
            || self.term_left.len() > ARCHIVE_MAX_TERMS
        {
            return Err(BytecodeError::Decode(
                "archive header count exceeds maximum".into(),
            ));
        }
        if m.program_start as usize + m.program_count as usize > self.program_headers.len()
            || m.function_start as usize + m.function_count as usize > self.function_headers.len()
            || m.function_count == 0
            || m.function_count as usize > ARCHIVE_MAX_FUNCTIONS
            || m.function_start != 0
            || self.function_headers.first().map(|f| f.program_id) != Some(m.program_start)
        {
            return Err(BytecodeError::Decode(
                "archive module span out of bounds".into(),
            ));
        }
        for p in &self.program_headers {
            if p.workspace_size == 0 || p.workspace_size > ARCHIVE_MAX_WORKSPACE {
                return Err(BytecodeError::Decode(
                    "archive workspace exceeds maximum".into(),
                ));
            }
        }
        let cols = [
            self.overwrite_input_base.len(),
            self.residual_workspace_base.len(),
            self.gather_output_base.len(),
            self.n_input_base.len(),
            self.call_callee_id.len(),
            self.case_input_base.len(),
        ];
        let mut row_at = [0usize; 6];
        let mut phase_at = 0usize;
        for pi in 0..m.program_count as usize {
            let h = &self.program_headers[m.program_start as usize + pi];
            let start = h.phase_start as usize;
            let count = h.phase_count as usize;
            if start != phase_at
                || start + count > self.phase_headers.len()
                || h.function_start as usize + h.function_count as usize
                    > self.function_headers.len()
            {
                return Err(BytecodeError::Decode(
                    "archive program span out of bounds".into(),
                ));
            }
            phase_at = start + count;
        }
        if phase_at != self.phase_headers.len() {
            return Err(BytecodeError::Decode("archive phase span gap".into()));
        }
        for p in &self.phase_headers {
            let k = p.kind as usize;
            let start = p.row_start as usize;
            let count = p.row_count as usize;
            if k == 4 && count != 1 {
                return Err(BytecodeError::Decode(
                    "archive call phase must contain exactly one row".into(),
                ));
            }
            if k >= cols.len() || start != row_at[k] || start + count > cols[k] {
                return Err(BytecodeError::Decode(
                    "archive phase range out of bounds".into(),
                ));
            }
            if k == 1 {
                let mut seen_order = vec![false; count];
                for offset in 0..count {
                    let row = start + offset;
                    let order = self.residual_update_order[row] as usize;
                    if order >= count || seen_order[order] {
                        return Err(BytecodeError::Decode(
                            "archive residual update order invalid".into(),
                        ));
                    }
                    seen_order[order] = true;
                    if self.residual_length[row] as usize <= offset {
                        return Err(BytecodeError::Decode(
                            "archive residual row output offset out of bounds".into(),
                        ));
                    }
                }
            }
            row_at[k] = start + count;
        }
        if row_at != cols {
            return Err(BytecodeError::Decode("archive phase row span gap".into()));
        }
        for p in &self.program_headers {
            let input_end = (p.input_spec_start as usize).checked_add(p.input_spec_count as usize);
            let output_end =
                (p.output_spec_start as usize).checked_add(p.output_spec_count as usize);
            if input_end.is_none()
                || output_end.is_none()
                || input_end.unwrap() > self.input_specs.len()
                || output_end.unwrap() > self.output_specs.len()
            {
                return Err(BytecodeError::Decode(
                    "archive program IO span invalid".into(),
                ));
            }
            for s in &self.input_specs[p.input_spec_start as usize..input_end.unwrap()] {
                if !in_range(s.workspace_offset, s.length, p.workspace_size) {
                    return Err(BytecodeError::Decode(
                        "program input spec out of workspace".into(),
                    ));
                }
            }
            for s in &self.output_specs[p.output_spec_start as usize..output_end.unwrap()] {
                if !in_range(s.workspace_offset, s.length, p.workspace_size) {
                    return Err(BytecodeError::Decode(
                        "program output spec out of workspace".into(),
                    ));
                }
            }
        }
        for f in &self.function_headers {
            let Some(program) = self.program_headers.get(f.program_id as usize) else {
                return Err(BytecodeError::Decode(
                    "archive function target invalid".into(),
                ));
            };
            let fend = (f.phase_start as usize).checked_add(f.phase_count as usize);
            let pend = (program.phase_start as usize).checked_add(program.phase_count as usize);
            let iend = (f.input_spec_start as usize).checked_add(f.input_spec_count as usize);
            let oend = (f.output_spec_start as usize).checked_add(f.output_spec_count as usize);
            if fend.is_none()
                || pend.is_none()
                || fend.unwrap() > pend.unwrap()
                || f.phase_start < program.phase_start
                || f.workspace_base as u64 + f.workspace_size as u64 > program.workspace_size as u64
                || iend.is_none()
                || oend.is_none()
                || iend.unwrap() > self.input_specs.len()
                || oend.unwrap() > self.output_specs.len()
            {
                return Err(BytecodeError::Decode(
                    "archive function target/range invalid".into(),
                ));
            }
            for s in &self.input_specs[f.input_spec_start as usize..iend.unwrap()] {
                if !in_range(s.workspace_offset, s.length, f.workspace_size) {
                    return Err(BytecodeError::Decode(
                        "function input spec out of workspace".into(),
                    ));
                }
            }
            for s in &self.output_specs[f.output_spec_start as usize..oend.unwrap()] {
                if !in_range(s.workspace_offset, s.length, f.workspace_size) {
                    return Err(BytecodeError::Decode(
                        "function output spec out of workspace".into(),
                    ));
                }
            }
        }
        validate_phase_function_ownership(self)?;
        validate_call_graph(self)?;

        let n = self.overwrite_input_base.len();
        if self.overwrite_output_base.len() != n
            || self.overwrite_input_len.len() != n
            || self.overwrite_output_len.len() != n
            || self.overwrite_term_start.len() != n + 1
            || self.term_left.len() != self.term_right.len()
            || self.term_left.len() != self.term_coeff.len()
        {
            return Err(BytecodeError::Decode(
                "invalid overwrite B table spans".into(),
            ));
        }
        validate_starts(
            &self.overwrite_term_start,
            self.term_left.len(),
            "overwrite terms",
        )?;
        for i in 0..n {
            let workspace = workspace_for_row(self, PHASE_OVERWRITE, i);
            if self.overwrite_output_len[i] != 1
                || !in_range(
                    self.overwrite_input_base[i],
                    self.overwrite_input_len[i],
                    workspace,
                )
                || !in_range(
                    self.overwrite_output_base[i],
                    self.overwrite_output_len[i],
                    workspace,
                )
                || ranges_overlap(
                    self.overwrite_input_base[i],
                    self.overwrite_input_len[i],
                    self.overwrite_output_base[i],
                    self.overwrite_output_len[i],
                )
            {
                return Err(BytecodeError::Decode(
                    "overwrite workspace range or output width invalid".into(),
                ));
            }
            for j in
                self.overwrite_term_start[i] as usize..self.overwrite_term_start[i + 1] as usize
            {
                if (self.term_left[j] != HOMOGENEOUS_TERM_INDEX
                    && self.term_left[j] >= self.overwrite_input_len[i])
                    || (self.term_right[j] != HOMOGENEOUS_TERM_INDEX
                        && self.term_right[j] >= self.overwrite_input_len[i])
                {
                    return Err(BytecodeError::Decode(
                        "overwrite term index out of bounds".into(),
                    ));
                }
            }
        }
        let r = self.residual_workspace_base.len();
        if self.residual_length.len() != r
            || self.residual_update_order.len() != r
            || self.residual_term_start.len() != r + 1
        {
            return Err(BytecodeError::Decode(
                "invalid residual B table spans".into(),
            ));
        }
        validate_starts(
            &self.residual_term_start,
            self.term_left.len(),
            "residual terms",
        )?;
        for i in 0..r {
            let workspace = workspace_for_row(self, PHASE_RESIDUAL, i);
            if !in_range(
                self.residual_workspace_base[i],
                self.residual_length[i],
                workspace,
            ) || self.residual_term_start[i] as usize > self.residual_term_start[i + 1] as usize
            {
                return Err(BytecodeError::Decode("residual range/index invalid".into()));
            }
            for j in self.residual_term_start[i] as usize..self.residual_term_start[i + 1] as usize
            {
                if (self.term_left[j] != HOMOGENEOUS_TERM_INDEX
                    && self.term_left[j] >= self.residual_length[i])
                    || (self.term_right[j] != HOMOGENEOUS_TERM_INDEX
                        && self.term_right[j] >= self.residual_length[i])
                {
                    return Err(BytecodeError::Decode(
                        "residual term index out of bounds".into(),
                    ));
                }
            }
        }
        if self.gather_source_indices.len()
            != self
                .gather_length
                .iter()
                .map(|&x| x as usize)
                .sum::<usize>()
            || self.gather_output_base.len() != self.gather_length.len()
        {
            return Err(BytecodeError::Decode("invalid gather table spans".into()));
        }
        let mut at = 0usize;
        for i in 0..self.gather_length.len() {
            let workspace = workspace_for_row(self, PHASE_GATHER, i);
            let l = self.gather_length[i] as usize;
            if !in_range(self.gather_output_base[i], self.gather_length[i], workspace) {
                return Err(BytecodeError::Decode(
                    "gather output range out of bounds".into(),
                ));
            }
            for &x in &self.gather_source_indices[at..at + l] {
                if x >= workspace
                    || (x >= self.gather_output_base[i]
                        && x < self.gather_output_base[i] + self.gather_length[i] as u32)
                {
                    return Err(BytecodeError::Decode(
                        "gather source index or overlap invalid".into(),
                    ));
                }
            }
            at += l;
        }
        let n = self.n_input_base.len();
        if self.n_input_len.len() != n
            || self.n_output_base.len() != n
            || self.n_output_len.len() != n
            || self.n_descriptor_start.len() != n
            || self.n_descriptor_count.len() != n
            || self.n_opcode.len() != self.n_left.len()
            || self.n_opcode.len() != self.n_right.len()
        {
            return Err(BytecodeError::Decode("invalid N table spans".into()));
        }
        let mut n_rows = 0usize;
        for phase in self
            .phase_headers
            .iter()
            .filter(|phase| phase.kind == PHASE_NONLINEAR)
        {
            let first = phase.row_start as usize;
            let last = first
                .checked_add(phase.row_count as usize)
                .ok_or_else(|| BytecodeError::Decode("N phase row span overflow".into()))?;
            if first != n_rows || last > n {
                return Err(BytecodeError::Decode(
                    "N phase metadata span invalid".into(),
                ));
            }
            for row in first..last {
                let workspace = workspace_for_row(self, PHASE_NONLINEAR, first);
                let ib = self.n_input_base[row];
                let il = self.n_input_len[row];
                let ob = self.n_output_base[row];
                let ol = self.n_output_len[row];
                let start = self.n_descriptor_start[row] as usize;
                let count = self.n_descriptor_count[row] as usize;
                if !in_range(ib, il, workspace)
                    || !in_range(ob, ol, workspace)
                    || ranges_overlap(ib, il, ob, ol)
                    || count != ol as usize
                    || start.checked_add(count).is_none()
                    || start + count > self.n_opcode.len()
                {
                    return Err(BytecodeError::Decode(
                        "N range or descriptor span invalid".into(),
                    ));
                }
                for descriptor in start..start + count {
                    let opcode = self.n_opcode[descriptor];
                    let Some(arity) = LegacyScalarOp::from_opcode(opcode)
                        .and_then(LegacyScalarOp::nonlinear_arity)
                    else {
                        return Err(BytecodeError::Decode("unsupported N opcode".into()));
                    };
                    if self.n_left[descriptor] == HOMOGENEOUS_TERM_INDEX
                        || self.n_left[descriptor] as u32 >= il as u32
                    {
                        return Err(BytecodeError::Decode("N left operand invalid".into()));
                    }
                    if arity == 1 {
                        if self.n_right[descriptor] != HOMOGENEOUS_TERM_INDEX {
                            return Err(BytecodeError::Decode(
                                "N unary right operand must be sentinel".into(),
                            ));
                        }
                    } else if self.n_right[descriptor] == HOMOGENEOUS_TERM_INDEX
                        || self.n_right[descriptor] as u32 >= il as u32
                    {
                        return Err(BytecodeError::Decode("N right operand invalid".into()));
                    }
                }
            }
            n_rows = last;
        }
        if n_rows != n {
            return Err(BytecodeError::Decode(
                "N phase/table correspondence gap".into(),
            ));
        }
        let c = self.case_input_base.len();
        if self.case_input_len.len() != c
            || self.case_condition.len() != c
            || self.case_then.len() != c
            || self.case_else.len() != c
            || self.case_output_base.len() != c
            || self.case_output_len.len() != c
        {
            return Err(BytecodeError::Decode("invalid Case table spans".into()));
        }
        for phase in self
            .phase_headers
            .iter()
            .filter(|phase| phase.kind == PHASE_CASE)
        {
            let first = phase.row_start as usize;
            let last = first
                .checked_add(phase.row_count as usize)
                .ok_or_else(|| BytecodeError::Decode("Case phase row span overflow".into()))?;
            if last > c {
                return Err(BytecodeError::Decode(
                    "Case phase metadata span invalid".into(),
                ));
            }
            for row in first..last {
                let workspace = workspace_for_row(self, PHASE_CASE, row);
                let len = self.case_input_len[row];
                if !in_range(self.case_input_base[row], len, workspace)
                    || self.case_output_len[row] != 1
                    || !in_range(self.case_output_base[row], 1, workspace)
                    || ranges_overlap(
                        self.case_input_base[row],
                        len,
                        self.case_output_base[row],
                        1,
                    )
                    || self.case_condition[row] >= len
                    || self.case_then[row] >= len
                    || self.case_else[row] >= len
                {
                    return Err(BytecodeError::Decode(
                        "Case operand or range invalid".into(),
                    ));
                }
            }
        }
        let calls = self.call_callee_id.len();
        if self.call_input_binding_start.len() != calls
            || self.call_input_binding_count.len() != calls
            || self.call_output_binding_start.len() != calls
            || self.call_output_binding_count.len() != calls
            || self.call_input_binding_kind.len() != self.call_input_binding_offset.len()
            || self.call_input_binding_kind.len() != self.call_input_binding_len.len()
            || self.call_input_binding_kind.len() != self.call_input_binding_const_start.len()
            || self.call_input_binding_kind.len() != self.call_input_binding_const_count.len()
            || self.call_output_binding_offset.len() != self.call_output_binding_len.len()
        {
            return Err(BytecodeError::Decode(
                "invalid call binding table spans".into(),
            ));
        }
        for i in 0..calls {
            let Some(callee) = self.function_headers.get(self.call_callee_id[i] as usize) else {
                return Err(BytecodeError::Decode(
                    "call function target out of bounds".into(),
                ));
            };
            for f in &self.function_headers {
                let fs = f.phase_start as usize;
                let fe = fs + f.phase_count as usize;
                if self.phase_headers[fs..fe].iter().any(|h| {
                    h.kind == PHASE_EVALUATE
                        && i >= h.row_start as usize
                        && i < h.row_start as usize + h.row_count as usize
                }) && f.program_id as u16 == self.call_callee_id[i]
                {
                    return Err(BytecodeError::Decode("recursive call graph".into()));
                }
            }
            let is = self.call_input_binding_start[i] as usize;
            let os = self.call_output_binding_start[i] as usize;
            let Some(ie) = is.checked_add(self.call_input_binding_count[i] as usize) else {
                return Err(BytecodeError::Decode("call input span".into()));
            };
            let Some(oe) = os.checked_add(self.call_output_binding_count[i] as usize) else {
                return Err(BytecodeError::Decode("call output span".into()));
            };
            if ie > self.call_input_binding_kind.len()
                || oe > self.call_output_binding_offset.len()
                || self.call_input_binding_count[i] != callee.input_spec_count
                || self.call_output_binding_count[i] != callee.output_spec_count
            {
                return Err(BytecodeError::Decode(
                    "call binding span/count invalid".into(),
                ));
            }
            let caller_workspace = workspace_for_row(self, PHASE_EVALUATE, i);
            for j in is..ie {
                let ix = callee.input_spec_start as usize + j - is;
                let Some(kind) = CallInputBindingKind::from_byte(self.call_input_binding_kind[j])
                else {
                    return Err(BytecodeError::Decode("call input binding invalid".into()));
                };
                if self.call_input_binding_len[j] != self.input_specs[ix].length
                    || (kind == CallInputBindingKind::Workspace
                        && !in_range(
                            self.call_input_binding_offset[j],
                            self.call_input_binding_len[j],
                            caller_workspace,
                        ))
                {
                    return Err(BytecodeError::Decode("call input binding invalid".into()));
                }
                let cs = self.call_input_binding_const_start[j] as usize;
                let ce = cs.checked_add(self.call_input_binding_const_count[j] as usize);
                if kind == CallInputBindingKind::Constant
                    && (ce.is_none()
                        || ce.unwrap() > self.call_input_binding_constants.len()
                        || self.call_input_binding_const_count[j]
                            != self.call_input_binding_len[j] as u32)
                {
                    return Err(BytecodeError::Decode(
                        "call constant binding invalid".into(),
                    ));
                }
            }
            for j in os..oe {
                let ox = callee.output_spec_start as usize + j - os;
                let spec = &self.output_specs[ox];
                if self.call_output_binding_len[j] != spec.length
                    || !in_range(
                        self.call_output_binding_offset[j],
                        spec.length,
                        caller_workspace,
                    )
                {
                    return Err(BytecodeError::Decode("call output binding invalid".into()));
                }
                if (is..ie).any(|input| {
                    CallInputBindingKind::from_byte(self.call_input_binding_kind[input])
                        == Some(CallInputBindingKind::Workspace)
                        && ranges_overlap(
                            self.call_input_binding_offset[input],
                            self.call_input_binding_len[input],
                            self.call_output_binding_offset[j],
                            spec.length,
                        )
                }) {
                    return Err(BytecodeError::Decode(
                        "call input and output bindings overlap".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
fn validate_phase_function_ownership(p: &OwnedModel) -> Result<(), BytecodeError> {
    for (phase_index, _) in p.phase_headers.iter().enumerate() {
        let owners = p
            .function_headers
            .iter()
            .filter(|f| {
                let start = f.phase_start as usize;
                let end = start.saturating_add(f.phase_count as usize);
                phase_index >= start && phase_index < end
            })
            .count();
        if owners != 1 {
            return Err(BytecodeError::Decode(
                "archive phase must map to exactly one function".into(),
            ));
        }
    }
    Ok(())
}

fn validate_call_graph(p: &OwnedModel) -> Result<(), BytecodeError> {
    let function_count = p.function_headers.len();
    for start in 0..function_count {
        let mut stack = [0u16; ARCHIVE_MAX_FUNCTIONS];
        let mut visited = [false; ARCHIVE_MAX_FUNCTIONS];
        let mut queued = [false; ARCHIVE_MAX_FUNCTIONS];
        let mut depth = 1usize;
        stack[0] = start as u16;
        queued[start] = true;
        while depth != 0 {
            depth -= 1;
            let current = stack[depth] as usize;
            if visited[current] {
                continue;
            }
            visited[current] = true;
            for call in 0..p.call_callee_id.len() {
                let owner = p
                    .function_headers
                    .iter()
                    .enumerate()
                    .find(|(_, f)| {
                        let start = f.phase_start as usize;
                        let end = start.saturating_add(f.phase_count as usize);
                        p.phase_headers[start..end].iter().any(|h| {
                            h.kind == PHASE_EVALUATE
                                && call >= h.row_start as usize
                                && call < h.row_start as usize + h.row_count as usize
                        })
                    })
                    .map(|(index, _)| index);
                if owner != Some(current) {
                    continue;
                }
                let callee = p.call_callee_id[call] as usize;
                if callee == start {
                    return Err(BytecodeError::Decode("recursive call graph".into()));
                }
                if callee < function_count && !queued[callee] {
                    queued[callee] = true;
                    stack[depth] = callee as u16;
                    depth += 1;
                }
            }
        }
    }
    Ok(())
}

fn workspace_for_row(p: &OwnedModel, kind: u8, row: usize) -> u32 {
    let mut owner = None;
    for f in &p.function_headers {
        let start = f.phase_start as usize;
        let end = start + f.phase_count as usize;
        if p.phase_headers[start..end].iter().any(|phase| {
            phase.kind == kind
                && row >= phase.row_start as usize
                && row < phase.row_start as usize + phase.row_count as usize
        }) {
            owner = Some(f.workspace_size);
            break;
        }
    }
    owner.unwrap_or(0)
}

fn in_range(base: u32, len: u16, workspace: u32) -> bool {
    base as u64 + len as u64 <= workspace as u64
}
fn ranges_overlap(a: u32, alen: u16, b: u32, blen: u16) -> bool {
    (a as u64) < b as u64 + blen as u64 && (b as u64) < a as u64 + alen as u64
}
fn validate_starts(starts: &[u32], limit: usize, what: &str) -> Result<(), BytecodeError> {
    let mut prior = 0usize;
    for &x in starts {
        let n = x as usize;
        if n < prior || n > limit {
            return Err(BytecodeError::Decode(format!("{what} span out of bounds")));
        }
        prior = n;
    }
    Ok(())
}
