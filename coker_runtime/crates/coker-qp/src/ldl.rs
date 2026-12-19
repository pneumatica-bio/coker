use crate::{CscError, CscMatrix, CscPattern};
/// Solves `A x = rhs` using a completed factorization. `scratch` is caller
/// owned and has length `n`; it also receives the solution in factor order.
pub fn solve_ldl(
    symbolic: LdlSymbolic<'_>,
    numeric: &LdlNumeric<'_>,
    rhs: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), LdlError> {
    let n = numeric.d.len();
    symbolic.validate(n)?;
    if rhs.len() != n || scratch.len() != n {
        return Err(LdlError::WorkspaceTooSmall);
    }
    if symbolic.permutation().is_empty() {
        scratch.copy_from_slice(rhs);
    } else {
        for c in 0..n {
            scratch[c] = rhs[symbolic.permutation()[c] as usize];
        }
    }
    for column in 0..n {
        let value = scratch[column];
        let start = symbolic.l_column_offsets()[column] as usize;
        let end = symbolic.l_column_offsets()[column + 1] as usize;
        for entry in start..end {
            let row = numeric.l_row_indices[entry] as usize;
            scratch[row] -= numeric.l_values[entry] * value;
        }
    }
    for column in 0..n {
        scratch[column] /= numeric.d[column];
    }
    for column in (0..n).rev() {
        let start = symbolic.l_column_offsets()[column] as usize;
        let end = symbolic.l_column_offsets()[column + 1] as usize;
        for entry in start..end {
            let row = numeric.l_row_indices[entry] as usize;
            scratch[column] -= numeric.l_values[entry] * scratch[row];
        }
    }
    if symbolic.permutation().is_empty() {
        rhs.copy_from_slice(scratch);
    } else {
        for c in 0..n {
            rhs[symbolic.permutation()[c] as usize] = scratch[c];
        }
    }
    Ok(())
}

/// Failure while analyzing or factorizing a symmetric sparse matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdlError {
    InvalidSymmetricPattern,
    WorkspaceTooSmall,
    SingularPivot,
    Csc(CscError),
}
impl From<CscError> for LdlError {
    fn from(value: CscError) -> Self {
        Self::Csc(value)
    }
}

/// Immutable symbolic LDL metadata. Permutations are optional for compatibility;
/// an empty permutation denotes identity ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdlSymbolic<'a> {
    parent: &'a [u32],
    l_column_offsets: &'a [u32],
    permutation: &'a [u32],
    inverse_permutation: &'a [u32],
    ordered_indptr: &'a [u32],
    ordered_indices: &'a [u32],
    ordered_source_slots: &'a [u32],
}
impl<'a> LdlSymbolic<'a> {
    /// Creates symbolic metadata for identity ordering.
    pub const fn new(parent: &'a [u32], l_column_offsets: &'a [u32]) -> Self {
        Self {
            parent,
            l_column_offsets,
            permutation: &[],
            inverse_permutation: &[],
            ordered_indptr: &[],
            ordered_indices: &[],
            ordered_source_slots: &[],
        }
    }
    /// Creates symbolic metadata for an archived symmetric permutation.
    pub const fn with_permutation(
        parent: &'a [u32],
        l_column_offsets: &'a [u32],
        permutation: &'a [u32],
        inverse_permutation: &'a [u32],
    ) -> Self {
        Self {
            parent,
            l_column_offsets,
            permutation,
            inverse_permutation,
            ordered_indptr: &[],
            ordered_indices: &[],
            ordered_source_slots: &[],
        }
    }
    /// Creates symbolic metadata with an artifact-compiled ordered numeric gather.
    pub const fn with_ordered_permutation(
        parent: &'a [u32],
        l_column_offsets: &'a [u32],
        permutation: &'a [u32],
        inverse_permutation: &'a [u32],
        ordered_indptr: &'a [u32],
        ordered_indices: &'a [u32],
        ordered_source_slots: &'a [u32],
    ) -> Self {
        Self {
            parent,
            l_column_offsets,
            permutation,
            inverse_permutation,
            ordered_indptr,
            ordered_indices,
            ordered_source_slots,
        }
    }
    pub const fn parent(self) -> &'a [u32] {
        self.parent
    }
    pub const fn l_column_offsets(self) -> &'a [u32] {
        self.l_column_offsets
    }
    pub const fn permutation(self) -> &'a [u32] {
        self.permutation
    }
    pub const fn inverse_permutation(self) -> &'a [u32] {
        self.inverse_permutation
    }
    pub const fn l_nnz(self) -> usize {
        match self.l_column_offsets.last() {
            Some(v) => *v as usize,
            None => 0,
        }
    }
    pub const fn ordered_indptr(self) -> &'a [u32] {
        self.ordered_indptr
    }
    pub const fn ordered_indices(self) -> &'a [u32] {
        self.ordered_indices
    }
    pub const fn ordered_source_slots(self) -> &'a [u32] {
        self.ordered_source_slots
    }
    /// Validates dimensions and ordering metadata.
    pub fn validate(self, n: usize) -> Result<(), LdlError> {
        if self.parent.len() != n || self.l_column_offsets.len() != n + 1 {
            return Err(LdlError::WorkspaceTooSmall);
        }
        if self.l_column_offsets.first().copied() != Some(0)
            || self.l_column_offsets.windows(2).any(|x| x[0] > x[1])
        {
            return Err(LdlError::InvalidSymmetricPattern);
        }
        for (i, &p) in self.parent.iter().enumerate() {
            if p != u32::MAX && (p as usize <= i || p as usize >= n) {
                return Err(LdlError::InvalidSymmetricPattern);
            }
        }
        if self.permutation.is_empty() != self.inverse_permutation.is_empty()
            || (!self.permutation.is_empty()
                && (self.permutation.len() != n || self.inverse_permutation.len() != n))
        {
            return Err(LdlError::WorkspaceTooSmall);
        }
        if !self.permutation.is_empty() {
            for i in 0..n {
                let p = self.permutation[i] as usize;
                if p >= n || self.inverse_permutation[p] as usize != i {
                    return Err(LdlError::InvalidSymmetricPattern);
                }
            }
        }
        Ok(())
    }
}

/// Numeric storage for one sparse LDL factorization.
pub struct LdlNumeric<'a> {
    pub l_row_indices: &'a mut [u32],
    pub l_values: &'a mut [f32],
    pub d: &'a mut [f32],
    pub work: &'a mut [f32],
    pub pattern: &'a mut [u32],
    pub flag: &'a mut [u32],
    pub column_counts: &'a mut [u32],
}

/// Builds an elimination tree and exact strict-lower column offsets for upper CSC.
pub fn analyze_upper(
    pattern: CscPattern<'_>,
    parent: &mut [u32],
    offsets: &mut [u32],
    flag: &mut [u32],
) -> Result<(), LdlError> {
    pattern.validate()?;
    let n = pattern.columns();
    if pattern.rows() != n || parent.len() != n || flag.len() != n || offsets.len() != n + 1 {
        return Err(LdlError::WorkspaceTooSmall);
    }
    validate_upper(pattern)?;
    parent.fill(u32::MAX);
    flag.fill(u32::MAX);
    offsets.fill(0);
    for c in 0..n {
        flag[c] = c as u32;
        for slot in pattern.column_range(c)? {
            let mut r = pattern.row_indices()[slot] as usize;
            if r >= c {
                continue;
            }
            while flag[r] != c as u32 {
                if parent[r] == u32::MAX {
                    parent[r] = c as u32;
                }
                offsets[r + 1] = offsets[r + 1]
                    .checked_add(1)
                    .ok_or(LdlError::WorkspaceTooSmall)?;
                flag[r] = c as u32;
                r = parent[r] as usize;
            }
        }
    }
    let mut total = 0u32;
    for offset in offsets.iter_mut().skip(1) {
        total = total
            .checked_add(*offset)
            .ok_or(LdlError::WorkspaceTooSmall)?;
        *offset = total;
    }
    Ok(())
}

/// Factorizes upper CSC input using archived symbolic metadata and no allocation.
pub fn factor_upper(
    matrix: CscMatrix<'_>,
    symbolic: LdlSymbolic<'_>,
    numeric: &mut LdlNumeric<'_>,
    pivot_tolerance: f32,
) -> Result<(), LdlError> {
    matrix.validate()?;
    let n = matrix.pattern().columns();
    if matrix.pattern().rows() != n {
        return Err(LdlError::InvalidSymmetricPattern);
    }
    validate_upper(matrix.pattern())?;
    symbolic.validate(n)?;
    if numeric.l_row_indices.len() != symbolic.l_nnz()
        || numeric.l_values.len() != symbolic.l_nnz()
        || numeric.d.len() != n
        || numeric.work.len() != n
        || numeric.pattern.len() != n
        || numeric.flag.len() != n
        || numeric.column_counts.len() != n
    {
        return Err(LdlError::WorkspaceTooSmall);
    }
    numeric.d.fill(0.0);
    numeric.work.fill(0.0);
    numeric.flag.fill(u32::MAX);
    numeric.column_counts.fill(0);
    let permuted = !symbolic.permutation().is_empty();
    for c in 0..n {
        let original_column = if permuted {
            symbolic.permutation()[c] as usize
        } else {
            c
        };
        let mut pattern_len = 0usize;
        numeric.flag[c] = c as u32;
        if permuted && !symbolic.ordered_source_slots().is_empty() {
            let indptr = symbolic.ordered_indptr();
            let indices = symbolic.ordered_indices();
            let source_slots = symbolic.ordered_source_slots();
            if indptr.len() != n + 1
                || indices.len() != source_slots.len()
                || indptr[n] as usize != indices.len()
            {
                return Err(LdlError::InvalidSymmetricPattern);
            }
            for slot in indptr[c] as usize..indptr[c + 1] as usize {
                let source = source_slots[slot] as usize;
                if source >= matrix.values().len() {
                    return Err(LdlError::InvalidSymmetricPattern);
                }
                let row = indices[slot] as usize;
                numeric.work[row] += matrix.values()[source];
                add_reach(row, c, symbolic, numeric, &mut pattern_len)?;
            }
        } else if permuted {
            for source_col in 0..n {
                for slot in matrix.pattern().column_range(source_col)? {
                    let source_row = matrix.pattern().row_indices()[slot] as usize;
                    let pc = symbolic.inverse_permutation()[source_col] as usize;
                    let pr = symbolic.inverse_permutation()[source_row] as usize;
                    if pc != c && pr != c {
                        continue;
                    }
                    let other = if pc == c { pr } else { pc };
                    if other > c {
                        continue;
                    }
                    numeric.work[other] += matrix.values()[slot];
                    add_reach(other, c, symbolic, numeric, &mut pattern_len)?;
                }
            }
        } else {
            for slot in matrix.pattern().column_range(original_column)? {
                let row = matrix.pattern().row_indices()[slot] as usize;
                numeric.work[row] += matrix.values()[slot];
                add_reach(row, c, symbolic, numeric, &mut pattern_len)?;
            }
        }
        // The reach walk records each ancestor immediately after its child.
        // LDL's left-looking update must instead visit columns in elimination
        // order: an ancestor update has to reach every descendant before that
        // descendant is divided by its pivot.  Sorting the bounded caller
        // workspace makes this invariant explicit without allocating.
        for i in 1..pattern_len {
            let value = numeric.pattern[i];
            let mut j = i;
            while j > 0 && numeric.pattern[j - 1] > value {
                numeric.pattern[j] = numeric.pattern[j - 1];
                j -= 1;
            }
            numeric.pattern[j] = value;
        }
        let mut diagonal = numeric.work[c];
        numeric.work[c] = 0.0;
        for index in 0..pattern_len {
            let row = numeric.pattern[index] as usize;
            let value = numeric.work[row];
            numeric.work[row] = 0.0;
            let dest =
                symbolic.l_column_offsets()[row] as usize + numeric.column_counts[row] as usize;
            if dest >= symbolic.l_column_offsets()[row + 1] as usize {
                return Err(LdlError::WorkspaceTooSmall);
            }
            let d = numeric.d[row];
            if !d.is_finite() || d.abs() <= pivot_tolerance {
                return Err(LdlError::SingularPivot);
            }
            let multiplier = value / d;
            numeric.l_row_indices[dest] = c as u32;
            numeric.l_values[dest] = multiplier;
            numeric.column_counts[row] += 1;
            diagonal -= multiplier * value;
            let start = symbolic.l_column_offsets()[row] as usize;
            for entry in start..dest {
                let target = numeric.l_row_indices[entry] as usize;
                numeric.work[target] -= numeric.l_values[entry] * value;
            }
        }
        if !diagonal.is_finite() || diagonal.abs() <= pivot_tolerance {
            return Err(LdlError::SingularPivot);
        }
        numeric.d[c] = diagonal;
    }
    Ok(())
}

fn add_reach(
    mut row: usize,
    column: usize,
    symbolic: LdlSymbolic<'_>,
    numeric: &mut LdlNumeric<'_>,
    length: &mut usize,
) -> Result<(), LdlError> {
    while row < column && numeric.flag[row] != column as u32 {
        if *length >= numeric.pattern.len() {
            return Err(LdlError::WorkspaceTooSmall);
        }
        numeric.pattern[*length] = row as u32;
        *length += 1;
        numeric.flag[row] = column as u32;
        match symbolic.parent()[row] {
            u32::MAX => break,
            p => row = p as usize,
        }
    }
    Ok(())
}
fn validate_upper(pattern: CscPattern<'_>) -> Result<(), LdlError> {
    for c in 0..pattern.columns() {
        for slot in pattern.column_range(c)? {
            if pattern.row_indices()[slot] as usize > c {
                return Err(LdlError::InvalidSymmetricPattern);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::numerical_test_support::LdlBuffers;

    fn assert_close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
    }

    #[test]
    fn symbolic_analysis_is_deterministic_and_exact() {
        let pattern = CscPattern::new(3, 3, &[0, 1, 3, 5], &[0, 0, 1, 1, 2]);
        let mut parent = [0; 3];
        let mut offsets = [0; 4];
        let mut flag = [0; 3];
        analyze_upper(pattern, &mut parent, &mut offsets, &mut flag).unwrap();
        assert_eq!(parent, [1, 2, u32::MAX]);
        assert_eq!(offsets, [0, 1, 2, 2]);
    }
    #[test]
    fn dense_quasi_definite_kkt_analysis_and_solve() {
        let pattern = CscPattern::new(
            6,
            6,
            &[0, 1, 3, 6, 10, 15, 21],
            &[
                0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5,
            ],
        );
        let matrix = CscMatrix::new(
            pattern,
            &[
                1.0001, 1.0, -0.0001, -1.0, 0.0, -1.0001, 1.0, 0.0, 0.0, -1.0001, -1.0, 0.0, 0.0,
                0.0, -1.0001, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0001,
            ],
        );
        let mut parent = [0; 6];
        let mut offsets = [0; 7];
        let mut flag = [0; 6];
        analyze_upper(pattern, &mut parent, &mut offsets, &mut flag).unwrap();
        assert_eq!(offsets, [0, 5, 9, 12, 14, 15, 15]);
        let symbolic = LdlSymbolic::new(&parent, &offsets);
        let mut buffers = LdlBuffers::<6, 15>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        factor_upper(matrix, symbolic, &mut numeric, 1e-7).unwrap();
        let mut rhs = [6.0, 0.0, 0.0, -1.0001, 2.0002, -3.0003];
        let mut scratch = [0.0; 6];
        solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).unwrap();
        for i in 0..3 {
            assert_close(rhs[i], 0.0);
        }
        assert_close(rhs[3], 1.0);
        assert_close(rhs[4], -2.0);
        assert_close(rhs[5], 3.0);
    }

    #[test]
    fn positive_definite_ldl_reconstructs_and_solves() {
        // A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]].
        let pattern = CscPattern::new(3, 3, &[0, 1, 3, 5], &[0, 0, 1, 1, 2]);
        let matrix = CscMatrix::new(pattern, &[4.0, 1.0, 3.0, 1.0, 2.0]);
        let parent = [1, 2, u32::MAX];
        let offsets = [0, 1, 2, 2];
        let symbolic = LdlSymbolic::new(&parent, &offsets);
        let mut buffers = LdlBuffers::<3, 2>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        factor_upper(matrix, symbolic, &mut numeric, 1e-6).unwrap();
        assert_eq!(numeric.l_row_indices, &[1, 2]);
        assert_close(numeric.l_values[0], 0.25);
        assert_close(numeric.l_values[1], 1.0 / 2.75);
        assert_close(numeric.d[0], 4.0);
        assert_close(numeric.d[1], 2.75);
        assert_close(numeric.d[2], 2.0 - 1.0 / 2.75);

        let mut dense = [[0.0f32; 3]; 3];
        for i in 0..3 {
            dense[i][i] = numeric.d[i];
        }
        for i in 0..3 {
            for entry in offsets[i] as usize..offsets[i + 1] as usize {
                let row = numeric.l_row_indices[entry] as usize;
                let value = numeric.l_values[entry];
                // L D Lᵀ contributes L[row,i]² D[i] to the row diagonal.
                dense[row][row] += value * value * numeric.d[i];
                dense[row][i] += value * numeric.d[i];
                dense[i][row] = dense[row][i];
            }
        }
        assert_close(dense[0][0], 4.0);
        assert_close(dense[0][1], 1.0);
        assert_close(dense[1][1], 3.0);
        let mut rhs = [5.0, 4.0, 3.0];
        let mut scratch = [0.0; 3];
        solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).unwrap();
        for (actual, expected) in rhs.iter().zip([1.1111112, 0.5555556, 1.2222222]) {
            assert_close(*actual, expected);
        }
    }

    #[test]
    fn quasi_definite_ldl_preserves_negative_pivot() {
        let pattern = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
        let matrix = CscMatrix::new(pattern, &[1.0, 1.0, -1.0]);
        let parent = [1, u32::MAX];
        let offsets = [0, 1, 1];
        let symbolic = LdlSymbolic::new(&parent, &offsets);
        let mut buffers = LdlBuffers::<2, 1>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        factor_upper(matrix, symbolic, &mut numeric, 1e-6).unwrap();
        assert_eq!(numeric.l_row_indices, &[1]);
        assert_close(numeric.l_values[0], 1.0);
        assert_eq!(numeric.d, &[1.0, -2.0]);
        let mut rhs = [2.0, 0.0];
        let mut scratch = [0.0; 2];
        solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).unwrap();
        assert_close(rhs[0], 1.0);
        assert_close(rhs[1], 1.0);
        let mut dense = [[0.0f32; 2]; 2];
        dense[0][0] = numeric.d[0];
        dense[1][1] = numeric.d[1] + numeric.l_values[0] * numeric.l_values[0] * numeric.d[0];
        dense[0][1] = numeric.l_values[0] * numeric.d[0];
        dense[1][0] = dense[0][1];
        assert_close(dense[0][0], 1.0);
        assert_close(dense[0][1], 1.0);
        assert_close(dense[1][1], -1.0);
    }

    #[test]
    fn amd_permutation_is_checked_and_used_by_factor_and_solve() {
        let pattern = CscPattern::new(3, 3, &[0, 1, 3, 5], &[0, 0, 1, 1, 2]);
        let mut amd_p = [0; 3];
        let mut amd_ip = [0; 3];
        let mut head = [0; 3];
        let mut edge_to = [0; 16];
        let mut edge_next = [0; 16];
        let mut degree = [0; 3];
        let mut marker = [0; 3];
        let mut neighbors = [0; 3];
        crate::amd_order(
            pattern,
            &mut amd_p,
            &mut amd_ip,
            &mut head,
            &mut edge_to,
            &mut edge_next,
            &mut degree,
            &mut marker,
            &mut neighbors,
        )
        .unwrap();
        assert_eq!(amd_p, [0, 1, 2]);
        assert_eq!(amd_ip, [0, 1, 2]);

        let permutation = [2, 1, 0];
        let inverse = [2, 1, 0];
        let offsets = [0, 1, 2, 2];
        let parent = [1, 2, u32::MAX];
        let symbolic = LdlSymbolic::with_permutation(&parent, &offsets, &permutation, &inverse);
        symbolic.validate(3).unwrap();
        assert_eq!(permutation, [2, 1, 0]);
        let matrix = CscMatrix::new(pattern, &[4.0, 1.0, 3.0, 1.0, 2.0]);
        let mut buffers = LdlBuffers::<3, 2>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        factor_upper(matrix, symbolic, &mut numeric, 1e-6).unwrap();
        assert_eq!(numeric.l_row_indices, &[1, 2]);
        assert_close(numeric.l_values[0], 0.5);
        assert_close(numeric.l_values[1], 1.0 / 2.5);
        assert_eq!(numeric.d, &[2.0, 2.5, 3.6]);
        let mut rhs = [8.0, 6.0, 7.0];
        let mut scratch = [0.0; 3];
        solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).unwrap();
        for (actual, expected) in rhs.iter().zip([1.9444444, 0.2222222, 3.3888888]) {
            assert_close(*actual, expected);
        }
    }
    #[test]
    fn branching_elimination_reach_is_processed_in_column_order() {
        // The reach walk for the final column is intentionally non-monotone:
        // [0, 4, 1, 3, 2].  Processing it as recorded would use an
        // incomplete Schur complement for columns 3 and 4.
        let pattern = CscPattern::new(
            6,
            6,
            &[0, 1, 2, 3, 5, 8, 12],
            &[0, 1, 2, 1, 3, 0, 2, 4, 0, 1, 2, 5],
        );
        let matrix = CscMatrix::new(
            pattern,
            &[
                10.0, 10.0, 10.0, 1.0, 10.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 10.0,
            ],
        );
        let mut parent = [0; 6];
        let mut offsets = [0; 7];
        let mut flag = [0; 6];
        analyze_upper(pattern, &mut parent, &mut offsets, &mut flag).unwrap();
        let symbolic = LdlSymbolic::new(&parent, &offsets);
        let mut buffers = LdlBuffers::<6, 16>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        factor_upper(matrix, symbolic, &mut numeric, 1e-6).unwrap();
        let mut rhs = [21.0, 30.0, 41.0, 42.0, 54.0, 66.0];
        let mut scratch = [0.0; 6];
        solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).unwrap();
        for (actual, expected) in rhs.iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) {
            assert_close(*actual, expected);
        }
    }
    #[test]
    fn canonical_equality_and_upper_kkt_batch_rejects_bad_numeric_systems() {
        // Both canonical systems use [x, multiplier] with the same upper CSC
        // structure. Equality and Gx <= h rows differ only in the multiplier
        // diagonal; this exercises the exact KKT convention used by QP.
        let pattern = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
        let parent = [1, u32::MAX];
        let offsets = [0, 1, 1];
        let symbolic = LdlSymbolic::new(&parent, &offsets);
        for (name, values, mut rhs) in [
            ("equality", [2.0, 1.0, -1.0], [3.0, 0.0]),
            ("upper inequality", [2.0, 1.0, -2.0], [3.0, -1.0]),
        ] {
            let matrix = CscMatrix::new(pattern, &values);
            let mut buffers = LdlBuffers::<2, 1>::new();
            let mut numeric = buffers.numeric(symbolic.l_nnz());
            factor_upper(matrix, symbolic, &mut numeric, 1e-6).expect(name);
            let mut scratch = [0.0; 2];
            solve_ldl(symbolic, &numeric, &mut rhs, &mut scratch).expect(name);
            assert_close(rhs[0], 1.0);
            assert_close(rhs[1], 1.0);
        }

        let mut buffers = LdlBuffers::<2, 1>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        for (name, values) in [
            ("singular", [1.0, 1.0, 1.0]),
            ("nonfinite", [f32::NAN, 1.0, -1.0]),
        ] {
            assert_eq!(
                factor_upper(
                    CscMatrix::new(pattern, &values),
                    symbolic,
                    &mut numeric,
                    1e-6
                ),
                Err(LdlError::SingularPivot),
                "{name}"
            );
        }
    }
}
