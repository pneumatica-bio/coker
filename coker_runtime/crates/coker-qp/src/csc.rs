/// Validation failure for a compressed sparse column matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CscError {
    /// The column-offset array does not contain one entry per column plus a terminal offset.
    InvalidColumnOffsetsLength,
    /// The first column offset is not zero.
    NonzeroInitialOffset,
    /// A column range is not monotonic.
    NonMonotonicColumnOffsets,
    /// The terminal column offset does not equal the number of stored row indices.
    InvalidTerminalOffset,
    /// A stored row index is outside the matrix row range.
    RowIndexOutOfBounds,
    /// Row indices within one column are not strictly increasing.
    UnsortedOrDuplicateRowIndex,
    /// The numeric value slice length does not match the sparse pattern.
    ValueCountMismatch,
    /// Input or output vector dimensions do not match the matrix dimensions.
    DimensionMismatch,
    /// A symmetric-upper operation received an entry below the diagonal.
    EntryBelowDiagonal,
}

/// Immutable compressed sparse column structure.
///
/// `column_offsets` partitions `row_indices` by column. Every column must use
/// strictly increasing row indices; duplicate entries are forbidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CscPattern<'a> {
    rows: usize,
    columns: usize,
    column_offsets: &'a [u32],
    row_indices: &'a [u32],
}

impl<'a> CscPattern<'a> {
    /// Creates a CSC pattern without inspecting its structural invariants.
    ///
    /// Call [`Self::validate`] before using externally supplied storage.
    pub const fn new(
        rows: usize,
        columns: usize,
        column_offsets: &'a [u32],
        row_indices: &'a [u32],
    ) -> Self {
        Self {
            rows,
            columns,
            column_offsets,
            row_indices,
        }
    }

    /// Returns the matrix row count.
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Returns the matrix column count.
    pub const fn columns(self) -> usize {
        self.columns
    }

    /// Returns the number of stored entries.
    pub const fn nnz(self) -> usize {
        self.row_indices.len()
    }

    /// Returns the immutable column-offset storage.
    pub const fn column_offsets(self) -> &'a [u32] {
        self.column_offsets
    }

    /// Returns the immutable row-index storage.
    pub const fn row_indices(self) -> &'a [u32] {
        self.row_indices
    }

    /// Validates CSC dimensions, offsets, indices, and per-column ordering.
    pub fn validate(self) -> Result<(), CscError> {
        if self.column_offsets.len() != self.columns.saturating_add(1) {
            return Err(CscError::InvalidColumnOffsetsLength);
        }
        if self.column_offsets.first().copied() != Some(0) {
            return Err(CscError::NonzeroInitialOffset);
        }
        if self.column_offsets.last().copied() != Some(self.row_indices.len() as u32) {
            return Err(CscError::InvalidTerminalOffset);
        }

        for column in 0..self.columns {
            let start = self.column_offsets[column] as usize;
            let end = self.column_offsets[column + 1] as usize;
            if start > end || end > self.row_indices.len() {
                return Err(CscError::NonMonotonicColumnOffsets);
            }

            let mut prior = None;
            for &row in &self.row_indices[start..end] {
                let row = row as usize;
                if row >= self.rows {
                    return Err(CscError::RowIndexOutOfBounds);
                }
                if prior.is_some_and(|previous| row <= previous) {
                    return Err(CscError::UnsortedOrDuplicateRowIndex);
                }
                prior = Some(row);
            }
        }
        Ok(())
    }

    /// Returns the storage range containing one column's entries.
    pub fn column_range(self, column: usize) -> Result<core::ops::Range<usize>, CscError> {
        if column >= self.columns || self.column_offsets.len() != self.columns.saturating_add(1) {
            return Err(CscError::DimensionMismatch);
        }
        let start = self.column_offsets[column] as usize;
        let end = self.column_offsets[column + 1] as usize;
        if start > end || end > self.row_indices.len() {
            return Err(CscError::NonMonotonicColumnOffsets);
        }
        Ok(start..end)
    }
}

/// Numeric values paired with an immutable CSC pattern.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CscMatrix<'a> {
    pattern: CscPattern<'a>,
    values: &'a [f32],
}

impl<'a> CscMatrix<'a> {
    /// Creates a CSC matrix view without validating the pattern or value count.
    pub const fn new(pattern: CscPattern<'a>, values: &'a [f32]) -> Self {
        Self { pattern, values }
    }

    /// Returns the matrix sparse pattern.
    pub const fn pattern(self) -> CscPattern<'a> {
        self.pattern
    }

    /// Returns the matrix numeric values in CSC storage order.
    pub const fn values(self) -> &'a [f32] {
        self.values
    }

    /// Validates the sparse pattern and numeric-value count.
    pub fn validate(self) -> Result<(), CscError> {
        self.pattern.validate()?;
        if self.values.len() != self.pattern.nnz() {
            return Err(CscError::ValueCountMismatch);
        }
        Ok(())
    }

    /// Computes `out = self * input` without allocating.
    pub fn mul(self, input: &[f32], out: &mut [f32]) -> Result<(), CscError> {
        if input.len() != self.pattern.columns || out.len() != self.pattern.rows {
            return Err(CscError::DimensionMismatch);
        }
        if self.values.len() != self.pattern.nnz() {
            return Err(CscError::ValueCountMismatch);
        }
        out.fill(0.0);
        for column in 0..self.pattern.columns {
            let input_value = input[column];
            let range = self.pattern.column_range(column)?;
            for slot in range {
                out[self.pattern.row_indices[slot] as usize] += self.values[slot] * input_value;
            }
        }
        Ok(())
    }

    /// Computes `out = selfᵀ * input` without allocating.
    pub fn transpose_mul(self, input: &[f32], out: &mut [f32]) -> Result<(), CscError> {
        if input.len() != self.pattern.rows || out.len() != self.pattern.columns {
            return Err(CscError::DimensionMismatch);
        }
        if self.values.len() != self.pattern.nnz() {
            return Err(CscError::ValueCountMismatch);
        }
        for column in 0..self.pattern.columns {
            let mut sum = 0.0;
            let range = self.pattern.column_range(column)?;
            for slot in range {
                sum += self.values[slot] * input[self.pattern.row_indices[slot] as usize];
            }
            out[column] = sum;
        }
        Ok(())
    }

    /// Computes `out = P * input` for a symmetric matrix stored in upper CSC form.
    ///
    /// Each diagonal entry is applied once. An off-diagonal stored entry at
    /// `(row, column)` with `row < column` contributes to both output rows.
    pub fn symmetric_upper_mul(self, input: &[f32], out: &mut [f32]) -> Result<(), CscError> {
        if self.pattern.rows != self.pattern.columns
            || input.len() != self.pattern.columns
            || out.len() != self.pattern.rows
        {
            return Err(CscError::DimensionMismatch);
        }
        if self.values.len() != self.pattern.nnz() {
            return Err(CscError::ValueCountMismatch);
        }
        out.fill(0.0);
        for column in 0..self.pattern.columns {
            let range = self.pattern.column_range(column)?;
            for slot in range {
                let row = self.pattern.row_indices[slot] as usize;
                if row > column {
                    return Err(CscError::EntryBelowDiagonal);
                }
                let value = self.values[slot];
                out[row] += value * input[column];
                if row != column {
                    out[column] += value * input[row];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_general_csc_matrix() {
        let pattern = CscPattern::new(3, 2, &[0, 2, 4], &[0, 2, 1, 2]);
        let matrix = CscMatrix::new(pattern, &[2.0, 3.0, 5.0, 7.0]);
        let mut output = [0.0; 3];

        matrix.mul(&[11.0, 13.0], &mut output).unwrap();

        assert_eq!(output, [22.0, 65.0, 124.0]);
    }

    #[test]
    fn multiplies_symmetric_upper_csc_matrix() {
        let pattern = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
        let matrix = CscMatrix::new(pattern, &[2.0, 3.0, 5.0]);
        let mut output = [0.0; 2];

        matrix
            .symmetric_upper_mul(&[7.0, 11.0], &mut output)
            .unwrap();

        assert_eq!(output, [47.0, 76.0]);
    }

    #[test]
    fn rejects_duplicate_row_indices() {
        let pattern = CscPattern::new(2, 1, &[0, 2], &[1, 1]);

        assert_eq!(
            pattern.validate(),
            Err(CscError::UnsortedOrDuplicateRowIndex)
        );
    }
}
