use crate::{CscMatrix, CscPattern, LdlNumeric};

pub(crate) fn matrix<'a>(
    rows: usize,
    columns: usize,
    offsets: &'a [u32],
    indices: &'a [u32],
    values: &'a [f32],
) -> CscMatrix<'a> {
    CscMatrix::new(CscPattern::new(rows, columns, offsets, indices), values)
}

pub(crate) fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

pub(crate) struct LdlBuffers<const N: usize, const NNZ: usize> {
    rows: [u32; NNZ],
    values: [f32; NNZ],
    d: [f32; N],
    work: [f32; N],
    reach: [u32; N],
    flags: [u32; N],
    counts: [u32; N],
}

impl<const N: usize, const NNZ: usize> LdlBuffers<N, NNZ> {
    pub(crate) fn new() -> Self {
        Self {
            rows: [0; NNZ],
            values: [0.0; NNZ],
            d: [0.0; N],
            work: [0.0; N],
            reach: [0; N],
            flags: [0; N],
            counts: [0; N],
        }
    }

    pub(crate) fn numeric(&mut self, nnz: usize) -> LdlNumeric<'_> {
        LdlNumeric {
            l_row_indices: &mut self.rows[..nnz],
            l_values: &mut self.values[..nnz],
            d: &mut self.d,
            work: &mut self.work,
            pattern: &mut self.reach,
            flag: &mut self.flags,
            column_counts: &mut self.counts,
        }
    }
}
