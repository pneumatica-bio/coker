use super::SymbolicQpDeclaration;
use super::{invalid, SymbolicQpOutput};
use crate::typed_dag::TypedDag;
use crate::CompileError;
use coker_bytecode::EmbeddedCscPattern;
use std::collections::BTreeSet;

/// Rust-derived CSC structures and update-slice ordering for a symbolic QP.
#[derive(Debug, Clone, PartialEq)]
pub struct SymbolicQpLowering {
    /// Canonical upper-triangular P pattern.
    pub p_pattern: EmbeddedCscPattern,
    /// Canonical equality matrix pattern.
    pub e_pattern: EmbeddedCscPattern,
    /// Canonical upper-inequality matrix pattern.
    pub g_pattern: EmbeddedCscPattern,
    /// KKT pattern used by the LDL symbolic factorization.
    pub kkt_pattern: EmbeddedCscPattern,
    /// Output slices in fixed `P,E,G,q,d,h,r` order.
    pub outputs: [SymbolicQpOutput; 7],
    /// Mapping from P data positions into KKT data positions.
    pub p_to_kkt: Vec<u32>,
    /// Mapping from E data positions into KKT data positions.
    pub e_to_kkt: Vec<u32>,
    /// Mapping from G data positions into KKT data positions.
    pub g_to_kkt: Vec<u32>,
    /// KKT diagonal positions for rho updates.
    pub rho_to_kkt: Vec<u32>,
}

impl SymbolicQpDeclaration {
    /// Validates labels/dimensions and derives all CSC/KKT index tables in Rust.
    pub fn lower(&self, evaluator: &TypedDag) -> Result<SymbolicQpLowering, CompileError> {
        let outputs = required_outputs(&self.outputs)?;
        let mut end = 0_u32;
        for output in &outputs {
            if output.start < end || output.start.checked_add(output.length).is_none() {
                return Err(invalid(
                    "outputs",
                    "slices must be ordered and non-overlapping",
                ));
            }
            end = output.start + output.length;
            if !evaluator
                .outputs
                .iter()
                .any(|node| node.label == output.label)
            {
                return Err(invalid(
                    "outputs",
                    "label is not present in coefficient evaluator",
                ));
            }
        }
        if self.equality_count.checked_add(self.inequality_count) != Some(self.m) {
            return Err(invalid(
                "counts",
                "equality_count plus inequality_count must equal m",
            ));
        }
        let p = csc(self.n, self.n, &self.p_entries, true, "p_entries")?;
        let e = csc(
            self.equality_count,
            self.n,
            &self.e_entries,
            false,
            "e_entries",
        )?;
        let g = csc(
            self.inequality_count,
            self.n,
            &self.g_entries,
            false,
            "g_entries",
        )?;
        let expected = [
            p.nnz,
            e.nnz,
            g.nnz,
            self.n,
            self.equality_count,
            self.inequality_count,
            1,
        ];
        for (output, &length) in outputs.iter().zip(expected.iter()) {
            if output.length != length {
                return Err(invalid(
                    "outputs",
                    "slice length does not match QP dimensions/pattern",
                ));
            }
        }
        let (kkt, p_to_kkt, e_to_kkt, g_to_kkt, rho_to_kkt) = kkt_pattern(
            &p,
            &e,
            &g,
            self.n,
            self.equality_count,
            self.inequality_count,
        );
        Ok(SymbolicQpLowering {
            p_pattern: p,
            e_pattern: e,
            g_pattern: g,
            kkt_pattern: kkt,
            outputs,
            p_to_kkt,
            e_to_kkt,
            g_to_kkt,
            rho_to_kkt,
        })
    }
}

fn required_outputs(outputs: &[SymbolicQpOutput]) -> Result<[SymbolicQpOutput; 7], CompileError> {
    let labels = ["P", "E", "G", "q", "d", "h", "r"];
    let mut found: [Option<SymbolicQpOutput>; 7] = std::array::from_fn(|_| None);
    for output in outputs {
        let index = labels
            .iter()
            .position(|label| *label == output.label)
            .ok_or_else(|| invalid("outputs", "unknown output label"))?;
        if found[index].replace(output.clone()).is_some() {
            return Err(invalid("outputs", "duplicate output label"));
        }
    }
    found
        .map(|value| value.ok_or_else(|| invalid("outputs", "missing required output label")))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| invalid("outputs", "invalid output declaration"))
}

fn csc(
    nrows: u32,
    ncols: u32,
    entries: &[(u32, u32)],
    upper: bool,
    field: &'static str,
) -> Result<EmbeddedCscPattern, CompileError> {
    let mut set = BTreeSet::new();
    for &(row, col) in entries {
        if row >= nrows || col >= ncols || (upper && row > col) {
            return Err(invalid(
                field,
                "entry is outside dimensions or P is not upper triangular",
            ));
        }
        if !set.insert((row, col)) {
            return Err(invalid(field, "duplicate structural entry"));
        }
    }
    let mut indptr = vec![0_u32];
    let mut indices = Vec::with_capacity(set.len());
    for col in 0..ncols {
        indices.extend(set.iter().filter_map(|&(row, c)| (c == col).then_some(row)));
        indptr.push(indices.len() as u32);
    }
    Ok(EmbeddedCscPattern {
        nrows,
        ncols,
        nnz: indices.len() as u32,
        indptr,
        indices,
    })
}

fn kkt_pattern(
    p: &EmbeddedCscPattern,
    e: &EmbeddedCscPattern,
    g: &EmbeddedCscPattern,
    n: u32,
    equality_count: u32,
    inequality_count: u32,
) -> (EmbeddedCscPattern, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let constraint_count = equality_count + inequality_count;
    let mut cols: Vec<Vec<u32>> = (0..(n + constraint_count)).map(|_| Vec::new()).collect();
    for (col, target) in cols.iter_mut().enumerate().take(n as usize) {
        *target = p.indices[p.indptr[col] as usize..p.indptr[col + 1] as usize].to_vec();
    }
    for (matrix, row_offset) in [(e, 0), (g, equality_count)] {
        for col in 0..n as usize {
            for &row in
                &matrix.indices[matrix.indptr[col] as usize..matrix.indptr[col + 1] as usize]
            {
                cols[n as usize + row_offset as usize + row as usize].push(col as u32);
            }
        }
    }
    for row in 0..constraint_count {
        cols[n as usize + row as usize].push(n + row);
    }
    let mut indptr = vec![0_u32];
    let mut indices = Vec::new();
    for col in &mut cols {
        col.sort_unstable();
        col.dedup();
        indices.extend(col.iter().copied());
        indptr.push(indices.len() as u32);
    }
    let kkt = EmbeddedCscPattern {
        nrows: n + constraint_count,
        ncols: n + constraint_count,
        nnz: indices.len() as u32,
        indptr,
        indices,
    };
    let mut pmap = Vec::new();
    for (col, rows) in cols.iter().enumerate().take(n as usize) {
        let base = kkt.indptr[col];
        for &row in &p.indices[p.indptr[col] as usize..p.indptr[col + 1] as usize] {
            pmap.push(base + rows.binary_search(&row).unwrap() as u32);
        }
    }
    let mut emap = Vec::new();
    let mut gmap = Vec::new();
    for (matrix, row_offset, map) in [(e, 0, &mut emap), (g, equality_count, &mut gmap)] {
        for col in 0..n as usize {
            for &row in
                &matrix.indices[matrix.indptr[col] as usize..matrix.indptr[col + 1] as usize]
            {
                let kcol = n as usize + row_offset as usize + row as usize;
                map.push(
                    kkt.indptr[kcol] + cols[kcol].binary_search(&(col as u32)).unwrap() as u32,
                );
            }
        }
    }
    let rho = (0..constraint_count as usize)
        .map(|row| {
            let col = n as usize + row;
            kkt.indptr[col] + cols[col].binary_search(&(n + row as u32)).unwrap() as u32
        })
        .collect();
    (kkt, pmap, emap, gmap, rho)
}
