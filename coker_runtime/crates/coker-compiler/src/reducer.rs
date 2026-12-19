//! Deterministic sparse bilinear reduction and conservative in-place residual selection.
use std::collections::BTreeMap;

/// Compiler tuning values for reduction and residual selection.
#[derive(Debug, Clone, Copy)]
pub struct LoweringPolicy {
    pub residual_max_terms_per_row: usize,
    pub residual_cycle_cost_limit: usize,
}
impl Default for LoweringPolicy {
    fn default() -> Self {
        Self {
            residual_max_terms_per_row: 1,
            residual_cycle_cost_limit: usize::MAX,
        }
    }
}
/// One sparse matrix coefficient, with row-major canonical ordering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseCoefficient {
    pub row: usize,
    pub column: usize,
    pub value: f64,
}
/// Canonical sparse matrix used by compile-time reducers.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMatrix {
    pub rows: usize,
    pub columns: usize,
    pub entries: Vec<SparseCoefficient>,
}
impl SparseMatrix {
    pub fn canonical(rows: usize, columns: usize, entries: &[SparseCoefficient]) -> Self {
        let mut m = BTreeMap::new();
        for e in entries
            .iter()
            .copied()
            .filter(|e| e.row < rows && e.column < columns && e.value != 0.0)
        {
            *m.entry((e.row, e.column)).or_insert(0.0) += e.value;
        }
        Self {
            rows,
            columns,
            entries: m
                .into_iter()
                .filter_map(|((row, column), value)| {
                    (value != 0.0).then_some(SparseCoefficient { row, column, value })
                })
                .collect(),
        }
    }
}
/// In-place residual map `S = I + R` and validated update order.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualCandidate {
    pub rows: usize,
    pub terms: Vec<SparseCoefficient>,
    pub update_order: Vec<usize>,
}
/// Rejects dense, cyclic, malformed, or out-of-range residual candidates.
pub fn analyze_residual(
    rows: usize,
    terms: &[SparseCoefficient],
    policy: LoweringPolicy,
) -> Option<ResidualCandidate> {
    if terms
        .iter()
        .any(|e| e.row >= rows || e.column >= rows || !e.value.is_finite())
    {
        return None;
    }
    let canonical = SparseMatrix::canonical(rows, rows, terms);
    let residual_terms: Vec<_> = canonical
        .entries
        .iter()
        .copied()
        .filter_map(|mut e| {
            if e.row == e.column {
                e.value -= 1.0;
            }
            (e.value != 0.0).then_some(e)
        })
        .collect();
    let mut degree = vec![0usize; rows];
    let mut edges = vec![Vec::new(); rows];
    let mut counts = vec![0usize; rows];
    for e in residual_terms.iter().copied() {
        if e.column != e.row {
            edges[e.row].push(e.column);
            degree[e.column] += 1;
        }
        counts[e.row] += 1;
    }
    if counts
        .iter()
        .any(|&n| n > policy.residual_max_terms_per_row)
    {
        return None;
    }
    let mut order = Vec::with_capacity(rows);
    let mut q = (0..rows).filter(|&i| degree[i] == 0).collect::<Vec<_>>();
    q.sort_unstable();
    while let Some(n) = q.pop() {
        order.push(n);
        for &to in &edges[n] {
            degree[to] -= 1;
            if degree[to] == 0 {
                q.push(to)
            }
        }
    }
    if order.len() != rows {
        return None;
    }
    Some(ResidualCandidate {
        rows,
        terms: residual_terms,
        update_order: order,
    })
}
/// Selects a residual only when its certificate and conservative cost policy win.
pub fn select_residual(
    overwrite_cost: usize,
    candidate: Option<ResidualCandidate>,
    policy: LoweringPolicy,
) -> Option<ResidualCandidate> {
    candidate.filter(|c| {
        c.terms.len().saturating_add(c.rows)
            <= overwrite_cost.saturating_add(policy.residual_cycle_cost_limit)
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn coefficient(row: usize, column: usize, value: f64) -> SparseCoefficient {
        SparseCoefficient { row, column, value }
    }

    #[test]
    fn direct_merges() {
        let m = SparseMatrix::canonical(1, 2, &[coefficient(0, 1, 1.0), coefficient(0, 1, 2.0)]);
        assert_eq!(m.entries[0].value, 3.0);
    }
    #[test]
    fn residual_one_point_zero_one() {
        let c = analyze_residual(1, &[coefficient(0, 0, 1.01)], LoweringPolicy::default()).unwrap();
        assert!((c.terms[0].value - 0.01).abs() < 1e-12);
    }
    #[test]
    fn residual_dependency_order_reads_before_write() {
        let c = analyze_residual(
            2,
            &[coefficient(0, 1, 0.5), coefficient(1, 1, 1.1)],
            LoweringPolicy::default(),
        )
        .unwrap();
        assert_eq!(c.update_order, vec![0, 1]);
    }
    #[test]
    fn residual_cycle_rejected() {
        let p = LoweringPolicy {
            residual_max_terms_per_row: 2,
            ..Default::default()
        };
        assert!(
            analyze_residual(2, &[coefficient(0, 1, 1.0), coefficient(1, 0, 1.0)], p).is_none()
        );
    }
}
