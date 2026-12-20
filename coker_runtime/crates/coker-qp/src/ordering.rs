use crate::{CscError, CscPattern};

/// Failure while constructing a fill-reducing symmetric ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderingError {
    InvalidPattern,
    WorkspaceTooSmall,
    GraphWorkspaceExhausted,
    Csc(CscError),
}
impl From<CscError> for OrderingError {
    fn from(value: CscError) -> Self {
        Self::Csc(value)
    }
}

/// Computes a deterministic sparse approximate minimum-degree ordering.
///
/// `head` has `n` entries. `edge_to` and `edge_next` are a caller-owned arena
/// of directed adjacency links; each undirected edge requires two slots, and
/// fill edges are appended during elimination. `degree`, `marker`, and
/// `neighbors` each have `n` entries. All slices are reused and no allocation
/// occurs. The lowest vertex index breaks equal-degree ties.
pub fn amd_order(
    pattern: CscPattern<'_>,
    permutation: &mut [u32],
    inverse_permutation: &mut [u32],
    head: &mut [u32],
    edge_to: &mut [u32],
    edge_next: &mut [u32],
    degree: &mut [u32],
    marker: &mut [u32],
    neighbors: &mut [u32],
) -> Result<(), OrderingError> {
    pattern.validate()?;
    let n = pattern.columns();
    if pattern.rows() != n {
        return Err(OrderingError::InvalidPattern);
    }
    if permutation.len() != n
        || inverse_permutation.len() != n
        || head.len() != n
        || degree.len() != n
        || marker.len() != n
        || neighbors.len() != n
        || edge_to.len() != edge_next.len()
    {
        return Err(OrderingError::WorkspaceTooSmall);
    }
    head.fill(u32::MAX);
    degree.fill(0);
    marker.fill(0);
    let mut used = 0usize;
    for column in 0..n {
        for slot in pattern.column_range(column)? {
            let row = pattern.row_indices()[slot] as usize;
            if row >= n {
                return Err(OrderingError::InvalidPattern);
            }
            if row == column || contains(head, edge_to, edge_next, column, row) {
                continue;
            }
            add_edge(head, edge_to, edge_next, &mut used, column, row)?;
            add_edge(head, edge_to, edge_next, &mut used, row, column)?;
            degree[column] += 1;
            degree[row] += 1;
        }
    }
    for step in 0..n {
        let mut pivot = usize::MAX;
        let mut best = u32::MAX;
        for vertex in 0..n {
            if marker[vertex] != u32::MAX && degree[vertex] < best {
                best = degree[vertex];
                pivot = vertex;
            }
        }
        if pivot == usize::MAX {
            return Err(OrderingError::InvalidPattern);
        }
        permutation[step] = pivot as u32;
        inverse_permutation[pivot] = step as u32;
        let mut count = 0usize;
        let mut edge = head[pivot];
        while edge != u32::MAX {
            let target = edge_to[edge as usize] as usize;
            if marker[target] != u32::MAX {
                neighbors[count] = target as u32;
                count += 1;
            }
            edge = edge_next[edge as usize];
        }
        for i in 0..count {
            let target = neighbors[i] as usize;
            remove_edge(head, edge_to, edge_next, target, pivot);
            degree[target] = degree[target].saturating_sub(1);
        }
        marker[pivot] = u32::MAX;
        degree[pivot] = 0;
        for i in 0..count {
            let left = neighbors[i] as usize;
            for j in i + 1..count {
                let right = neighbors[j] as usize;
                if !contains(head, edge_to, edge_next, left, right) {
                    add_edge(head, edge_to, edge_next, &mut used, left, right)?;
                    add_edge(head, edge_to, edge_next, &mut used, right, left)?;
                    degree[left] += 1;
                    degree[right] += 1;
                }
            }
        }
    }
    Ok(())
}

fn contains(head: &[u32], to: &[u32], next: &[u32], from: usize, target: usize) -> bool {
    let mut edge = head[from];
    while edge != u32::MAX {
        if to[edge as usize] as usize == target {
            return true;
        }
        edge = next[edge as usize];
    }
    false
}
fn add_edge(
    head: &mut [u32],
    to: &mut [u32],
    next: &mut [u32],
    used: &mut usize,
    from: usize,
    target: usize,
) -> Result<(), OrderingError> {
    if *used >= to.len() {
        return Err(OrderingError::GraphWorkspaceExhausted);
    }
    let slot = *used;
    *used += 1;
    to[slot] = target as u32;
    next[slot] = head[from];
    head[from] = slot as u32;
    Ok(())
}
fn remove_edge(head: &mut [u32], to: &[u32], next: &mut [u32], from: usize, target: usize) {
    let mut edge = head[from];
    let mut previous = u32::MAX;
    while edge != u32::MAX {
        let following = next[edge as usize];
        if to[edge as usize] as usize == target {
            if previous == u32::MAX {
                head[from] = following;
            } else {
                next[previous as usize] = following;
            }
            return;
        }
        previous = edge;
        edge = following;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn orders_star_deterministically() {
        let pattern = CscPattern::new(4, 4, &[0, 1, 2, 3, 4], &[0, 0, 0, 0]);
        let mut p = [0; 4];
        let mut ip = [0; 4];
        let mut head = [0; 4];
        let mut to = [0; 32];
        let mut next = [0; 32];
        let mut degree = [0; 4];
        let mut marker = [0; 4];
        let mut neighbors = [0; 4];
        amd_order(
            pattern,
            &mut p,
            &mut ip,
            &mut head,
            &mut to,
            &mut next,
            &mut degree,
            &mut marker,
            &mut neighbors,
        )
        .unwrap();
        assert_eq!(p, [1, 2, 0, 3]);
        assert_eq!(ip, [2, 0, 1, 3]);
    }
}
