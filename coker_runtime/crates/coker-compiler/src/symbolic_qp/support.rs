use super::invalid;
use crate::typed_dag::TypedDag;
use crate::CompileError;
pub(super) fn reachable_nodes(
    source: &TypedDag,
    cost: u32,
    residuals: &[u32],
) -> Result<Vec<bool>, CompileError> {
    let mut seen = vec![false; source.operations.len()];
    let mut stack = vec![cost];
    stack.extend(residuals.iter().copied());
    while let Some(node) = stack.pop() {
        let index = node as usize;
        if index >= source.operations.len() {
            return Err(invalid("source", "node index"));
        }
        if seen[index] {
            continue;
        }
        seen[index] = true;
        let start = source.operand_starts[index] as usize;
        let end = start + source.operand_counts[index] as usize;
        if end > source.operand_indices.len() {
            return Err(invalid("source", "operand range"));
        }
        stack.extend(source.operand_indices[start..end].iter().copied());
    }
    Ok(seen)
}
