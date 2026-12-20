//! Allocation-free numeric assembly for the reduced QP KKT system.
//!
//! The maps in this module are archived during symbolic setup.  They contain
//! offsets into the caller-owned upper-CSC numeric buffer, so every update is a
//! linear pass over existing slices and performs no allocation.

/// Failure while applying an archived scatter map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReducedKktError {
    /// A source vector and its scatter map have different lengths.
    SourceMapLengthMismatch,
    /// A diagonal vector and its diagonal map have different lengths.
    DiagonalMapLengthMismatch,
    /// A target offset is outside the archived numeric buffer.
    TargetOutOfBounds,
    /// The diagonal map contains a duplicate target offset.
    DuplicateDiagonalTarget,
}

/// Maps each source CSC numeric entry to one slot in an archived KKT buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CscScatterMap<'a> {
    target_for_source: &'a [u32],
}

impl<'a> CscScatterMap<'a> {
    /// Creates a map. Each target is an index in the archived upper-CSC values.
    pub const fn new(target_for_source: &'a [u32]) -> Self {
        Self { target_for_source }
    }

    /// Returns the source-entry to archived-slot map.
    pub const fn targets(self) -> &'a [u32] {
        self.target_for_source
    }

    /// Checks that all targets address `numeric`.
    pub fn validate(self, numeric: &[f32]) -> Result<(), ReducedKktError> {
        for &target in self.target_for_source {
            if target as usize >= numeric.len() {
                return Err(ReducedKktError::TargetOutOfBounds);
            }
        }
        Ok(())
    }
}

/// Maps one diagonal value per row to an archived KKT numeric slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiagonalScatterMap<'a> {
    target_for_row: &'a [u32],
}

impl<'a> DiagonalScatterMap<'a> {
    /// Creates a diagonal map. A row may be omitted only by using a separate
    /// map; each supplied row has exactly one target slot.
    pub const fn new(target_for_row: &'a [u32]) -> Self {
        Self { target_for_row }
    }

    /// Returns the row-to-archived-slot map.
    pub const fn targets(self) -> &'a [u32] {
        self.target_for_row
    }

    /// Checks bounds and duplicate targets, which would otherwise double-write
    /// one diagonal entry and make updates dependent on iteration order.
    pub fn validate(self, numeric: &[f32]) -> Result<(), ReducedKktError> {
        for (i, &target) in self.target_for_row.iter().enumerate() {
            if target as usize >= numeric.len() {
                return Err(ReducedKktError::TargetOutOfBounds);
            }
            if self.target_for_row[..i].contains(&target) {
                return Err(ReducedKktError::DuplicateDiagonalTarget);
            }
        }
        Ok(())
    }
}

/// Adds source CSC values into archived slots, multiplying each by `scale`.
/// Existing values are preserved, allowing independent KKT blocks to be
/// scattered into one numeric buffer.
pub fn scatter_add(
    source: &[f32],
    map: CscScatterMap<'_>,
    numeric: &mut [f32],
    scale: f32,
) -> Result<(), ReducedKktError> {
    if source.len() != map.target_for_source.len() {
        return Err(ReducedKktError::SourceMapLengthMismatch);
    }
    map.validate(numeric)?;
    for (value, &target) in source.iter().zip(map.target_for_source) {
        numeric[target as usize] += scale * *value;
    }
    Ok(())
}

/// Assembles `P + rho I` into an empty archived numeric buffer.
pub fn assemble_primal(
    p: &[f32],
    p_map: CscScatterMap<'_>,
    primal_diagonal: DiagonalScatterMap<'_>,
    rho: f32,
    numeric: &mut [f32],
) -> Result<(), ReducedKktError> {
    numeric.fill(0.0);
    scatter_add(p, p_map, numeric, 1.0)?;
    add_diagonal(primal_diagonal, numeric, rho)
}

/// Assembles an equality block's diagonal as `-delta I` and scatters its A
/// entries into the archived upper KKT buffer.
pub fn assemble_equality(
    a: &[f32],
    a_map: CscScatterMap<'_>,
    equality_diagonal: DiagonalScatterMap<'_>,
    delta: f32,
    numeric: &mut [f32],
) -> Result<(), ReducedKktError> {
    scatter_add(a, a_map, numeric, 1.0)?;
    add_diagonal(equality_diagonal, numeric, -delta)
}

/// Assembles an inequality block's diagonal as `-(S/Z + delta I)` and
/// scatters its A entries into the archived upper KKT numeric buffer.
pub fn assemble_inequality(
    a: &[f32],
    a_map: CscScatterMap<'_>,
    s: &[f32],
    z: &[f32],
    inequality_diagonal: DiagonalScatterMap<'_>,
    delta: f32,
    numeric: &mut [f32],
) -> Result<(), ReducedKktError> {
    if s.len() != z.len() {
        return Err(ReducedKktError::DiagonalMapLengthMismatch);
    }
    scatter_add(a, a_map, numeric, 1.0)?;
    if inequality_diagonal.target_for_row.len() != s.len() {
        return Err(ReducedKktError::DiagonalMapLengthMismatch);
    }
    inequality_diagonal.validate(numeric)?;
    for ((&slack, &dual), &target) in s.iter().zip(z).zip(inequality_diagonal.target_for_row) {
        numeric[target as usize] = -(slack / dual + delta);
    }
    Ok(())
}

fn add_diagonal(
    map: DiagonalScatterMap<'_>,
    numeric: &mut [f32],
    value: f32,
) -> Result<(), ReducedKktError> {
    map.validate(numeric)?;
    for &target in map.target_for_row {
        numeric[target as usize] += value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_known_blocks_and_scatter_slots() {
        let mut values = [0.0; 7];
        assemble_primal(
            &[2.0, 3.0, 4.0],
            CscScatterMap::new(&[0, 2, 3]),
            DiagonalScatterMap::new(&[0, 3]),
            0.5,
            &mut values,
        )
        .unwrap();
        assert_eq!(values, [2.5, 0.0, 3.0, 4.5, 0.0, 0.0, 0.0]);
        assemble_equality(
            &[7.0, 8.0],
            CscScatterMap::new(&[1, 4]),
            DiagonalScatterMap::new(&[5]),
            0.25,
            &mut values,
        )
        .unwrap();
        assert_eq!(values, [2.5, 7.0, 3.0, 4.5, 8.0, -0.25, 0.0]);
        assemble_inequality(
            &[9.0],
            CscScatterMap::new(&[6]),
            &[2.0],
            &[4.0],
            DiagonalScatterMap::new(&[2]),
            0.1,
            &mut values,
        )
        .unwrap();
        assert_eq!(values, [2.5, 7.0, -0.6, 4.5, 8.0, -0.25, 9.0]);
    }

    #[test]
    fn rejects_bad_maps() {
        let mut values = [0.0; 1];
        assert_eq!(
            scatter_add(&[1.0], CscScatterMap::new(&[1]), &mut values, 1.0),
            Err(ReducedKktError::TargetOutOfBounds)
        );
        assert_eq!(
            assemble_primal(
                &[1.0],
                CscScatterMap::new(&[0]),
                DiagonalScatterMap::new(&[]),
                1.0,
                &mut values
            ),
            Ok(())
        );
    }
}
