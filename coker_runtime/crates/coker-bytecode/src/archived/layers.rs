use super::*;
/// Archived accessor helpers for mapped plain programs.
impl ArchivedProgram {
    /// Returns the number of scalar workspace slots local to this program.
    pub fn local_scalar_slots(&self) -> u32 {
        self.local_scalar_slots.to_native()
    }

    /// Returns the archived flat input specification list.
    pub fn input_specs(&self) -> &[ArchivedInputSpec] {
        &self.input_specs
    }

    /// Returns the archived flat output specification list.
    pub fn output_specs(&self) -> &[ArchivedOutputSpec] {
        &self.output_specs
    }

    /// Returns the archived intermediate layer sequence.
    pub fn intermediate_layers(&self) -> &[ArchivedLayer] {
        &self.intermediate_layers
    }
}

/// Archived accessor helpers for direct-mapped CSC patterns.
impl ArchivedEmbeddedCscPattern {
    /// Returns the explicit number of CSC entries required by the QP ABI.
    pub fn nnz(&self) -> u32 {
        self.nnz.to_native()
    }
}
