use super::*;

impl ArchivedQpSolverPlan {
    pub fn ldl_plan(&self) -> &ArchivedQpLdlPlan {
        &self.ldl_plan
    }
    pub fn parameters(&self) -> &ArchivedEmbeddedQpSettings {
        &self.parameters
    }
    /// Number of equality rows in the canonical QP KKT system.
    pub fn equality_count(&self) -> u32 {
        self.equality_count.to_native()
    }
    /// Number of inequality rows in the canonical QP KKT system.
    pub fn inequality_count(&self) -> u32 {
        self.inequality_count.to_native()
    }
}

impl ArchivedQpLdlPlan {
    pub fn symbolic_l(&self) -> &ArchivedLdlSymbolicL {
        &self.symbolic_l
    }
    pub fn kkt_pattern(&self) -> &ArchivedEmbeddedCscPattern {
        &self.kkt_pattern
    }
}
impl ArchivedLdlSymbolicL {
    pub fn l_pattern(&self) -> &ArchivedEmbeddedCscPattern {
        &self.l_pattern
    }
    pub fn etree(&self) -> &ArchivedU32Vec {
        &self.etree
    }
}
