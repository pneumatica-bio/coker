use crate::BilinearTerms;
use rkyv::{Archive, Deserialize, Serialize};

/// Sparse bilinear layer that updates one vector in compiler-certified order.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct ResidualBilinearLayer {
    pub inout_offset: u32,
    pub inout_length: u16,
    pub terms: BilinearTerms,
}
