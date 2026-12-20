use crate::BilinearTerms;
use rkyv::{Archive, Deserialize, Serialize};

/// Sparse bilinear layer with disjoint input and output ranges.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct BilinearLayer {
    pub in_offset: u32,
    pub out_offset: u32,
    pub in_length: u16,
    pub out_length: u16,
    pub terms: BilinearTerms,
}
