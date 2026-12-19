use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// Comparison used by a case row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[repr(u8)]
pub enum CaseOp {
    Equal,
    LessThan,
    LessEqual,
}

/// One embedded comparison and branch selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct CaseRow {
    pub comparison: CaseOp,
    pub left: u16,
    pub right: u16,
    pub then_value: u16,
    pub else_value: u16,
}

/// Ternary layer with embedded comparisons and a disjoint output range.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct CaseLayer {
    pub in_offset: u32,
    pub out_offset: u32,
    pub in_length: u16,
    pub out_length: u16,
    pub rows: Vec<CaseRow>,
}
