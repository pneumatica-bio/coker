use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// Copies selected workspace scalars into one disjoint contiguous output range.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct GatherLayer {
    pub source_offsets: Vec<u32>,
    pub destination_offset: u32,
}
