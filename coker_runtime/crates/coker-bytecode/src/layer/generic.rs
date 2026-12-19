use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// Nonlinear operation layer with disjoint input and output ranges.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct GenericLayer {
    pub in_offset: u32,
    pub out_offset: u32,
    pub in_length: u16,
    pub out_length: u16,
    pub ops: Vec<RowOp>,
    /// Layer-local scalar literals referenced by tagged row operands.
    pub literals: Vec<f32>,
}

/// Scalar opcode stored in bytecode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[repr(u8)]
pub enum NonlinearOp {
    Identity,
    Sin,
    Cos,
    Tan,
    Exp,
    Sqrt,
    Log,
    Abs,
    Div,
    Pow,
    IntPow,
    Atan2,
    ArcSin,
    ArcCos,
    ArcTan,
}
impl NonlinearOp {
    /// Returns the input arity for generic nonlinear execution.
    pub const fn nonlinear_arity(self) -> u8 {
        match self {
            Self::Identity
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::ArcSin
            | Self::ArcCos
            | Self::ArcTan
            | Self::Exp
            | Self::Sqrt
            | Self::Log
            | Self::Abs => 1,
            Self::Div | Self::Pow | Self::IntPow | Self::Atan2 => 2,
        }
    }
}

/// One generic-layer output operation. The output coordinate is its row index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct RowOp {
    pub first: u16,
    pub second: u16,
    pub op: NonlinearOp,
}
