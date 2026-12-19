use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// One input supplied to an internal or QP call.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub enum EvaluateInputBinding {
    Workspace { offset: u32 },
    Constant { start: u32 },
}

/// One output written by an internal or QP call.
#[derive(Debug, Clone, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct EvaluateOutputBinding {
    pub destination_offset: u32,
}

/// Calls a private ordinary executable.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct EvaluateLayer {
    pub callee_function_id: u16,
    pub input_bindings: Vec<EvaluateInputBinding>,
    pub output_bindings: Vec<EvaluateOutputBinding>,
}
