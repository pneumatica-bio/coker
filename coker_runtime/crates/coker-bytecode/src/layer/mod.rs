mod bilinear;
mod case;
mod evaluate;
mod gather;
mod generic;
mod qp;
mod residual_bilinear;

pub use bilinear::*;
pub use case::*;
pub use evaluate::*;
pub use gather::*;
pub use generic::*;
pub use qp::*;
pub use residual_bilinear::*;

use rkyv::{Archive, Deserialize, Serialize};

/// One ordered operation in an ordinary bytecode program.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub enum Layer {
    Bilinear(BilinearLayer),
    ResidualBilinear(ResidualBilinearLayer),
    Gather(GatherLayer),
    Generic(GenericLayer),
    Case(CaseLayer),
    Evaluate(EvaluateLayer),
    Qp(QpLayer),
}
