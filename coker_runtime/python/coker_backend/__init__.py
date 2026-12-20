"""Coker's embedded Rust backend integration."""

from coker.backends.backend import register_backend

from .artifacts import ArtifactMetadata, CompiledArtifact, write_artifact
from .core import (
    BoundCokerModule,
    CokerArtifact,
    CokerArtifactFunction,
    CokerBackend,
    CokerLoweringOptions,
    WorkspaceRequirements,
)
from .qp_types import (
    InvalidInput,
    IterationLimit,
    NumericalFailure,
    PrimalInfeasible,
    QpSolveFailure,
    QpSolveStatus,
)

register_backend("coker", CokerBackend)
from .settings import CokerQpSettings

__all__ = [
    "ArtifactMetadata",
    "CompiledArtifact",
    "CokerArtifact",
    "BoundCokerModule",
    "CokerArtifactFunction",
    "CokerBackend",
    "CokerLoweringOptions",
    "CokerQpSettings",
    "InvalidInput",
    "IterationLimit",
    "NumericalFailure",
    "PrimalInfeasible",
    "QpSolveFailure",
    "QpSolveStatus",
    "WorkspaceRequirements",
    "write_artifact",
]
