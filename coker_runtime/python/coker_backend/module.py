"""Host orchestration for Coker optimisation modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from coker.algebra.dimensions import Dimension
from coker.algebra.graph import Tracer
from coker.algebra.ops import Operator
from coker.backends.optimisation import InputBinding

from .qp_types import CokerSolver


@dataclass(frozen=True)
class QpCallMetadata:
    """Reusable native QP snapshot and host metadata for one traced call."""

    program: Any
    outputs: tuple[Tracer, ...]
    identity: int
    parameter_bindings: tuple[InputBinding, ...]


class QpModuleCallOp(Operator):
    """A traced call to a prebuilt fixed-shape QP module.

    One operation materializes all selected QP outputs contiguously.  The
    caller projects that aggregate into the public output tracers below.
    """

    def __init__(self, metadata: QpCallMetadata):
        self.metadata = metadata

    def __hash__(self) -> int:
        return hash((QpModuleCallOp, self.metadata.identity))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, QpModuleCallOp)
            and self.metadata.identity == other.metadata.identity
        )

    def compute_shape(self, *dims):
        expected = self.metadata.parameter_bindings
        if len(dims) != len(expected):
            raise ValueError(
                f"QP call expected {len(expected)} inputs, got {len(dims)}"
            )
        for index, (actual, binding) in enumerate(zip(dims, expected, strict=True)):
            if actual is None or actual.flat() != binding.dim.flat():
                got = "unknown" if actual is None else actual.flat()
                raise ValueError(
                    f"QP input {index} has {got} scalars, expected {binding.dim.flat()}"
                )
        total = sum(output.dim.flat() for output in self.metadata.outputs)
        return Dimension((total,))

def _traced_qp_call(module: "CokerModule", args: tuple[object, ...]):
    if any(not isinstance(arg, Tracer) for arg in args):
        raise TypeError("traced QP calls require every input to be a Tracer")
    tape = args[0]._active_tape()
    if any(arg._active_tape() is not tape for arg in args):
        raise ValueError("QP call inputs must belong to the active tape")
    metadata = module._qp_metadata

    aggregate = Tracer(tape, tape.append(QpModuleCallOp(metadata), *args))
    outputs = []
    offset = 0
    for output in metadata.outputs:
        width = output.dim.flat()
        if output.dim.is_scalar():
            outputs.append(aggregate[offset])
        else:
            outputs.append(
                np.reshape(aggregate[offset : offset + width], output.dim.dim)
            )
        offset += width
    return outputs
class CokerModule:
    """Expose a Coker solver as a numerical module in a composed function."""
    def __init__(self, solver: CokerSolver):
        self._solver = solver
        self.last_solve_info = None
        self._qp_metadata = QpCallMetadata(
            solver.native_program,
            tuple(solver.outputs),
            id(self),
            tuple(solver.parameter_bindings),
        )

    def __call__(self, *args):
        if any(isinstance(arg, Tracer) for arg in args):
            return _traced_qp_call(self, args)
        try:
            return self._solver(*args)
        finally:
            self.last_solve_info = self._solver.last_solve_info


