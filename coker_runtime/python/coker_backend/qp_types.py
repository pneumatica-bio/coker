"""Coker QP runtime-facing value types and solver adapter."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

from coker.algebra.graph import Tape, Tracer
from coker.backends.optimisation import InputBinding, normalise_runtime_args
from coker.toolkits.codesign.optimisation import SolveFailure, SolveInfo


class QpSolveStatus(str, Enum):
    """Typed terminal outcomes reported by Coker's direct QP solver."""

    SOLVED = "solved"
    PRIMAL_INFEASIBLE = "primal_infeasible"
    ITERATION_LIMIT = "iteration_limit"
    NUMERICAL_FAILURE = "numerical_failure"
    INVALID_INPUT = "invalid_input"

    @classmethod
    def from_native(cls, status: object) -> "QpSolveStatus":
        """Convert the stable native QP-outcome binding."""
        if isinstance(status, cls):
            return status
        return cls(status.name)


@dataclass(frozen=True, kw_only=True)
class CokerSolveInfo(SolveInfo):
    """Coker's immutable normalized outcome and native diagnostic payload."""

    qp_status: QpSolveStatus
    outcome: object
    native_info: object
    qps: list[object]
    output_valid: bool
    primal_residual: float
    dual_residual: float
    certificate: object | None


class QpSolveFailure(SolveFailure):
    """A typed failed outcome carrying the native report and all QP diagnostics."""

    def __init__(self, solve_info: object):
        self.qp_status = solve_info.qp_status
        self.outcome = solve_info.outcome
        self.native_info = solve_info.native_info
        self.qps = solve_info.qps
        self.output_valid = solve_info.output_valid
        self.certificate = solve_info.certificate
        super().__init__(
            f"QP solve failed: {self.qp_status.value}",
            solve_info,
        )


class PrimalInfeasible(QpSolveFailure):
    """The QP is infeasible, proved by a primal Farkas certificate."""


class IterationLimit(QpSolveFailure):
    """The QP did not converge before its iteration budget was exhausted."""


class NumericalFailure(QpSolveFailure):
    """Numerical instability prevented a reliable QP solution."""


class InvalidInput(QpSolveFailure):
    """The native QP solver rejected invalid numerical input."""


_FAILURE_TYPE_BY_STATUS = {
    QpSolveStatus.PRIMAL_INFEASIBLE: PrimalInfeasible,
    QpSolveStatus.ITERATION_LIMIT: IterationLimit,
    QpSolveStatus.NUMERICAL_FAILURE: NumericalFailure,
    QpSolveStatus.INVALID_INPUT: InvalidInput,
}


def qp_solve_failure(solve_info: object) -> QpSolveFailure:
    """Return the typed exception for a non-solved QP result."""
    return _FAILURE_TYPE_BY_STATUS[solve_info.qp_status](solve_info)


class CokerSolverRuntime(Protocol):
    output_layout: tuple[dict[str, object], ...]

    def solve(
        self,
        runtime_args: tuple[object, ...],
    ) -> tuple[np.ndarray, object]: ...

    def profile(self, runtime_args: tuple[object, ...]) -> object: ...

    def reset(self) -> None: ...

    def push_forward(
        self, *tangent_spaces: object
    ) -> tuple[np.ndarray, np.ndarray]: ...


class CokerSolver:
    """Solve a native QP and shape its ordered requested output values."""

    def __init__(
        self,
        *,
        tape: Tape,
        backend,
        decision_bindings: list[InputBinding],
        parameter_bindings: list[InputBinding],
        outputs: list[Tracer],
        initial_guess: np.ndarray,
        runtime_qp: CokerSolverRuntime,
        native_program,
        native_info: dict[str, object],
    ):
        self.tape = tape
        self.backend = backend
        self.decision_bindings = decision_bindings
        self.parameter_bindings = parameter_bindings
        self.outputs = outputs
        self.initial_guess = np.asarray(initial_guess, dtype=float)
        self.runtime_qp = runtime_qp
        self.native_program = native_program
        self.native_info = native_info
        self.last_solve_info = None

    def reset(self):
        """Clear the bound solver's native warm state and last solve report."""
        self.runtime_qp.reset()
        self.last_solve_info = None

    def __call__(self, *runtime_args):
        runtime_args_tuple = normalise_runtime_args(
            runtime_args, self.parameter_bindings
        )
        try:
            solution, solve_info = self.runtime_qp.solve(runtime_args_tuple)
        except QpSolveFailure as failure:
            self.last_solve_info = failure.solve_info
            raise
        self.last_solve_info = solve_info
        values = np.asarray(solution).reshape(-1)
        result = []
        for output in self.runtime_qp.output_layout:
            start = output["start"]
            block = values[start : start + output["length"]]
            shape = tuple(output["shape"])
            result.append(block.reshape(shape) if shape else float(block[0]))
        return result
