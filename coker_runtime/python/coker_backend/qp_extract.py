"""Thin host adapter for native Coker QP import and compilation."""

from __future__ import annotations

import coker_compiler

from coker.algebra.graph import Tracer
from coker.backends.optimisation import InputBinding, build_initial_guess
from coker.toolkits.codesign import SolverOptions

from .qp_types import CokerSolver
from .runtime import CokerSolverRuntime
from .settings import CokerQpSettings


def _input_bindings(tape, records):
    return [
        InputBinding(
            record["index"],
            tape.dim[record["index"]],
            record["start"],
            record["stop"],
        )
        for record in records
    ]


def build_optimisation_problem(
    backend,
    cost: Tracer,
    constraints: list[object],
    parameters: list[Tracer],
    outputs: list[Tracer],
    initial_conditions: dict[int, object],
    *,
    options: SolverOptions | None = None,
):
    if options is None:
        settings = CokerQpSettings()
    elif isinstance(options, CokerQpSettings):
        settings = options
    else:
        settings = CokerQpSettings(warm_start=options.warm_start)
    native_program = coker_compiler.import_qp(
        cost, constraints, parameters, outputs, settings=settings.to_native()
    )
    native_info = native_program.info()
    tape = cost.tape
    decision_bindings = _input_bindings(tape, native_info["decision_bindings"])
    parameter_bindings = _input_bindings(tape, native_info["parameter_bindings"])
    initial_guess = build_initial_guess(decision_bindings, initial_conditions)
    return CokerSolver(
        tape=tape,
        backend=backend,
        decision_bindings=decision_bindings,
        parameter_bindings=parameter_bindings,
        outputs=outputs,
        initial_guess=initial_guess,
        runtime_qp=CokerSolverRuntime(native_program.compile(), native_info["outputs"]),
        native_program=native_program,
        native_info=native_info,
    )
