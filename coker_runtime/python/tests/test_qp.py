import json
from pathlib import Path
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from coker import VectorSpace
from coker_backend import (
    InvalidInput,
    IterationLimit,
    NumericalFailure,
    PrimalInfeasible,
    QpSolveStatus,
)
from coker_backend.core import CokerBackend
from coker.toolkits.codesign.optimisation import SolveInfo
from coker.toolkits.codesign.optimisation import bounded
from coker.toolkits.codesign import Minimise, ProblemBuilder
from coker_backend.settings import CokerQpSettings
from runtime_support import build_solver, qp_solver


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("termination_tolerance", 0.0, ValueError),
        ("max_iterations", 0, ValueError),
        ("pmm_enabled", 1, TypeError),
        ("warm_start", 1, TypeError),
    ],
)
def test_coker_qp_settings_rejects_invalid_native_values(field, value, error):
    with pytest.raises(error):
        CokerQpSettings(**{field: value}).to_native()


FOOTHOLD_DECISIONS = 4
FOOTHOLD_OBJECTIVE_ROWS = 4
FOOTHOLD_CONSTRAINT_ROWS = 24


def _timing_aware_foothold_fixture():
    """Load the first failing QP from the reported timing-aware scenario."""
    path = Path(__file__).with_name("fixtures") / "timing_aware_foothold_qp.json"
    streams = json.loads(path.read_text(encoding="utf-8"))["streams"]
    objective_values, target, constraint_values, lower, upper = (
        np.asarray(stream, dtype=float) for stream in streams
    )
    objective = np.diag(objective_values)
    constraints = constraint_values.reshape(
        FOOTHOLD_DECISIONS, FOOTHOLD_CONSTRAINT_ROWS
    ).T
    return objective, constraints, target, lower, upper


def _timing_aware_foothold_problem(settings, objective, constraints):
    """Compile the reported four-variable, 24-row foothold QP."""
    with ProblemBuilder(
        arguments=[
            VectorSpace("target", FOOTHOLD_OBJECTIVE_ROWS),
            VectorSpace("lower", FOOTHOLD_CONSTRAINT_ROWS),
            VectorSpace("upper", FOOTHOLD_CONSTRAINT_ROWS),
        ]
    ) as builder:
        target, lower, upper = builder.arguments
        decision = builder.new_variable(
            "decision",
            shape=(FOOTHOLD_DECISIONS,),
            initial_value=np.zeros(FOOTHOLD_DECISIONS),
        )
        builder.objective = Minimise(
            np.dot(objective @ decision - target, objective @ decision - target)
        )
        builder.constraints = [bounded(constraints @ decision, lower, upper)]
        builder.outputs = [decision]

    return build_solver(CokerBackend(), builder, options=settings)


def test_timing_aware_foothold_fixture_is_infeasible():
    """Distinguish the reported solver failure from a timing-policy rejection."""
    from scipy.optimize import linprog

    _, constraints, _, lower, upper = _timing_aware_foothold_fixture()
    finite = 1.0e19
    upper_rows = upper < finite
    lower_rows = lower > -finite
    result = linprog(
        np.zeros(FOOTHOLD_DECISIONS),
        A_ub=np.concatenate((constraints[upper_rows], -constraints[lower_rows])),
        b_ub=np.concatenate((upper[upper_rows], -lower[lower_rows])),
        bounds=[(None, None)] * FOOTHOLD_DECISIONS,
        method="highs",
    )
    assert result.status == 2  # HiGHS must prove infeasibility, not merely fail.


@pytest.mark.parametrize("warm_start", (True, False), ids=("warm-start", "cold-start"))
def test_compiled_timing_aware_foothold_qp_raises_primal_infeasible(warm_start):
    objective, constraints, target, lower, upper = _timing_aware_foothold_fixture()
    settings = CokerQpSettings(max_iterations=100_000, warm_start=warm_start)
    solver = _timing_aware_foothold_problem(settings, objective, constraints)

    with pytest.raises(PrimalInfeasible) as raised:
        solver(target, lower, upper)

    failure = raised.value
    info = failure.solve_info
    certificate = failure.certificate
    assert solver.last_solve_info is info
    assert info.qp_status is QpSolveStatus.PRIMAL_INFEASIBLE
    assert certificate is info.certificate
    assert certificate.valid
    assert certificate.multiplier_l1_norm > 0.0
    assert certificate.stationarity_residual <= certificate.stationarity_margin
    assert certificate.contradiction < -certificate.contradiction_margin
    assert certificate.minimum_inequality_multiplier >= -certificate.nonnegative_margin


def test_qp_preserves_structural_off_diagonal_hessian_entries(coker_backend):
    with ProblemBuilder(arguments=[VectorSpace("target", 2)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        cost = (x[0] + x[1]) ** 2 + (x[0] - target[0]) ** 2 + (x[1] - target[1]) ** 2
    solver = coker_backend.build_optimisation_problem(
        cost, [], builder.arguments, [cost, x], builder.initial_conditions
    )
    objective, solution = solver(np.array([3.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(solution, [2.0, -1.0], atol=2e-4)
    assert objective == pytest.approx(3.0, abs=3e-4)


@pytest.mark.parametrize("nonlinear_constraint", (False, True))
def test_qp_compiler_reports_context_for_nonquadratic_program(nonlinear_constraint):
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", initial_value=0.0)
        builder.objective = Minimise(x**2 if nonlinear_constraint else x**3)
        builder.constraints = [x**2 <= 1.0] if nonlinear_constraint else []
        builder.outputs = [x]
    context = "constraint" if nonlinear_constraint else "output cost source node"
    with pytest.raises(Exception, match=rf"{context} .*decision degree"):
        build_solver(CokerBackend(), builder)


@pytest.mark.parametrize("strided_float64", (False, True), ids=("float32", "strided-float64"))
def test_direct_qp_owns_outputs_across_solves_without_mutating_inputs(coker_backend, strided_float64):
    source = (
        np.arange(8, dtype=np.float64)[::2]
        if strided_float64 else np.array([3.0, -1.0], dtype=np.float32)
    )
    saved_source = source.copy()
    with ProblemBuilder(arguments=[VectorSpace("target", source.size)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=source.shape, initial_value=np.zeros(source.size))
        builder.objective = Minimise(np.dot(x - target, x - target))
        builder.outputs = [x]
    solver = build_solver(coker_backend, builder)
    cost, first = solver(source)
    assert cost == pytest.approx(0.0, abs=1e-4)
    assert first.dtype == np.float32
    np.testing.assert_allclose(first, saved_source, atol=1e-4, rtol=1e-5)
    first_snapshot = first.copy()
    next_source = -saved_source if strided_float64 else np.array([-2.0, 4.0], dtype=np.float32)
    _, second = solver(next_source)
    np.testing.assert_array_equal(first, first_snapshot)
    assert not np.shares_memory(first, second)
    assert not np.shares_memory(source, first)
    np.testing.assert_array_equal(source, saved_source)
    first[:] = -1.0
    np.testing.assert_array_equal(source, saved_source)


def test_compiles_constrained_symbolic_program_to_direct_qp():
    with ProblemBuilder(arguments=[VectorSpace("target", 2)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        builder.objective = Minimise(np.dot(x - target, x - target))
        builder.outputs = [x]
        builder.constraints = [x[0] >= 1.5]
    solver = build_solver(CokerBackend(), builder)

    objective, solution = solver(np.array([0.0, -1.0]))

    assert objective == pytest.approx(2.25, abs=1.0e-4)
    assert np.allclose(solution, np.array([1.5, -1.0]), atol=1.0e-4)


@pytest.mark.parametrize(
    ("status", "exception_type", "settings", "value", "infeasible"),
    [
        ("primal_infeasible", PrimalInfeasible, CokerQpSettings(), -2.0, True),
        ("iteration_limit", IterationLimit, CokerQpSettings(max_iterations=1), -2.0, False),
        (
            "numerical_failure",
            NumericalFailure,
            CokerQpSettings(ldl_pivot_tolerance=1e30, pmm_enabled=False),
            -2.0,
            False,
        ),
        ("invalid_input", InvalidInput, CokerQpSettings(), np.nan, False),
    ],
)
def test_qp_terminal_outcomes_raise_typed_exceptions(
    coker_backend, status, exception_type, settings, value, infeasible
):
    solver = qp_solver(coker_backend, settings=settings, infeasible=infeasible)
    with pytest.raises(exception_type) as raised:
        solver(np.array([value], dtype=np.float32))
    info = raised.value.solve_info
    assert solver.last_solve_info is info
    assert not info.success
    assert raised.value.qp_status.value == status
    assert info.qp_status.value == status
    assert info.return_status == status
    assert isinstance(info, SolveInfo)
    with pytest.raises(FrozenInstanceError):
        info.output_valid = True
    assert not info.output_valid


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        ("decision", (1.0,)),
        ("cost", (9.0,)),
        ("reordered", (1.0, 9.0)),
    ],
)
def test_selected_qp_outputs_preserve_order_with_native_solution(
    coker_backend, selected, expected
):
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", initial_value=0.0)
        objective = Minimise((x + 2.0) ** 2)
        builder.objective = objective
        builder.constraints = [x >= 1.0]
    selections = {
        "decision": [x],
        "cost": [objective.expression],
        "reordered": [x, objective.expression],
    }
    solver = coker_backend.build_optimisation_problem(
        objective.expression,
        builder.constraints,
        [],
        selections[selected],
        builder.initial_conditions,
    )
    outputs = solver()
    np.testing.assert_allclose(
        [float(np.asarray(value)) for value in outputs], expected, atol=2e-4
    )


def test_problem_builder_settings_control_real_iteration_outcome(coker_backend):
    with ProblemBuilder(
        arguments=[VectorSpace("target", 1)],
        solver_options=CokerQpSettings(max_iterations=1, warm_start=False),
    ) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(1,), initial_value=np.zeros(1))
        builder.objective = Minimise(np.dot(x - target, x - target))
        builder.constraints = [x >= np.ones(1)]
        builder.outputs = [x]
        program = builder.build("coker")
    with pytest.raises(IterationLimit) as raised:
        program(np.array([-2.0], dtype=np.float32))
    assert raised.value.solve_info.qp_status is QpSolveStatus.ITERATION_LIMIT
    assert not raised.value.solve_info.success
