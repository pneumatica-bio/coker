"""Analytic consumers of native QP import, compilation and execution."""

import numpy as np
import pytest

import coker_compiler
import coker_runtime
from coker import Scalar, VectorSpace, function
from coker.toolkits.codesign import ProblemBuilder
from coker.toolkits.codesign.optimisation import bounded
from coker_backend.module import CokerModule
from coker_backend.settings import CokerQpSettings
from runtime_support import module_runtime


def _runtime(program, profile="standard", settings=None):
    artifact = program.compile(profile=profile, settings=settings)
    return coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))


def _solved(runtime, values, expected, atol=5e-4):
    output, report = runtime.execute_packed_with_info(np.asarray(values, dtype=np.float32))
    assert report.output_valid
    assert report.outcome.name == "solved"
    assert report.qps and all(qp.output_valid for qp in report.qps)
    np.testing.assert_allclose(output, expected, atol=atol, rtol=1e-5)
    return report


@pytest.mark.parametrize(
    ("kind", "target", "solution"),
    [
        ("equality", -3.0, 2.0),
        ("lower", -3.0, 1.0),
        ("upper", 3.0, 1.0),
        ("strict_lower", -3.0, 1.0),
        ("two_sided", 3.0, 2.0),
        ("integer", 6.0, 7.0),
        ("integer_numpy", 6.0, 7.0),
        ("bounded_equality", -3.0, 2.0),
        ("unbounded", -3.0, -3.0),
    ],
)
def test_scalar_canonical_constraints_have_analytic_solutions(kind, target, solution):
    with ProblemBuilder(arguments=[Scalar("target")]) as builder:
        (parameter,) = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - parameter) ** 2
        constraints = {
            "equality": [x == 2.0],
            "lower": [x >= 1.0],
            "upper": [x <= 1.0],
            "strict_lower": [x > 1.0],
            "two_sided": [bounded(x, 1.0, 2.0)],
            "integer": [bounded(x, 7, 9)],
            "integer_numpy": [bounded(x, np.int64(7), np.int64(9))],
            "bounded_equality": [bounded(x, 2, 2)],
            "unbounded": [bounded(x, -np.inf, np.inf)],
        }[kind]
    program = coker_compiler.import_qp(cost, constraints, [parameter], [cost, x])
    _solved(_runtime(program), [target], [(solution - target) ** 2, solution], atol=2e-3)


@pytest.mark.parametrize("shape", [(2, 2), (2, 1, 2)])
@pytest.mark.parametrize("broadcast", [True, False])
def test_tensor_constraints_flatten_in_c_order_and_broadcast(shape, broadcast):
    target = np.array([-3.0, 3.0, -2.0, 4.0]).reshape(shape)
    lower = 0 if broadcast else np.array([0.0, 0.5, 1.0, 1.5]).reshape(shape)
    upper = np.array([1.0, 2.0, 3.0, 4.0]).reshape(shape)
    with ProblemBuilder(arguments=[VectorSpace("target", shape)]) as builder:
        (parameter,) = builder.arguments
        x = builder.new_variable("x", shape=shape, initial_value=np.zeros(shape))
        error = np.reshape(x - parameter, (4,))
        cost = np.dot(error, error)
    program = coker_compiler.import_qp(cost, [bounded(x, lower, upper)], [parameter], [x, cost])
    info = program.info()
    assert info["n"] == 4 and info["m"] == 8
    assert info["constraint_row_offsets"] == [0, 8]
    assert [(row["side"], row["row"]) for row in info["canonical_rows"]] == [
        *(('lower', row) for row in range(4)),
        *(('upper', row) for row in range(4)),
    ]
    expected = np.clip(target, lower, upper)
    _solved(_runtime(program), target.reshape(-1), [*expected.reshape(-1), np.sum((expected - target) ** 2)], atol=2e-3)


def test_mixed_literal_tensor_rows_keep_equality_and_side_provenance():
    with ProblemBuilder(arguments=[VectorSpace("target", (2, 2))]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2, 2), initial_value=np.zeros((2, 2)))
        error = np.reshape(x - target, (4,))
        cost = np.dot(error, error)
        lower = np.array([[1.0, -np.inf], [0.0, -np.inf]])
        upper = np.array([[1.0, 2.0], [np.inf, np.inf]])
    program = coker_compiler.import_qp(cost, [bounded(x, lower, upper)], [target], [x])
    assert [(row["side"], row["row"]) for row in program.info()["canonical_rows"]] == [
        ("equality", 0), ("lower", 2), ("upper", 1),
    ]
    _solved(_runtime(program), [-3.0, 3.0, -2.0, 4.0], [1.0, 2.0, 0.0, 4.0])


@pytest.mark.parametrize("same_node", [True, False])
def test_symbolic_equal_bounds_depend_on_identity_and_update_each_solve(same_node):
    with ProblemBuilder(arguments=[Scalar("bound")]) as builder:
        (bound,) = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = x * x
        upper = bound if same_node else bound + 0.0
    program = coker_compiler.import_qp(cost, [bounded(x, bound, upper)], [bound], [cost, x])
    sides = [row["side"] for row in program.info()["canonical_rows"]]
    assert sides == (["equality"] if same_node else ["lower", "upper"])
    # Coincident inequalities retain nonunique duals; qualify their f32
    # complementarity tolerance explicitly, without converting them to equality.
    settings = None if same_node else coker_compiler.QpSettings(termination_tolerance=1e-5)
    runtime = _runtime(program, settings=settings)
    for value in (2.0, -1.0, 3.0):
        _solved(runtime, [value], [value * value, value], atol=1e-3)


def test_symbolic_two_sided_bounds_change_with_runtime_parameters():
    with ProblemBuilder(arguments=[Scalar("centre"), Scalar("target")]) as builder:
        centre, target = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - target) ** 2
    program = coker_compiler.import_qp(cost, [bounded(x, centre - 1.0, centre + 2.0)], [target, centre], [x, cost])
    runtime = _runtime(program)
    for target_value, centre_value in [(-4.0, 2.0), (7.0, 1.0), (0.0, -1.0)]:
        solution = np.clip(target_value, centre_value - 1.0, centre_value + 2.0)
        _solved(runtime, [target_value, centre_value], [solution, (solution - target_value) ** 2], atol=2e-3)


def test_nonlinear_decision_independent_coefficients_and_reordered_parameter_abi():
    with ProblemBuilder(arguments=[Scalar("phase"), Scalar("target"), VectorSpace("unused", 2)]) as builder:
        phase, target, unused = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        weight = np.exp(phase) + 1.0
        centre = target + np.sin(phase)
        cost = weight * (x - centre) ** 2
        constraints = [bounded(x, np.sin(phase) - 1.0, np.exp(phase) + 1.0)]
    parameters = [unused, target, phase]
    program = coker_compiler.import_qp(cost, constraints, parameters, [x, cost])
    bindings = program.info()["parameter_bindings"]
    assert [binding["index"] for binding in bindings] == [value.index for value in parameters]
    assert [(binding["start"], binding["stop"]) for binding in bindings] == [(0, 2), (2, 3), (3, 4)]
    artifact = program.compile()
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    assert tuple(runtime.input_lengths()) == (2, 1, 1)
    qp = runtime.info()["qps"][0]
    identity = (qp["executable_id"], qp["layer_index"])
    assert qp["settings"]["warm_start"]
    retained = None
    previous_scales = None
    for phase_value, target_value in [(0.0, -3.0), (0.5, 4.0), (-0.5, 0.0)]:
        centre_value = target_value + np.sin(phase_value)
        solution = np.clip(centre_value, np.sin(phase_value) - 1.0, np.exp(phase_value) + 1.0)
        objective = (np.exp(phase_value) + 1.0) * (solution - centre_value) ** 2
        values = np.array([91.0, -27.0, target_value, phase_value], dtype=np.float32)
        phase_f32 = np.float32(phase_value)
        raw_bounds = np.array(
            [np.sin(phase_f32) - np.float32(1.0), np.exp(phase_f32) + np.float32(1.0)],
            dtype=np.float32,
        )
        scales = np.float32(1.0) / np.maximum(np.float32(1.0), np.abs(raw_bounds))
        output, report, entry = runtime._test_observe_qp_entry(*identity, values)
        assert report.output_valid and report.outcome.name == "solved"
        assert report.qps and all(row.output_valid for row in report.qps)
        np.testing.assert_allclose(output, [solution, objective], atol=2e-3, rtol=1e-5)
        entry_primal, entry_dual, actual_warm = entry
        assert actual_warm == (retained is not None)
        if retained is not None:
            np.testing.assert_array_equal(entry_primal, retained[0])
            expected_dual = np.asarray(retained[1], dtype=np.float32) * (previous_scales / scales)
            np.testing.assert_allclose(entry_dual, expected_dual, rtol=2e-6, atol=0.0)
        retained = runtime._test_qp_state(*identity)
        previous_scales = scales
    cold = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    cold_output, cold_report = cold.execute_packed_with_info(values)
    assert cold_report.output_valid and cold_report.outcome.name == "solved"
    np.testing.assert_allclose(cold_output, [solution, objective], atol=2e-3, rtol=1e-5)
    np.testing.assert_allclose(output, cold_output, atol=2e-3, rtol=1e-5)


def test_changed_bounds_rebase_both_inequality_duals_without_changing_equality_dual():
    with ProblemBuilder(arguments=[Scalar("lower"), Scalar("upper"), Scalar("target")]) as builder:
        lower, upper, target = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        cost = (x[0] - target) ** 2 + (x[1] - target) ** 2
    program = coker_compiler.import_qp(
        cost, [x[0] == 1.0, bounded(x[1], lower, upper)], [lower, upper, target], [x, cost]
    )
    runtime = _runtime(program)
    qp = runtime.info()["qps"][0]
    identity = (qp["executable_id"], qp["layer_index"])
    _solved(runtime, [-1.0, 2.0, -2.0], [1.0, -1.0, 10.0])
    retained_primal, retained_dual = runtime._test_qp_state(*identity)
    assert len(retained_dual) == 3 and abs(retained_dual[0]) > 1.0
    output, report, entry = runtime._test_observe_qp_entry(
        *identity, np.array([-2.0, 4.0, 5.0], dtype=np.float32)
    )
    assert report.output_valid and report.outcome.name == "solved"
    assert entry[2]
    np.testing.assert_array_equal(entry[0], retained_primal)
    expected_dual = np.asarray(retained_dual, dtype=np.float32) * [1.0, 2.0, 2.0]
    np.testing.assert_allclose(entry[1], expected_dual, rtol=2e-6, atol=0.0)
    assert entry[1][0] == retained_dual[0]
    np.testing.assert_allclose(output, [1.0, 4.0, 17.0], atol=2e-3, rtol=1e-5)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("source", ["matrix", "bound"])
@pytest.mark.parametrize("warm", [False, True])
def test_nonfinite_runtime_coefficients_preserve_invalid_input_and_invalidate_warm_state(
    bad_value, source, warm
):
    with ProblemBuilder(arguments=[Scalar("gain"), Scalar("upper")]) as builder:
        gain, upper = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - 2.0) ** 2
    program = coker_compiler.import_qp(cost, [gain * x <= upper], [gain, upper], [x, cost])
    runtime = _runtime(program)
    identity = runtime.info()["qps"][0]
    identity = (identity["executable_id"], identity["layer_index"])
    valid_values = np.array([1.0, 1.0], dtype=np.float32)
    if warm:
        _solved(runtime, valid_values, [1.0, 1.0])
    invalid_values = np.array(
        [bad_value, 1.0] if source == "matrix" else [1.0, bad_value], dtype=np.float32
    )
    _, report = runtime.execute_packed_with_info(invalid_values)
    assert not report.output_valid and report.outcome.name == "invalid_input"
    assert len(report.qps) == 1 and not report.qps[0].output_valid
    assert report.qps[0].iterations == 0
    output, report, entry = runtime._test_observe_qp_entry(*identity, valid_values)
    assert report.output_valid and report.outcome.name == "solved"
    assert not entry[2]
    np.testing.assert_allclose(output, [1.0, 1.0], atol=5e-4, rtol=1e-5)
    strict_output = np.full(2, 71.0, dtype=np.float32)
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(invalid_values, strict_output)
    assert raised.value.outcome.name == "invalid_input"
    np.testing.assert_array_equal(strict_output, [71.0, 71.0])


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(np.nan, 1.0), (0.0, np.nan), (np.inf, np.inf), (-np.inf, -np.inf), (2.0, 1.0), ([0.0, 1.0, 2.0], 3.0)],
)
def test_invalid_literal_bounds_rejected_with_constraint_context(lower, upper):
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        cost = np.dot(x, x)
    with pytest.raises(ValueError, match=r"constraint"):
        coker_compiler.import_qp(cost, [bounded(x, lower, upper)], [], [x])


@pytest.mark.parametrize("kind", ["nan_lower", "nan_upper", "wrong_lower_inf", "wrong_upper_inf"])
def test_invalid_comparison_bounds_are_not_omitted(kind):
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", initial_value=0.0)
        cost = x * x
        constraint = {
            "nan_lower": x >= np.nan,
            "nan_upper": x <= np.nan,
            "wrong_lower_inf": x >= np.inf,
            "wrong_upper_inf": x <= -np.inf,
        }[kind]
    with pytest.raises(ValueError, match=r"constraint"):
        coker_compiler.import_qp(cost, [constraint], [], [x])


@pytest.mark.parametrize("same_bound", [True, False])
def test_decision_dependent_explicit_bounds_rejected_before_cancellation(same_bound):
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", initial_value=0.0)
        cost = x * x
        upper = x if same_bound else x + 1.0
    with pytest.raises(ValueError, match=r"constraint.*(bound|decision)"):
        coker_compiler.import_qp(cost, [bounded(x, x, upper)], [], [x])


def test_unused_decision_coordinate_remains_in_regularized_native_solution():
    with ProblemBuilder(arguments=[Scalar("target"), VectorSpace("unused_parameter", 2)]) as builder:
        target, unused_parameter = builder.arguments
        x = builder.new_variable("active", initial_value=0.0)
        unused = builder.new_variable("unused_decision", initial_value=0.0)
        cost = (x - target) ** 2
    program = coker_compiler.import_qp(cost, [], [unused_parameter, target], [x, unused])
    info = program.info()
    assert info["n"] == 2
    assert [binding["index"] for binding in info["decision_bindings"]] == [x.index, unused.index]
    _solved(_runtime(program), [91.0, -27.0, 3.0], [3.0, 0.0])


FLOAT_SETTINGS = (
    "termination_tolerance", "pmm_delta", "pmm_rho", "pmm_delta_min", "pmm_rho_min", "ldl_pivot_tolerance",
)


@pytest.mark.parametrize("field", FLOAT_SETTINGS)
@pytest.mark.parametrize(
    ("value", "error"),
    [(value, TypeError) for value in (True, False, "0.1", None)]
    + [(value, ValueError) for value in (0.0, -1.0, np.nan, np.inf, -np.inf, 1e-50, 1e50)],
)
def test_native_settings_require_positive_real_representable_f32(field, value, error):
    with pytest.raises(error):
        coker_compiler.QpSettings(**{field: value})


@pytest.mark.parametrize("field", ["pmm_enabled", "warm_start"])
@pytest.mark.parametrize("value", [0, 1, 0.0, "true", None])
def test_native_settings_flags_require_actual_bool(field, value):
    with pytest.raises(TypeError):
        coker_compiler.QpSettings(**{field: value})


@pytest.mark.parametrize("value", [True, False, 1.0, "4000", None])
def test_native_settings_iteration_budget_requires_integer_not_bool(value):
    with pytest.raises(TypeError):
        coker_compiler.QpSettings(max_iterations=value)


@pytest.mark.parametrize("value", [0, -1, 2**32])
def test_native_settings_iteration_budget_has_positive_u32_range(value):
    with pytest.raises((ValueError, OverflowError)):
        coker_compiler.QpSettings(max_iterations=value)


@pytest.mark.parametrize("field", ["pmm_delta_min", "pmm_rho_min"])
def test_native_settings_minimum_cannot_exceed_initial_regularization(field):
    with pytest.raises(ValueError):
        coker_compiler.QpSettings(**{field: 1.0})


def test_native_settings_reject_unknown_keyword():
    with pytest.raises(TypeError):
        coker_compiler.QpSettings(unknown_setting=1)


def test_native_settings_reject_positional_arguments():
    with pytest.raises(TypeError):
        coker_compiler.QpSettings(1e-6)



SETTINGS_A = {
    "termination_tolerance": 2e-5,
    "max_iterations": 2345,
    "pmm_enabled": True,
    "pmm_delta": 3e-5,
    "pmm_rho": 0.15,
    "pmm_delta_min": 2e-7,
    "pmm_rho_min": 3e-7,
    "ldl_pivot_tolerance": 2e-10,
    "warm_start": True,
}
SETTINGS_B = {
    "termination_tolerance": 4e-5,
    "max_iterations": 3456,
    "pmm_enabled": False,
    "pmm_delta": 5e-8,
    "pmm_rho": 2.5e-7,
    "pmm_delta_min": 4e-8,
    "pmm_rho_min": 5e-8,
    "ldl_pivot_tolerance": 4e-10,
    "warm_start": False,
}


def _assert_settings(archived, declared):
    assert set(archived) == set(declared)
    for field, value in declared.items():
        assert type(archived[field]) is type(value)
        assert archived[field] == value


def _configured_solver(backend, settings):
    with ProblemBuilder(arguments=[Scalar("target")]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - target) ** 2
        constraints = [x >= 1.0]
    return backend.build_optimisation_problem(cost, constraints, [target], [cost, x], builder.initial_conditions, options=CokerQpSettings(**settings))


def test_all_nine_settings_survive_direct_override_and_distinct_composed_qps(coker_backend):
    left = _configured_solver(coker_backend, SETTINGS_A)
    right = _configured_solver(coker_backend, SETTINGS_B)
    for solver, declared in [(left, SETTINGS_A), (right, SETTINGS_B)]:
        runtime = _runtime(solver.native_program)
        _assert_settings(runtime.info()["qps"][0]["settings"], declared)
        _solved(runtime, [-2.0], [9.0, 1.0], atol=2e-3)
    overridden = _runtime(left.native_program, settings=CokerQpSettings(**SETTINGS_B).to_native())
    _assert_settings(overridden.info()["qps"][0]["settings"], SETTINGS_B)
    _solved(overridden, [-2.0], [9.0, 1.0], atol=2e-3)
    left_module, right_module = CokerModule(left), CokerModule(right)

    def controller(target):
        return [*left_module(target), *right_module(target), *left_module(target + 1.0)]

    model = function([Scalar("target")], controller, backend="coker")
    runtime = module_runtime(model, warm_start=False, max_iter=1)
    archived = runtime.info()["qps"]
    assert len(archived) == 2
    for declared in (SETTINGS_A, SETTINGS_B):
        matching = [entry for entry in archived if entry["settings"]["max_iterations"] == declared["max_iterations"]]
        assert len(matching) == 1
        _assert_settings(matching[0]["settings"], declared)
    report = _solved(runtime, [-2.0], [9.0, 1.0, 9.0, 1.0, 4.0, 1.0], atol=2e-3)
    assert len(report.qps) == 3
    assert (report.qps[0].executable_id, report.qps[0].layer_index) == (report.qps[2].executable_id, report.qps[2].layer_index)


@pytest.mark.parametrize("composed", [False, True])
def test_declared_iteration_budget_controls_real_outcome(coker_backend, composed):
    limited = dict(SETTINGS_A, max_iterations=1)
    solver = _configured_solver(coker_backend, limited)
    if composed:
        qp = CokerModule(solver)
        model = function([Scalar("target")], lambda target: qp(target), backend="coker")
        runtime = module_runtime(model, warm_start=False, max_iter=4000)
    else:
        runtime = _runtime(solver.native_program)
    _assert_settings(runtime.info()["qps"][0]["settings"], limited)
    values = np.array([-2.0], dtype=np.float32)
    _, report = runtime.execute_packed_with_info(values)
    assert report.outcome.name == "iteration_limit"
    assert not report.output_valid
    assert report.qps[0].iterations == 1
    output = np.full(2, 53.0, dtype=np.float32)
    runtime.reset()
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(values, output)
    assert raised.value.outcome.name == "iteration_limit"
    np.testing.assert_array_equal(output, [53.0, 53.0])


def _derived_solver(backend):
    inner = function([Scalar("value")], lambda value: value * value + value, backend="coker")
    outer = function([Scalar("value")], lambda value: inner(value) * inner(value), backend="coker")
    with ProblemBuilder(arguments=[VectorSpace("target", 2)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        error = x - target
        cost = np.dot(error, error)
        outputs = [x[1], cost, x, np.sin(x), np.reshape(x, (1, 2)), x[1], outer(x[1]), target + 3.0]
    solver = backend.build_optimisation_problem(cost, [x[0] == 1.0], [target], outputs, builder.initial_conditions)
    return solver, outputs


def _derived_analytic(values):
    first, second = values
    nested = (second * second + second) ** 2
    primal = np.array([second, (1.0 - first) ** 2, 1.0, second, np.sin(1.0), np.sin(second), 1.0, second, second, nested, first + 3.0, second + 3.0])
    jacobian = np.zeros((12, 2))
    jacobian[1, 0] = 2.0 * (first - 1.0)
    jacobian[10, 0] = 1.0
    jacobian[[0, 3, 7, 8, 11], 1] = 1.0
    jacobian[5, 1] = np.cos(second)
    jacobian[9, 1] = 2.0 * (second * second + second) * (2.0 * second + 1.0)
    return primal, jacobian


def _disable_python_replay(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("native QP requested outputs must not replay Python graph operations")

    monkeypatch.setattr("coker.backends.evaluator.evaluate_inner", reject)
    monkeypatch.setattr("coker.backends.evaluator.evaluate", reject)


def test_requested_outputs_preserve_order_duplicates_shapes_and_native_execution(coker_backend, monkeypatch):
    solver, outputs = _derived_solver(coker_backend)
    info = solver.native_program.info()
    assert [record["index"] for record in info["outputs"]] == [output.index for output in outputs]
    assert [tuple(record["shape"]) for record in info["outputs"]] == [(), (), (2,), (2,), (1, 2), (), (), (2,)]
    assert [record["start"] for record in info["outputs"]] == [0, 1, 2, 4, 6, 8, 9, 10]
    assert [record["length"] for record in info["outputs"]] == [1, 1, 2, 2, 2, 1, 1, 2]
    runtime = _runtime(solver.native_program)
    _disable_python_replay(monkeypatch)
    for values in [np.array([-2.0, 0.4], dtype=np.float32), np.array([3.0, -0.2], dtype=np.float32)]:
        expected, _ = _derived_analytic(values)
        actual = solver(values)
        assert [np.asarray(value).shape for value in actual] == [(), (), (2,), (2,), (1, 2), (), (), (2,)]
        np.testing.assert_allclose(np.concatenate([np.asarray(value).reshape(-1) for value in actual]), expected, atol=2e-3)
        _solved(runtime, values, expected, atol=2e-3)


@pytest.mark.parametrize("composed", [False, True])
def test_derived_requested_outputs_native_primal_jvp_vjp_are_analytic(coker_backend, monkeypatch, composed):
    solver, _ = _derived_solver(coker_backend)
    if composed:
        qp = CokerModule(solver)
        model = function([VectorSpace("target", 2)], lambda target: qp(target), backend="coker")
        runtime = module_runtime(model, profile="autodiff", max_iter=1)
    else:
        runtime = _runtime(solver.native_program, profile="autodiff")
    assert runtime.info()["profile"] == "autodiff"
    _disable_python_replay(monkeypatch)
    values = np.array([-2.0, 0.4], dtype=np.float32)
    direction = np.array([0.5, -0.25], dtype=np.float32)
    cotangent = np.linspace(-1.0, 2.0, 12, dtype=np.float32)
    expected, jacobian = _derived_analytic(values)
    primal, pushed = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, expected, atol=2e-3)
    np.testing.assert_allclose(pushed, jacobian @ direction, atol=2e-3)
    np.testing.assert_allclose(runtime.retain_primal(values), expected, atol=2e-3)
    np.testing.assert_allclose(runtime.vjp_cached_primal(cotangent), jacobian.T @ cotangent, atol=3e-3)
    cached_primal, cached_tangent = runtime.jvp_cached_primal(direction)
    np.testing.assert_allclose(cached_primal, expected, atol=2e-3)
    np.testing.assert_allclose(cached_tangent, jacobian @ direction, atol=2e-3)


@pytest.mark.parametrize("selection", ["constant", "parameter"])
@pytest.mark.parametrize("composed", [False, True])
def test_decision_independent_requested_outputs_do_not_prune_mandatory_solve(coker_backend, selection, composed):
    with ProblemBuilder(arguments=[Scalar("target")]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - target) ** 2
        output = cost.tape.insert_value(7.0) if selection == "constant" else target + 3.0
    solver = coker_backend.build_optimisation_problem(cost, [x >= 1.0, x <= 0.0], [target], [output], builder.initial_conditions)
    if composed:
        qp = CokerModule(solver)
        model = function([Scalar("target")], lambda target: qp(target), backend="coker")
        runtime = module_runtime(model)
    else:
        runtime = _runtime(solver.native_program)
    values = np.array([-2.0], dtype=np.float32)
    _, report = runtime.execute_packed_with_info(values)
    assert report.outcome.name == "primal_infeasible" and not report.output_valid
    assert len(report.qps) == 1
    runtime.reset()
    output_buffer = np.array([83.0], dtype=np.float32)
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(values, output_buffer)
    assert raised.value.outcome.name == "primal_infeasible"
    np.testing.assert_array_equal(output_buffer, [83.0])


@pytest.mark.parametrize("symbolic_scalar", [False, True])
def test_symbolic_tensor_equalities_flatten_and_broadcast(symbolic_scalar):
    bound_space = Scalar("bound") if symbolic_scalar else VectorSpace("bound", (2, 2))
    with ProblemBuilder(arguments=[bound_space]) as builder:
        (bound,) = builder.arguments
        x = builder.new_variable("x", shape=(2, 2), initial_value=np.zeros((2, 2)))
        flat = np.reshape(x, (4,))
        cost = np.dot(flat, flat)
    program = coker_compiler.import_qp(cost, [bounded(x, bound, bound)], [bound], [x, cost])
    assert [(row["side"], row["row"]) for row in program.info()["canonical_rows"]] == [
        ("equality", row) for row in range(4)
    ]
    runtime = _runtime(program)
    for values in ([2.0], [-1.0]) if symbolic_scalar else ([1.0, -2.0, 3.0, -4.0], [-1.0, 2.0, -3.0, 4.0]):
        expected = np.full(4, values[0]) if symbolic_scalar else np.array(values)
        _solved(runtime, values, [*expected, np.dot(expected, expected)], atol=2e-3)


def test_symbolic_tensor_bounds_broadcast_and_update_in_declared_parameter_order():
    centre = np.array([[-3.0, 4.0], [-2.0, 5.0]])
    with ProblemBuilder(arguments=[Scalar("lower"), VectorSpace("upper", (2, 2))]) as builder:
        lower, upper = builder.arguments
        x = builder.new_variable("x", shape=(2, 2), initial_value=np.zeros((2, 2)))
        error = np.reshape(x - centre, (4,))
        cost = np.dot(error, error)
    program = coker_compiler.import_qp(cost, [bounded(x, lower, upper)], [upper, lower], [x, cost])
    assert program.info()["m"] == 8
    runtime = _runtime(program)
    for lower_value, upper_values in [(1.0, [2.0, 3.0, 4.0, 6.0]), (-1.0, [0.0, 2.0, 3.0, 4.0])]:
        upper_array = np.array(upper_values).reshape(2, 2)
        expected = np.clip(centre, lower_value, upper_array)
        _solved(runtime, [*upper_values, lower_value], [*expected.reshape(-1), np.sum((expected - centre) ** 2)], atol=2e-3)


def test_native_iteration_budget_accepts_full_positive_u32_boundary():
    settings = coker_compiler.QpSettings(max_iterations=2**32 - 1)
    with ProblemBuilder() as builder:
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - 2.0) ** 2
    program = coker_compiler.import_qp(cost, [], [], [x], settings=settings)
    runtime = _runtime(program)
    assert runtime.info()["qps"][0]["settings"]["max_iterations"] == 2**32 - 1
    _solved(runtime, [], [2.0])


@pytest.mark.parametrize("infeasible", [False, True])
def test_standalone_empty_output_request_still_executes_native_qp(infeasible):
    with ProblemBuilder(arguments=[Scalar("target")]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", initial_value=0.0)
        cost = (x - target) ** 2
        constraints = [x >= 1.0]
        if infeasible:
            constraints.append(x <= 0.0)
    program = coker_compiler.import_qp(cost, constraints, [target], [])
    runtime = _runtime(program)
    values = np.array([-2.0], dtype=np.float32)
    output, report = runtime.execute_packed_with_info(values)
    assert output.size == 0 and len(report.qps) == 1
    assert report.output_valid == (not infeasible)
    assert report.outcome.name == ("primal_infeasible" if infeasible else "solved")
    runtime.reset()
    buffer = np.empty(0, dtype=np.float32)
    if infeasible:
        with pytest.raises(coker_runtime.ExecuteError) as raised:
            runtime.execute_into(values, buffer)
        assert raised.value.outcome.name == "primal_infeasible"
    else:
        runtime.execute_into(values, buffer)


@pytest.mark.parametrize(
    ("equality", "expected", "objective"),
    [(False, [1.5, 0.5], 4.5), (True, [0.8, 0.4], 3.2)],
)
def test_affine_comparisons_allow_decisions_on_both_sides(equality, expected, objective):
    with ProblemBuilder(arguments=[VectorSpace("target", 2)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        error = x - target
        cost = np.dot(error, error)
        constraint = x[0] == 2.0 * x[1] if equality else x[0] >= x[1] + 1.0
    program = coker_compiler.import_qp(cost, [constraint], [target], [x, cost])
    _solved(_runtime(program), [0.0, 2.0], [*expected, objective], atol=2e-3)
