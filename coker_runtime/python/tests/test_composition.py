import numpy as np
import pytest

import coker_compiler
import coker_runtime
from coker import FunctionSpace, Scalar, VectorSpace, function
from coker.toolkits.codesign import Minimise, ProblemBuilder
from coker_backend import CokerLoweringOptions
from coker_backend.module import CokerModule
from runtime_support import aligned_workspace, build_solver, ordinary_model


def _fixed_qp(backend, offset, symbolic=False):
    with ProblemBuilder(arguments=[VectorSpace("target", 1)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(1,), initial_value=np.zeros(1))
        residual = x - (target + offset)
        builder.objective = Minimise(np.dot(residual, residual))
        builder.outputs = [x]
        if symbolic:
            return builder.build("coker")
    return CokerModule(build_solver(backend, builder))


@pytest.mark.parametrize("symbolic", (False, True), ids=("modules", "mathematical-programs"))
def test_public_function_composes_two_fixed_shape_qps(coker_backend, symbolic):
    left = _fixed_qp(coker_backend, -1.0, symbolic)
    right = _fixed_qp(coker_backend, 2.0, symbolic)
    if symbolic:
        cost, solution = left(np.array([3.0], dtype=np.float32))
        assert cost == pytest.approx(0.0, abs=1e-4)
        np.testing.assert_allclose(solution, [2.0], atol=1e-4, rtol=1e-5)
        assert left.solve_info.success

    def compose(target):
        left_cost, left_solution = left(target)
        right_cost, right_solution = right(target)
        return [left_cost, left_solution, right_cost, right_solution]

    composed = function(arguments=[VectorSpace("target", 1)], implementation=compose, backend="coker")
    lowered = coker_backend.lower(composed)
    for target in (3.0, -1.0, 3.0):
        output = lowered(np.array([target], dtype=np.float32))
        for cost, solution, offset in ((output[0], output[1], -1.0), (output[2], output[3], 2.0)):
            assert cost == pytest.approx(0.0, abs=1e-4)
            np.testing.assert_allclose(solution, [target + offset], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("module_first", (False, True))
def test_mathematical_program_and_module_keep_distinct_output_views(coker_backend, module_first):
    program = _fixed_qp(coker_backend, 2.0, symbolic=True)
    # The Coker interop protocol exposes the module's private capture outputs,
    # while the mathematical program exposes only objective and requested outputs.
    module = program._optimisation_module
    views = (module, program) if module_first else (program, module)

    def compose(target):
        results = []
        for view in views:
            cost, *values = view(target)
            results.extend((cost, values[-1]))
        return results

    lowered = coker_backend.lower(
        function([VectorSpace("target", 1)], compose, backend="coker")
    )
    for target in (3.0, -1.0, 3.0):
        output = lowered(np.array([target], dtype=np.float32))
        for cost, solution in ((output[0], output[1]), (output[2], output[3])):
            assert cost == pytest.approx(0.0, abs=1e-4)
            np.testing.assert_allclose(solution, [target + 2.0], atol=1e-4)


def test_public_function_reaches_private_qp_through_ordinary_callee(coker_backend):
    qp = _fixed_qp(coker_backend, 2.0)
    target_space = VectorSpace("target", 1)
    private_space = FunctionSpace("private_qp_caller", [target_space], [VectorSpace("private_output", 1)])

    def private_caller(target):
        _, solution = qp(target)
        return solution

    private_function = function(arguments=[target_space], implementation=private_caller, backend="coker")
    public_function = function(arguments=[target_space, private_space],
                               implementation=lambda target, caller: caller(target), backend="coker")
    lowered = coker_backend.lower(public_function)
    for target in (3.0, -1.0, 3.0):
        output = lowered.execute([np.array([target], dtype=np.float32), private_function])
        np.testing.assert_allclose(output[0], [target + 2.0], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("profile", ("standard", "autodiff"))
def test_composed_qp_executes_with_exact_published_workspace(coker_backend, profile):
    qp = _fixed_qp(coker_backend, 2.0)

    compiled = function([VectorSpace("target", 1)], lambda target: qp(target), backend="coker")
    artifact = coker_backend.lower(compiled, CokerLoweringOptions(profile=profile)).export_artifact()
    runtime = coker_runtime.RuntimeModule(artifact.validated_artifact)
    requirements = artifact.workspace_requirements
    assert requirements.byte_length == runtime.workspace_byte_length()
    assert requirements.alignment == runtime.workspace_alignment()
    runtime = coker_runtime.RuntimeModule(artifact.validated_artifact, workspace=aligned_workspace(runtime.info()))
    for value in (3.0, -1.0):
        inputs = np.array([value], dtype=np.float32)
        if profile == "autodiff":
            primal, tangent = runtime.jvp(inputs, np.array([0.5], dtype=np.float32))
            np.testing.assert_allclose(tangent, [0.0, 0.5], atol=1e-3)
        else:
            primal = runtime.execute_arrays([inputs])
        np.testing.assert_allclose(primal, [0.0, value + 2.0], atol=1.0e-3)


def test_ordinary_callee_composes_native_tensor_derived_qp_outputs(coker_backend):
    with ProblemBuilder(arguments=[VectorSpace("target", 2)]) as builder:
        (target,) = builder.arguments
        x = builder.new_variable("x", shape=(2,), initial_value=np.zeros(2))
        error = x - (target + 2.0)
        cost = np.dot(error, error)
        derived = np.reshape(np.sin(x) + x * x, (1, 2))
    solver = coker_backend.build_optimisation_problem(
        cost, [], [target], [derived], builder.initial_conditions
    )
    qp = CokerModule(solver)
    target_space = VectorSpace("target", 2)
    output_space = VectorSpace("derived", (1, 2))
    private = function(
        [target_space], lambda target: qp(target)[0], backend="coker"
    )
    public = function(
        [target_space, FunctionSpace("caller", [target_space], [output_space])],
        lambda target, caller: caller(target),
        backend="coker",
    )
    dags, programs = coker_compiler.import_module(
        public, bound_functions={"caller": private}
    )
    artifact = coker_compiler.compile_module_composition(
        dags, programs, profile="autodiff", max_iter=1
    )
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    values = np.array([0.4, -0.2], dtype=np.float32)
    direction = np.array([0.5, -0.25], dtype=np.float32)
    solution = values + 2.0
    expected = np.sin(solution) + solution * solution
    derivative = np.cos(solution) + 2.0 * solution
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, expected, atol=2e-3)
    np.testing.assert_allclose(tangent, derivative * direction, atol=2e-3)
    np.testing.assert_allclose(runtime.retain_primal(values), expected, atol=2e-3)
    cotangent = np.array([2.0, -3.0], dtype=np.float32)
    np.testing.assert_allclose(
        runtime.vjp_cached_primal(cotangent), derivative * cotangent, atol=3e-3
    )
    lowered = coker_backend.lower(public)
    result = lowered.execute([values, private])
    assert result[0].shape == (1, 2)
    np.testing.assert_allclose(result[0], expected.reshape(1, 2), atol=2e-3)


def test_inspection_preserves_ordered_flat_public_segments(coker_backend):
    model = function(
        arguments=[Scalar("x"), VectorSpace("v", 2), Scalar("y")],
        implementation=lambda x, v, y: [v + y, x * y, y],
        backend="coker",
    )
    data = coker_backend.lower(model).export_artifact().bytes
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    info = runtime.info()
    assert info["inputs"] == [
        {"index": 0, "flat_offset": 0, "length": 1, "name": None},
        {"index": 1, "flat_offset": 1, "length": 2, "name": None},
        {"index": 2, "flat_offset": 3, "length": 1, "name": None},
    ]
    assert info["outputs"] == [
        {"index": 0, "flat_offset": 0, "length": 2, "name": None},
        {"index": 1, "flat_offset": 2, "length": 1, "name": None},
        {"index": 2, "flat_offset": 3, "length": 1, "name": None},
    ]
    assert tuple(runtime.input_lengths()) == (1, 2, 1)
    assert runtime.output_length() == 4
    assert info["capabilities"]["ordinary"]
    assert not info["capabilities"]["autodiff"]
    assert not info["persistent_qp_state"]
    output = np.empty(4, dtype=np.float32)
    runtime.execute_into(np.array([2.0, 3.0, 4.0, -1.0], dtype=np.float32), output)
    np.testing.assert_allclose(output, [2.0, 3.0, -2.0, -1.0])


@pytest.mark.parametrize("profile", ("standard", "autodiff"))
def test_real_ordinary_compiler_diagnostics_match_sources_and_selected_archive(
    coker_backend, profile
):
    model = ordinary_model()
    dags, programs = coker_compiler.import_module(model)
    assert not programs
    artifacts = (
        coker_compiler.compile_module_composition(dags, programs, profile=profile),
        coker_compiler.compile_function(model, profile=profile),
    )
    if profile == "standard":
        artifacts += (coker_compiler.compile_module(dags),)
    source_count = sum(dag.counts()[0] for dag in dags)
    for artifact in artifacts:
        data = artifact.to_bytes()
        runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
        inspected = runtime.info()
        diagnostics = artifact.info()["diagnostics"]
        assert inspected["profile"] == artifact.info()["profile"] == profile
        assert diagnostics["archive_bytes"] == len(data)
        assert diagnostics["dag_nodes"] == source_count
        assert diagnostics["workspace_span"] * 4 == inspected["workspace_bytes"]
        assert diagnostics["b_terms"] > 0
        assert diagnostics["qp_layers"] == diagnostics["qp_variables"] == 0
        assert diagnostics["extraction_source_nodes"] == 0
        np.testing.assert_allclose(
            runtime.execute_packed(np.array([2.0, -1.0], dtype=np.float32)),
            [10.0, -2.0],
        )
