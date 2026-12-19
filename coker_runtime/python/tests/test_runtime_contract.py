"""Runtime acceptance through compiled Coker graphs and the public native facade.

The two ``_test_*`` runtime probes and malformed-artifact builder require the
native test-support features; they inspect semantic state, never arena offsets.
"""

import gc
import weakref
from functools import cache

import numpy as np
import pytest

import coker_compiler
import coker_runtime
from coker import FunctionSpace, Scalar, VectorSpace, function
from coker_backend import CokerLoweringOptions
from coker_backend.module import CokerModule
from coker_backend.settings import CokerQpSettings
from runtime_support import (
    aligned_workspace as _aligned_workspace,
    module_runtime,
    qp_solver as _qp_solver,
    invalid_buffers,
    ordinary_model,
)


@cache
def _ordinary_artifact(backend, profile="standard"):
    model = ordinary_model()
    return backend.lower(
        model, CokerLoweringOptions(profile=profile)
    ).export_artifact()



@cache
def _qp_artifact(backend, **kwargs):
    return _qp_solver(backend, **kwargs).runtime_qp.program


@cache
def _nested_artifact(backend):
    x_space = Scalar("x")
    callee = function(
        arguments=[x_space], implementation=lambda x: x * x + x, backend="coker"
    )
    callee_space = FunctionSpace("callee", [x_space], [Scalar("y")])
    public = function(
        arguments=[x_space, callee_space],
        implementation=lambda x, call: call(x) * call(x),
        backend="coker",
    )
    lowered = backend.lower(public, CokerLoweringOptions(profile="autodiff"))
    lowered.execute([2.0, callee])
    return lowered.export_artifact().bytes


def _composed_qp_import(backend):
    qp = CokerModule(_qp_solver(backend, mixed_duals=True))
    model = function(
        [VectorSpace("target", 1)], lambda target: qp(target), backend="coker"
    )
    return coker_compiler.import_module(model)


@cache
def _composed_qp_artifact(backend, profile="autodiff"):
    dags, programs = _composed_qp_import(backend)
    return coker_compiler.compile_module_composition(
        dags, programs, profile=profile, max_iter=4000
    )


def _assert_cached_rejected(runtime, width, outputs):
    for call, width in ((runtime.jvp_cached_primal, width), (runtime.vjp_cached_primal, outputs)):
        with pytest.raises(coker_runtime.ExecuteError) as raised:
            call(np.ones(width, dtype=np.float32))
        assert raised.value.kind == "retained_primal_unavailable"


@pytest.mark.parametrize("profile", ("standard", "autodiff"))
def test_inspection_and_exact_bound_caller_output(coker_backend, profile):
    artifact = _ordinary_artifact(coker_backend, profile)
    inspected = coker_runtime.RuntimeModule(artifact.validated_artifact).info()
    assert inspected["workspace_bytes"] == artifact.workspace_requirements.byte_length
    assert inspected["workspace_alignment"] == artifact.workspace_requirements.alignment
    assert inspected["inputs"] == [{"index": 0, "flat_offset": 0, "length": 2, "name": None}]
    assert inspected["outputs"] == [{"index": 0, "flat_offset": 0, "length": 2, "name": None}]
    assert inspected["profile"] == profile
    workspace = _aligned_workspace(inspected)
    runtime = coker_runtime.RuntimeModule(artifact.validated_artifact, workspace=workspace)
    assert runtime.info() == inspected
    owner = np.full(6, -123.0, dtype=np.float32)
    output = owner[2:4]
    for values in ([2.0, -1.0], [-2.0, 0.5], [2.0, -1.0]):
        inputs = np.asarray(values, dtype=np.float32)
        saved_input = inputs.copy()
        runtime.execute_into(inputs, output)
        assert np.any(workspace != 0xA5)
        np.testing.assert_allclose(output, inputs**3 + inputs, rtol=1e-6)
        np.testing.assert_array_equal(inputs, saved_input)
        np.testing.assert_array_equal(owner[[0, 1, 4, 5]], [-123.0] * 4)
        np.testing.assert_allclose(runtime.execute_packed(inputs), output)
        np.testing.assert_allclose(runtime.execute_arrays([inputs]), output)
        packed, packed_info = runtime.execute_packed_with_info(inputs)
        arrays, arrays_info = runtime.execute_arrays_with_info([inputs])
        np.testing.assert_allclose(packed, output)
        np.testing.assert_allclose(arrays, output)
        assert packed_info.output_valid and arrays_info.output_valid
        assert list(packed_info.qps) == list(arrays_info.qps) == []


@pytest.mark.parametrize("bad_bytes", (b"", b"C", bytes(range(128)), b"not bytecode" * 20))
def test_arbitrary_bytes_rejected_before_binding(bad_bytes):
    loaded = coker_runtime.load_artifact(bad_bytes)
    assert loaded.to_bytes() == bad_bytes
    with pytest.raises(coker_runtime.LoadError) as raised:
        coker_runtime.validate_artifact(loaded)
    assert raised.value.kind in ("truncated_header", "unsupported_format")


@pytest.mark.parametrize("extension", (coker_runtime, coker_compiler))
def test_loading_is_separate_from_validation_in_both_extensions(extension):
    loaded = extension.load_artifact(b"invalid archive")
    with pytest.raises(ValueError):
        extension.validate_artifact(loaded)
    with pytest.raises(ValueError):
        loaded.to_bytes()


def test_binding_requires_proof_and_pins_an_immutable_snapshot(coker_backend):
    source = bytearray(_ordinary_artifact(coker_backend).bytes)
    expected = bytes(source)
    loaded = coker_runtime.load_artifact(source)
    with pytest.raises(TypeError):
        coker_runtime.RuntimeModule(source)
    with pytest.raises(TypeError):
        coker_runtime.RuntimeModule(loaded)
    source[:] = bytes(len(source))
    validated = coker_runtime.validate_artifact(loaded)
    assert validated.to_bytes() == expected
    with pytest.raises(TypeError):
        coker_runtime.ValidatedArtifact()
    first = coker_runtime.RuntimeModule(validated)
    second = coker_runtime.RuntimeModule(validated)
    del source, loaded, validated
    gc.collect()
    values = np.array([2.0, -1.0], dtype=np.float32)
    for module in (first, second):
        np.testing.assert_array_equal(module.execute_packed(values), [10.0, -2.0])


def test_compiler_external_validation_owns_source_and_rejects_runtime_type_confusion(coker_backend):
    source = bytearray(_ordinary_artifact(coker_backend).bytes)
    loaded = coker_compiler.load_artifact(source)
    source[:] = bytes(len(source))
    compiled = coker_compiler.validate_artifact(loaded)
    np.testing.assert_array_equal(compiled.execute([[2.0, -1.0]]), [10.0, -2.0])
    # The extensions do not assume a shared PyO3 class identity.
    with pytest.raises(TypeError):
        coker_runtime.RuntimeModule(compiled)


@pytest.mark.parametrize("profile", ("standard", "autodiff"))
def test_truncated_real_artifacts_rejected(coker_backend, profile):
    data = _ordinary_artifact(coker_backend, profile).bytes
    for length in (0, 1, len(data) // 2, len(data) - 1):
        loaded = coker_runtime.load_artifact(data[:length])
        with pytest.raises(coker_runtime.LoadError):
            coker_runtime.validate_artifact(loaded)


@pytest.mark.parametrize(
    ("kind", "expected_kind"),
    [
        ("truncated", "truncated_header"),
        ("magic", "unsupported_format"),
        ("header", "header"),
        ("version", "unsupported_version"),
        ("archive", "archive_structure"),
        ("range", "ordinary"),
        ("autodiff_primal", "autodiff_layout"),
        ("autodiff_primal_length", "autodiff_layout"),
        ("autodiff_tangent", "autodiff_layout"),
        ("autodiff_tape", "autodiff_layout"),
        ("autodiff_tape_offset", "autodiff_layout"),
        ("autodiff_alignment", "autodiff_layout"),
        ("autodiff_region_alignment", "autodiff_layout"),
        ("autodiff_bounds", "autodiff_layout"),
        ("autodiff_overlap", "autodiff_layout"),
    ],
)
def test_real_corrupted_artifacts_have_typed_load_errors(coker_backend, kind, expected_kind):
    profile = "autodiff" if kind.startswith("autodiff_") else "standard"
    data = _ordinary_artifact(coker_backend, profile).bytes
    malformed = coker_compiler._test_invalid_artifact(data, kind)
    loaded = coker_runtime.load_artifact(malformed)
    with pytest.raises(coker_runtime.LoadError) as raised:
        coker_runtime.validate_artifact(loaded)
    assert raised.value.kind == expected_kind
    if kind == "version":
        assert raised.value.expected is not None
        assert raised.value.actual != raised.value.expected


@pytest.mark.parametrize("problem", ("short", "rank", "dtype", "readonly", "strided", "misaligned"))
def test_invalid_workspaces_rejected_before_native_borrow(coker_backend, problem):
    artifact = _ordinary_artifact(coker_backend)
    info = coker_runtime.RuntimeModule(artifact.validated_artifact).info()
    workspace = _aligned_workspace(info)
    if problem == "short":
        workspace = workspace[:-1]
    elif problem == "rank":
        workspace = workspace.reshape(1, -1)
    elif problem == "dtype":
        workspace = np.empty(info["workspace_bytes"], dtype=np.float32)
    elif problem == "readonly":
        workspace.flags.writeable = False
    elif problem == "strided":
        workspace = np.empty(info["workspace_bytes"] * 2, dtype=np.uint8)[::2]
    else:
        owner = np.empty(info["workspace_bytes"] + info["workspace_alignment"], dtype=np.uint8)
        offset = (-owner.ctypes.data) % info["workspace_alignment"] + 1
        workspace = owner[offset : offset + info["workspace_bytes"]]
    with pytest.raises(coker_runtime.BindError) as raised:
        coker_runtime.RuntimeModule(artifact.validated_artifact, workspace=workspace)
    assert raised.value.kind.startswith("workspace_")
    if problem == "short":
        assert raised.value.expected == info["workspace_bytes"]
        assert raised.value.actual == info["workspace_bytes"] - 1


@pytest.mark.parametrize("which", ("input", "output"))
@pytest.mark.parametrize("problem", ("short", "long", "rank", "dtype", "strided", "misaligned"))
def test_invalid_execution_buffers_preserve_caller_output(coker_backend, which, problem):
    runtime = coker_runtime.RuntimeModule(_ordinary_artifact(coker_backend).validated_artifact)
    inputs = np.array([2.0, -1.0], dtype=np.float32)
    output = np.full(2, 91.0, dtype=np.float32)
    invalid = inputs.copy() if which == "input" else output
    if problem == "short":
        invalid = invalid[:1]
    elif problem == "long":
        invalid = np.zeros(3, dtype=np.float32)
    elif problem == "rank":
        invalid = invalid.reshape(1, 2)
    elif problem == "dtype":
        invalid = invalid.astype(np.float64)
    elif problem == "strided":
        invalid = np.zeros(4, dtype=np.float32)[::2]
    else:
        storage = np.zeros(9, dtype=np.uint8)
        invalid = np.ndarray((2,), dtype=np.float32, buffer=storage, offset=1)
    if which == "input":
        inputs = invalid
    else:
        output = invalid
    saved = output.copy()
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(inputs, output)
    assert raised.value.kind.startswith(which + "_")
    if problem in ("short", "long"):
        assert raised.value.expected == 2
        assert raised.value.actual == (1 if problem == "short" else 3)
    np.testing.assert_array_equal(output, saved)


def test_readonly_output_rejected_but_readonly_input_accepted(coker_backend):
    runtime = coker_runtime.RuntimeModule(_ordinary_artifact(coker_backend).validated_artifact)
    inputs = np.array([2.0, -1.0], dtype=np.float32)
    inputs.flags.writeable = False
    output = np.zeros(2, dtype=np.float32)
    runtime.execute_into(inputs, output)
    np.testing.assert_allclose(output, [10.0, -2.0])
    output.flags.writeable = False
    saved_output = output.copy()
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(np.array([3.0, 4.0], dtype=np.float32), output)
    assert raised.value.kind == "output_readonly"
    np.testing.assert_array_equal(output, saved_output)


@pytest.mark.parametrize("overlap", ("input_output", "input_workspace", "output_workspace"))
def test_overlapping_buffers_rejected_without_writes(coker_backend, overlap):
    data = _ordinary_artifact(coker_backend).bytes
    info = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data))).info()
    workspace = _aligned_workspace(info)
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=workspace)
    inputs = np.array([2.0, -1.0], dtype=np.float32)
    output = np.full(2, 91.0, dtype=np.float32)
    if overlap == "input_output":
        owner = np.array([2.0, -1.0, 91.0], dtype=np.float32)
        inputs, output = owner[:2], owner[1:]
    elif overlap == "input_workspace":
        inputs = workspace[:8].view(np.float32)
    else:
        output = workspace[:8].view(np.float32)
    before_input, before_output, before_workspace = inputs.copy(), output.copy(), workspace.copy()
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(inputs, output)
    assert raised.value.kind == "buffer_overlap"
    np.testing.assert_array_equal(inputs, before_input)
    np.testing.assert_array_equal(output, before_output)
    np.testing.assert_array_equal(workspace, before_workspace)


def test_bound_workspace_owner_is_pinned_until_runtime_destruction(coker_backend):
    data = _ordinary_artifact(coker_backend).bytes
    workspace = _aligned_workspace(coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data))).info())
    owner_reference = weakref.ref(workspace.base)
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=workspace)
    del workspace
    gc.collect()
    assert owner_reference() is not None
    np.testing.assert_allclose(runtime.execute_packed(np.array([2.0, -1.0], dtype=np.float32)), [10.0, -2.0])
    with pytest.raises(ValueError):
        owner_reference().resize(owner_reference().size + 1024)
    del runtime
    gc.collect()
    assert owner_reference() is None


@pytest.mark.parametrize(
    ("settings", "target", "infeasible", "status"),
    [
        (CokerQpSettings(), -2.0, False, "solved"),
        (CokerQpSettings(), -2.0, True, "primal_infeasible"),
        (CokerQpSettings(max_iterations=1), -2.0, False, "iteration_limit"),
        (CokerQpSettings(ldl_pivot_tolerance=1e30, pmm_enabled=False), -2.0, False, "numerical_failure"),
        (CokerQpSettings(), np.nan, False, "invalid_input"),
    ],
)
def test_real_qp_outcomes_and_output_usability(coker_backend, settings, target, infeasible, status):
    data = _qp_artifact(coker_backend, settings=settings, infeasible=infeasible)
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    values = np.array([target], dtype=np.float32)
    diagnostic_output, info = runtime.execute_packed_with_info(values)
    assert isinstance(info, coker_runtime.QpExecutionInfo)
    assert info.outcome.name == status
    assert info.output_valid == (status == "solved")
    assert len(info.qps) == 1
    qp = info.qps[0]
    assert qp.outcome.name == status
    assert qp.output_valid == info.output_valid
    assert qp.iterations >= 0
    archived_settings = _archived_qp(runtime, qp)["settings"]
    assert qp.iterations <= archived_settings["max_iterations"]
    assert qp.primal_residual >= 0.0 and qp.dual_residual >= 0.0
    assert qp.executable_id >= 0 and qp.layer_index >= 0
    output = np.full(2, 73.0, dtype=np.float32)
    if status == "solved":
        runtime.execute_into(values, output)
        np.testing.assert_allclose(output, [9.0, 1.0], atol=2e-4)
        np.testing.assert_allclose(diagnostic_output, output, atol=2e-4)
    else:
        runtime.reset()
        with pytest.raises(coker_runtime.ExecuteError) as raised:
            runtime.execute_into(values, output)
        assert raised.value.kind == "qp_outcome"
        assert raised.value.outcome.name == status
        np.testing.assert_array_equal(output, [73.0, 73.0])
    if status == "primal_infeasible":
        certificate = qp.certificate
        assert certificate.valid
        assert certificate.multiplier_l1_norm > 0.0
        assert certificate.stationarity_residual <= certificate.stationarity_margin
        assert certificate.contradiction < -certificate.contradiction_margin
        assert certificate.minimum_inequality_multiplier >= -certificate.nonnegative_margin


def test_first_failed_qp_not_masked_by_later_solved_qp(coker_backend):
    failed = CokerModule(_qp_solver(coker_backend, infeasible=True))
    solved = CokerModule(_qp_solver(coker_backend))

    def controller(target):
        failed_cost, failed_x = failed(target)
        solved_cost, solved_x = solved(target)
        return [failed_cost, failed_x, solved_cost, solved_x]

    model = function(arguments=[VectorSpace("target", 1)], implementation=controller, backend="coker")
    runtime = module_runtime(model, max_iter=4000)
    values = np.array([-2.0], dtype=np.float32)
    _, info = runtime.execute_arrays_with_info([values])
    assert not info.output_valid
    assert info.outcome.name == "primal_infeasible"
    assert [qp.outcome.name for qp in info.qps] == ["primal_infeasible", "solved"]
    assert [qp.output_valid for qp in info.qps] == [False, True]
    assert len({(qp.executable_id, qp.layer_index) for qp in info.qps}) == 2
    assert info.qps[0].certificate.valid
    runtime.reset()
    output = np.full(4, 31.0, dtype=np.float32)
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.execute_into(values, output)
    assert raised.value.outcome.name == "primal_infeasible"
    np.testing.assert_array_equal(output, [31.0] * 4)


def test_ordinary_cached_derivatives_are_analytic_and_have_explicit_lifetime(coker_backend):
    data = _ordinary_artifact(coker_backend, "autodiff").bytes
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    values = np.array([2.0, -1.0], dtype=np.float32)
    tangent = np.array([0.5, 2.0], dtype=np.float32)
    cotangent = np.array([2.0, -3.0], dtype=np.float32)
    _assert_cached_rejected(runtime, 2, 2)
    np.testing.assert_allclose(runtime.retain_primal(values), [10.0, -2.0])
    cached_primal, cached_tangent = runtime.jvp_cached_primal(tangent)
    np.testing.assert_allclose(cached_primal, [10.0, -2.0])
    np.testing.assert_allclose(cached_tangent, [6.5, 8.0])
    np.testing.assert_allclose(runtime.vjp_cached_primal(cotangent), [26.0, -12.0])
    np.testing.assert_allclose(runtime.jvp_cached_primal(tangent)[1], [6.5, 8.0])
    runtime.reset()
    _assert_cached_rejected(runtime, 2, 2)
    runtime.retain_primal(values)
    runtime.execute_packed(values)
    _assert_cached_rejected(runtime, 2, 2)
    runtime.retain_primal(values)
    with pytest.raises(coker_runtime.ExecuteError):
        runtime.execute_into(values[:1], np.zeros(2, dtype=np.float32))
    _assert_cached_rejected(runtime, 2, 2)
    runtime.retain_primal(values)
    runtime.jvp(np.array([-2.0, 0.5], dtype=np.float32), tangent)
    _assert_cached_rejected(runtime, 2, 2)
    runtime.retain_primal(np.array([-2.0, 0.5], dtype=np.float32))
    np.testing.assert_allclose(runtime.jvp_cached_primal(tangent)[1], [6.5, 3.5])


def test_nested_ordinary_jvp_and_cached_vjp(coker_backend):
    data = _nested_artifact(coker_backend)
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    values = np.array([2.0], dtype=np.float32)
    primal, tangent = runtime.jvp(values, np.array([0.5], dtype=np.float32))
    np.testing.assert_allclose(primal, [36.0])
    np.testing.assert_allclose(tangent, [30.0])
    _assert_cached_rejected(runtime, 1, 1)
    runtime.retain_primal(values)
    np.testing.assert_allclose(runtime.jvp_cached_primal(np.array([0.5], dtype=np.float32))[1], [30.0])
    np.testing.assert_allclose(runtime.vjp_cached_primal(np.array([2.0], dtype=np.float32)), [120.0])
    runtime.reset()
    _assert_cached_rejected(runtime, 1, 1)


def test_standard_profile_rejects_all_derivative_surfaces(coker_backend):
    runtime = coker_runtime.RuntimeModule(_ordinary_artifact(coker_backend).validated_artifact)
    values = np.array([2.0, -1.0], dtype=np.float32)
    calls = (
        lambda: runtime.jvp(values, values),
        lambda: runtime.retain_primal(values),
        lambda: runtime.jvp_cached_primal(values),
        lambda: runtime.vjp_cached_primal(values),
    )
    for call in calls:
        with pytest.raises(coker_runtime.ExecuteError) as raised:
            call()
        assert raised.value.kind == "standard_artifact"


def test_failed_derivative_invalidates_retained_primal(coker_backend):
    model = function(
        arguments=[Scalar("x")], implementation=lambda x: np.sqrt(x), backend="coker"
    )
    data = coker_backend.lower(
        model, CokerLoweringOptions(profile="autodiff")
    ).export_artifact().bytes
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    values = np.array([4.0], dtype=np.float32)
    runtime.retain_primal(values)
    np.testing.assert_allclose(
        runtime.jvp_cached_primal(np.array([2.0], dtype=np.float32))[1], [0.5]
    )
    with pytest.raises(coker_runtime.ExecuteError) as raised:
        runtime.jvp(np.array([-1.0], dtype=np.float32), np.array([1.0], dtype=np.float32))
    assert raised.value.kind == "autodiff_domain"
    _assert_cached_rejected(runtime, 1, 1)


def test_qp_cost_decision_jvp_vjp_and_cached_lifecycle(coker_backend):
    compiled = _composed_qp_artifact(coker_backend)
    data = compiled.to_bytes()
    workspace = _aligned_workspace(compiled.info())
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=workspace)
    values = np.array([-2.0], dtype=np.float32)
    tangent = np.array([0.5], dtype=np.float32)
    _assert_cached_rejected(runtime, 1, 3)
    primal, pushed = runtime.jvp(values, tangent)
    np.testing.assert_allclose(primal, [25.0, 1.0, 2.0], atol=2e-3)
    np.testing.assert_allclose(pushed, [-7.0, 0.0, 0.0], atol=2e-3)
    np.testing.assert_allclose(runtime.retain_primal(values), primal, atol=2e-3)
    cached_primal, cached_tangent = runtime.jvp_cached_primal(tangent)
    np.testing.assert_allclose(cached_primal, primal, atol=2e-3)
    np.testing.assert_allclose(cached_tangent, pushed, atol=2e-3)
    np.testing.assert_allclose(
        runtime.vjp_cached_primal(np.array([2.0, 3.0, -4.0], dtype=np.float32)),
        [-28.0], atol=2e-3,
    )
    runtime.reset()
    _assert_cached_rejected(runtime, 1, 3)
    runtime.retain_primal(values)
    runtime.execute_arrays([values])
    _assert_cached_rejected(runtime, 1, 3)
    runtime.retain_primal(values)
    with pytest.raises(coker_runtime.ExecuteError):
        runtime.retain_primal(np.array([np.nan], dtype=np.float32))
    _assert_cached_rejected(runtime, 1, 3)
    runtime.reset()
    runtime.retain_primal(np.array([-1.0], dtype=np.float32))
    np.testing.assert_allclose(runtime.jvp_cached_primal(tangent)[1], [-5.0, 0.0, 0.0], atol=2e-3)


@pytest.mark.parametrize("surface", (
    coker_runtime.RuntimeModule.execute_packed,
    coker_runtime.RuntimeModule.execute_arrays,
    coker_runtime.RuntimeModule.execute_packed_with_info,
    coker_runtime.RuntimeModule.execute_arrays_with_info,
))
def test_allocating_surfaces_keep_native_input_validation(coker_backend, surface):
    runtime = coker_runtime.RuntimeModule(_ordinary_artifact(coker_backend).validated_artifact)
    arrays = surface in (coker_runtime.RuntimeModule.execute_arrays,
                         coker_runtime.RuntimeModule.execute_arrays_with_info)
    for invalid in invalid_buffers(np.zeros(2, dtype=np.float32)):
        with pytest.raises(coker_runtime.ExecuteError):
            surface(runtime, [invalid] if arrays else invalid)
    if arrays:
        for argument in ([], [np.zeros(2, dtype=np.float32)] * 2):
            with pytest.raises(coker_runtime.ExecuteError) as raised:
                surface(runtime, argument)
            assert raised.value.kind == "input_count"
            assert raised.value.expected == 1
            assert raised.value.actual == len(argument)


@pytest.mark.parametrize("surface", (
    lambda runtime, values, invalid: runtime.jvp(values, invalid),
    lambda runtime, values, invalid: runtime.retain_primal(invalid),
    lambda runtime, values, invalid: runtime.jvp_cached_primal(invalid),
    lambda runtime, values, invalid: runtime.vjp_cached_primal(invalid),
))
def test_derivative_surfaces_reject_invalid_native_buffers(coker_backend, surface):
    data = _ordinary_artifact(coker_backend, "autodiff").bytes
    values = np.array([2.0, -1.0], dtype=np.float32)
    for invalid in invalid_buffers(values):
        runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
        runtime.retain_primal(values)
        with pytest.raises(coker_runtime.ExecuteError):
            surface(runtime, values, invalid)


def test_array_jvp_rejects_wrong_tangent_count_and_width(coker_backend):
    runtime = coker_runtime.RuntimeModule(_ordinary_artifact(coker_backend, "autodiff").validated_artifact)
    values = np.array([2.0, -1.0], dtype=np.float32)
    for tangents in ([], [values, values], [values[:1]]):
        with pytest.raises(coker_runtime.ExecuteError):
            runtime.jvp([values], tangents)


def _archived_qp(runtime, qp):
    return next(
        entry for entry in runtime.info()["qps"]
        if (entry["executable_id"], entry["layer_index"])
        == (qp.executable_id, qp.layer_index)
    )


def _qp_state(runtime, qp):
    primal, dual = runtime._test_qp_state(qp.executable_id, qp.layer_index)
    return np.asarray(primal, dtype=np.float32), np.asarray(dual, dtype=np.float32)


def _observed_qp_execute(runtime, qp, target):
    output, info, entry = runtime._test_observe_qp_entry(
        qp.executable_id, qp.layer_index, np.array([target], dtype=np.float32)
    )
    primal, dual, warm_enabled = entry
    assert info.output_valid
    np.testing.assert_allclose(
        output, [(1.0 - target) ** 2 + (2.0 - target) ** 2, 1.0, 2.0],
        atol=3e-4,
    )
    return info, (np.asarray(primal), np.asarray(dual), warm_enabled)


def test_retained_primal_and_both_duals_are_consumed_at_real_solve_entry(coker_backend):
    # Exercise retention with a convergent f32 tolerance, not iteration exhaustion.
    data = _qp_artifact(
        coker_backend, mixed_duals=True,
        settings=CokerQpSettings(termination_tolerance=1e-5),
    )
    workspace = _aligned_workspace(coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data))).info())
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=workspace)
    _, info = runtime.execute_packed_with_info(np.array([-2.0], dtype=np.float32))
    assert info.output_valid
    qp = info.qps[0]
    assert _archived_qp(runtime, qp)["settings"]["warm_start"]
    primal, dual = _qp_state(runtime, qp)
    np.testing.assert_allclose(primal, [1.0, 2.0], atol=2e-4)
    assert dual.size == 2
    assert np.all(np.abs(dual) > 1.0)
    for target in (-1.0, -3.0, -2.0):
        _, entry = _observed_qp_execute(runtime, qp, target)
        np.testing.assert_array_equal(entry[0], primal)
        np.testing.assert_array_equal(entry[1], dual)
        assert entry[2]
        next_primal, next_dual = _qp_state(runtime, qp)
        assert not np.array_equal(next_dual, dual)
        primal, dual = next_primal, next_dual


def test_reset_restores_fresh_cold_state_without_touching_another_instance(coker_backend):
    data = _qp_artifact(
        coker_backend, mixed_duals=True,
        settings=CokerQpSettings(termination_tolerance=1e-5),
    )
    info = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data))).info()
    first_workspace = _aligned_workspace(info)
    second_workspace = _aligned_workspace(info)
    first = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=first_workspace)
    second = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)), workspace=second_workspace)
    _, first_info = first.execute_packed_with_info(np.array([-2.0], dtype=np.float32))
    _, second_info = second.execute_packed_with_info(np.array([-4.0], dtype=np.float32))
    assert first_info.output_valid and second_info.output_valid
    qp = first_info.qps[0]
    second_qp = second_info.qps[0]
    first_state = _qp_state(first, qp)
    second_state = _qp_state(second, second_qp)
    assert not np.array_equal(first_state[1], second_state[1])
    second_bytes = second_workspace.copy()
    first.reset()
    cold = _qp_state(first, qp)
    fresh = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    fresh_cold = _qp_state(fresh, qp)
    for actual, expected in zip(cold, fresh_cold, strict=True):
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, np.zeros_like(actual))
    for actual, expected in zip(_qp_state(second, second_qp), second_state, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(second_workspace, second_bytes)
    first_report, first_entry = _observed_qp_execute(first, qp, -2.0)
    fresh_report, fresh_entry = _observed_qp_execute(fresh, qp, -2.0)
    assert not first_entry[2] and not fresh_entry[2]
    for actual, expected in zip(first_entry[:2], fresh_entry[:2], strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert first_report.qps[0].iterations == fresh_report.qps[0].iterations
    assert first_report.qps[0].primal_residual == fresh_report.qps[0].primal_residual
    assert first_report.qps[0].dual_residual == fresh_report.qps[0].dual_residual
    _, second_entry = _observed_qp_execute(second, second_qp, -3.0)
    np.testing.assert_array_equal(second_entry[0], second_state[0])
    np.testing.assert_array_equal(second_entry[1], second_state[1])
    assert second_entry[2]


def test_disabled_warm_start_uses_cold_numerical_entry_after_each_solve(coker_backend):
    data = _qp_artifact(
        coker_backend, mixed_duals=True, settings=CokerQpSettings(warm_start=False)
    )
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    _, info = runtime.execute_packed_with_info(np.array([-2.0], dtype=np.float32))
    qp = info.qps[0]
    assert not _archived_qp(runtime, qp)["settings"]["warm_start"]
    for target in (-1.0, -3.0, -2.0):
        retained = _qp_state(runtime, qp)
        assert np.any(retained[0] != 0.0) and np.any(retained[1] != 0.0)
        _, entry = _observed_qp_execute(runtime, qp, target)
        assert not entry[2]
        np.testing.assert_array_equal(entry[0], np.zeros_like(entry[0]))
        # This is the solver's cold dual initialization, not its final dual.
        cold_runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
        _, cold_entry = _observed_qp_execute(cold_runtime, qp, target)
        np.testing.assert_array_equal(entry[1], cold_entry[1])


@pytest.mark.parametrize("artifact, expected_kind, kinds", (
    ("nested", "ordinary", ("call", "call_cycle")),
    ("composed", "autodiff_layout", (
        "autodiff_qp_scratch", "autodiff_qp_overlap", "autodiff_qp_identity",
        "autodiff_qp_active_tolerance", "autodiff_qp_pivot_tolerance",
        "autodiff_qp_bounds", "autodiff_qp_overflow", "autodiff_qp_executable",
        "autodiff_qp_index", "autodiff_qp_missing", "autodiff_qp_plan_count",
        "autodiff_qp_duplicate",
    )),
    ("qp", "qp_plan", (
        "qp_plan", "qp_plan_version", "qp_permutation", "qp_kkt_slot",
        "qp_symbolic", "qp_numeric_overlap", "qp_state", "qp_output_overlap",
    )),
    ("composed", "qp_plan", ("qp_retained_overlap",)),
))
def test_invalid_nested_and_qp_artifacts_rejected_before_binding(
    coker_backend, artifact, expected_kind, kinds
):
    factories = {
        "nested": lambda: _nested_artifact(coker_backend),
        "composed": lambda: _composed_qp_artifact(coker_backend).to_bytes(),
        "qp": lambda: _qp_artifact(coker_backend),
    }
    data = factories[artifact]()
    for kind in kinds:
        malformed = coker_compiler._test_invalid_artifact(data, kind)
        loaded = coker_runtime.load_artifact(malformed)
        with pytest.raises(coker_runtime.LoadError) as raised:
            coker_runtime.validate_artifact(loaded)
        assert raised.value.kind == expected_kind, kind


def test_retained_derivative_caches_are_instance_local(coker_backend):
    data = _ordinary_artifact(coker_backend, "autodiff").bytes
    first = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    second = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    first.retain_primal(np.array([2.0, -1.0], dtype=np.float32))
    second.retain_primal(np.array([-2.0, 0.5], dtype=np.float32))
    tangent = np.array([0.5, 2.0], dtype=np.float32)
    first_primal, first_tangent = first.jvp_cached_primal(tangent.copy())
    second_primal, second_tangent = second.jvp_cached_primal(tangent.copy())
    np.testing.assert_allclose(first_primal, [10.0, -2.0])
    np.testing.assert_allclose(first_tangent, [6.5, 8.0])
    np.testing.assert_allclose(second_primal, [-10.0, 0.625])
    np.testing.assert_allclose(second_tangent, [6.5, 3.5])
    first.reset()
    _assert_cached_rejected(first, 2, 2)
    repeated_primal, repeated_tangent = second.jvp_cached_primal(tangent.copy())
    np.testing.assert_array_equal(repeated_primal, second_primal)
    np.testing.assert_array_equal(repeated_tangent, second_tangent)


def test_diagnostics_include_each_repeated_private_qp_call(coker_backend):
    qp = CokerModule(_qp_solver(coker_backend))

    def controller(target):
        first_cost, first_x = qp(target)
        second_cost, second_x = qp(target + 1.0)
        return [first_cost, first_x, second_cost, second_x]

    model = function(
        arguments=[VectorSpace("target", 1)], implementation=controller, backend="coker"
    )
    dags, programs = coker_compiler.import_module(model)
    assert len(programs) == 1
    private = programs[0].compile()
    direct_diagnostics = private.info()["diagnostics"]
    artifact = coker_compiler.compile_module_composition(dags, programs, max_iter=4000)
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    diagnostics = artifact.info()["diagnostics"]
    assert diagnostics["dag_nodes"] == (
        sum(dag.counts()[0] for dag in dags) + direct_diagnostics["dag_nodes"]
    )
    assert diagnostics["archive_bytes"] == len(artifact.to_bytes())
    assert diagnostics["qp_layers"] == 1
    assert diagnostics["qp_variables"] == direct_diagnostics["qp_variables"] == 1
    assert diagnostics["qp_constraints"] == direct_diagnostics["qp_constraints"] == 1
    assert diagnostics["call_phases"] >= 2
    assert 0 < diagnostics["extraction_source_nodes"] <= direct_diagnostics["dag_nodes"]
    output, info = runtime.execute_packed_with_info(np.array([-2.0], dtype=np.float32))
    assert info.output_valid
    assert len(info.qps) == 2
    assert all(qp.outcome.name == "solved" and qp.output_valid for qp in info.qps)
    np.testing.assert_allclose(output, [9.0, 1.0, 4.0, 1.0], atol=2e-3)





@pytest.mark.parametrize("profile", ("standard", "autodiff"))
def test_real_qp_compiler_diagnostics_preserve_private_source_and_resource_semantics(
    coker_backend, profile
):
    dags, programs = _composed_qp_import(coker_backend)
    assert len(programs) == 1
    direct = programs[0].compile()
    direct_info = direct.info()
    direct_diagnostics = direct_info["diagnostics"]
    assert direct_info["profile"] == "standard"
    assert direct_diagnostics["archive_bytes"] == len(direct.to_bytes())
    assert direct_diagnostics["qp_variables"] == 2
    assert direct_diagnostics["qp_constraints"] == 2
    assert direct_diagnostics["qp_e_nnz"] == direct_diagnostics["qp_g_nnz"] == 1
    assert 0 < direct_diagnostics["extraction_source_nodes"] <= direct_diagnostics["dag_nodes"]
    composed = coker_compiler.compile_module_composition(
        dags, programs, profile=profile, max_iter=4000
    )
    data = composed.to_bytes()
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    inspected = runtime.info()
    diagnostics = composed.info()["diagnostics"]
    assert inspected["profile"] == composed.info()["profile"] == profile
    assert diagnostics["archive_bytes"] == len(data)
    assert diagnostics["dag_nodes"] == (
        sum(dag.counts()[0] for dag in dags) + direct_diagnostics["dag_nodes"]
    )
    assert diagnostics["workspace_span"] * 4 == inspected["workspace_bytes"]
    assert diagnostics["qp_workspace_bytes"] == inspected["workspace_bytes"]
    assert diagnostics["qp_layers"] == len(inspected["qps"]) == 1
    assert diagnostics["call_phases"] > 0
    for key in (
        "qp_variables", "qp_constraints", "qp_p_nnz", "qp_e_nnz", "qp_g_nnz",
        "qp_kkt_nnz", "extraction_source_nodes", "extraction_synthesized_nodes",
    ):
        assert diagnostics[key] == direct_diagnostics[key]
    assert diagnostics["qp_state_bytes"] > 0
    values = np.array([-2.0], dtype=np.float32)
    expected = [25.0, 1.0, 2.0]
    np.testing.assert_allclose(
        coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(direct.to_bytes()))).execute_packed(values),
        expected,
        atol=2e-3,
    )
    np.testing.assert_allclose(runtime.execute_packed(values), expected, atol=2e-3)


@pytest.mark.parametrize("warm_start", [False, True])
def test_declared_warm_state_is_consumed_by_composed_native_qp(coker_backend, warm_start):
    settings = CokerQpSettings(
        termination_tolerance=1e-5, warm_start=warm_start, max_iterations=4000
    )
    solver = _qp_solver(coker_backend, settings=settings, mixed_duals=True)
    qp_module = CokerModule(solver)
    model = function(
        [VectorSpace("target", 1)],
        lambda target: qp_module(target),
        backend="coker",
    )
    dags, programs = coker_compiler.import_module(model)
    artifact = coker_compiler.compile_module_composition(
        dags, programs, warm_start=not warm_start, max_iter=1
    )
    data = artifact.to_bytes()
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
    _, first_report = runtime.execute_packed_with_info(
        np.array([-2.0], dtype=np.float32)
    )
    assert first_report.output_valid
    qp = first_report.qps[0]
    archived = _archived_qp(runtime, qp)["settings"]
    assert archived["warm_start"] == warm_start
    assert archived["max_iterations"] == 4000
    retained = _qp_state(runtime, qp)
    assert np.all(np.abs(retained[1]) > 1.0)
    for target in (-1.0, -3.0):
        previous = _qp_state(runtime, qp)
        report, entry = _observed_qp_execute(runtime, qp, target)
        assert report.qps[0].iterations <= archived["max_iterations"]
        assert entry[2] == warm_start
        if warm_start:
            np.testing.assert_array_equal(entry[0], previous[0])
            np.testing.assert_array_equal(entry[1], previous[1])
        else:
            cold = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(data)))
            cold_report, cold_entry = _observed_qp_execute(cold, qp, target)
            np.testing.assert_array_equal(entry[0], cold_entry[0])
            np.testing.assert_array_equal(entry[1], cold_entry[1])
            assert report.qps[0].iterations == cold_report.qps[0].iterations
