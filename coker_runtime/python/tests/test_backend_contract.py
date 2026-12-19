import numpy as np
import pytest

import coker_runtime
from coker import Scalar, VectorSpace, function
from coker_backend import CokerLoweringOptions
from runtime_support import aligned_workspace, invalid_buffers


@pytest.fixture
def identity_handle(coker_backend):
    identity = function(arguments=[Scalar("x")], implementation=lambda x: x, backend="coker")
    return identity, coker_backend.lower(identity)


def test_coker_backend_converts_and_reshapes_arrays(coker_backend):
    values = np.array([1.0, 2.0], dtype=np.float32)
    backend_values = coker_backend.to_backend_array(values)
    np.testing.assert_array_equal(coker_backend.to_numpy_array(backend_values), values)
    np.testing.assert_array_equal(coker_backend.reshape(values, (2, 1)), [[1.0], [2.0]])
    assert np.ndarray in coker_backend.native_types()


def test_lowered_handle_contract_and_artifact_export(identity_handle):
    identity, lowered = identity_handle
    assert lowered.signature == identity.signature
    assert lowered.backend_name == "coker"
    assert lowered.capabilities.eager_execution
    assert not lowered.capabilities.symbolic_execution
    lowered.prepare()
    artifact = lowered.export_artifact()
    runtime = coker_runtime.RuntimeModule(artifact.validated_artifact)
    assert tuple(runtime.input_lengths()) == (1,)
    assert runtime.output_length() == 1
    assert runtime.workspace_byte_length() == artifact.workspace_requirements.byte_length
    assert runtime.workspace_alignment() == artifact.workspace_requirements.alignment




@pytest.mark.parametrize("values, expected", [
    ([np.array([2.0], dtype=np.float32)], [2.0]),
    (np.array([1.25], dtype=np.float64), [1.25]),
    (1.25, [1.25]),
])
def test_artifact_binds_workspace_and_converts_inputs(identity_handle, values, expected):
    _, lowered = identity_handle
    artifact = lowered.export_artifact()
    workspace = aligned_workspace(coker_runtime.RuntimeModule(artifact.validated_artifact).info())
    result = artifact.bind_workspace(workspace).execute(values)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("problem", ("dtype", "short"))
def test_bound_workspace_rejects_wrong_shape_and_capacity(identity_handle, problem):
    _, lowered = identity_handle
    artifact = lowered.export_artifact()
    size = artifact.workspace_requirements.byte_length
    workspace = (np.empty(size, dtype=np.float32) if problem == "dtype"
                 else np.empty(max(0, size - 1), dtype=np.uint8))
    with pytest.raises(coker_runtime.BindError):
        artifact.bind_workspace(workspace)


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("arrays", (False, True))
def test_runtime_jvp_returns_primal_and_analytic_tangent(coker_backend, bound, arrays):
    compiled = function(arguments=[VectorSpace("x", 2)],
                        implementation=lambda x: (x * x) * x, backend="coker")
    artifact = coker_backend.lower(compiled, CokerLoweringOptions(profile="autodiff")).export_artifact()
    workspace = aligned_workspace(coker_runtime.RuntimeModule(artifact.validated_artifact).info()) if bound else None
    runtime = coker_runtime.RuntimeModule(artifact.validated_artifact, workspace=workspace)
    values = np.array([2.0, -1.0], dtype=np.float32)
    tangents = np.array([2.0, 0.5], dtype=np.float32)
    primal, tangent = runtime.jvp([values] if arrays else values, [tangents] if arrays else tangents)
    np.testing.assert_allclose(primal, [8.0, -1.0])
    np.testing.assert_allclose(tangent, [24.0, 1.5])
    for invalid in invalid_buffers(values):
        with pytest.raises(coker_runtime.ExecuteError):
            runtime.jvp([invalid] if arrays else invalid, [tangents] if arrays else tangents)
