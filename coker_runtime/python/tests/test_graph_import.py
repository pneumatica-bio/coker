"""Owned native import boundaries exercised with real Coker graphs."""

import gc
import weakref

import numpy as np
import pytest
import scipy.sparse as sparse

import coker_compiler
import coker_runtime
from coker import FunctionSpace, Scalar, VectorSpace, function
from coker.algebra.function import BoundCallable, Function
from coker.algebra.graph import Tape, TraceContext, Tracer


def _runtime(dag, *, profile="standard"):
    artifact = coker_compiler.compile_module_composition((dag,), (), profile=profile)
    return coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))


def test_shared_intermediate_and_reachable_source_map(coker_backend):
    recorded = {}

    def implementation(x):
        recorded["dead"] = np.sin(x)
        shared = x * x
        recorded["shared"] = shared
        return [shared + shared, np.dot(shared, shared)]

    model = function([VectorSpace("x", 2)], implementation, backend="coker")
    first = coker_compiler.import_function(model, output_labels=("twice", "quartic"))
    second = coker_compiler.import_function(model, output_labels=("twice", "quartic"))
    sources = [model.tape.input_indicies[0], recorded["shared"].index]
    sources.extend(output.index for output in model.output)
    mapped = [first.source_node(source) for source in sources]
    assert mapped == [second.source_node(source) for source in sources]
    assert len(set(mapped)) == len(sources)
    assert first.output_labels() == ["twice", "quartic"]
    assert first.counts()[0] == len(model.tape) - 1
    with pytest.raises(ValueError):
        first.source_node(recorded["dead"].index)
    with pytest.raises(ValueError):
        first.source_node(len(model.tape) + 1)
    values = np.array([2.0, -1.0], dtype=np.float32)
    direction = np.array([0.5, 2.0], dtype=np.float32)
    runtime = _runtime(first, profile="autodiff")
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, [8.0, 2.0, 17.0])
    np.testing.assert_allclose(tangent, [4.0, -8.0, 8.0])
    _, gradient = runtime.vjp(values, np.array([1.0, 2.0, 0.5], dtype=np.float32))
    np.testing.assert_allclose(gradient, [24.0, -10.0])


def test_two_captures_bind_in_order_and_share_the_ordinary_target(coker_backend):
    scalar = Scalar("x")
    target = function(
        [scalar, Scalar("scale"), Scalar("offset")],
        lambda x, scale, offset: scale * x + offset,
        backend="coker",
    )
    callable_space = FunctionSpace("affine", [scalar], [Scalar("value")])
    forward = function(
        [scalar, callable_space], lambda x, call: call(x), backend="coker"
    )

    def entry(x, scale, offset):
        first = BoundCallable(target, callable_space, (scale, offset))
        second = BoundCallable(target, callable_space, (offset, scale))
        return [forward(x, first), forward(x + 1.0, second)]

    model = function(
        [scalar, Scalar("scale"), Scalar("offset")], entry, backend="coker"
    )
    dags, programs = coker_compiler.import_module(model)
    assert not programs
    with pytest.raises(ValueError):
        coker_compiler.import_function(model)
    artifact = coker_compiler.compile_function(model, profile="autodiff")
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    values = np.array([2.0, 3.0, -1.0], dtype=np.float32)
    direction = np.array([0.5, 2.0, 4.0], dtype=np.float32)
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, [5.0, 0.0])
    np.testing.assert_allclose(tangent, [9.5, 13.5])
    # Both captured invocations use one affine target, not duplicated source IR.
    assert artifact.info()["diagnostics"]["dag_nodes"] == sum(
        dag.counts()[0] for dag in dags
    )
    leaf_dags = [
        dag for dag in dags
        if not any(reference < len(dags) for reference in dag.function_references())
    ]
    assert len(leaf_dags) == 1
    assert leaf_dags[0].counts()[3] == 3


def test_multiple_ordinary_calls_share_targets_and_deterministic_module_order(coker_backend):
    scalar = Scalar("x")
    left = function([scalar], lambda x: x * x + 1.0, backend="coker")
    right = function([scalar], lambda x: 5.0 * x, backend="coker")

    def entry(x):
        first = left(x)
        second = left(x + 1.0)
        third = right(x)
        return [third, second, first]

    model = function([scalar], entry, backend="coker")
    dags, programs = coker_compiler.import_module(model)
    repeated, repeated_programs = coker_compiler.import_module(model)
    assert len(dags) == len(repeated) == 3
    assert not programs and not repeated_programs
    assert [dag.function_references() for dag in dags] == [
        dag.function_references() for dag in repeated
    ]
    root_targets = [
        reference for reference in dags[0].function_references()
        if reference < len(dags)
    ]
    assert len(root_targets) == 3
    assert len(set(root_targets)) == 2
    artifact = coker_compiler.compile_module_composition(dags, programs)
    np.testing.assert_allclose(artifact.execute([[2.0]]), [10.0, 10.0, 5.0])


@pytest.mark.parametrize("binding_key", ("call", "source_index"))
def test_function_parameter_binding_is_snapshotted_and_missing_binding_rejected(
    coker_backend, binding_key
):
    scalar = Scalar("x")
    call_space = FunctionSpace("call", [scalar], [Scalar("value")])
    public = function(
        [scalar, call_space], lambda x, call: call(x) + x, backend="coker"
    )
    callee = function([scalar], lambda x: x * x, backend="coker")
    replacement = function([scalar], lambda x: 3.0 * x, backend="coker")
    key = "call" if binding_key == "call" else public.tape.input_indicies[1]
    bindings = {key: callee}
    dags, programs = coker_compiler.import_module(public, bound_functions=bindings)
    assert len(dags) == 2 and not programs
    bindings[key] = replacement
    artifact = coker_compiler.compile_module_composition(dags, programs)
    np.testing.assert_allclose(
        coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes()))).execute_packed(
            np.array([2.0], dtype=np.float32)
        ),
        [6.0],
    )
    rebound = coker_compiler.compile_function(public, bound_functions=bindings)
    np.testing.assert_allclose(rebound.execute([[2.0]]), [8.0])
    with pytest.raises(ValueError):
        coker_compiler.import_module(public)


@pytest.mark.parametrize(
    "layout", ("contiguous", "float32", "strided", "foreign_endian", "integer")
)
def test_constant_buffers_are_owned_and_normalized_numerically(coker_backend, layout):
    original = np.array([1.25, -2.5, 4.0], dtype=np.float64)
    if layout == "strided":
        owner = np.zeros(6, dtype=np.float64)
        owner[::2] = original
        constant = owner[::2]
    elif layout == "foreign_endian":
        constant = original.astype(np.dtype(np.float64).newbyteorder("S"))
    elif layout == "integer":
        constant = np.array([1, -2, 4], dtype=np.int32)
    elif layout == "float32":
        constant = original.astype(np.float32)
    else:
        constant = original.copy()
    expected_constant = constant.astype(np.float64).copy()
    model = function(
        [VectorSpace("x", 3)], lambda x: x + constant, backend="coker"
    )
    dag = coker_compiler.import_function(model)
    observed = dag.import_info()
    assert observed["owned_constant_bytes"] >= expected_constant.nbytes
    assert observed["dense_constant_elements"] == 3
    if layout == "contiguous":
        assert observed["buffer_borrows"] > 0
    if layout in ("strided", "foreign_endian"):
        assert observed["buffer_normalizations"] > 0
    model_reference = weakref.ref(model)
    constant_reference = weakref.ref(constant)
    constant[:] = 99
    del model, constant
    if layout == "strided":
        del owner
    gc.collect()
    assert model_reference() is None
    assert constant_reference() is None
    runtime = _runtime(dag)
    values = np.array([2.0, -1.0, 0.5], dtype=np.float32)
    np.testing.assert_allclose(runtime.execute_packed(values), values + expected_constant)


@pytest.mark.parametrize("shape", ((), (3,), (2, 3), (2, 2, 3)))
def test_numeric_scalar_vector_matrix_and_tensor_shapes(coker_backend, shape):
    width = int(np.prod(shape)) if shape else 1
    declaration = VectorSpace("x", shape) if shape else Scalar("x")
    constant = np.arange(1, width + 1, dtype=np.float64).reshape(shape)
    model = function(
        [declaration], lambda x: x * constant + constant, backend="coker"
    )
    dag = coker_compiler.import_function(model)
    runtime = _runtime(dag)
    values = np.arange(width, dtype=np.float32) - 1.5
    assert tuple(runtime.input_lengths()) == (width,)
    assert runtime.output_length() == width
    np.testing.assert_allclose(
        runtime.execute_packed(values), (values + 1.0) * constant.reshape(-1)
    )


def test_tensor_shapes_scalar_constants_reshape_concat_and_transpose(coker_backend):
    weights = np.array([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]])

    def implementation(x, scale):
        matrix = x + weights
        joined = np.concatenate((matrix, matrix * scale), axis=1)
        return [joined.T, np.reshape(matrix, (6,)), scale + 2.5]

    model = function(
        [VectorSpace("x", (2, 3)), Scalar("scale")], implementation, backend="coker"
    )
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(coker_compiler.compile_function(model).to_bytes())))
    values = np.array([[2.0, -1.0, 0.5], [3.0, 1.0, -2.0]], dtype=np.float32)
    packed = np.concatenate((values.reshape(-1), np.array([2.0], dtype=np.float32)))
    matrix = values + weights
    expected = np.concatenate(
        (np.concatenate((matrix, 2.0 * matrix), axis=1).T.reshape(-1), matrix.reshape(-1), [4.5])
    )
    assert tuple(runtime.input_lengths()) == (6, 1)
    assert [item["length"] for item in runtime.info()["outputs"]] == [12, 6, 1]
    np.testing.assert_allclose(runtime.execute_packed(packed), expected)


def test_nested_multi_output_bundle_select_preserves_selected_segments(coker_backend):
    scalar = Scalar("x")
    vector = VectorSpace("v", 3)
    inner = function(
        [scalar, vector], lambda x, v: [x * x, v * x, v + v], backend="coker"
    )

    def outer(x, v):
        squared, product, doubled = inner(x, v)
        return [product, squared, doubled[2]]

    model = function([scalar, vector], outer, backend="coker")
    dags, programs = coker_compiler.import_module(model)
    assert len(dags) == 2 and not programs
    artifact = coker_compiler.compile_module_composition(dags, programs, profile="autodiff")
    runtime = coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))
    values = np.array([2.0, 1.0, -3.0, 4.0], dtype=np.float32)
    direction = np.array([0.5, 2.0, -1.0, 3.0], dtype=np.float32)
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, [2.0, -6.0, 8.0, 4.0, 8.0])
    np.testing.assert_allclose(tangent, [4.5, -3.5, 8.0, 2.0, 6.0])
    assert dags[0].import_info()["selector_index_elements"] > 0


@pytest.mark.parametrize("format", ("csr", "csc", "coo"))
def test_sparse_selectors_preserve_arbitrary_and_duplicate_positions(coker_backend, format):
    positions = np.array([7, 0, 4, 4], dtype=np.int32)
    selector = sparse.coo_array(
        (np.ones(4), (np.arange(4), positions)), shape=(4, 9)
    ).asformat(format)
    model = function(
        [VectorSpace("x", 9)],
        lambda x: np.reshape(np.matmul(selector, x), (2, 2)),
        backend="coker",
    )
    dag = coker_compiler.import_function(model)
    observed = dag.import_info()
    assert observed["sparse_nonzeros"] == 4
    assert observed["dense_constant_elements"] == 0
    assert observed["selector_index_elements"] >= 4
    values = np.arange(9, dtype=np.float32) - 2.0
    direction = np.arange(9, dtype=np.float32) * 0.25
    runtime = _runtime(dag, profile="autodiff")
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, values[positions])
    np.testing.assert_allclose(tangent, direction[positions])
    _, gradient = runtime.vjp(values, np.ones(4, dtype=np.float32))
    expected_gradient = np.zeros(9, dtype=np.float32)
    np.add.at(expected_gradient, positions, 1.0)
    np.testing.assert_allclose(gradient, expected_gradient)


@pytest.mark.parametrize("width", (5, 1009))
def test_sparse_weighted_matvec_coalesces_duplicates_and_keeps_empty_rows(coker_backend, width):
    matrix = sparse.coo_array(
        (np.array([2.0, -1.0, 3.0, 0.5, 0.0]),
         (np.array([0, 0, 2, 2, 3]), np.array([1, 1, 0, 3, 4]))),
        shape=(4, width),
    )
    saved = (matrix.data.copy(), matrix.row.copy(), matrix.col.copy())
    model = function(
        [VectorSpace("x", width)], lambda x: np.matmul(matrix, x), backend="coker"
    )
    dag = coker_compiler.import_function(model)
    observed = dag.import_info()
    # These cumulative counters include generated scalar coefficients and zeros:
    # budget one coefficient per stored entry and one zero per output row.
    # Neither budget grows with input width, so a dense matrix/selector cannot
    # masquerade as compressed storage, including for the wide fixture.
    nnz = matrix.nnz
    rows = matrix.shape[0]
    scalar_budget = nnz + rows
    assert observed["dense_constant_elements"] <= scalar_budget
    assert 0 < observed["sparse_nonzeros"] <= nnz
    # Allow up to eight bytes each for CSR values, indices and row offsets,
    # plus the generated coefficients/zeros; this is not peak-memory accounting.
    storage_budget = np.dtype(np.float64).itemsize * (2 * nnz + rows + 1 + scalar_budget)
    assert observed["owned_constant_bytes"] <= storage_budget
    # Compact gathers may store indices too, but not a width-by-rows selector.
    assert observed["selector_index_elements"] <= 2 * scalar_budget
    for actual, expected in zip((matrix.data, matrix.row, matrix.col), saved):
        np.testing.assert_array_equal(actual, expected)
    matrix.data[:] = 99
    matrix.row[:] = 0
    matrix.col[:] = width - 1
    runtime = _runtime(dag, profile="autodiff")
    values = np.ones(width, dtype=np.float32)
    values[:5] = [2.0, -3.0, 4.0, 6.0, 7.0]
    direction = np.full(width, -2.0, dtype=np.float32)
    direction[:5] = [0.5, 2.0, 3.0, -1.0, 4.0]
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, [-3.0, 0.0, 9.0, 0.0])
    np.testing.assert_allclose(tangent, [2.0, 0.0, 1.0, 0.0])
    # Distinct cotangents expose duplicate summation, the empty row and the
    # explicit zero coefficient, including all unused columns in the wide case.
    primal, gradient = runtime.vjp(values, np.array([2.0, 7.0, 1.0, -3.0], dtype=np.float32))
    np.testing.assert_allclose(primal, [-3.0, 0.0, 9.0, 0.0])
    expected_gradient = np.zeros(width, dtype=np.float32)
    expected_gradient[:5] = [3.0, 2.0, 0.0, 0.5, 0.0]
    np.testing.assert_allclose(gradient, expected_gradient)


@pytest.mark.parametrize("side", ("left", "right"))
def test_sparse_matrix_products_accumulate_duplicates_and_preserve_derivatives(
    coker_backend, side
):
    matrix = sparse.coo_array(
        (np.array([2.0, -1.0, 3.0, 0.5, 0.0]),
         (np.array([0, 0, 2, 2, 2]), np.array([1, 1, 0, 3, 2]))),
        shape=(3, 4),
    )
    dense = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0],
                      [3.0, 0.0, 0.0, 0.5]])
    shape = (4, 2) if side == "left" else (2, 3)
    output_shape = (3, 2) if side == "left" else (2, 4)
    model = function(
        [VectorSpace("x", shape)],
        (lambda x: np.matmul(matrix, x)) if side == "left"
        else (lambda x: np.matmul(x, matrix)),
        backend="coker",
    )
    dag = coker_compiler.import_function(model)
    assert dag.import_info()["sparse_nonzeros"] > 0
    matrix.data[:] = 99.0
    runtime = _runtime(dag, profile="autodiff")
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) - 2.0
    direction = np.linspace(-1.0, 2.0, values.size, dtype=np.float32).reshape(shape)
    cotangent = np.arange(np.prod(output_shape), dtype=np.float32).reshape(output_shape) + 1.0
    expected = dense @ values if side == "left" else values @ dense
    expected_tangent = dense @ direction if side == "left" else direction @ dense
    expected_gradient = dense.T @ cotangent if side == "left" else cotangent @ dense.T
    primal, tangent = runtime.jvp(values.reshape(-1), direction.reshape(-1))
    np.testing.assert_allclose(primal, expected.reshape(-1), atol=1e-6)
    np.testing.assert_allclose(tangent, expected_tangent.reshape(-1), atol=1e-6)
    primal, gradient = runtime.vjp(values.reshape(-1), cotangent.reshape(-1))
    np.testing.assert_allclose(primal, expected.reshape(-1), atol=1e-6)
    np.testing.assert_allclose(gradient, expected_gradient.reshape(-1), atol=1e-6)


@pytest.mark.parametrize("side", ("left", "right"))
def test_sparse_dot_accumulates_duplicates_and_preserves_derivatives(coker_backend, side):
    # Coker DOT accepts matching covectors; its constant hash requires 2D
    # sparse inputs because it converts them to CSC during tracing.
    weights = sparse.coo_array(
        (np.array([2.0, -1.0, 0.5, 0.0]),
         (np.zeros(4, dtype=np.int32), np.array([1, 1, 3, 2]))),
        shape=(1, 4),
    )
    dense = np.array([0.0, 1.0, 0.0, 0.5])
    model = function(
        [VectorSpace("x", (1, 4))],
        (lambda x: np.dot(weights, x)) if side == "left"
        else (lambda x: np.dot(x, weights)),
        backend="coker",
    )
    dag = coker_compiler.import_function(model)
    assert dag.import_info()["sparse_nonzeros"] > 0
    weights.data[:] = 99.0
    runtime = _runtime(dag, profile="autodiff")
    values = np.array([2.0, -3.0, 4.0, 6.0], dtype=np.float32)
    direction = np.array([0.5, 2.0, 3.0, -1.0], dtype=np.float32)
    primal, tangent = runtime.jvp(values, direction)
    np.testing.assert_allclose(primal, [dense @ values])
    np.testing.assert_allclose(tangent, [dense @ direction])
    primal, gradient = runtime.vjp(values, np.array([2.0], dtype=np.float32))
    np.testing.assert_allclose(primal, [dense @ values])
    np.testing.assert_allclose(gradient, 2.0 * dense)


def test_unreachable_unsupported_operation_does_not_poison_numeric_outputs(coker_backend):
    def implementation(x):
        np.linalg.norm(x)
        return x

    model = function(
        [VectorSpace("matrix", (2, 2))], implementation, backend="coker"
    )
    dag = coker_compiler.import_function(model)
    values = np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float32)
    np.testing.assert_array_equal(_runtime(dag).execute_packed(values), values)


def test_unused_numeric_parameter_keeps_its_public_input_and_source_identity(coker_backend):
    model = function(
        [Scalar("x"), VectorSpace("unused", 2)], lambda x, unused: x + x,
        backend="coker",
    )
    dag = coker_compiler.import_function(model)
    numeric_input = model.tape.input_indicies[1]
    assert 0 <= dag.source_node(numeric_input) < dag.counts()[0]
    runtime = _runtime(dag)
    assert tuple(runtime.input_lengths()) == (1, 2)
    np.testing.assert_allclose(
        runtime.execute_packed(np.array([3.0, -99.0, 123.0], dtype=np.float32)),
        [6.0],
    )


def test_unsupported_matrix_operation_is_rejected_during_import(coker_backend):
    model = function(
        [VectorSpace("matrix", (2, 2))], lambda x: np.linalg.norm(x), backend="coker"
    )
    with pytest.raises(NotImplementedError):
        coker_compiler.import_function(model)
    with pytest.raises(NotImplementedError):
        coker_compiler.compile_function(model)


def test_recursive_ordinary_call_is_rejected_before_compilation(coker_backend):
    tape = Tape(backend="coker")
    x = tape.input(Scalar("x"))
    recursive = Function(tape, x, backend="coker")
    with TraceContext(tape):
        result = recursive(x)
    recursive.output = [result]
    with pytest.raises(ValueError):
        coker_compiler.import_module(recursive)
    with pytest.raises(ValueError):
        coker_compiler.compile_function(recursive)


def test_foreign_output_source_is_not_confused_with_same_numeric_index(coker_backend):
    local = Tape()
    local.input(Scalar("x"))
    foreign = Tape()
    wrong_output = foreign.input(Scalar("x"))
    model = Function(local, wrong_output, backend="coker")
    with pytest.raises(ValueError):
        coker_compiler.import_function(model)


def test_missing_output_source_is_rejected_during_import(coker_backend):
    model = function([Scalar("x")], lambda x: x, backend="coker")
    model.output[0] = Tracer(model.tape, len(model.tape) + 3)
    with pytest.raises(ValueError):
        coker_compiler.import_function(model)
