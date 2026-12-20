import numpy as np

import coker_compiler
import coker_runtime
from coker import VectorSpace, function
from coker.toolkits.codesign import Minimise, ProblemBuilder
from coker_backend.settings import CokerQpSettings


def ordinary_model():
    return function(
        arguments=[VectorSpace("x", 2)],
        implementation=lambda x: (x * x) * x + x,
        backend="coker",
    )


def module_runtime(model, **options):
    dags, programs = coker_compiler.import_module(model)
    artifact = coker_compiler.compile_module_composition(dags, programs, **options)
    return coker_runtime.RuntimeModule(coker_runtime.validate_artifact(coker_runtime.load_artifact(artifact.to_bytes())))


def qp_solver(backend, *, settings=None, infeasible=False, mixed_duals=False):
    with ProblemBuilder(arguments=[VectorSpace("target", 1)]) as builder:
        (target,) = builder.arguments
        width = 2 if mixed_duals else 1
        x = builder.new_variable("x", shape=(width,), initial_value=np.zeros(width))
        builder.objective = Minimise(sum((x[i] - target[0]) ** 2 for i in range(width)))
        builder.constraints = (
            [x[0] == 1.0, x[1] >= 2.0] if mixed_duals else [x >= np.ones(1)]
        )
        if infeasible:
            builder.constraints.append(x <= np.zeros(width))
        builder.outputs = [x]
    return build_solver(backend, builder, options=settings or CokerQpSettings())


def aligned_workspace(info):
    size, alignment = info["workspace_bytes"], info["workspace_alignment"]
    owner = np.full(size + alignment, 0xA5, dtype=np.uint8)
    offset = (-owner.ctypes.data) % alignment
    return owner[offset : offset + size]


def build_solver(backend, builder, *, options=None, constraints=None):
    return backend.build_optimisation_problem(
        builder.objective.expression,
        builder.constraints if constraints is None else constraints,
        builder.arguments,
        [builder.objective.expression, *builder.outputs],
        builder.initial_conditions,
        options=options,
    )


def invalid_buffers(values):
    return (
        values[:1],
        values.reshape(1, -1),
        values.astype(np.float64),
        np.zeros(values.size * 2, dtype=np.float32)[::2],
        np.ndarray(values.shape, dtype=np.float32,
                   buffer=np.zeros(values.nbytes + 1, dtype=np.uint8), offset=1),
    )
