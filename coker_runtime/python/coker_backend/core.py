"""Coker backend facade and typed Rust-artifact lowering handle."""

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple, Type

import numpy as np

from coker.algebra.dimensions import (
    Dimension,
    FunctionSpace,
    Scalar,
    VectorSpace,
)
from coker.algebra.function import Function
from coker.algebra.graph import Tracer
from coker.backends.backend import (
    ArrayLike,
    Backend,
    split_function_parameter_values,
)
from coker.backends.lowered import (
    LoweredFunction,
    LoweringCapabilities,
    LoweringOptions,
)
from coker.toolkits.codesign import SolverOptions


from .module import CokerModule
from .artifacts import ArtifactMetadata
from .optimisation import build_optimisation_problem as build_qp_optimisation_problem


@dataclass(frozen=True)
class WorkspaceRequirements:
    """Caller workspace capacity and alignment required by an artifact."""

    byte_length: int
    alignment: int


@dataclass(frozen=True)
class CokerArtifact:
    """Immutable compiled bytes and their caller-workspace requirements."""

    data: bytes
    metadata: ArtifactMetadata
    validated_artifact: object

    @property
    def workspace_requirements(self) -> WorkspaceRequirements:
        return WorkspaceRequirements(
            self.metadata.workspace_bytes, self.metadata.workspace_alignment
        )

    @property
    def inputs(self):
        return self.metadata.inputs

    @property
    def outputs(self):
        return self.metadata.outputs

    @property
    def input_lengths(self) -> tuple[int, ...]:
        return self.metadata.input_lengths

    @property
    def output_length(self) -> int:
        return sum(self.metadata.output_lengths)

    @property
    def bytes(self) -> bytes:
        """Return the immutable bytecode mapping."""
        return self.data

    def bind_workspace(self, workspace):
        """Bind immutable bytecode to caller-provided workspace storage."""
        return BoundCokerModule(self, workspace)


@dataclass(frozen=True)
class CokerLoweringOptions(LoweringOptions):
    """Typed options for lowering Coker bytecode artifacts."""

    profile: Literal["standard", "autodiff"] = "standard"

    def __post_init__(self):
        if self.profile not in ("standard", "autodiff"):
            raise ValueError(
                f"unsupported bytecode profile {self.profile!r}; "
                "expected 'standard' or 'autodiff'"
            )


class CokerArtifactFunction(LoweredFunction):
    """A Python tape compiled for the mapped Rust runtime."""

    def __init__(
        self,
        function: Function,
        backend,
        *,
        output_labels=None,
        warm_start=True,
        max_iter=None,
        options: CokerLoweringOptions | None = None,
    ):
        if options is None:
            options = CokerLoweringOptions()
        if not isinstance(options, CokerLoweringOptions):
            raise TypeError(
                "Coker artifact lowering requires CokerLoweringOptions; "
                f"got {type(options).__name__}"
            )
        self.function = function
        self._backend = backend
        self._output_labels = output_labels
        self._warm_start = warm_start
        self._max_iter = max_iter
        self._options = options
        self._artifact = None
        self._artifact_bytes = None
        self._exported_artifact = None
        self._bound_functions = {}
        self._bound_key = None

    def _compile(self):
        self._backend.discard_runtime(self)
        self._exported_artifact = None
        try:
            import coker_compiler
        except ImportError as error:
            raise RuntimeError("coker_compiler extension is required") from error
        compiled = coker_compiler.compile_function(
            self.function,
            output_labels=self._output_labels,
            bound_functions=self._bound_functions,
            warm_start=self._warm_start,
            max_iter=self._max_iter,
            profile=self._options.profile,
        )
        import coker_runtime

        data = compiled.to_bytes()
        loaded = coker_runtime.load_artifact(data)
        self._artifact = coker_runtime.validate_artifact(loaded)
        self._artifact_bytes = data

    @property
    def backend_name(self):
        return self._backend.name

    @property
    def signature(self):
        return self.function.signature

    @property
    def capabilities(self):
        return LoweringCapabilities(
            eager_execution=True,
            symbolic_execution=False,
            autograd=False,
        )

    def prepare(self):
        """Compile the current bound-function configuration into bytecode."""
        if self._artifact is None:
            self._compile()

    def close(self):
        """Release this handle's reusable Python host runtime."""
        self._backend.discard_runtime(self)

    def export_artifact(self):
        """Export immutable bytecode with its runtime workspace requirements."""
        self.prepare()
        if self._exported_artifact is None:
            data = self._artifact_bytes
            self._exported_artifact = CokerArtifact(
                data=data,
                metadata=ArtifactMetadata.from_info(self._artifact.info()),
                validated_artifact=self._artifact,
            )
        return self._exported_artifact

    def execute(self, inputs):
        arrays = inputs if isinstance(inputs, (tuple, list)) else (inputs,)
        if len(arrays) != len(self.function.tape.input_indicies):
            raise ValueError("input count does not match function signature")
        bound_functions = {
            node: value
            for node, value in zip(
                self.function.tape.input_indicies, arrays, strict=True
            )
            if isinstance(self.function.tape.dim[node], FunctionSpace)
            and isinstance(value, Function)
        }
        expected_bound = sum(
            isinstance(self.function.tape.dim[node], FunctionSpace)
            for node in self.function.tape.input_indicies
        )
        if len(bound_functions) != expected_bound:
            raise TypeError("FunctionSpace inputs require concrete Functions")
        bound_key = tuple(
            (node, id(function)) for node, function in sorted(bound_functions.items())
        )
        if self._bound_key != bound_key:
            self._backend.discard_runtime(self)
            self._bound_functions = bound_functions
            self._bound_key = bound_key
            self._artifact = None
        numeric_inputs = []
        for node, value in zip(
            self.function.tape.input_indicies, arrays, strict=True
        ):
            dimension = self.function.tape.dim[node]
            if isinstance(dimension, FunctionSpace):
                continue
            if not dimension.is_scalar() and int(np.prod(dimension.dim)) == 0:
                if np.asarray(value).size != 0:
                    raise ValueError("zero-width input must be empty")
                continue
            numeric_inputs.append(value)
        if all(
            output is None
            or (
                isinstance(output, Tracer)
                and not output.dim.is_scalar()
                and int(np.prod(output.dim.dim)) == 0
            )
            for output in self.function.output
        ):
            return tuple(self._restore_outputs(()))
        arrays = tuple(
            np.ascontiguousarray(np.asarray(value, dtype=np.float32).reshape(-1))
            for value in numeric_inputs
        )
        return tuple(
            self._restore_outputs(
                self._backend.execute(self, self.export_artifact().validated_artifact, arrays)
            )
        )

    def _restore_outputs(self, result):
        outputs = []
        cursor = 0
        for output in self.function.output:
            if output is None:
                outputs.append(None)
                continue
            size = int(np.prod(output.dim.dim)) if not output.dim.is_scalar() else 1
            values = np.asarray(result[cursor : cursor + size], dtype=np.float32)
            outputs.append(
                values.reshape(output.dim.dim)
                if not output.dim.is_scalar()
                else values[0]
            )
            cursor += size
        return outputs


class BoundCokerModule:
    """Flat-ABI execution bound to one artifact and caller workspace."""

    def __init__(self, artifact, workspace):
        import coker_runtime

        self._runtime = coker_runtime.RuntimeModule(
            artifact.validated_artifact, workspace=workspace
        )

    @staticmethod
    def _arrays(inputs):
        arrays = inputs if isinstance(inputs, (tuple, list)) else (inputs,)
        return tuple(
            np.ascontiguousarray(np.asarray(value, dtype=np.float32).reshape(-1))
            for value in arrays
        )

    def execute(self, inputs):
        """Coerce ordered numeric inputs and return a flat float32 output."""
        return np.asarray(
            self._runtime.execute_arrays(self._arrays(inputs)), dtype=np.float32
        )

    def execute_into(self, inputs, output):
        """Execute the native packed-buffer ABI without copying either buffer."""
        return self._runtime.execute_into(inputs, output)

    def reset(self):
        """Clear numeric warm state and retained derivative state."""
        return self._runtime.reset()

    def info(self):
        return self._runtime.info()

    def retain_primal(self, inputs):
        return self._runtime.retain_primal(self._arrays(inputs))

    def jvp(self, inputs, tangents):
        return self._runtime.jvp(self._arrays(inputs), self._arrays(tangents))

    def vjp(self, inputs, cotangent):
        cotangent = np.ascontiguousarray(
            np.asarray(cotangent, dtype=np.float32).reshape(-1)
        )
        return self._runtime.vjp(self._arrays(inputs), cotangent)

    def jvp_cached_primal(self, tangents):
        return self._runtime.jvp_cached_primal(self._arrays(tangents))

    def vjp_cached_primal(self, cotangent):
        cotangent = np.ascontiguousarray(
            np.asarray(cotangent, dtype=np.float32).reshape(-1)
        )
        return self._runtime.vjp_cached_primal(cotangent)


class CokerBackend(Backend):
    def __init__(self):
        self._runtimes = {}

    def discard_runtime(self, compiled):
        self._runtimes.pop(compiled, None)

    def execute(self, compiled, artifact, inputs):
        runtime = self._runtimes.get(compiled)
        if runtime is None:
            try:
                import coker_runtime
            except ImportError as error:
                raise RuntimeError("coker_runtime extension is required") from error
            runtime = coker_runtime.RuntimeModule(artifact)
            self._runtimes[compiled] = runtime
        return runtime.execute_arrays(inputs)

    def to_backend_array(self, array: ArrayLike):
        return np.asarray(array)

    def to_numpy_array(self, array) -> ArrayLike:
        return np.asarray(array)

    def _materialize_parameter(self, target, declaration, blocks):
        """Reconstruct one public parameter from captured QP output blocks."""
        flat_values = self._concatenate_parameter_blocks(blocks)
        if isinstance(target, FunctionSpace):
            return self._fit_function_parameter(declaration, target, flat_values)
        if isinstance(target, VectorSpace):
            return flat_values.reshape(target.dimension)
        if isinstance(target, Scalar):
            if flat_values.size != 1:
                raise ValueError("scalar parameter must have one solver value")
            return flat_values[0]
        raise TypeError("parameter target must be a scalar, vector, or function space")

    @staticmethod
    def _concatenate_parameter_blocks(blocks):
        if not blocks:
            raise ValueError("parameter blocks must not be empty")
        return np.concatenate(
            tuple(np.asarray(block, dtype=np.float32).reshape(-1) for block in blocks)
        )

    def _fit_function_parameter(self, declaration, target, flat_values):
        from coker.parameters.function_parameters import FittedFunction

        parameters = split_function_parameter_values(declaration, flat_values)
        target = declaration.validate_target(target)
        native = self.lower(declaration.build_function(target, self.name))
        return FittedFunction(
            declaration,
            target,
            lambda argument: native(argument, *parameters),
            parameters,
        )

    def native_types(self) -> Tuple[Type]:
        return (
            np.ndarray,
            np.int32,
            np.int64,
            np.float32,
            np.float64,
            int,
            float,
        )

    def call(self, op, *args) -> ArrayLike:
        raise NotImplementedError(
            "CokerBackend evaluates compiled functions, not eager operations"
        )

    def reshape(
        self, array: ArrayLike, shape: Dimension | Tuple[int, ...]
    ) -> ArrayLike:
        shape = shape.dim if isinstance(shape, Dimension) else shape
        return np.asarray(array).reshape(shape)

    def get_evaluator(self):
        """Reject graph interpretation; this backend executes lowered artifacts only."""
        raise NotImplementedError(
            "CokerBackend evaluates compiled functions, not eager operations"
        )

    def lower(
        self, function: Function, options: LoweringOptions | None = None
    ) -> CokerArtifactFunction:
        """Lower a function using Coker's typed lowering options."""
        if options is None:
            coker_options = CokerLoweringOptions()
        elif isinstance(options, CokerLoweringOptions):
            coker_options = options
        elif isinstance(options, LoweringOptions):
            coker_options = CokerLoweringOptions(backend=options.backend)
        else:
            raise TypeError(
                "Coker backend lowering requires LoweringOptions; "
                f"got {type(options).__name__}"
            )
        return CokerArtifactFunction(function, self, options=coker_options)

    def build_optimisation_problem(
        self,
        cost: Tracer,
        constraints: List[Tracer],
        parameters: List[Tracer],
        outputs: List[Tracer],
        initial_conditions: Dict[int, ArrayLike],
        *,
        options: SolverOptions | None = None,
    ):
        if options is not None and not isinstance(options, SolverOptions):
            raise TypeError(
                "Coker QP solving requires SolverOptions; "
                f"got {type(options).__name__}"
            )
        return build_qp_optimisation_problem(
            self,
            cost,
            constraints,
            parameters,
            outputs,
            initial_conditions,
            options=options,
        )

    def make_optimisation_module(self, implementation):
        """Wrap a prebuilt QP solver for numerical module composition."""
        return CokerModule(implementation)
