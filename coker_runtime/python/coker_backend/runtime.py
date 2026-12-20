import numpy as np

import coker_runtime


def _runtime_input_buffer(arg, index: int, expected: int) -> np.ndarray:
    if isinstance(arg, (int, float, bool, np.bool_)):
        return np.asarray([arg], dtype=np.float32)
    if isinstance(arg, np.ndarray):
        if arg.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"input {index} dtype mismatch: expected {expected} native "
                f"float32 values, got {arg.dtype}"
            )
        # Preserve native contiguous float32 inputs as-is.  Other dtypes and
        # layouts use the documented conversion fallback, which never writes
        # through to the caller's array.
        if arg.dtype == np.dtype(np.float32) and arg.flags.c_contiguous:
            return arg.reshape(-1)
        try:
            return np.ascontiguousarray(arg, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"input {index} dtype/layout is unsupported; expected "
                f"{expected} native float32 values"
            ) from error
    raise TypeError(
        f"input {index} has unsupported type {type(arg)}; expected "
        f"{expected} native float32 values"
    )


def _packed_runtime_inputs(
    runtime_args: tuple[object, ...], input_lengths: tuple[int, ...]
) -> np.ndarray:
    if len(runtime_args) != len(input_lengths):
        raise ValueError(
            f"input count does not match module signature: expected "
            f"{len(input_lengths)}, got {len(runtime_args)}"
        )
    inputs = [
        _runtime_input_buffer(arg, index, expected)
        for index, (arg, expected) in enumerate(
            zip(runtime_args, input_lengths, strict=True)
        )
    ]
    for index, (values, expected) in enumerate(zip(inputs, input_lengths, strict=True)):
        if values.size != expected:
            raise ValueError(
                f"input {index} length does not match module signature: "
                f"expected {expected}, got {values.size}"
            )
    if len(inputs) == 1:
        return inputs[0]
    return np.concatenate(inputs) if inputs else np.empty(0, dtype=np.float32)


class CokerSolverRuntime:
    """One immutable direct-QP artifact bound to persistent native solver state.

    Input coercion and allocating solve/profile conveniences may allocate Python
    buffers; the native instance and its warm state are reused across calls.
    """

    def __init__(self, program, output_layout):
        self._program = program.to_bytes()
        loaded = coker_runtime.load_artifact(self._program)
        validated = coker_runtime.validate_artifact(loaded)
        self._runtime = coker_runtime.RuntimeModule(validated)
        self._input_lengths = tuple(self._runtime.input_lengths())
        self.output_layout = tuple(output_layout)
        self.last_solve_info = None

    @property
    def program(self) -> bytes:
        return self._program

    def reset(self):
        """Clear native warm state and any retained primal without rebinding."""
        self._runtime.reset()
        self.last_solve_info = None

    def _record_solve_info(self, native_info):
        from .qp_types import CokerSolveInfo, QpSolveStatus, qp_solve_failure

        outcome = QpSolveStatus.from_native(native_info.outcome)
        info = CokerSolveInfo(
            backend="coker",
            solver="qp",
            success=bool(native_info.output_valid) and outcome is QpSolveStatus.SOLVED,
            return_status=outcome.value,
            iteration_count=int(native_info.iterations),
            qp_status=outcome,
            outcome=native_info.outcome,
            native_info=native_info,
            qps=native_info.qps,
            output_valid=native_info.output_valid,
            primal_residual=native_info.primal_residual,
            dual_residual=native_info.dual_residual,
            certificate=native_info.certificate,
        )
        self.last_solve_info = info
        if not info.success:
            raise qp_solve_failure(info)
        return info

    def solve(self, runtime_args):
        native_arrays = len(runtime_args) == len(self._input_lengths) and all(
            isinstance(arg, np.ndarray)
            and arg.dtype == np.dtype(np.float32)
            and arg.flags.c_contiguous
            and arg.ndim == 1
            for arg in runtime_args
        )
        if native_arrays:
            result, native_info = self._runtime.execute_arrays_with_info(
                list(runtime_args)
            )
        else:
            packed = _packed_runtime_inputs(runtime_args, self._input_lengths)
            result, native_info = self._runtime.execute_packed_with_info(packed)

        info = self._record_solve_info(native_info)
        return np.asarray(result), info

    def profile(self, runtime_args):
        """Profile one solve, preserving warm state and rejecting invalid output."""
        profile = self._runtime.profile_packed(
            _packed_runtime_inputs(runtime_args, self._input_lengths)
        )
        self._record_solve_info(profile["info"])
        return profile

    def push_forward(self, *tangent_spaces):
        raise ValueError(
            "High-level QP push-forward is unsupported; compile native_program "
            "with profile='autodiff' to use native JVP/VJP"
        )
