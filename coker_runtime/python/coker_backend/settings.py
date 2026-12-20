"""Native-authoritative configuration for embedded Coker QP compilation."""

from dataclasses import dataclass
import coker_compiler
from coker.toolkits.codesign import SolverOptions

_DEFAULTS = coker_compiler.QpSettings()


@dataclass(frozen=True, slots=True)
class CokerQpSettings(SolverOptions):
    """Controls for the embedded PMM/LDL QP solver.

    Defaults and validation are owned by the native compiler. Conversion
    forwards all nine declared controls without Python-side coercion.
    """

    termination_tolerance: float = _DEFAULTS.termination_tolerance
    max_iterations: int = _DEFAULTS.max_iterations
    pmm_enabled: bool = _DEFAULTS.pmm_enabled
    pmm_delta: float = _DEFAULTS.pmm_delta
    pmm_rho: float = _DEFAULTS.pmm_rho
    pmm_delta_min: float = _DEFAULTS.pmm_delta_min
    pmm_rho_min: float = _DEFAULTS.pmm_rho_min
    ldl_pivot_tolerance: float = _DEFAULTS.ldl_pivot_tolerance
    warm_start: bool = _DEFAULTS.warm_start

    def to_native(self):
        """Build the native compiler settings object."""
        return coker_compiler.QpSettings(
            termination_tolerance=self.termination_tolerance,
            max_iterations=self.max_iterations,
            pmm_enabled=self.pmm_enabled,
            pmm_delta=self.pmm_delta,
            pmm_rho=self.pmm_rho,
            pmm_delta_min=self.pmm_delta_min,
            pmm_rho_min=self.pmm_rho_min,
            ldl_pivot_tolerance=self.ldl_pivot_tolerance,
            warm_start=self.warm_start,
        )
