"""Public Coker QP optimisation entry points.

The generic optimisation interface remains backend-neutral: CasADi may lower
broader nonlinear problems, while this embedded Coker implementation currently
accepts only QPs.
"""

from .qp_extract import build_optimisation_problem
from .qp_types import CokerSolver, CokerSolverRuntime

__all__ = [
    "CokerSolver",
    "CokerSolverRuntime",
    "build_optimisation_problem",
]
