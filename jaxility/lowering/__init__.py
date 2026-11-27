# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""JAX → CasADi → acados lowering pipeline.

The single biggest technical complexity in Jaxility lives here. The
pipeline is structured as three distinct passes (ADR-001) so a future
JAX → MLIR substrate can replace ``jax_to_casadi`` without touching the
rest of the package. Concrete implementations land later; the
coverage declaration (T-013) landed first.
"""

from .casadi_to_acados import (
    CASADI_TO_ACADOS_SCHEMA_V0,
    OcpTemplateSpec,
    build_ocp,
)
from .continuous import (
    INTEGRATION_METHODS,
    ContinuousDynamics,
    IntegratedStep,
    continuous_dynamics,
    integrated_step,
)
from .coverage import (
    COVERAGE_TABLE,
    CoverageEntry,
    assert_supported,
    coverage_markdown,
    lookup,
)
from .discrete import DiscreteStep, SampleClock, discrete_step
from .fixed_point import (
    FixedPointController,
    FixedPointReport,
    QFormat,
    WordLengthProposal,
    propose_word_lengths,
    to_fixed_point,
)
from .jax_to_casadi import (
    JAX_TO_CASADI_SCHEMA_V0,
    CasadiFunction,
    UnsupportedOp,
    find_unsupported,
    translate,
)
from .pinocchio_rbd import generate_dynamics
from .static_check import (
    CheckerRun,
    StaticCheckReport,
    StaticFinding,
    check_generated_c,
)

__all__ = [
    "CASADI_TO_ACADOS_SCHEMA_V0",
    "COVERAGE_TABLE",
    "CasadiFunction",
    "CheckerRun",
    "ContinuousDynamics",
    "CoverageEntry",
    "DiscreteStep",
    "SampleClock",
    "FixedPointController",
    "FixedPointReport",
    "INTEGRATION_METHODS",
    "IntegratedStep",
    "JAX_TO_CASADI_SCHEMA_V0",
    "OcpTemplateSpec",
    "QFormat",
    "StaticCheckReport",
    "StaticFinding",
    "UnsupportedOp",
    "WordLengthProposal",
    "assert_supported",
    "build_ocp",
    "check_generated_c",
    "continuous_dynamics",
    "coverage_markdown",
    "discrete_step",
    "find_unsupported",
    "generate_dynamics",
    "integrated_step",
    "lookup",
    "propose_word_lengths",
    "to_fixed_point",
    "translate",
]
