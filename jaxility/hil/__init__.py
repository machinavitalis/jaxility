# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Hardware-in-the-loop co-simulation.

Source simulation runs on the host; the deployed artifact runs on the
target (or on Arm FVP); each cycle is step-locked and compared.
Divergence reports point at the offending code-generation step
(invariant 6). HIL parity is the release gate for a target (ADR-011).

Public surface (T-033):

* :func:`run_hil` / :class:`HILReport` — the step-locked parity check.
* :class:`TargetRunner` / :class:`LocalRunner` / :class:`ContainerRunner` /
  :class:`SshRunner` — the transport to the deployed artifact (local
  subprocess, a cross-built binary in a local container image off the
  board, or SSH to a real Cortex-A target such as the Raspberry Pi 5).
* :func:`cross_build_controller_hil_binary` — an OCP controller's
  closed-loop HIL binary for a Cortex-A target, linked against the build's
  own shared object.
* :class:`StateSchema` / :func:`parse_trace` / :data:`CARTPOLE_SCHEMA` —
  the JSONL trace contract the on-target artifact emits.
* :func:`ocp_closed_loop_reference` — the host reference of an OCP
  controller's HIL comparison (acados control, RK4 plant).
* :func:`run_with_plant` / :class:`PlantProcess` / :class:`Fault` — a
  controller step server against a plant in its own process, with named
  signals, faults at stated times and per-step timing; a
  :class:`RealTimePlant` is paced by the wall clock (:class:`RealTimeRecord`).
"""

from __future__ import annotations

from .controller import (
    CARTPOLE_LQR_TRACE,
    TraceQuantity,
    build_controller_hil_binary,
    cross_build_controller_hil_binary,
    generate_controller_hil_source,
)
from .cosim import (
    CosimRecord,
    Fault,
    JaxonomyPlant,
    ParameterChange,
    PlantProcess,
    StepConnection,
    run_with_plant,
)
from .harness import HIL_REPORT_SCHEMA_V0, HILReport, run_hil
from .realtime import RealTimePlant, RealTimeRecord
from .reference import ocp_closed_loop_reference, rk4_step
from .remote import build_controller_on_target
from .runner import (
    DEFAULT_TIMEOUT_S,
    ContainerRunner,
    LocalRunner,
    SshRunner,
    TargetRunner,
)
from .trace import (
    CARTPOLE_LQR_SCHEMA,
    CARTPOLE_SCHEMA,
    HIL_TRACE_SCHEMA_V0,
    StateSchema,
    parse_trace,
)

__all__ = [
    "ContainerRunner",
    "CosimRecord",
    "Fault",
    "JaxonomyPlant",
    "ParameterChange",
    "PlantProcess",
    "RealTimePlant",
    "RealTimeRecord",
    "StepConnection",
    "run_with_plant",
    "CARTPOLE_LQR_SCHEMA",
    "CARTPOLE_LQR_TRACE",
    "CARTPOLE_SCHEMA",
    "DEFAULT_TIMEOUT_S",
    "HIL_REPORT_SCHEMA_V0",
    "HIL_TRACE_SCHEMA_V0",
    "HILReport",
    "LocalRunner",
    "SshRunner",
    "StateSchema",
    "TargetRunner",
    "TraceQuantity",
    "build_controller_hil_binary",
    "build_controller_on_target",
    "cross_build_controller_hil_binary",
    "generate_controller_hil_source",
    "ocp_closed_loop_reference",
    "parse_trace",
    "rk4_step",
    "run_hil",
]
