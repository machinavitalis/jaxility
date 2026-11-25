# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A built step function as a compiled FMI 2.0 co-simulation FMU.

:func:`export_fmu` takes a :func:`jaxility.build_function` host build of a
:func:`~jaxility.lowering.discrete_step` (or the step, or the jaxonomy system
itself) and writes ``<name>.fmu``: an FMI 2.0 co-simulation FMU whose binary
is the build's own generated C, behind the firmware API
(:mod:`jaxility.firmware`), and a small FMI wrapper, compiled for this host
with the host target's compiler. Any FMI 2.0 master loads it; the recipient
needs no Python, no jaxonomy and no jaxility.

By default the FMU holds two members, ``modelDescription.xml`` and
``binaries/<platform>/<name>.<ext>``: no C source, no model document and no
Python. The description names only the interface (inputs, outputs, run-time
parameters); the state stays inside. The binary exports only the ``fmi2*``
functions, with its local symbols stripped. ``sources=True`` adds the C it was
compiled from under ``sources/``, listed in the description.

At a communication point the FMU holds the state of that sample, ``x[n]``;
its outputs are the step's outputs for that state and the inputs set, and a
communication step applies the step's update, as the build computes them::

    y = g(x[n], u)                  # fmi2GetReal, for the inputs u set
    doStep(t[n], h)                 # h = k * period: k updates, u held
    x[n+1] = f(x[n], u)

so setting ``u[n]`` and reading gives the build's ``n``-th outputs, and
``doStep`` takes the state to the next sample (step-locked). The outputs
depend on the inputs directly: a master that reads them before it sets the
inputs gets those of the inputs set before. A step that is not a whole number
of periods, or a ``doStep`` out of sequence, is refused with the reason
logged.

A continuous-time plant (a jaxonomy system with continuous state) is
integrated at a fixed step, stated: the method (``"rk4"`` or ``"euler"``)
and the step, which is the FMU's period
(:func:`~jaxility.lowering.integrated_step`). Before the FMU is written, the
build's own C is run against the engine's run of the plant (its own solver,
``rtol`` ``1e-10``, ``atol`` ``1e-12``) over a stated number of steps with
the inputs held; the figures are the export's :class:`PlantParity`
(``parity.json`` beside the manifest). A step that does not hold the plant
within the tolerance is refused, naming a step that does.

``out_dir`` gets ``<name>.fmu`` and the FMU's ``manifest.json``: its artifact
is the ``.fmu`` (its BLAKE3), its source handle the step build's manifest
hash, so ``jaxility verify manifest.json --artifact <name>.fmu`` checks the
file and the chain leads back to the build. What an FMU from jaxility does not
do is in ``KNOWN_GAPS.md`` ("FMU export").

``platforms=`` adds binaries for other platforms to the same FMU, the same C
compiled with a compiler for each: ``aarch64-linux`` with the pinned aarch64
Linux compiler (the Pi 5's), in the toolchain image when it is not on
``PATH`` (``JAXILITY_TOOLCHAIN_IMAGE``); ``linux64`` with an x86_64 Linux
compiler (``x86_64-linux-gnu-gcc``) on ``PATH``. Either sits under
``binaries/linux64/``: FMI 2.0 names 64-bit Linux ``linux64`` whatever its
instruction set, and an FMI 2.0 master on aarch64 Linux (FMPy's) loads its
binary from there, so an FMU carries one of the two, not both
(:data:`FOLDERS`).
:func:`run_fmu_in_image` steps an ``aarch64-linux`` binary in the image's
container through a small FMI 2.0 master in C, and :func:`platform_parity`
holds a plant's to the engine's run as the export holds the host's.

``fmi_version="3.0"`` writes the same binary behind the FMI 3.0 co-simulation
functions (every one exported; those of the interfaces it does not have
refuse, saying why), the description to FMI 3.0's schema (``Float64``
variables with 2.0's value references, an instantiation token, the
independent ``time`` after them), and each binary under its platform tuple
(:data:`TUPLES`): ``binaries/aarch64-darwin/``, ``binaries/aarch64-linux/``,
``binaries/x86_64-linux/``. A tuple names the instruction set, so one FMI 3.0
FMU carries both 64-bit Linux binaries. FMI 2.0 stays the default, its bytes
unchanged, because more tools read it. :func:`run_fmu` steps the host's binary
through jaxility's own FMI master in C (2.0's or 3.0's, as the FMU is), and
:func:`run_fmu_in_image` the aarch64 Linux one in the image's container.
"""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import blake3
import numpy as np

from .errors import EquivalenceError, TargetError, ToolchainError

FMI_VERSION = "2.0"
"""The FMI version :func:`export_fmu` writes by default."""
FMI_VERSIONS = ("2.0", "3.0")
"""The FMI versions :func:`export_fmu` writes (``fmi_version=``)."""
WRAPPER_C = "fmi2_wrapper.c"
WRAPPER3_C = "fmi3_wrapper.c"
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
"""Every member's timestamp, so the same build gives the same FMU bytes."""


@dataclass(frozen=True)
class FmuVariable:
    """One scalar variable of the FMU's interface."""

    name: str
    value_reference: int
    causality: str
    """``"input"``, ``"output"`` or ``"parameter"``."""
    variability: str
    """``"continuous"`` (an input, sampled at each step), ``"discrete"`` (an
    output, held between steps) or ``"tunable"`` (a parameter)."""
    start: float | None
    unit: str | None


ENGINE_RTOL, ENGINE_ATOL = 1e-10, 1e-12
"""The engine's solver tolerances for the run a plant's FMU is checked against."""
_FINER = (2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 100, 200, 250, 500, 1000)
"""Divisors of a refused step tried, coarsest first, for the step to name."""


@dataclass(frozen=True)
class OutputParity:
    """One output of a plant's FMU against the engine's run."""

    name: str
    max_abs_error: float
    tolerance: float
    """The absolute part of the bound."""
    rel_tolerance: float
    """The part of the bound relative to the engine's peak."""
    peak: float
    """The largest magnitude of the output over the engine's run."""
    bound: float
    """``tolerance + rel_tolerance * peak``."""
    passed: bool


@dataclass(frozen=True)
class PlantParity:
    """A continuous plant's integrated step against the engine's own run.

    The candidate is the FMU's binary's C (the step build's host library),
    stepped ``steps`` times from the plant's initial state with ``inputs``
    held; the reference is ``jaxonomy.simulate`` of the plant over the same
    span, read at each step (the engine's own solver at ``engine_rtol`` /
    ``engine_atol``, its dense output on a fixed grid).
    """

    method: str
    step_s: float
    steps: int
    inputs: tuple[tuple[float, ...], ...]
    """Each input port's held value, flattened."""
    engine_rtol: float
    engine_atol: float
    outputs: tuple[OutputParity, ...]
    passed: bool

    def to_json(self) -> dict[str, Any]:
        """The report as JSON-ready data (``parity.json``)."""
        doc = asdict(self)
        doc["kind"] = "jaxility.fmu_parity"
        return doc


@dataclass(frozen=True)
class FmuExport:
    """A written FMU (see :func:`export_fmu`)."""

    path: Path
    """``<out_dir>/<name>.fmu``."""
    name: str
    """The model identifier: the binary's name and the C API prefix."""
    guid: str
    members: tuple[str, ...]
    """The FMU's zip members, sorted."""
    variables: tuple[FmuVariable, ...]
    period_s: float
    """The fixed communication step (``DefaultExperiment`` ``stepSize``)."""
    binary_hash: str
    """BLAKE3 hex of the compiled binary inside the FMU."""
    manifest: Any
    """The FMU's :class:`~jaxility.manifest.Manifest`: its artifact is the
    ``.fmu``, its source handle the step build's manifest hash."""
    manifest_path: Path
    build: Any
    """The :class:`~jaxility.FunctionBuild` whose C the binary is."""
    parity: PlantParity | None = None
    """For a continuous plant: its integration against the engine's run."""
    platforms: tuple[FmuBinary, ...] = ()
    """Each binary the FMU carries, the host's first."""
    fmi_version: str = FMI_VERSION
    """``"2.0"`` or ``"3.0"``: the description's schema and the functions the
    binary exports."""


@dataclass(frozen=True)
class FmuBinary:
    """One platform's binary inside an FMU."""

    platform: str
    """FMI 2.0: ``darwin64``, ``linux64`` (x86_64) or ``aarch64-linux``.
    FMI 3.0: its platform tuple (:data:`TUPLES`)."""
    member: str
    """``binaries/<folder>/<name>.<ext>``: FMI 2.0's folder for the platform
    (:data:`FOLDERS`), or FMI 3.0's, the platform tuple itself."""
    binary_hash: str
    """BLAKE3 hex of the binary."""
    compiler: str
    """The compiler and its version (``"aarch64-none-linux-gnu-gcc 15.2.1"``)."""
    built_in: str
    """Where it was compiled: this host, or a toolchain image's container."""


PLATFORMS = ("darwin64", "linux64", "aarch64-linux")
"""The platforms an FMU from jaxility carries binaries for."""

FOLDERS = {"darwin64": "darwin64", "linux64": "linux64", "aarch64-linux": "linux64"}
"""The folder under ``binaries/`` FMI 2.0 gives each platform's binary. FMI 2.0
names 64-bit Linux ``linux64`` whatever the instruction set, and an FMI 2.0
master on aarch64 Linux (FMPy's) loads its binary from ``binaries/linux64``;
so x86_64 and aarch64 Linux share one folder, and an FMU carries one of them."""

TUPLES = ("aarch64-darwin", "x86_64-darwin", "aarch64-linux", "x86_64-linux")
"""The FMI 3.0 platform tuples an FMU from jaxility carries binaries for, each
under ``binaries/<tuple>/``: unlike FMI 2.0's ``linux64``, a tuple names the
instruction set, so one FMI 3.0 FMU carries both 64-bit Linux binaries."""

_LINUX64_CC = "x86_64-linux-gnu-gcc"
_MACHINES = {
    "arm64": "aarch64",
    "aarch64": "aarch64",
    "x86_64": "x86_64",
    "AMD64": "x86_64",
}


def _host_tuple() -> str:
    """This host's FMI 3.0 platform tuple."""
    import platform as _machine

    folder, _ = _platform()
    arch = _MACHINES.get(_machine.machine())
    if arch is None:
        raise TargetError(
            f"an FMI 3.0 FMU names its binary's instruction set, and "
            f"{_machine.machine()!r} is not one jaxility builds for (aarch64, x86_64)"
        )
    return f"{arch}-{'darwin' if folder == 'darwin64' else 'linux'}"


def _platform() -> tuple[str, str]:
    """FMI 2.0's binaries folder and library suffix for this host."""
    if sys.platform == "darwin":
        return "darwin64", ".dylib"
    if sys.platform.startswith("linux"):
        return "linux64", ".so"
    raise TargetError(
        f"an FMU is built for this host, and {sys.platform!r} is not one jaxility "
        "builds for (macOS or Linux)."
    )


def _continuous(system: Any, input_shapes: Sequence[Sequence[int]]) -> bool:
    """Whether a jaxonomy system holds continuous state."""
    from contextlib import ExitStack

    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree

    if len(input_shapes) != len(system.input_ports):
        return False  # discrete_step names the mismatch
    with ExitStack() as stack:
        for port, shape in zip(system.input_ports, input_shapes):
            stack.enter_context(port.fixed(jnp.zeros(tuple(shape))))
        ctx = system.create_context()
    return bool(ravel_pytree(ctx.continuous_state)[0].size)


def _plant_step(
    system: Any,
    input_shapes: Sequence[Sequence[int]],
    step_s: float | None,
    period_s: float | None,
    method: str,
) -> Any:
    """A continuous plant integrated at the step the caller states."""
    from .lowering import integrated_step

    if step_s is not None and period_s is not None and step_s != period_s:
        raise TargetError(
            f"a plant's FMU steps at its integration step: step_s={step_s!r} and "
            f"period_s={period_s!r} differ (a master may still communicate every "
            "whole number of steps)"
        )
    step = step_s if step_s is not None else period_s
    if step is None:
        name = getattr(system, "name", type(system).__name__)
        raise TargetError(
            f"{name!r} is a continuous plant with no sample time of its own: its "
            "FMU integrates it at a fixed step, so state the step (step_s=..., in "
            "seconds) and the method (method='rk4' or 'euler')"
        )
    shapes = tuple(tuple(int(n) for n in s) for s in input_shapes)
    return integrated_step(system, input_shapes=shapes, step_s=step, method=method)


def _step_build(
    source: Any,
    out: Path,
    input_shapes: Any,
    name: str | None,
    plant: tuple[float | None, float | None, str],
) -> Any:
    """A host build of a step, from a build, a step or a jaxonomy system."""
    from .builder_function import FunctionBuild, build_function
    from .lowering import DiscreteStep, discrete_step
    from .targets.registry import is_host

    if isinstance(source, FunctionBuild):
        if not is_host(source.target):
            raise TargetError(
                f"the build is for {source.target.name!r}; an FMU's binary is for "
                "this host: build the step with target='host'."
            )
        return source
    if not isinstance(source, DiscreteStep):
        if not hasattr(type(source), "create_context"):
            raise TargetError(
                f"{type(source).__name__}: an FMU is exported from a build_function "
                "host build of a discrete_step, the DiscreteStep, or a jaxonomy "
                "system (with input_shapes)."
            )
        if input_shapes is None:
            raise TargetError("export_fmu needs input_shapes for a jaxonomy system")
        if _continuous(source, input_shapes):
            source = _plant_step(source, input_shapes, *plant)
        else:
            source = discrete_step(source, input_shapes=tuple(input_shapes))
    return build_function(
        source, target="host", out_dir=out / "build", name=name or "step"
    )


def _engine_outputs(step: Any, inputs: Sequence[Any], steps: int) -> list[np.ndarray]:
    """The engine's run of the plant: each output port at ``k * period``."""
    import logging
    from contextlib import ExitStack

    import jaxonomy
    from jaxonomy.simulation import ResultsMode, ResultsOptions

    system, h = step.system, float(step.period)
    ports = list(system.output_ports)
    engine_log = logging.getLogger("jaxonomy")
    level = engine_log.level
    engine_log.setLevel(max(level, logging.WARNING))
    try:
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            result = jaxonomy.simulate(
                system,
                step.context,
                (float(step.context.time), float(step.context.time) + steps * h),
                options=jaxonomy.SimulatorOptions(rtol=ENGINE_RTOL, atol=ENGINE_ATOL),
                results_options=ResultsOptions(
                    mode=ResultsMode.fixed_interval, fixed_results_interval=h
                ),
                recorded_signals={f"y{k}": port for k, port in enumerate(ports)},
            )
    except (ValueError, TypeError) as exc:
        raise TargetError(
            f"the engine cannot run the plant on a grid of {h!r} s for its parity "
            f"check ({exc}); state a step that is a whole number of nanoseconds"
        ) from exc
    finally:
        engine_log.setLevel(level)
    return [
        np.asarray(result.outputs[f"y{k}"], dtype=np.float64)[:steps].reshape(steps, -1)
        for k in range(len(ports))
    ]


def _errors(
    engine: Sequence[np.ndarray], candidate: Sequence[np.ndarray]
) -> list[float]:
    return [
        float(np.max(np.abs(np.asarray(c).reshape(e.shape) - e))) if e.size else 0.0
        for e, c in zip(engine, candidate)
    ]


def _bounds(engine: Sequence[np.ndarray], tolerance: float, rel: float) -> list[float]:
    """Each output's bound: absolute, plus relative to its peak over the run (a
    plant that grows, or one in large units, is held to the same digits)."""
    peaks = [float(np.max(np.abs(e))) if e.size else 0.0 for e in engine]
    return [tolerance + rel * peak for peak in peaks]


def _finer_step(
    step: Any,
    method: str,
    inputs: Sequence[Any],
    steps: int,
    engine: Sequence[np.ndarray],
    bounds: Sequence[float],
    start: int = 2,
) -> tuple[float, float] | None:
    """The coarsest step ``period / k`` (``k >= start``) whose integration with
    ``method`` holds the plant: ``(step_s, worst error)``, run in JAX and read
    at the original step's instants."""
    import jax
    import jax.numpy as jnp

    from .lowering import integrated_step

    system, h = step.system, float(step.period)
    shapes = tuple(tuple(s) for s in step.in_shapes[1:])
    held = tuple(jnp.asarray(v) for v in inputs)
    for k in (1, *_FINER):
        if k < start:
            continue
        finer = h / k
        if abs(finer * 1e9 - round(finer * 1e9)) > 1e-6 or steps * k > 2_000_000:
            continue
        trial = integrated_step(
            system,
            input_shapes=shapes,
            step_s=finer,
            method=method,
            context=step.context,
        )

        def body(x: Any, _: Any, trial: Any = trial) -> tuple[Any, Any]:
            out = trial.fn(x, *held)
            return out[0], tuple(jnp.ravel(y) for y in out[1:])

        _, ys = jax.lax.scan(
            jax.jit(body), jnp.asarray(trial.initial_state), None, length=steps * k
        )
        errors = _errors(engine, [np.asarray(y)[::k] for y in ys])
        if all(e <= b for e, b in zip(errors, bounds)):
            return finer, max(errors, default=0.0)
    return None


def _plant_parity(
    step: Any,
    build: Any,
    names: Sequence[str],
    *,
    steps: int,
    inputs: Sequence[Any] | None,
    tolerance: float,
    rel_tolerance: float,
) -> PlantParity:
    """The build's C against the engine's run; refused when it does not hold."""
    import jax.numpy as jnp

    shapes = [tuple(s) for s in step.in_shapes[1:]]
    if steps < 1:
        raise TargetError(f"parity_steps must be at least 1; got {steps}")
    given = list(inputs) if inputs is not None else [np.zeros(s) for s in shapes]
    if len(given) != len(shapes):
        raise TargetError(
            f"parity_inputs gives {len(given)} values for {len(shapes)} input ports"
        )
    held = [
        jnp.asarray(np.asarray(v, dtype=np.float64).reshape(s))
        for v, s in zip(given, shapes)
    ]
    engine = _engine_outputs(step, held, steps)
    sample = tuple(np.asarray(v) for v in held)
    _, outs = build.load().run_steps(step.initial_state, [sample] * steps)
    errors = _errors(engine, outs)
    bounds = _bounds(engine, tolerance, rel_tolerance)
    results = tuple(
        OutputParity(
            name=n,
            max_abs_error=e,
            tolerance=tolerance,
            rel_tolerance=rel_tolerance,
            peak=float(np.max(np.abs(y))) if y.size else 0.0,
            bound=b,
            passed=e <= b,
        )
        for n, e, b, y in zip(names, errors, bounds, engine)
    )
    parity = PlantParity(
        method=step.method,
        step_s=float(step.period),
        steps=steps,
        inputs=tuple(tuple(float(x) for x in np.ravel(v)) for v in sample),
        engine_rtol=ENGINE_RTOL,
        engine_atol=ENGINE_ATOL,
        outputs=results,
        passed=all(r.passed for r in results),
    )
    if parity.passed:
        return parity
    worst = max(results, key=lambda r: r.max_abs_error / r.bound)
    h = parity.step_s
    finer = _finer_step(step, step.method, held, steps, engine, bounds)
    if finer is not None:
        hint = (
            f"a step of {finer[0]!r} s holds it ({finer[1]:.3g}): export with "
            f"step_s={finer[0]!r}"
        )
    else:
        hint = f"no step down to {h / _FINER[-1]!r} s holds it with {step.method}"
        other = (
            _finer_step(step, "rk4", held, steps, engine, bounds, start=1)
            if step.method != "rk4"
            else None
        )
        if other is not None:
            hint += (
                f"; with rk4 a step of {other[0]!r} s does ({other[1]:.3g}): "
                f"export with method='rk4', step_s={other[0]!r}"
            )
    raise EquivalenceError(
        f"{getattr(step.system, 'name', 'the plant')!r} integrated with "
        f"{step.method} at a fixed step of {h!r} s is {worst.max_abs_error:.3g} off "
        f"the engine's run on output {worst.name!r} (bound {worst.bound:.3g}: "
        f"{tolerance:g} + {rel_tolerance:g} of its peak {worst.peak:.3g}, {steps} "
        f"steps); {hint}"
    )


def _shape_names(name: str, shape: Sequence[int]) -> list[str]:
    """``name`` for a scalar, ``name[1] .. name[n]`` for a vector (FMI's
    structured convention counts from 1)."""
    if len(shape) == 0:
        return [name]
    return [f"{name}[{k + 1}]" for k in range(math.prod(shape))]


_SI_DERIVED = ("N", "J", "W", "Pa", "Hz", "C", "V", "ohm", "F", "H", "Wb", "T")
"""Named SI units a unit the model derives (and so leaves unnamed) is given."""
_SI_BASE = ("kg", "m", "s", "A", "K", "mol", "cd")
"""jaxonomy's ``Unit.dims`` order."""


def _unit_of(port: Any) -> str | None:
    unit = getattr(port, "units", None)
    if unit is None or getattr(unit, "is_dimensionless", False):
        return None
    label = getattr(unit, "name", None)
    if isinstance(label, str) and label and label != "dimensionless":
        return label
    # A unit the model's own rules derived carries no name: give it the SI
    # name it equals, else its base units (``kg.m.s-2``, Modelica's form).
    try:
        from jaxonomy.framework.units import parse_unit
    except ImportError:  # pragma: no cover - an older jaxonomy
        return None
    for symbol in _SI_DERIVED:
        if parse_unit(symbol) == unit:
            return symbol
    dims = getattr(unit, "dims", None)
    plain = (
        getattr(unit, "scale", 1.0) == 1.0
        and getattr(unit, "offset", 0.0) == 0.0
        and not any(getattr(unit, "currency", ()) or ())
        and getattr(unit, "physical_quantity", None) is None
    )
    if dims is None or len(dims) != len(_SI_BASE) or not plain:
        return None
    parts = [b if e == 1 else f"{b}{e}" for b, e in zip(_SI_BASE, dims) if e]
    return ".".join(parts) or None


def _port_unit(system: Any, which: str, index: int) -> str | None:
    """A port's unit: its own, else the unit of the port it exports from a
    block inside the diagram, followed down to the block that states one."""
    ports = getattr(system, which, None) or []
    if index >= len(ports):
        return None
    unit = _unit_of(ports[index])
    if unit is not None:
        return unit
    exported = getattr(
        system,
        "exported_input_ports" if which == "input_ports" else "exported_output_ports",
        None,
    )
    for (block, inner), at in (exported or {}).items():
        if at == index:
            return _port_unit(block, which, inner)
    return None


def _propagate_units(system: Any) -> None:
    """Stamp the units a diagram's blocks determine on its output ports, as
    jaxonomy's own run does; a mismatch leaves only the declared units."""
    import warnings

    try:
        from jaxonomy.framework import propagate_diagram_units
        from jaxonomy.framework.units import UnitMismatchError
    except ImportError:  # pragma: no cover - an older jaxonomy
        return
    try:
        propagate_diagram_units(system)
    except UnitMismatchError as exc:
        warnings.warn(
            f"the model's units do not agree ({exc}); the FMU carries only the "
            "units its ports declare",
            stacklevel=3,
        )


def _port_names(system: Any, which: str) -> list[str] | None:
    """The system's port names, when every one is a lowercase C identifier."""
    ports = getattr(system, which, None)
    if not ports:
        return None
    names = [getattr(p, "name", None) for p in ports]
    pattern = re.compile(r"^[a-z_][a-z0-9_]*$")
    found = [n for n in names if isinstance(n, str) and pattern.match(n)]
    return found if len(found) == len(names) else None


def _variables(
    ctl: Any, step: Any, out_shapes: Sequence[Sequence[int]]
) -> tuple[FmuVariable, ...]:
    system = step.system
    n_in = len(ctl.inputs)
    in_shapes = step.in_shapes[1 : 1 + n_in]
    if system is not None:
        _propagate_units(system)
    found: list[FmuVariable] = []

    def add(names: list[str], causality: str, variability: str, start: Any, unit: Any):
        for k, n in enumerate(names):
            found.append(
                FmuVariable(
                    name=n,
                    value_reference=len(found),
                    causality=causality,
                    variability=variability,
                    start=None if start is None else float(start[k]),
                    unit=unit,
                )
            )

    for k, ((sig, size), shape) in enumerate(zip(ctl.inputs, in_shapes)):
        unit = _port_unit(system, "input_ports", k)
        add(_shape_names(sig, shape), "input", "continuous", [0.0] * size, unit)
    for k, ((sig, _), shape) in enumerate(zip(ctl.outputs, out_shapes)):
        unit = _port_unit(system, "output_ports", k)
        add(_shape_names(sig, shape), "output", "discrete", None, unit)
    for (p, values), value in zip(ctl.params, step.param_values):
        add(_shape_names(p, value.shape), "parameter", "tunable", values, None)
    names = [v.name for v in found]
    if len(set(names)) != len(names):
        repeated = sorted({n for n in names if names.count(n) > 1})
        raise TargetError(
            f"the FMU's variables would repeat names {repeated}: give input_names "
            "and output_names that differ from each other and from the parameters"
        )
    return tuple(found)


def _integration(step: Any) -> str | None:
    """How a plant's FMU integrates it, in words; ``None`` for a discrete step."""
    method = getattr(step, "method", None)
    if method is None:
        return None
    label = {"rk4": "classic fourth-order Runge-Kutta", "euler": "explicit Euler"}
    return (
        f"A continuous-time plant integrated with {method} "
        f"({label.get(method, method)}) at a fixed step of {step.period!r} s, "
        "the inputs held over each step."
    )


def _guid(
    ctl: Any,
    variables: Sequence[FmuVariable],
    step: Any = None,
    fmi_version: str = FMI_VERSION,
) -> str:
    """A GUID from what the binary computes and its interface: the same build
    gives the same GUID, a changed one (or another jaxility) a new GUID. FMI
    3.0's instantiation token is made the same way, its version in it."""
    from . import __version__

    digest = blake3.blake3(__version__.encode())
    if fmi_version != FMI_VERSION:
        digest.update(f"fmi {fmi_version}".encode())
    digest.update(ctl.c_source)
    digest.update(repr((ctl.period_s, ctl.initial_state)).encode())
    if _integration(step) is not None:
        digest.update(str(_integration(step)).encode())
    for v in variables:
        digest.update(repr((v.name, v.causality, v.start, v.unit)).encode())
    h = digest.hexdigest()[:32]
    return "{" + f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}" + "}"


def _model_description(
    ctl: Any,
    variables: Sequence[FmuVariable],
    guid: str,
    source_files: Sequence[str],
    description: str | None = None,
) -> str:
    from . import __version__

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<fmiModelDescription",
        f'  fmiVersion="{FMI_VERSION}"',
        f"  modelName={quoteattr(ctl.name)}",
        *([f"  description={quoteattr(description)}"] if description else []),
        f'  guid="{guid}"',
        f'  generationTool="Jaxility {__version__}"',
        '  variableNamingConvention="structured"',
        '  numberOfEventIndicators="0">',
        "  <CoSimulation",
        f'    modelIdentifier="{ctl.name}"',
        '    needsExecutionTool="false"',
        '    canHandleVariableCommunicationStepSize="false"',
        '    canInterpolateInputs="false"',
        '    maxOutputDerivativeOrder="0"',
        '    canRunAsynchronuously="false"',
        '    canBeInstantiatedOnlyOncePerProcess="false"',
        '    canNotUseMemoryManagementFunctions="false"',
        '    canGetAndSetFMUstate="false"',
        '    canSerializeFMUstate="false"',
        '    providesDirectionalDerivative="false"' + (">" if source_files else "/>"),
    ]
    if source_files:
        lines.append("    <SourceFiles>")
        lines += [f'      <File name="{f}"/>' for f in source_files]
        lines += ["    </SourceFiles>", "  </CoSimulation>"]
    units = sorted({v.unit for v in variables if v.unit})
    if units:
        lines.append("  <UnitDefinitions>")
        lines += [f"    <Unit name={quoteattr(u)}/>" for u in units]
        lines.append("  </UnitDefinitions>")
    lines.append(f'  <DefaultExperiment startTime="0.0" stepSize="{ctl.period_s!r}"/>')
    lines.append("  <ModelVariables>")
    for v in variables:
        initial = ' initial="calculated"' if v.causality == "output" else ""
        lines.append(
            f"    <ScalarVariable name={quoteattr(v.name)} "
            f'valueReference="{v.value_reference}" causality="{v.causality}" '
            f'variability="{v.variability}"{initial}>'
        )
        attrs = ""
        if v.start is not None:
            attrs += f' start="{v.start!r}"'
        if v.unit:
            attrs += f" unit={quoteattr(v.unit)}"
        lines.append(f"      <Real{attrs}/>")
        lines.append("    </ScalarVariable>")
    lines.append("  </ModelVariables>")
    lines.append("  <ModelStructure>")
    outputs = [k + 1 for k, v in enumerate(variables) if v.causality == "output"]
    if outputs:
        lines.append("    <Outputs>")
        lines += [f'      <Unknown index="{i}"/>' for i in outputs]
        lines.append("    </Outputs>")
        lines.append("    <InitialUnknowns>")
        lines += [f'      <Unknown index="{i}"/>' for i in outputs]
        lines.append("    </InitialUnknowns>")
    lines.append("  </ModelStructure>")
    lines.append("</fmiModelDescription>")
    return "\n".join(lines) + "\n"


def _step_call(ctl: Any, ctl_ref: str) -> str:
    """``<name>_step(ctl, u..., y...)`` over the instance's buffers."""
    args, at = [ctl_ref], 0
    for _, size in ctl.inputs:
        args.append(f"&inst->u[{at}]")
        at += size
    at = 0
    for _, size in ctl.outputs:
        args.append(f"&inst->y[{at}]")
        at += size
    return f"{ctl.name}_step({', '.join(args)})"


def _wrapper_slots(ctl: Any, variables: Sequence[FmuVariable]) -> tuple[str, str]:
    """``(kind list, slot lines)``: each variable's kind (input 0, output 1,
    parameter 2) and the instance's buffer its value reference reads."""
    kinds = {"input": 0, "output": 1, "parameter": 2}
    slots: list[str] = []
    offset = {"input": 0, "output": 0}
    for v in variables:
        if v.causality == "input":
            slots.append(f"&inst->u[{offset['input']}]")
            offset["input"] += 1
        elif v.causality == "output":
            slots.append(f"&inst->y[{offset['output']}]")
            offset["output"] += 1
    for p, values in ctl.params:
        slots += [f"&inst->ctl.param_{p}[{k}]" for k in range(len(values))]
    kind_list = ", ".join(str(kinds[v.causality]) for v in variables) or "0"
    slot_lines = "\n".join(f"  inst->slot[{k}] = {s};" for k, s in enumerate(slots))
    return kind_list, slot_lines


def _wrapper_source(ctl: Any, variables: Sequence[FmuVariable], guid: str) -> str:
    """The FMI 2.0 co-simulation functions over ``<name>_init`` / ``_step``."""
    from .firmware import _banner

    n = ctl.name
    n_in = sum(s for _, s in ctl.inputs)
    n_out = sum(s for _, s in ctl.outputs)

    def step_call(ctl_ref: str) -> str:
        return _step_call(ctl, ctl_ref)

    kind_list, slot_lines = _wrapper_slots(ctl, variables)
    return (
        _banner(ctl)
        + f"""/*
 * FMI 2.0 co-simulation interface of {n}: the outputs are {n}_step's for
 * the current state and the inputs set (computed on a copy, the state kept);
 * one doStep of h = k * {n.upper()}_PERIOD_S runs {n}_step k times with the
 * inputs held.
 */
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "{n}/{n}.h"

#if defined(_WIN32)
#define FMI2_EXPORT __declspec(dllexport)
#else
#define FMI2_EXPORT __attribute__((visibility("default")))
#endif

/* The FMI 2.0 types (fmi2TypesPlatform.h, fmi2FunctionTypes.h). */
typedef void *fmi2Component;
typedef void *fmi2ComponentEnvironment;
typedef void *fmi2FMUstate;
typedef unsigned int fmi2ValueReference;
typedef double fmi2Real;
typedef int fmi2Integer;
typedef int fmi2Boolean;
typedef char fmi2Char;
typedef const fmi2Char *fmi2String;
typedef char fmi2Byte;
typedef enum {{
  fmi2OK, fmi2Warning, fmi2Discard, fmi2Error, fmi2Fatal, fmi2Pending
}} fmi2Status;
typedef enum {{ fmi2ModelExchange, fmi2CoSimulation }} fmi2Type;
typedef enum {{
  fmi2DoStepStatus, fmi2PendingStatus, fmi2LastSuccessfulTime, fmi2Terminated
}} fmi2StatusKind;
typedef void (*fmi2CallbackLogger)(fmi2ComponentEnvironment, fmi2String, fmi2Status,
                                   fmi2String, fmi2String, ...);
typedef void *(*fmi2CallbackAllocateMemory)(size_t, size_t);
typedef void (*fmi2CallbackFreeMemory)(void *);
typedef void (*fmi2StepFinished)(fmi2ComponentEnvironment, fmi2Status);
typedef struct {{
  fmi2CallbackLogger logger;
  fmi2CallbackAllocateMemory allocateMemory;
  fmi2CallbackFreeMemory freeMemory;
  fmi2StepFinished stepFinished;
  fmi2ComponentEnvironment componentEnvironment;
}} fmi2CallbackFunctions;

#define N_IN {n_in}
#define N_OUT {n_out}
#define N_VR {len(variables)}
#define KIND_INPUT 0
#define KIND_OUTPUT 1
#define KIND_PARAMETER 2

static const char FMU_GUID[] = "{guid}";
static const unsigned char KIND[{max(len(variables), 1)}] = {{{kind_list}}};

enum {{ MODE_INSTANTIATED, MODE_INITIALIZATION, MODE_STEP, MODE_TERMINATED }};

typedef struct {{
  {n}_t ctl;
  double u[N_IN > 0 ? N_IN : 1];
  double y[N_OUT > 0 ? N_OUT : 1];
  double *slot[N_VR > 0 ? N_VR : 1];
  long long steps;    /* periods stepped since the start time */
  double start_time;
  int mode;
  fmi2CallbackFunctions cb;
  char name[128];
}} instance_t;

static void say(instance_t *inst, fmi2Status status, const char *message) {{
  if (inst != NULL && inst->cb.logger != NULL) {{
    inst->cb.logger(inst->cb.componentEnvironment, inst->name, status,
                    status == fmi2OK ? "logAll" : "logStatusError", message);
  }}
}}

static void start(instance_t *inst) {{
  (void){n}_init(&inst->ctl);
  (void)memset(inst->u, 0, sizeof inst->u);
  (void)memset(inst->y, 0, sizeof inst->y);
  inst->steps = 0;
}}

/* The outputs for the current state and inputs: the step of a copy. */
static int outputs(instance_t *inst) {{
  {n}_t copy;
  (void)memcpy(&copy, &inst->ctl, sizeof copy);
  return {step_call("&copy")};
}}

FMI2_EXPORT const char *fmi2GetTypesPlatform(void) {{ return "default"; }}
FMI2_EXPORT const char *fmi2GetVersion(void) {{ return "{FMI_VERSION}"; }}

FMI2_EXPORT fmi2Status fmi2SetDebugLogging(fmi2Component c, fmi2Boolean loggingOn,
                                           size_t nCategories,
                                           const fmi2String categories[]) {{
  (void)loggingOn; (void)nCategories; (void)categories;
  return c == NULL ? fmi2Error : fmi2OK;
}}

FMI2_EXPORT fmi2Component fmi2Instantiate(fmi2String instanceName, fmi2Type fmuType,
                                          fmi2String fmuGUID,
                                          fmi2String fmuResourceLocation,
                                          const fmi2CallbackFunctions *functions,
                                          fmi2Boolean visible, fmi2Boolean loggingOn) {{
  instance_t *inst;
  (void)fmuResourceLocation; (void)visible; (void)loggingOn;
  if (functions == NULL) return NULL;
  if (fmuType != fmi2CoSimulation) {{
    if (functions->logger != NULL)
      functions->logger(functions->componentEnvironment, instanceName, fmi2Error,
                        "logStatusError", "{n} is a co-simulation FMU only");
    return NULL;
  }}
  if (fmuGUID == NULL || strcmp(fmuGUID, FMU_GUID) != 0) {{
    if (functions->logger != NULL)
      functions->logger(functions->componentEnvironment, instanceName, fmi2Error,
                        "logStatusError", "the GUID does not match this binary");
    return NULL;
  }}
  inst = functions->allocateMemory != NULL
             ? (instance_t *)functions->allocateMemory(1, sizeof(instance_t))
             : (instance_t *)calloc(1, sizeof(instance_t));
  if (inst == NULL) return NULL;
  (void)memset(inst, 0, sizeof *inst);
  inst->cb = *functions;
  if (instanceName != NULL) {{
    (void)strncpy(inst->name, instanceName, sizeof inst->name - 1);
  }}
{slot_lines}
  start(inst);
  inst->mode = MODE_INSTANTIATED;
  return inst;
}}

FMI2_EXPORT void fmi2FreeInstance(fmi2Component c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return;
  if (inst->cb.freeMemory != NULL) {{
    inst->cb.freeMemory(inst);
  }} else {{
    free(inst);
  }}
}}

FMI2_EXPORT fmi2Status fmi2SetupExperiment(fmi2Component c,
                                           fmi2Boolean toleranceDefined,
                                           fmi2Real tolerance, fmi2Real startTime,
                                           fmi2Boolean stopTimeDefined,
                                           fmi2Real stopTime) {{
  instance_t *inst = (instance_t *)c;
  (void)toleranceDefined; (void)tolerance; (void)stopTimeDefined; (void)stopTime;
  if (inst == NULL) return fmi2Error;
  inst->start_time = startTime;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2EnterInitializationMode(fmi2Component c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi2Error;
  inst->mode = MODE_INITIALIZATION;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2ExitInitializationMode(fmi2Component c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi2Error;
  inst->mode = MODE_STEP;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2Terminate(fmi2Component c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi2Error;
  inst->mode = MODE_TERMINATED;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2Reset(fmi2Component c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi2Error;
  start(inst);
  inst->mode = MODE_INSTANTIATED;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2GetReal(fmi2Component c, const fmi2ValueReference vr[],
                                   size_t nvr, fmi2Real value[]) {{
  instance_t *inst = (instance_t *)c;
  size_t k;
  int computed = 0;
  if (inst == NULL) return fmi2Error;
  for (k = 0; k < nvr; k++) {{
    if (vr[k] >= N_VR) {{
      say(inst, fmi2Error, "fmi2GetReal: no variable has this value reference");
      return fmi2Error;
    }}
    if (KIND[vr[k]] == KIND_OUTPUT && !computed) {{
      if (outputs(inst) != 0) {{
        say(inst, fmi2Error, "the step function returned a non-zero status");
        return fmi2Error;
      }}
      computed = 1;
    }}
    value[k] = *inst->slot[vr[k]];
  }}
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2SetReal(fmi2Component c, const fmi2ValueReference vr[],
                                   size_t nvr, const fmi2Real value[]) {{
  instance_t *inst = (instance_t *)c;
  size_t k;
  if (inst == NULL) return fmi2Error;
  for (k = 0; k < nvr; k++) {{
    if (vr[k] >= N_VR) {{
      say(inst, fmi2Error, "fmi2SetReal: no variable has this value reference");
      return fmi2Error;
    }}
    if (KIND[vr[k]] == KIND_OUTPUT) {{
      say(inst, fmi2Error, "fmi2SetReal: an output cannot be set");
      return fmi2Error;
    }}
    *inst->slot[vr[k]] = value[k];
  }}
  return fmi2OK;
}}

static fmi2Status none_of(fmi2Component c, size_t nvr, const char *what) {{
  if (c == NULL) return fmi2Error;
  if (nvr == 0) return fmi2OK;
  say((instance_t *)c, fmi2Error, what);
  return fmi2Error;
}}

FMI2_EXPORT fmi2Status fmi2GetInteger(fmi2Component c, const fmi2ValueReference vr[],
                                      size_t nvr, fmi2Integer value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no Integer variables");
}}
FMI2_EXPORT fmi2Status fmi2GetBoolean(fmi2Component c, const fmi2ValueReference vr[],
                                      size_t nvr, fmi2Boolean value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no Boolean variables");
}}
FMI2_EXPORT fmi2Status fmi2GetString(fmi2Component c, const fmi2ValueReference vr[],
                                     size_t nvr, fmi2String value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no String variables");
}}
FMI2_EXPORT fmi2Status fmi2SetInteger(fmi2Component c, const fmi2ValueReference vr[],
                                      size_t nvr, const fmi2Integer value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no Integer variables");
}}
FMI2_EXPORT fmi2Status fmi2SetBoolean(fmi2Component c, const fmi2ValueReference vr[],
                                      size_t nvr, const fmi2Boolean value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no Boolean variables");
}}
FMI2_EXPORT fmi2Status fmi2SetString(fmi2Component c, const fmi2ValueReference vr[],
                                     size_t nvr, const fmi2String value[]) {{
  (void)vr; (void)value;
  return none_of(c, nvr, "this FMU has no String variables");
}}

static fmi2Status unsupported(fmi2Component c, const char *what) {{
  say((instance_t *)c, fmi2Error, what);
  return fmi2Error;
}}

FMI2_EXPORT fmi2Status fmi2GetFMUstate(fmi2Component c, fmi2FMUstate *s) {{
  (void)s;
  return unsupported(c, "canGetAndSetFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2SetFMUstate(fmi2Component c, fmi2FMUstate s) {{
  (void)s;
  return unsupported(c, "canGetAndSetFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2FreeFMUstate(fmi2Component c, fmi2FMUstate *s) {{
  (void)s;
  return unsupported(c, "canGetAndSetFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2SerializedFMUstateSize(fmi2Component c, fmi2FMUstate s,
                                                  size_t *size) {{
  (void)s; (void)size;
  return unsupported(c, "canSerializeFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2SerializeFMUstate(fmi2Component c, fmi2FMUstate s,
                                             fmi2Byte bytes[], size_t size) {{
  (void)s; (void)bytes; (void)size;
  return unsupported(c, "canSerializeFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2DeSerializeFMUstate(fmi2Component c, const fmi2Byte bytes[],
                                               size_t size, fmi2FMUstate *s) {{
  (void)bytes; (void)size; (void)s;
  return unsupported(c, "canSerializeFMUstate is false");
}}
FMI2_EXPORT fmi2Status fmi2GetDirectionalDerivative(
    fmi2Component c, const fmi2ValueReference vUnknown[], size_t nUnknown,
    const fmi2ValueReference vKnown[], size_t nKnown, const fmi2Real dvKnown[],
    fmi2Real dvUnknown[]) {{
  (void)vUnknown; (void)nUnknown; (void)vKnown; (void)nKnown; (void)dvKnown;
  (void)dvUnknown;
  return unsupported(c, "providesDirectionalDerivative is false");
}}
FMI2_EXPORT fmi2Status fmi2SetRealInputDerivatives(fmi2Component c,
                                                   const fmi2ValueReference vr[],
                                                   size_t nvr,
                                                   const fmi2Integer order[],
                                                   const fmi2Real value[]) {{
  (void)vr; (void)order; (void)value;
  return none_of(c, nvr, "canInterpolateInputs is false");
}}
FMI2_EXPORT fmi2Status fmi2GetRealOutputDerivatives(fmi2Component c,
                                                    const fmi2ValueReference vr[],
                                                    size_t nvr,
                                                    const fmi2Integer order[],
                                                    fmi2Real value[]) {{
  (void)vr; (void)order; (void)value;
  return none_of(c, nvr, "maxOutputDerivativeOrder is 0");
}}

FMI2_EXPORT fmi2Status fmi2DoStep(fmi2Component c, fmi2Real currentCommunicationPoint,
                                  fmi2Real communicationStepSize,
                                  fmi2Boolean noSetFMUStatePriorToCurrentPoint) {{
  instance_t *inst = (instance_t *)c;
  double ratio, now;
  long long k, n;
  char message[256];
  (void)noSetFMUStatePriorToCurrentPoint;
  if (inst == NULL) return fmi2Error;
  if (inst->mode != MODE_STEP) {{
    say(inst, fmi2Error, "fmi2DoStep outside step mode");
    return fmi2Error;
  }}
  ratio = communicationStepSize / {n.upper()}_PERIOD_S;
  n = (long long)floor(ratio + 0.5);
  if (n < 1 || fabs((double)n - ratio) > 1e-9 * ratio) {{
    (void)snprintf(message, sizeof message,
                   "the communication step %.17g s is not a whole number of the "
                   "period %.17g s",
                   communicationStepSize, {n.upper()}_PERIOD_S);
    say(inst, fmi2Error, message);
    return fmi2Error;
  }}
  now = inst->start_time + (double)inst->steps * {n.upper()}_PERIOD_S;
  if (fabs(currentCommunicationPoint - now) > 1e-6 * {n.upper()}_PERIOD_S) {{
    (void)snprintf(message, sizeof message,
                   "fmi2DoStep at t = %.17g s, but the FMU is at t = %.17g s",
                   currentCommunicationPoint, now);
    say(inst, fmi2Error, message);
    return fmi2Error;
  }}
  for (k = 0; k < n; k++) {{
    if ({step_call("&inst->ctl")} != 0) {{
      say(inst, fmi2Error, "the step function returned a non-zero status");
      return fmi2Error;
    }}
  }}
  inst->steps += n;
  return fmi2OK;
}}

FMI2_EXPORT fmi2Status fmi2CancelStep(fmi2Component c) {{
  return unsupported(c, "doStep never runs asynchronously");
}}
FMI2_EXPORT fmi2Status fmi2GetStatus(fmi2Component c, const fmi2StatusKind s,
                                     fmi2Status *value) {{
  (void)s; (void)value;
  return unsupported(c, "doStep never runs asynchronously");
}}
FMI2_EXPORT fmi2Status fmi2GetRealStatus(fmi2Component c, const fmi2StatusKind s,
                                         fmi2Real *value) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi2Error;
  if (s != fmi2LastSuccessfulTime) return unsupported(c, "no such Real status");
  *value = inst->start_time + (double)inst->steps * {n.upper()}_PERIOD_S;
  return fmi2OK;
}}
FMI2_EXPORT fmi2Status fmi2GetIntegerStatus(fmi2Component c, const fmi2StatusKind s,
                                            fmi2Integer *value) {{
  (void)s; (void)value;
  return unsupported(c, "no Integer status");
}}
FMI2_EXPORT fmi2Status fmi2GetBooleanStatus(fmi2Component c, const fmi2StatusKind s,
                                            fmi2Boolean *value) {{
  if (c == NULL) return fmi2Error;
  if (s != fmi2Terminated) return unsupported(c, "no such Boolean status");
  *value = 0;
  return fmi2OK;
}}
FMI2_EXPORT fmi2Status fmi2GetStringStatus(fmi2Component c, const fmi2StatusKind s,
                                           fmi2String *value) {{
  (void)s; (void)value;
  return unsupported(c, "no String status");
}}
"""
    )


def _model_description3(
    ctl: Any,
    variables: Sequence[FmuVariable],
    token: str,
    description: str | None = None,
) -> str:
    """The FMI 3.0 description: Float64 variables (their value references the
    FMI 2.0 export's), the independent ``time`` after them, an instantiation
    token where 2.0 has a GUID."""
    from . import __version__

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<fmiModelDescription",
        '  fmiVersion="3.0"',
        f"  modelName={quoteattr(ctl.name)}",
        *([f"  description={quoteattr(description)}"] if description else []),
        f'  instantiationToken="{token}"',
        f'  generationTool="Jaxility {__version__}"',
        '  variableNamingConvention="structured">',
        "  <CoSimulation",
        f'    modelIdentifier="{ctl.name}"',
        '    needsExecutionTool="false"',
        '    canBeInstantiatedOnlyOncePerProcess="false"',
        '    canGetAndSetFMUState="false"',
        '    canSerializeFMUState="false"',
        '    providesDirectionalDerivatives="false"',
        '    providesAdjointDerivatives="false"',
        '    providesPerElementDependencies="false"',
        '    canHandleVariableCommunicationStepSize="false"',
        f'    fixedInternalStepSize="{ctl.period_s!r}"',
        '    maxOutputDerivativeOrder="0"',
        '    providesIntermediateUpdate="false"',
        '    mightReturnEarlyFromDoStep="false"',
        '    canReturnEarlyAfterIntermediateUpdate="false"',
        '    hasEventMode="false"',
        '    providesEvaluateDiscreteStates="false"/>',
    ]
    units = sorted({v.unit for v in variables if v.unit} | {"s"})
    lines.append("  <UnitDefinitions>")
    lines += [f"    <Unit name={quoteattr(u)}/>" for u in units]
    lines.append("  </UnitDefinitions>")
    lines.append(f'  <DefaultExperiment startTime="0.0" stepSize="{ctl.period_s!r}"/>')
    lines.append("  <ModelVariables>")
    for v in variables:
        attrs = (
            f'name={quoteattr(v.name)} valueReference="{v.value_reference}" '
            f'causality="{v.causality}" variability="{v.variability}"'
        )
        if v.causality == "output":
            attrs += ' initial="calculated"'
        if v.start is not None:
            attrs += f' start="{v.start!r}"'
        if v.unit:
            attrs += f" unit={quoteattr(v.unit)}"
        lines.append(f"    <Float64 {attrs}/>")
    lines.append(
        f'    <Float64 name="time" valueReference="{len(variables)}" '
        'causality="independent" variability="continuous" unit="s" '
        'description="Simulation time"/>'
    )
    lines.append("  </ModelVariables>")
    lines.append("  <ModelStructure>")
    outputs = [v.value_reference for v in variables if v.causality == "output"]
    lines += [f'    <Output valueReference="{r}"/>' for r in outputs]
    lines += [f'    <InitialUnknown valueReference="{r}"/>' for r in outputs]
    lines.append("  </ModelStructure>")
    lines.append("</fmiModelDescription>")
    return "\n".join(lines) + "\n"


def _build_description3(ctl: Any, files: Sequence[str]) -> str:
    """``sources/buildDescription.xml``: FMI 3.0 lists the C there, not in
    the model description."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<fmiBuildDescription fmiVersion="3.0">',
        f'  <BuildConfiguration modelIdentifier="{ctl.name}">',
        '    <SourceFileSet language="C99">',
        '      <PreprocessorDefinition name="CASADI_SYMBOL_EXPORT" value=""/>',
        *[f'      <SourceFile name="{f}"/>' for f in files],
        "    </SourceFileSet>",
        "  </BuildConfiguration>",
        "</fmiBuildDescription>",
    ]
    return "\n".join(lines) + "\n"


def _none3(kind: str, getter: bool) -> str:
    """An FMI 3.0 get or set of a type the FMU has no variable of."""
    word = "Get" if getter else "Set"
    const = "" if getter else "const "
    return (
        f"FMI3_EXPORT fmi3Status fmi3{word}{kind}(fmi3Instance c,\n"
        f"    const fmi3ValueReference vr[], size_t nvr, {const}fmi3{kind} values[],\n"
        "    size_t nValues) {\n"
        "  (void)vr; (void)values; (void)nValues;\n"
        f'  return none_of(c, nvr, "this FMU has no {kind} variables");\n'
        "}\n"
    )


_FMI3_UNSUPPORTED = (
    (
        "fmi3Instance fmi3InstantiateModelExchange(fmi3String instanceName,\n"
        "    fmi3String instantiationToken, fmi3String resourcePath,\n"
        "    fmi3Boolean visible,\n"
        "    fmi3Boolean loggingOn, fmi3InstanceEnvironment instanceEnvironment,\n"
        "    fmi3LogMessageCallback logMessage)",
        "(void)instantiationToken; (void)resourcePath; (void)visible;\n"
        "  (void)loggingOn;\n"
        "  if (logMessage != NULL)\n"
        '    logMessage(instanceEnvironment, fmi3Error, "logStatusError",\n'
        '               "@N@ is a co-simulation FMU only");\n'
        "  (void)instanceName;\n  return NULL;",
    ),
    (
        "fmi3Instance fmi3InstantiateScheduledExecution(fmi3String instanceName,\n"
        "    fmi3String instantiationToken, fmi3String resourcePath,\n"
        "    fmi3Boolean visible,\n"
        "    fmi3Boolean loggingOn, fmi3InstanceEnvironment instanceEnvironment,\n"
        "    fmi3LogMessageCallback logMessage, fmi3ClockUpdateCallback clockUpdate,\n"
        "    fmi3LockPreemptionCallback lockPreemption,\n"
        "    fmi3UnlockPreemptionCallback unlockPreemption)",
        "(void)instantiationToken; (void)resourcePath; (void)visible;\n"
        "  (void)loggingOn;\n"
        "  (void)clockUpdate; (void)lockPreemption; (void)unlockPreemption;\n"
        "  if (logMessage != NULL)\n"
        '    logMessage(instanceEnvironment, fmi3Error, "logStatusError",\n'
        '               "@N@ is a co-simulation FMU only");\n'
        "  (void)instanceName;\n  return NULL;",
    ),
)

_FMI3_REFUSED = (
    # (signature after "fmi3Status ", the arguments to void, why)
    ("fmi3EnterEventMode(fmi3Instance c)", "", "hasEventMode is false"),
    ("fmi3EnterStepMode(fmi3Instance c)", "", "hasEventMode is false"),
    (
        "fmi3GetBinary(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    size_t valueSizes[], fmi3Binary values[], size_t nValues)",
        "(void)vr; (void)nvr; (void)valueSizes; (void)values; (void)nValues;",
        "this FMU has no Binary variables",
    ),
    (
        "fmi3SetBinary(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    const size_t valueSizes[], const fmi3Binary values[], size_t nValues)",
        "(void)vr; (void)nvr; (void)valueSizes; (void)values; (void)nValues;",
        "this FMU has no Binary variables",
    ),
    (
        "fmi3GetClock(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    fmi3Clock values[])",
        "(void)vr; (void)nvr; (void)values;",
        "this FMU has no clocks",
    ),
    (
        "fmi3SetClock(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    const fmi3Clock values[])",
        "(void)vr; (void)nvr; (void)values;",
        "this FMU has no clocks",
    ),
    (
        "fmi3GetNumberOfVariableDependencies(fmi3Instance c, fmi3ValueReference vr,\n"
        "    size_t *n)",
        "(void)vr; (void)n;",
        "providesPerElementDependencies is false",
    ),
    (
        "fmi3GetVariableDependencies(fmi3Instance c, fmi3ValueReference dependent,\n"
        "    size_t elementIndicesOfDependent[], fmi3ValueReference independents[],\n"
        "    size_t elementIndicesOfIndependents[], fmi3DependencyKind kinds[],\n"
        "    size_t n)",
        "(void)dependent; (void)elementIndicesOfDependent; (void)independents;\n"
        "  (void)elementIndicesOfIndependents; (void)kinds; (void)n;",
        "providesPerElementDependencies is false",
    ),
    (
        "fmi3GetFMUState(fmi3Instance c, fmi3FMUState *s)",
        "(void)s;",
        "canGetAndSetFMUState is false",
    ),
    (
        "fmi3SetFMUState(fmi3Instance c, fmi3FMUState s)",
        "(void)s;",
        "canGetAndSetFMUState is false",
    ),
    (
        "fmi3FreeFMUState(fmi3Instance c, fmi3FMUState *s)",
        "(void)s;",
        "canGetAndSetFMUState is false",
    ),
    (
        "fmi3SerializedFMUStateSize(fmi3Instance c, fmi3FMUState s, size_t *size)",
        "(void)s; (void)size;",
        "canSerializeFMUState is false",
    ),
    (
        "fmi3SerializeFMUState(fmi3Instance c, fmi3FMUState s, fmi3Byte bytes[],\n"
        "    size_t size)",
        "(void)s; (void)bytes; (void)size;",
        "canSerializeFMUState is false",
    ),
    (
        "fmi3DeserializeFMUState(fmi3Instance c, const fmi3Byte bytes[], size_t size,\n"
        "    fmi3FMUState *s)",
        "(void)bytes; (void)size; (void)s;",
        "canSerializeFMUState is false",
    ),
    (
        "fmi3GetDirectionalDerivative(fmi3Instance c, const fmi3ValueReference u[],\n"
        "    size_t nu, const fmi3ValueReference k[], size_t nk,\n"
        "    const fmi3Float64 seed[],\n"
        "    size_t ns, fmi3Float64 sensitivity[], size_t nsens)",
        "(void)u; (void)nu; (void)k; (void)nk; (void)seed; (void)ns;\n"
        "  (void)sensitivity; (void)nsens;",
        "providesDirectionalDerivatives is false",
    ),
    (
        "fmi3GetAdjointDerivative(fmi3Instance c, const fmi3ValueReference u[],\n"
        "    size_t nu, const fmi3ValueReference k[], size_t nk,\n"
        "    const fmi3Float64 seed[],\n"
        "    size_t ns, fmi3Float64 sensitivity[], size_t nsens)",
        "(void)u; (void)nu; (void)k; (void)nk; (void)seed; (void)ns;\n"
        "  (void)sensitivity; (void)nsens;",
        "providesAdjointDerivatives is false",
    ),
    (
        "fmi3EnterConfigurationMode(fmi3Instance c)",
        "",
        "this FMU has no structural parameters",
    ),
    (
        "fmi3ExitConfigurationMode(fmi3Instance c)",
        "",
        "this FMU has no structural parameters",
    ),
    (
        "fmi3GetIntervalDecimal(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr, fmi3Float64 intervals[], fmi3IntervalQualifier q[])",
        "(void)vr; (void)nvr; (void)intervals; (void)q;",
        "this FMU has no clocks",
    ),
    (
        "fmi3GetIntervalFraction(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr, fmi3UInt64 counters[], fmi3UInt64 resolutions[],\n"
        "    fmi3IntervalQualifier q[])",
        "(void)vr; (void)nvr; (void)counters; (void)resolutions; (void)q;",
        "this FMU has no clocks",
    ),
    (
        "fmi3GetShiftDecimal(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    fmi3Float64 shifts[])",
        "(void)vr; (void)nvr; (void)shifts;",
        "this FMU has no clocks",
    ),
    (
        "fmi3GetShiftFraction(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    fmi3UInt64 counters[], fmi3UInt64 resolutions[])",
        "(void)vr; (void)nvr; (void)counters; (void)resolutions;",
        "this FMU has no clocks",
    ),
    (
        "fmi3SetIntervalDecimal(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr, const fmi3Float64 intervals[])",
        "(void)vr; (void)nvr; (void)intervals;",
        "this FMU has no clocks",
    ),
    (
        "fmi3SetIntervalFraction(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr, const fmi3UInt64 counters[], const fmi3UInt64 resolutions[])",
        "(void)vr; (void)nvr; (void)counters; (void)resolutions;",
        "this FMU has no clocks",
    ),
    (
        "fmi3SetShiftDecimal(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    const fmi3Float64 shifts[])",
        "(void)vr; (void)nvr; (void)shifts;",
        "this FMU has no clocks",
    ),
    (
        "fmi3SetShiftFraction(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr,\n"
        "    const fmi3UInt64 counters[], const fmi3UInt64 resolutions[])",
        "(void)vr; (void)nvr; (void)counters; (void)resolutions;",
        "this FMU has no clocks",
    ),
    (
        "fmi3EvaluateDiscreteStates(fmi3Instance c)",
        "",
        "providesEvaluateDiscreteStates is false",
    ),
    (
        "fmi3UpdateDiscreteStates(fmi3Instance c, fmi3Boolean *needUpdate,\n"
        "    fmi3Boolean *terminate, fmi3Boolean *nominalsChanged,\n"
        "    fmi3Boolean *valuesChanged, fmi3Boolean *nextEventTimeDefined,\n"
        "    fmi3Float64 *nextEventTime)",
        "(void)needUpdate; (void)terminate; (void)nominalsChanged;\n"
        "  (void)valuesChanged;\n"
        "  (void)nextEventTimeDefined; (void)nextEventTime;",
        "hasEventMode is false",
    ),
    ("fmi3EnterContinuousTimeMode(fmi3Instance c)", "", "a co-simulation FMU only"),
    (
        "fmi3CompletedIntegratorStep(fmi3Instance c, fmi3Boolean noSetPrior,\n"
        "    fmi3Boolean *enterEventMode, fmi3Boolean *terminate)",
        "(void)noSetPrior; (void)enterEventMode; (void)terminate;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3SetTime(fmi3Instance c, fmi3Float64 time)",
        "(void)time;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3SetContinuousStates(fmi3Instance c, const fmi3Float64 x[], size_t nx)",
        "(void)x; (void)nx;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetContinuousStateDerivatives(fmi3Instance c, fmi3Float64 dx[],\n"
        "    size_t nx)",
        "(void)dx; (void)nx;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetEventIndicators(fmi3Instance c, fmi3Float64 z[], size_t nz)",
        "(void)z; (void)nz;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetContinuousStates(fmi3Instance c, fmi3Float64 x[], size_t nx)",
        "(void)x; (void)nx;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetNominalsOfContinuousStates(fmi3Instance c, fmi3Float64 nominals[],\n"
        "    size_t nx)",
        "(void)nominals; (void)nx;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetNumberOfEventIndicators(fmi3Instance c, size_t *nz)",
        "(void)nz;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetNumberOfContinuousStates(fmi3Instance c, size_t *nx)",
        "(void)nx;",
        "a co-simulation FMU only",
    ),
    (
        "fmi3GetOutputDerivatives(fmi3Instance c, const fmi3ValueReference vr[],\n"
        "    size_t nvr, const fmi3Int32 orders[], fmi3Float64 values[],\n"
        "    size_t nValues)",
        "(void)vr; (void)nvr; (void)orders; (void)values; (void)nValues;",
        "maxOutputDerivativeOrder is 0",
    ),
    (
        "fmi3ActivateModelPartition(fmi3Instance c, fmi3ValueReference clock,\n"
        "    fmi3Float64 activationTime)",
        "(void)clock; (void)activationTime;",
        "a co-simulation FMU only",
    ),
)


def _wrapper3_source(ctl: Any, variables: Sequence[FmuVariable], token: str) -> str:
    """The FMI 3.0 co-simulation functions over ``<name>_init`` / ``_step``:
    the 2.0 wrapper's semantics, every FMI 3.0 function exported."""
    from .firmware import _banner

    n = ctl.name
    n_in = sum(s for _, s in ctl.inputs)
    n_out = sum(s for _, s in ctl.outputs)
    kind_list, slot_lines = _wrapper_slots(ctl, variables)
    period = f"{n.upper()}_PERIOD_S"
    none_types = (
        "Float32",
        "Int8",
        "UInt8",
        "Int16",
        "UInt16",
        "Int32",
        "UInt32",
        "Int64",
        "UInt64",
        "Boolean",
        "String",
    )
    nones = "".join(_none3(k, g) for k in none_types for g in (True, False))
    unsupported = "".join(
        f"FMI3_EXPORT {sig} {{\n  {body.replace('@N@', n)}\n}}\n"
        for sig, body in _FMI3_UNSUPPORTED
    )
    refused = "".join(
        f"FMI3_EXPORT fmi3Status {sig} {{\n"
        + (f"  {void}\n" if void else "")
        + f'  return unsupported(c, "{why}");\n}}\n'
        for sig, void, why in _FMI3_REFUSED
    )
    return (
        _banner(ctl)
        + f"""/*
 * FMI 3.0 co-simulation interface of {n}: the outputs are {n}_step's for
 * the current state and the inputs set (computed on a copy, the state kept);
 * one doStep of h = k * {period} runs {n}_step k times with the inputs held.
 * The independent variable time has the value reference after the others.
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "{n}/{n}.h"

#if defined(_WIN32)
#define FMI3_EXPORT __declspec(dllexport)
#else
#define FMI3_EXPORT __attribute__((visibility("default")))
#endif

/* The FMI 3.0 types (fmi3PlatformTypes.h, fmi3FunctionTypes.h). */
typedef void *fmi3Instance;
typedef void *fmi3InstanceEnvironment;
typedef void *fmi3FMUState;
typedef uint32_t fmi3ValueReference;
typedef float fmi3Float32;
typedef double fmi3Float64;
typedef int8_t fmi3Int8;
typedef uint8_t fmi3UInt8;
typedef int16_t fmi3Int16;
typedef uint16_t fmi3UInt16;
typedef int32_t fmi3Int32;
typedef uint32_t fmi3UInt32;
typedef int64_t fmi3Int64;
typedef uint64_t fmi3UInt64;
typedef bool fmi3Boolean;
typedef char fmi3Char;
typedef const fmi3Char *fmi3String;
typedef uint8_t fmi3Byte;
typedef const fmi3Byte *fmi3Binary;
typedef bool fmi3Clock;
typedef enum {{ fmi3OK, fmi3Warning, fmi3Discard, fmi3Error, fmi3Fatal }} fmi3Status;
typedef enum {{
  fmi3Independent, fmi3Constant, fmi3Fixed, fmi3Tunable, fmi3Discrete, fmi3Dependent
}} fmi3DependencyKind;
typedef enum {{
  fmi3IntervalNotYetKnown, fmi3IntervalUnchanged, fmi3IntervalChanged
}} fmi3IntervalQualifier;
typedef void (*fmi3LogMessageCallback)(fmi3InstanceEnvironment, fmi3Status,
                                       fmi3String, fmi3String);
typedef void (*fmi3ClockUpdateCallback)(fmi3InstanceEnvironment);
typedef void (*fmi3IntermediateUpdateCallback)(
    fmi3InstanceEnvironment, fmi3Float64, fmi3Boolean, fmi3Boolean, fmi3Boolean,
    fmi3Boolean, fmi3Boolean *, fmi3Float64 *);
typedef void (*fmi3LockPreemptionCallback)(void);
typedef void (*fmi3UnlockPreemptionCallback)(void);

#define N_IN {n_in}
#define N_OUT {n_out}
#define N_VR {len(variables)}
#define VR_TIME N_VR
#define KIND_INPUT 0
#define KIND_OUTPUT 1
#define KIND_PARAMETER 2

static const char FMU_TOKEN[] = "{token}";
static const unsigned char KIND[{max(len(variables), 1)}] = {{{kind_list}}};

enum {{ MODE_INSTANTIATED, MODE_INITIALIZATION, MODE_STEP, MODE_TERMINATED }};

typedef struct {{
  {n}_t ctl;
  double u[N_IN > 0 ? N_IN : 1];
  double y[N_OUT > 0 ? N_OUT : 1];
  double *slot[N_VR > 0 ? N_VR : 1];
  long long steps;    /* periods stepped since the start time */
  double start_time;
  int mode;
  fmi3InstanceEnvironment env;
  fmi3LogMessageCallback log;
}} instance_t;

static void say(instance_t *inst, fmi3Status status, const char *message) {{
  if (inst != NULL && inst->log != NULL) {{
    inst->log(inst->env, status, status == fmi3OK ? "logAll" : "logStatusError",
              message);
  }}
}}

static void start(instance_t *inst) {{
  (void){n}_init(&inst->ctl);
  (void)memset(inst->u, 0, sizeof inst->u);
  (void)memset(inst->y, 0, sizeof inst->y);
  inst->steps = 0;
}}

/* The outputs for the current state and inputs: the step of a copy. */
static int outputs(instance_t *inst) {{
  {n}_t copy;
  (void)memcpy(&copy, &inst->ctl, sizeof copy);
  return {_step_call(ctl, "&copy")};
}}

static double now(const instance_t *inst) {{
  return inst->start_time + (double)inst->steps * {period};
}}

static fmi3Status none_of(fmi3Instance c, size_t nvr, const char *what) {{
  if (c == NULL) return fmi3Error;
  if (nvr == 0) return fmi3OK;
  say((instance_t *)c, fmi3Error, what);
  return fmi3Error;
}}

static fmi3Status unsupported(fmi3Instance c, const char *what) {{
  say((instance_t *)c, fmi3Error, what);
  return fmi3Error;
}}

FMI3_EXPORT const char *fmi3GetVersion(void) {{ return "3.0"; }}

FMI3_EXPORT fmi3Status fmi3SetDebugLogging(fmi3Instance c, fmi3Boolean loggingOn,
                                           size_t nCategories,
                                           const fmi3String categories[]) {{
  (void)loggingOn; (void)nCategories; (void)categories;
  return c == NULL ? fmi3Error : fmi3OK;
}}

FMI3_EXPORT fmi3Instance fmi3InstantiateCoSimulation(
    fmi3String instanceName, fmi3String instantiationToken, fmi3String resourcePath,
    fmi3Boolean visible, fmi3Boolean loggingOn, fmi3Boolean eventModeUsed,
    fmi3Boolean earlyReturnAllowed,
    const fmi3ValueReference requiredIntermediateVariables[],
    size_t nRequiredIntermediateVariables, fmi3InstanceEnvironment instanceEnvironment,
    fmi3LogMessageCallback logMessage,
    fmi3IntermediateUpdateCallback intermediateUpdate) {{
  instance_t *inst;
  (void)instanceName; (void)resourcePath; (void)visible; (void)loggingOn;
  (void)earlyReturnAllowed; (void)requiredIntermediateVariables;
  (void)nRequiredIntermediateVariables; (void)intermediateUpdate;
  if (eventModeUsed) {{
    if (logMessage != NULL)
      logMessage(instanceEnvironment, fmi3Error, "logStatusError",
                 "{n} has no event mode (hasEventMode is false)");
    return NULL;
  }}
  if (instantiationToken == NULL || strcmp(instantiationToken, FMU_TOKEN) != 0) {{
    if (logMessage != NULL)
      logMessage(instanceEnvironment, fmi3Error, "logStatusError",
                 "the instantiation token does not match this binary");
    return NULL;
  }}
  inst = (instance_t *)calloc(1, sizeof(instance_t));
  if (inst == NULL) return NULL;
  inst->env = instanceEnvironment;
  inst->log = logMessage;
{slot_lines}
  start(inst);
  inst->mode = MODE_INSTANTIATED;
  return inst;
}}

{unsupported}
FMI3_EXPORT void fmi3FreeInstance(fmi3Instance c) {{
  free(c);
}}

FMI3_EXPORT fmi3Status fmi3EnterInitializationMode(fmi3Instance c,
                                                   fmi3Boolean toleranceDefined,
                                                   fmi3Float64 tolerance,
                                                   fmi3Float64 startTime,
                                                   fmi3Boolean stopTimeDefined,
                                                   fmi3Float64 stopTime) {{
  instance_t *inst = (instance_t *)c;
  (void)toleranceDefined; (void)tolerance; (void)stopTimeDefined; (void)stopTime;
  if (inst == NULL) return fmi3Error;
  inst->start_time = startTime;
  inst->mode = MODE_INITIALIZATION;
  return fmi3OK;
}}

FMI3_EXPORT fmi3Status fmi3ExitInitializationMode(fmi3Instance c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi3Error;
  inst->mode = MODE_STEP;
  return fmi3OK;
}}

FMI3_EXPORT fmi3Status fmi3Terminate(fmi3Instance c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi3Error;
  inst->mode = MODE_TERMINATED;
  return fmi3OK;
}}

FMI3_EXPORT fmi3Status fmi3Reset(fmi3Instance c) {{
  instance_t *inst = (instance_t *)c;
  if (inst == NULL) return fmi3Error;
  start(inst);
  inst->mode = MODE_INSTANTIATED;
  return fmi3OK;
}}

FMI3_EXPORT fmi3Status fmi3GetFloat64(fmi3Instance c, const fmi3ValueReference vr[],
                                      size_t nvr, fmi3Float64 values[],
                                      size_t nValues) {{
  instance_t *inst = (instance_t *)c;
  size_t k;
  int computed = 0;
  if (inst == NULL) return fmi3Error;
  if (nValues != nvr) {{
    say(inst, fmi3Error, "fmi3GetFloat64: one value per scalar variable");
    return fmi3Error;
  }}
  for (k = 0; k < nvr; k++) {{
    if (vr[k] == VR_TIME) {{
      values[k] = now(inst);
      continue;
    }}
    if (vr[k] >= N_VR) {{
      say(inst, fmi3Error, "fmi3GetFloat64: no variable has this value reference");
      return fmi3Error;
    }}
    if (KIND[vr[k]] == KIND_OUTPUT && !computed) {{
      if (outputs(inst) != 0) {{
        say(inst, fmi3Error, "the step function returned a non-zero status");
        return fmi3Error;
      }}
      computed = 1;
    }}
    values[k] = *inst->slot[vr[k]];
  }}
  return fmi3OK;
}}

FMI3_EXPORT fmi3Status fmi3SetFloat64(fmi3Instance c, const fmi3ValueReference vr[],
                                      size_t nvr, const fmi3Float64 values[],
                                      size_t nValues) {{
  instance_t *inst = (instance_t *)c;
  size_t k;
  if (inst == NULL) return fmi3Error;
  if (nValues != nvr) {{
    say(inst, fmi3Error, "fmi3SetFloat64: one value per scalar variable");
    return fmi3Error;
  }}
  for (k = 0; k < nvr; k++) {{
    if (vr[k] == VR_TIME) {{
      say(inst, fmi3Error, "fmi3SetFloat64: time is independent, not set");
      return fmi3Error;
    }}
    if (vr[k] >= N_VR) {{
      say(inst, fmi3Error, "fmi3SetFloat64: no variable has this value reference");
      return fmi3Error;
    }}
    if (KIND[vr[k]] == KIND_OUTPUT) {{
      say(inst, fmi3Error, "fmi3SetFloat64: an output cannot be set");
      return fmi3Error;
    }}
    *inst->slot[vr[k]] = values[k];
  }}
  return fmi3OK;
}}

{nones}
{refused}
FMI3_EXPORT fmi3Status fmi3DoStep(fmi3Instance c,
                                  fmi3Float64 currentCommunicationPoint,
                                  fmi3Float64 communicationStepSize,
                                  fmi3Boolean noSetFMUStatePriorToCurrentPoint,
                                  fmi3Boolean *eventHandlingNeeded,
                                  fmi3Boolean *terminateSimulation,
                                  fmi3Boolean *earlyReturn,
                                  fmi3Float64 *lastSuccessfulTime) {{
  instance_t *inst = (instance_t *)c;
  double ratio;
  long long k, n;
  char message[256];
  (void)noSetFMUStatePriorToCurrentPoint;
  if (inst == NULL) return fmi3Error;
  if (eventHandlingNeeded != NULL) *eventHandlingNeeded = false;
  if (terminateSimulation != NULL) *terminateSimulation = false;
  if (earlyReturn != NULL) *earlyReturn = false;
  if (lastSuccessfulTime != NULL) *lastSuccessfulTime = now(inst);
  if (inst->mode != MODE_STEP) {{
    say(inst, fmi3Error, "fmi3DoStep outside step mode");
    return fmi3Error;
  }}
  ratio = communicationStepSize / {period};
  n = (long long)floor(ratio + 0.5);
  if (n < 1 || fabs((double)n - ratio) > 1e-9 * ratio) {{
    (void)snprintf(message, sizeof message,
                   "the communication step %.17g s is not a whole number of the "
                   "period %.17g s",
                   communicationStepSize, {period});
    say(inst, fmi3Error, message);
    return fmi3Error;
  }}
  if (fabs(currentCommunicationPoint - now(inst)) > 1e-6 * {period}) {{
    (void)snprintf(message, sizeof message,
                   "fmi3DoStep at t = %.17g s, but the FMU is at t = %.17g s",
                   currentCommunicationPoint, now(inst));
    say(inst, fmi3Error, message);
    return fmi3Error;
  }}
  for (k = 0; k < n; k++) {{
    if ({_step_call(ctl, "&inst->ctl")} != 0) {{
      say(inst, fmi3Error, "the step function returned a non-zero status");
      return fmi3Error;
    }}
  }}
  inst->steps += n;
  if (lastSuccessfulTime != NULL) *lastSuccessfulTime = now(inst);
  return fmi3OK;
}}
"""
    )


def _link_flags(name: str, suffix: str) -> list[str]:
    """Name the library by itself (not its path) and strip local symbols."""
    if suffix == ".dylib":
        return [f"-Wl,-install_name,@rpath/{name}{suffix}", "-Wl,-x"]
    return [f"-Wl,-soname,{name}{suffix}", "-s"]


def _compile(
    compiler: str,
    sources: Mapping[str, bytes],
    name: str,
    suffix: str,
    timeout_s: float,
    image: str | None = None,
) -> bytes:
    from .builder_function import HOST_CFLAGS

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, data in sources.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)
        units = sorted(rel for rel in sources if rel.endswith(".c"))
        argv = [
            compiler,
            *HOST_CFLAGS,
            "-fvisibility=hidden",
            "-DCASADI_SYMBOL_EXPORT=",
            *units,
            "-o",
            f"{name}{suffix}",
            *_link_flags(name, suffix),
            "-lm",
        ]
        if image is not None:
            from .toolchain_image import in_image

            argv = in_image(image, argv, cwd=root)
        done = subprocess.run(
            argv, cwd=root, capture_output=True, text=True, timeout=timeout_s
        )
        if done.returncode != 0:
            raise ToolchainError(
                f"compiling the FMU binary of {name} failed ({done.returncode}):\n"
                f"{done.stderr[-2000:]}"
            )
        return (root / f"{name}{suffix}").read_bytes()


def _platform_compiler(platform: str) -> tuple[str, str | None, str, str]:
    """``(compiler, image or None, version, where)`` for another platform's
    binary; refused by name when this machine has no compiler for it."""
    import shutil

    from .builder_cross import verify_toolchain_installed
    from .targets import PI5
    from .toolchain_image import ENV, image_for, image_platform

    if platform == "aarch64-linux":
        cc = PI5.toolchain.name
        version = verify_toolchain_installed(PI5)  # in the image when it is there
        image = image_for(cc)
        where = (
            "this host"
            if image is None
            else f"the {image} image's {image_platform(image)} container"
        )
        return cc, image, version, where
    if platform in ("linux64", "x86_64-linux"):
        if shutil.which(_LINUX64_CC) is None:
            raise ToolchainError(
                f"no compiler for {platform} (x86_64 Linux) on this machine: "
                f"{_LINUX64_CC} is not on PATH, and the toolchain image ({ENV}) "
                "builds for aarch64 only; nothing is downloaded"
            )
        done = subprocess.run(
            [_LINUX64_CC, "-dumpfullversion"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return _LINUX64_CC, None, done.stdout.strip() or "unknown", "this host"
    raise ToolchainError(
        f"no compiler for {platform} on this machine: a {platform} binary is built "
        "on its own host"
    )


def _platforms(asked: Sequence[str] | None, host: str) -> list[str]:
    """The host's platform first, then the others asked, each once; two that
    FMI 2.0 puts in one folder are refused."""
    out = [host]
    for p in asked or ():
        if p not in PLATFORMS:
            raise TargetError(
                f"an FMU from jaxility carries binaries for {', '.join(PLATFORMS)}; "
                f"{p!r} is not one of them"
            )
        if p in out:
            continue
        taken = next((q for q in out if FOLDERS[q] == FOLDERS[p]), None)
        if taken is not None:
            raise TargetError(
                f"FMI 2.0 has one folder for 64-bit Linux, binaries/"
                f"{FOLDERS[p]}, whatever the instruction set: {taken!r} has it, "
                f"so this FMU cannot also carry {p!r}"
            )
        out.append(p)
    return out


def _tuples(asked: Sequence[str] | None, host: str) -> list[str]:
    """FMI 3.0: the host's platform tuple first, then the others asked, each
    once; FMI 2.0's platform names are refused, naming the tuples."""
    out = [host]
    for p in asked or ():
        if p in PLATFORMS and p not in TUPLES:
            raise TargetError(
                f"{p!r} is FMI 2.0's platform name; an FMI 3.0 FMU names each "
                "binary by its platform tuple, the instruction set with it: "
                "x86_64-linux or aarch64-linux for 64-bit Linux, aarch64-darwin "
                "or x86_64-darwin for macOS"
            )
        if p not in TUPLES:
            raise TargetError(
                f"an FMI 3.0 FMU from jaxility carries binaries for "
                f"{', '.join(TUPLES)}; {p!r} is not one of them"
            )
        if p not in out:
            out.append(p)
    return out


def _zip(members: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as fmu:
        for rel in sorted(members):
            info = zipfile.ZipInfo(rel, date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            fmu.writestr(info, members[rel])
    return buffer.getvalue()


def export_fmu(
    source: Any,
    out_dir: Path | str,
    *,
    name: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    period_s: float | None = None,
    sources: bool = False,
    input_shapes: Sequence[Sequence[int]] | None = None,
    build_timestamp_utc: int | None = None,
    timeout_s: float = 120.0,
    step_s: float | None = None,
    method: str = "rk4",
    tolerance: float = 1e-6,
    rel_tolerance: float = 1e-6,
    parity_steps: int = 1000,
    parity_inputs: Sequence[Any] | None = None,
    platforms: Sequence[str] | None = None,
    fmi_version: str = FMI_VERSION,
) -> FmuExport:
    """Write an FMI 2.0 (or 3.0) co-simulation FMU of a built step, and its
    manifest.

    Args
    ----
    source
        A :func:`jaxility.build_function` host build of a
        :func:`~jaxility.lowering.discrete_step` or an
        :func:`~jaxility.lowering.integrated_step`; or the step itself, or a
        jaxonomy system (then ``input_shapes``), built here for the host into
        ``out_dir/build``. A system with continuous state is a plant, and is
        integrated at ``step_s`` with ``method``.
    out_dir
        An empty (or new) directory: it gets ``<name>.fmu`` and
        ``manifest.json``.
    name, input_names, output_names, period_s
        As for :func:`jaxility.firmware.controller_of`: the model identifier,
        the variables' names (a vector signal ``x`` of ``n`` elements gives
        ``x[1]`` .. ``x[n]``) and the communication step (default the step's
        period; a stateless law has none, so pass it). The names default to
        the system's port names when each is a lowercase C identifier, else
        ``u0, u1, ...`` and ``y0, y1, ...``.
    sources
        Also ship the C the binary was compiled from under ``sources/``
        (listed in ``modelDescription.xml``). Off by default: the FMU then
        holds only ``modelDescription.xml`` and its binary.
    input_shapes
        For a jaxonomy system: the shape of each input port.
    build_timestamp_utc
        The manifest's timestamp (outside its content hash).
    timeout_s
        Compiler timeout.
    step_s, method
        For a continuous plant: the fixed integration step in seconds (a
        whole number of nanoseconds; ``period_s`` may give it instead) and
        the method, ``"rk4"`` (default) or ``"euler"``. The step is the FMU's
        period. A plant has no sample time of its own, so one of them is
        required.
    tolerance, rel_tolerance, parity_steps, parity_inputs
        For a continuous plant: each output's error against the engine's run
        is bound by ``tolerance + rel_tolerance * peak``, its peak the largest
        magnitude over the run (both ``1e-6`` by default); the steps compared
        (default 1000), and each input port's held value (default zero).
    platforms
        Other platforms to carry a binary for, beside the host's (always
        built): ``"aarch64-linux"`` (the pinned aarch64 Linux compiler, in the
        toolchain image when it is not on ``PATH``) or ``"linux64"`` (an
        x86_64 Linux compiler on ``PATH``), either under ``binaries/linux64``
        (FMI 2.0's one 64-bit Linux folder: one of the two, and neither on a
        Linux build host, whose own binary is there). Any other is refused by
        name. For FMI 3.0, platform tuples (:data:`TUPLES`): ``"aarch64-linux"``
        and ``"x86_64-linux"`` (the same compilers), each under its own
        ``binaries/<tuple>/``, so both can be carried; FMI 2.0's names are
        refused, naming the tuples.
    fmi_version
        ``"2.0"`` (the default, which more tools read) or ``"3.0"``: the
        description to FMI 3.0's schema (``Float64`` variables, an
        ``instantiationToken``, the independent ``time`` after the other value
        references, which are 2.0's), every FMI 3.0 function exported over the
        same step, and each binary under its platform tuple. The C, the step
        semantics and what the FMU cannot do are 2.0's; ``sources=True`` lists
        the C in ``sources/buildDescription.xml``, as FMI 3.0 asks.

    Returns
    -------
    FmuExport

    Raises
    ------
    TargetError
        ``source`` is not a step or a host build of one; ``out_dir`` is not
        empty; names repeat or are not C identifiers; there is no period; an
        FMI version or a platform jaxility does not write.
    CoverageError
        A jaxonomy system that does not become a step function, each block
        named: a plant with discrete state, a reset or a mode, or a clock.
    EquivalenceError
        A plant that its step does not hold within the bound, naming a step
        that does.
    ToolchainError
        The host compiler, or a platform's, is missing or the compile fails.
    """
    from .builder_function import _host_compiler_version
    from .firmware import _api_header, _api_source, controller_of
    from .manifest import SCHEMA_VERSION_V0, Manifest

    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise TargetError(f"{out} is not an empty directory")
    from .lowering import IntegratedStep

    if fmi_version not in FMI_VERSIONS:
        raise TargetError(
            f"jaxility writes FMI {' and '.join(FMI_VERSIONS)} co-simulation FMUs, "
            f"not FMI {fmi_version}"
        )
    three = fmi_version == "3.0"
    folder, suffix = _platform()
    host = _host_tuple() if three else folder
    wanted = _tuples(platforms, host) if three else _platforms(platforms, folder)
    # Every other platform's compiler before anything is built or written: a
    # missing one is refused by name first.
    resolved = [(other, _platform_compiler(other)) for other in wanted[1:]]
    build = _step_build(source, out, input_shapes, name, (step_s, period_s, method))
    step = build.source
    if step is None:
        raise TargetError(
            "the build was not made from a discrete_step; an FMU wraps a step "
            "function step(state, *inputs) -> (next_state, *outputs)"
        )
    n_in = len(step.in_shapes) - 1 - len(step.param_names)
    if input_names is None:
        given = _port_names(step.system, "input_ports")
        input_names = given if given is not None and len(given) == n_in else None
    if output_names is None:
        given = _port_names(step.system, "output_ports")
        n_out = len(build.function.output_shapes) - 1
        output_names = given if given is not None and len(given) == n_out else None
    ctl = controller_of(
        build,
        name=name,
        input_names=input_names,
        output_names=output_names,
        period_s=period_s,
    )
    variables = _variables(ctl, step, build.function.output_shapes[1:])
    parity = None
    if isinstance(step, IntegratedStep):
        if ctl.period_s != step.period:
            raise TargetError(
                f"a plant's FMU steps at its integration step ({step.period!r} s), "
                f"not period_s={period_s!r}"
            )
        parity = _plant_parity(
            step,
            build,
            [sig for sig, _ in ctl.outputs],
            steps=parity_steps,
            inputs=parity_inputs,
            tolerance=tolerance,
            rel_tolerance=rel_tolerance,
        )
    guid = _guid(ctl, variables, step, fmi_version)
    wrapper = (
        (WRAPPER3_C, _wrapper3_source(ctl, variables, guid))
        if three
        else (WRAPPER_C, _wrapper_source(ctl, variables, guid))
    )
    compiled = {
        f"{ctl.kernel}.c": ctl.c_source,
        f"{ctl.name}_api.c": _api_source(ctl).encode(),
        f"{ctl.name}/{ctl.name}.h": _api_header(ctl).encode(),
        wrapper[0]: wrapper[1].encode(),
    }
    if ctl.c_header is not None:
        compiled[f"{ctl.kernel}.h"] = ctl.c_header
    compiler = build.target.toolchain.detect_command[0]
    version = _host_compiler_version(build.target)
    from .toolchain_image import manifest_entries

    binary = _compile(compiler, compiled, ctl.name, suffix, timeout_s)
    listed = sorted(rel for rel in compiled if rel.endswith(".c")) if sources else []
    host_member = f"binaries/{host}/{ctl.name}{suffix}"
    description = (
        _model_description3(ctl, variables, guid, _integration(step))
        if three
        else _model_description(ctl, variables, guid, listed, _integration(step))
    )
    members = {"modelDescription.xml": description.encode(), host_member: binary}
    binaries = [
        FmuBinary(
            platform=host,
            member=host_member,
            binary_hash=blake3.blake3(binary).hexdigest(),
            compiler=f"{compiler} {version}",
            built_in="this host",
        )
    ]
    versions = {build.target.toolchain.name: version, "fmi": fmi_version}
    for other, (cc, image, cc_version, where) in resolved:
        blob = _compile(cc, compiled, ctl.name, ".so", timeout_s, image=image)
        member = f"binaries/{other if three else FOLDERS[other]}/{ctl.name}.so"
        members[member] = blob
        binaries.append(
            FmuBinary(
                platform=other,
                member=member,
                binary_hash=blake3.blake3(blob).hexdigest(),
                compiler=f"{cc} {cc_version}",
                built_in=where,
            )
        )
        versions[cc] = cc_version
        versions.update(manifest_entries(cc))
    if sources:
        members.update({f"sources/{rel}": data for rel, data in compiled.items()})
        if three:
            members["sources/buildDescription.xml"] = _build_description3(
                ctl, listed
            ).encode()
    payload = _zip(members)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{ctl.name}.fmu"
    path.write_bytes(payload)
    manifest = Manifest(
        schema_version=SCHEMA_VERSION_V0,
        source_attestation_handle=build.manifest.content_hash(),
        toolchain_versions=versions,
        target_profile_hash=build.target.hash,
        artifact_content_hash=blake3.blake3(payload).digest(),
        build_timestamp_utc=(
            build_timestamp_utc
            if build_timestamp_utc is not None
            else int(time.time() * 1_000_000)
        ),
    )
    manifest_path = out / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n")
    if parity is not None:
        (out / "parity.json").write_text(
            json.dumps(parity.to_json(), indent=2, sort_keys=True) + "\n"
        )
    return FmuExport(
        path=path,
        name=ctl.name,
        guid=guid,
        members=tuple(sorted(members)),
        variables=variables,
        period_s=ctl.period_s,
        binary_hash=blake3.blake3(binary).hexdigest(),
        manifest=manifest,
        manifest_path=manifest_path,
        build=build,
        parity=parity,
        platforms=tuple(binaries),
        fmi_version=fmi_version,
    )


_MASTER_C = r"""/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The Jaxility Authors
 *
 * GENERATED by jaxility.fmu -- a minimal FMI 2.0 co-simulation master: loads
 * <lib>, instantiates it, and for each step reads the inputs on stdin, sets
 * them, prints the outputs (%.17g) and does one communication step.
 *   argv: lib guid n_in n_out steps h vr_in... vr_out...
 */
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

typedef void *fmi2Component;
typedef unsigned int fmi2ValueReference;
typedef struct {
    void (*logger)(void *, const char *, int, const char *, const char *, ...);
    void *(*allocateMemory)(size_t, size_t);
    void (*freeMemory)(void *);
    void (*stepFinished)(void *, int);
    void *componentEnvironment;
} fmi2CallbackFunctions;

typedef fmi2Component (*fmi2InstantiateTYPE)(const char *, int, const char *,
                                              const char *,
                                              const fmi2CallbackFunctions *, int,
                                              int);
typedef int (*fmi2SetupExperimentTYPE)(fmi2Component, int, double, double, int,
                                       double);
typedef int (*fmi2EnterInitializationModeTYPE)(fmi2Component);
typedef int (*fmi2ExitInitializationModeTYPE)(fmi2Component);
typedef int (*fmi2SetRealTYPE)(fmi2Component, const fmi2ValueReference *,
                               size_t, const double *);
typedef int (*fmi2GetRealTYPE)(fmi2Component, const fmi2ValueReference *,
                               size_t, double *);
typedef int (*fmi2DoStepTYPE)(fmi2Component, double, double, int);
typedef int (*fmi2TerminateTYPE)(fmi2Component);
typedef void (*fmi2FreeInstanceTYPE)(fmi2Component);

static void jx_log(void *env, const char *name, int status, const char *cat,
                   const char *msg, ...) {
    va_list ap;
    (void)env;
    fprintf(stderr, "%s [%s, %d]: ", name, cat, status);
    va_start(ap, msg);
    vfprintf(stderr, msg, ap);
    va_end(ap);
    fprintf(stderr, "\n");
}

#define SYM(n) n##TYPE n = (n##TYPE)dlsym(lib, #n); \
    if (n == NULL) { fprintf(stderr, "no %s in the binary\n", #n); return 3; }

int main(int argc, char **argv) {
    int n_in, n_out, steps, k, i;
    double h, t = 0.0, *u, *y;
    fmi2ValueReference *vr_in, *vr_out;
    fmi2CallbackFunctions cb = {jx_log, calloc, free, NULL, NULL};
    fmi2Component c;
    void *lib;
    if (argc < 7) {
        fprintf(stderr, "usage: lib guid n_in n_out steps h vr...\n");
        return 2;
    }
    n_in = atoi(argv[3]);
    n_out = atoi(argv[4]);
    steps = atoi(argv[5]);
    h = strtod(argv[6], NULL);
    if (argc != 7 + n_in + n_out) {
        fprintf(stderr, "wrong number of value references\n");
        return 2;
    }
    vr_in = calloc((size_t)n_in + 1, sizeof *vr_in);
    vr_out = calloc((size_t)n_out + 1, sizeof *vr_out);
    u = calloc((size_t)n_in + 1, sizeof *u);
    y = calloc((size_t)n_out + 1, sizeof *y);
    for (i = 0; i < n_in; ++i) {
        vr_in[i] = (fmi2ValueReference)strtoul(argv[7 + i], NULL, 10);
    }
    for (i = 0; i < n_out; ++i) {
        vr_out[i] = (fmi2ValueReference)strtoul(argv[7 + n_in + i], NULL, 10);
    }
    lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 3;
    }
    {
        SYM(fmi2Instantiate)
        SYM(fmi2SetupExperiment)
        SYM(fmi2EnterInitializationMode)
        SYM(fmi2ExitInitializationMode)
        SYM(fmi2SetReal)
        SYM(fmi2GetReal)
        SYM(fmi2DoStep)
        SYM(fmi2Terminate)
        SYM(fmi2FreeInstance)
        c = fmi2Instantiate("jaxility", 1, argv[2], "file:///", &cb, 0, 0);
        if (c == NULL) {
            fprintf(stderr, "fmi2Instantiate failed\n");
            return 4;
        }
        if (fmi2SetupExperiment(c, 0, 0.0, 0.0, 0, 0.0) > 1
            || fmi2EnterInitializationMode(c) > 1
            || fmi2ExitInitializationMode(c) > 1) {
            fprintf(stderr, "initialisation failed\n");
            return 4;
        }
        for (k = 0; k < steps; ++k) {
            for (i = 0; i < n_in; ++i) {
                if (scanf("%lf", &u[i]) != 1) {
                    fprintf(stderr, "step %d: expected %d inputs\n", k, n_in);
                    return 2;
                }
            }
            if ((n_in > 0 && fmi2SetReal(c, vr_in, (size_t)n_in, u) > 1)
                || fmi2GetReal(c, vr_out, (size_t)n_out, y) > 1) {
                fprintf(stderr, "step %d: set or get failed\n", k);
                return 5;
            }
            for (i = 0; i < n_out; ++i) {
                printf(i ? " %.17g" : "%.17g", y[i]);
            }
            printf("\n");
            if (fmi2DoStep(c, t, h, 1) > 1) {
                fprintf(stderr, "step %d: doStep failed\n", k);
                return 5;
            }
            t += h;
        }
        fmi2Terminate(c);
        fmi2FreeInstance(c);
    }
    return 0;
}
"""


_MASTER3_C = r"""/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The Jaxility Authors
 *
 * GENERATED by jaxility.fmu -- a minimal FMI 3.0 co-simulation master: loads
 * <lib>, instantiates it, and for each step reads the inputs on stdin, sets
 * them, prints the outputs (%.17g) and does one communication step.
 *   argv: lib token n_in n_out steps h vr_in... vr_out...
 */
#include <dlfcn.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void *fmi3Instance;
typedef uint32_t fmi3ValueReference;
typedef void (*fmi3LogMessageCallback)(void *, int, const char *, const char *);

typedef fmi3Instance (*fmi3InstantiateCoSimulationTYPE)(
    const char *, const char *, const char *, bool, bool, bool, bool,
    const fmi3ValueReference *, size_t, void *, fmi3LogMessageCallback, void *);
typedef int (*fmi3EnterInitializationModeTYPE)(fmi3Instance, bool, double, double,
                                               bool, double);
typedef int (*fmi3ExitInitializationModeTYPE)(fmi3Instance);
typedef int (*fmi3SetFloat64TYPE)(fmi3Instance, const fmi3ValueReference *, size_t,
                                  const double *, size_t);
typedef int (*fmi3GetFloat64TYPE)(fmi3Instance, const fmi3ValueReference *, size_t,
                                  double *, size_t);
typedef int (*fmi3DoStepTYPE)(fmi3Instance, double, double, bool, bool *, bool *,
                              bool *, double *);
typedef int (*fmi3TerminateTYPE)(fmi3Instance);
typedef void (*fmi3FreeInstanceTYPE)(fmi3Instance);

static void jx_log(void *env, int status, const char *cat, const char *msg) {
    (void)env;
    fprintf(stderr, "[%s, %d]: %s\n", cat, status, msg);
}

#define SYM(n) n##TYPE n = (n##TYPE)dlsym(lib, #n); \
    if (n == NULL) { fprintf(stderr, "no %s in the binary\n", #n); return 3; }

int main(int argc, char **argv) {
    int n_in, n_out, steps, k, i;
    double h, t = 0.0, last = 0.0, *u, *y;
    bool event = false, stop = false, early = false;
    fmi3ValueReference *vr_in, *vr_out;
    fmi3Instance c;
    void *lib;
    if (argc < 7) {
        fprintf(stderr, "usage: lib token n_in n_out steps h vr...\n");
        return 2;
    }
    n_in = atoi(argv[3]);
    n_out = atoi(argv[4]);
    steps = atoi(argv[5]);
    h = strtod(argv[6], NULL);
    if (argc != 7 + n_in + n_out) {
        fprintf(stderr, "wrong number of value references\n");
        return 2;
    }
    vr_in = calloc((size_t)n_in + 1, sizeof *vr_in);
    vr_out = calloc((size_t)n_out + 1, sizeof *vr_out);
    u = calloc((size_t)n_in + 1, sizeof *u);
    y = calloc((size_t)n_out + 1, sizeof *y);
    for (i = 0; i < n_in; ++i) {
        vr_in[i] = (fmi3ValueReference)strtoul(argv[7 + i], NULL, 10);
    }
    for (i = 0; i < n_out; ++i) {
        vr_out[i] = (fmi3ValueReference)strtoul(argv[7 + n_in + i], NULL, 10);
    }
    lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 3;
    }
    {
        SYM(fmi3InstantiateCoSimulation)
        SYM(fmi3EnterInitializationMode)
        SYM(fmi3ExitInitializationMode)
        SYM(fmi3SetFloat64)
        SYM(fmi3GetFloat64)
        SYM(fmi3DoStep)
        SYM(fmi3Terminate)
        SYM(fmi3FreeInstance)
        c = fmi3InstantiateCoSimulation("jaxility", argv[2], NULL, false, false, false,
                                        false, NULL, 0, NULL, jx_log, NULL);
        if (c == NULL) {
            fprintf(stderr, "fmi3InstantiateCoSimulation failed\n");
            return 4;
        }
        if (fmi3EnterInitializationMode(c, false, 0.0, 0.0, false, 0.0) > 1
            || fmi3ExitInitializationMode(c) > 1) {
            fprintf(stderr, "initialisation failed\n");
            return 4;
        }
        for (k = 0; k < steps; ++k) {
            for (i = 0; i < n_in; ++i) {
                if (scanf("%lf", &u[i]) != 1) {
                    fprintf(stderr, "step %d: expected %d inputs\n", k, n_in);
                    return 2;
                }
            }
            if ((n_in > 0
                 && fmi3SetFloat64(c, vr_in, (size_t)n_in, u, (size_t)n_in) > 1)
                || fmi3GetFloat64(c, vr_out, (size_t)n_out, y, (size_t)n_out) > 1) {
                fprintf(stderr, "step %d: set or get failed\n", k);
                return 5;
            }
            for (i = 0; i < n_out; ++i) {
                printf(i ? " %.17g" : "%.17g", y[i]);
            }
            printf("\n");
            if (fmi3DoStep(c, t, h, true, &event, &stop, &early, &last) > 1
                || stop) {
                fprintf(stderr, "step %d: doStep failed\n", k);
                return 5;
            }
            t += h;
        }
        fmi3Terminate(c);
        fmi3FreeInstance(c);
    }
    return 0;
}
"""


@dataclass(frozen=True)
class _Described:
    """What a master needs from ``modelDescription.xml``."""

    ident: str
    token: str
    """FMI 2.0's GUID, or FMI 3.0's instantiation token."""
    vr_in: list[int]
    vr_out: list[int]
    step: float
    version: str


def _description(fmu: zipfile.ZipFile) -> _Described:
    """The FMU's model identifier, GUID or token, its real (2.0) or Float64
    (3.0) inputs' and outputs' value references in order, and its step."""
    from xml.etree import ElementTree

    root = ElementTree.fromstring(fmu.read("modelDescription.xml"))
    cs = root.find("CoSimulation")
    if cs is None:
        raise TargetError("the FMU is not a co-simulation FMU")
    version = root.get("fmiVersion", "")
    ins, outs = [], []
    if version.startswith("3"):
        listed = root.find("ModelVariables")
        found = [] if listed is None else [v for v in listed if v.tag == "Float64"]
        token = root.get("instantiationToken", "")
    else:
        found = [v for v in root.iter("ScalarVariable") if v.find("Real") is not None]
        token = root.get("guid", "")
    for var in found:
        if var.get("causality") == "input":
            ins.append(int(var.get("valueReference", "0")))
        elif var.get("causality") == "output":
            outs.append(int(var.get("valueReference", "0")))
    exp = root.find("DefaultExperiment")
    step = float(exp.get("stepSize", "0")) if exp is not None else 0.0
    return _Described(cs.get("modelIdentifier", ""), token, ins, outs, step, version)


def _master_argv(
    master: Path, library: Path, d: _Described, steps: int, h: float
) -> list[str]:
    return [
        str(master),
        str(library),
        d.token,
        str(len(d.vr_in)),
        str(len(d.vr_out)),
        str(steps),
        repr(h),
        *(str(v) for v in d.vr_in),
        *(str(v) for v in d.vr_out),
    ]


def _master_rows(
    ran: subprocess.CompletedProcess[str], rows: np.ndarray, n_out: int, what: str
) -> np.ndarray:
    lines = [ln for ln in ran.stdout.splitlines() if ln.strip()]
    if ran.returncode != 0 or len(lines) != rows.shape[0]:
        raise ToolchainError(
            f"{what} exited {ran.returncode} after {len(lines)} of {rows.shape[0]} "
            f"steps: {ran.stderr.strip()[-1500:]}"
        )
    return np.asarray([[float(w) for w in ln.split()] for ln in lines]).reshape(
        rows.shape[0], n_out
    )


def _input_rows(inputs: Any, n_in: int) -> np.ndarray:
    rows = np.asarray(inputs, dtype=np.float64)
    rows = rows.reshape(rows.shape[0], -1) if rows.ndim else rows.reshape(1, 1)
    if rows.shape[1] != n_in:
        raise TargetError(
            f"{rows.shape[1]} input columns for the FMU's {n_in} real inputs"
        )
    return rows


def run_fmu(
    fmu: Path | str,
    inputs: Any,
    *,
    step_s: float | None = None,
    timeout_s: float = 300.0,
) -> np.ndarray:
    """Step the FMU's binary for this host through jaxility's own FMI master
    in C (FMI 2.0's or 3.0's, as the FMU is), compiled here with the host's
    ``cc``: for each row of ``inputs`` (``(steps, n_inputs)``, the FMU's real
    inputs in order) it sets the inputs, reads every real output and does one
    communication step of ``step_s`` (default the FMU's ``stepSize``).
    Returns the outputs, ``(steps, n_outputs)``.

    Raises
    ------
    TargetError
        The FMU has no binary for this host.
    ToolchainError
        The master does not build or run.
    """
    folder, suffix = _platform()
    with zipfile.ZipFile(fmu) as z:
        d = _description(z)
        where = _host_tuple() if d.version.startswith("3") else folder
        member = f"binaries/{where}/{d.ident}{suffix}"
        if member not in z.namelist():
            raise TargetError(f"{fmu} has no {member}")
        blob = z.read(member)
    rows = _input_rows(inputs, len(d.vr_in))
    h = float(step_s if step_s is not None else d.step)
    source = _MASTER3_C if d.version.startswith("3") else _MASTER_C
    with tempfile.TemporaryDirectory(prefix="jaxility-fmu-run-") as tmp:
        root = Path(tmp).resolve()
        library = root / f"{d.ident}{suffix}"
        library.write_bytes(blob)
        (root / "fmu_master.c").write_text(source)
        built = subprocess.run(
            ["cc", "-O2", "-std=c99", "fmu_master.c", "-o", "fmu_master", "-ldl"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if built.returncode != 0:
            raise ToolchainError(
                f"the FMI master did not build: {built.stderr[-1500:]}"
            )
        ran = subprocess.run(
            _master_argv(root / "fmu_master", library, d, rows.shape[0], h),
            input="\n".join(" ".join(repr(float(v)) for v in r) for r in rows) + "\n",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    return _master_rows(ran, rows, len(d.vr_out), f"the FMU's {where} binary")


def run_fmu_in_image(
    fmu: Path | str,
    inputs: Any,
    *,
    platform: str = "aarch64-linux",
    image: str | None = None,
    step_s: float | None = None,
    timeout_s: float = 300.0,
) -> np.ndarray:
    """Step an FMU's ``platform`` binary in the toolchain image's container.

    A small FMI co-simulation master (C, compiled there with the pinned
    aarch64 compiler; FMI 2.0's or 3.0's, as the FMU is) loads
    ``binaries/linux64/<id>.so`` for FMI 2.0, where an FMI 2.0 master on
    aarch64 Linux looks (:data:`FOLDERS`), or ``binaries/aarch64-linux/<id>.so``
    for FMI 3.0, and for each row
    of ``inputs`` (``(steps, n_inputs)``: the FMU's Real inputs in their
    order) sets the inputs, reads every Real output and does one
    communication step of ``step_s`` (default the FMU's ``stepSize``); no
    pull, no network. Returns the outputs, ``(steps, n_outputs)``. The machine
    is a Linux container on this build host, not a board.

    Raises
    ------
    ToolchainError
        No image is named (``JAXILITY_TOOLCHAIN_IMAGE``), or the master does
        not build or run.
    TargetError
        ``platform`` is not ``aarch64-linux`` (the image's), or the FMU has no
        binary for it.
    """
    import os

    from .targets import PI5
    from .toolchain_image import ENV, image_id, in_image

    if platform != "aarch64-linux":
        raise TargetError(
            "jaxility runs an FMU's binary in the toolchain image's aarch64 "
            f"container: aarch64-linux, not {platform!r}"
        )
    image = image or os.environ.get(ENV) or None
    if image is None:
        raise ToolchainError(
            f"no toolchain image is named ({ENV}): an aarch64-linux binary runs "
            "in that image's container"
        )
    image_id(image)
    with zipfile.ZipFile(fmu) as z:
        d = _description(z)
        three = d.version.startswith("3")
        member = f"binaries/{platform if three else FOLDERS[platform]}/{d.ident}.so"
        if member not in z.namelist():
            raise TargetError(f"{fmu} has no {member}")
        blob = z.read(member)
    rows = _input_rows(inputs, len(d.vr_in))
    h = float(step_s if step_s is not None else d.step)
    cc = PI5.toolchain.name
    with tempfile.TemporaryDirectory(prefix="jaxility-fmu-run-") as tmp:
        root = Path(tmp).resolve()
        (root / f"{d.ident}.so").write_bytes(blob)
        (root / "fmu_master.c").write_text(_MASTER3_C if three else _MASTER_C)
        built = subprocess.run(
            in_image(
                image,
                [cc, "-O2", "-std=c99", "fmu_master.c", "-o", "fmu_master", "-ldl"],
                cwd=root,
            ),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if built.returncode != 0:
            raise ToolchainError(
                f"the FMI master did not build in {image}: {built.stderr[-1500:]}"
            )
        argv = _master_argv(
            root / "fmu_master", root / f"{d.ident}.so", d, rows.shape[0], h
        )
        ran = subprocess.run(
            in_image(image, argv, mounts=(root,), interactive=True),
            input="\n".join(" ".join(repr(float(v)) for v in r) for r in rows) + "\n",
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    return _master_rows(
        ran, rows, len(d.vr_out), f"the FMU's {platform} binary in {image}"
    )


def platform_parity(
    export: FmuExport, platform: str, *, image: str | None = None
) -> PlantParity:
    """A plant's ``platform`` binary against the engine's run, as the export
    held the host's: the same steps, held inputs and bound per output, the
    binary stepped in the toolchain image's container
    (:func:`run_fmu_in_image`).

    Raises
    ------
    TargetError
        ``export`` is a controller's FMU (its binary is compared with its
        build's step, not with the engine's run of a plant).
    """
    import jax.numpy as jnp

    host = export.parity
    step = export.build.source
    if host is None or step is None:
        raise TargetError(
            "platform_parity takes a plant's FMU, whose parity is against the "
            "engine's run; a controller's binary is compared with its build's step"
        )
    shapes = [tuple(s) for s in step.in_shapes[1:]]
    held = [
        jnp.asarray(np.asarray(v, dtype=np.float64).reshape(s))
        for v, s in zip(host.inputs, shapes)
    ]
    engine = _engine_outputs(step, held, host.steps)
    flat = np.asarray([float(x) for v in host.inputs for x in v], dtype=np.float64)
    got = run_fmu_in_image(
        export.path,
        np.tile(flat, (host.steps, 1)),
        platform=platform,
        image=image,
    )
    cuts = np.cumsum([e.shape[1] for e in engine])[:-1]
    errors = _errors(engine, np.split(got, cuts, axis=1))
    outputs = tuple(
        OutputParity(
            name=h.name,
            max_abs_error=e,
            tolerance=h.tolerance,
            rel_tolerance=h.rel_tolerance,
            peak=h.peak,
            bound=h.bound,
            passed=e <= h.bound,
        )
        for h, e in zip(host.outputs, errors)
    )
    return PlantParity(
        method=host.method,
        step_s=host.step_s,
        steps=host.steps,
        inputs=host.inputs,
        engine_rtol=host.engine_rtol,
        engine_atol=host.engine_atol,
        outputs=outputs,
        passed=all(o.passed for o in outputs),
    )


__all__ = [
    "FMI_VERSIONS",
    "FOLDERS",
    "PLATFORMS",
    "TUPLES",
    "FmuBinary",
    "FmuExport",
    "FmuVariable",
    "OutputParity",
    "PlantParity",
    "export_fmu",
    "platform_parity",
    "run_fmu",
    "run_fmu_in_image",
]
