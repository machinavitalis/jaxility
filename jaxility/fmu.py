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

``out_dir`` gets ``<name>.fmu`` and the FMU's ``manifest.json``: its artifact
is the ``.fmu`` (its BLAKE3), its source handle the step build's manifest
hash, so ``jaxility verify manifest.json --artifact <name>.fmu`` checks the
file and the chain leads back to the build. What an FMU from jaxility does not
do is in ``KNOWN_GAPS.md`` ("FMU export").
"""

from __future__ import annotations

import io
import math
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import blake3

from .errors import TargetError, ToolchainError

FMI_VERSION = "2.0"
WRAPPER_C = "fmi2_wrapper.c"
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


def _step_build(source: Any, out: Path, input_shapes: Any, name: str | None) -> Any:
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
        # A continuous model is refused here with discrete_step's reason.
        source = discrete_step(source, input_shapes=tuple(input_shapes))
    return build_function(
        source, target="host", out_dir=out / "build", name=name or "step"
    )


def _shape_names(name: str, shape: Sequence[int]) -> list[str]:
    """``name`` for a scalar, ``name[1] .. name[n]`` for a vector (FMI's
    structured convention counts from 1)."""
    if len(shape) == 0:
        return [name]
    return [f"{name}[{k + 1}]" for k in range(math.prod(shape))]


def _unit_of(port: Any) -> str | None:
    unit = getattr(port, "units", None)
    label = getattr(unit, "name", None)
    if not isinstance(label, str) or not label or label == "dimensionless":
        return None
    if getattr(unit, "is_dimensionless", False):
        return None
    return label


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
    in_ports = list(getattr(system, "input_ports", None) or [None] * n_in)
    out_ports = list(getattr(system, "output_ports", None) or [None] * len(out_shapes))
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

    for (sig, size), shape, port in zip(ctl.inputs, in_shapes, in_ports):
        add(
            _shape_names(sig, shape),
            "input",
            "continuous",
            [0.0] * size,
            _unit_of(port),
        )
    for (sig, _), shape, port in zip(ctl.outputs, out_shapes, out_ports):
        add(_shape_names(sig, shape), "output", "discrete", None, _unit_of(port))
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


def _guid(ctl: Any, variables: Sequence[FmuVariable]) -> str:
    """A GUID from what the binary computes and its interface: the same build
    gives the same GUID, a changed one (or another jaxility) a new GUID."""
    from . import __version__

    digest = blake3.blake3(__version__.encode())
    digest.update(ctl.c_source)
    digest.update(repr((ctl.period_s, ctl.initial_state)).encode())
    for v in variables:
        digest.update(repr((v.name, v.causality, v.start, v.unit)).encode())
    h = digest.hexdigest()[:32]
    return "{" + f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}" + "}"


def _model_description(
    ctl: Any,
    variables: Sequence[FmuVariable],
    guid: str,
    source_files: Sequence[str],
) -> str:
    from . import __version__

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<fmiModelDescription",
        f'  fmiVersion="{FMI_VERSION}"',
        f"  modelName={quoteattr(ctl.name)}",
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


def _wrapper_source(ctl: Any, variables: Sequence[FmuVariable], guid: str) -> str:
    """The FMI 2.0 co-simulation functions over ``<name>_init`` / ``_step``."""
    from .firmware import _banner

    n = ctl.name
    kinds = {"input": 0, "output": 1, "parameter": 2}
    n_in = sum(s for _, s in ctl.inputs)
    n_out = sum(s for _, s in ctl.outputs)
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

    def step_call(ctl_ref: str) -> str:
        args, at = [ctl_ref], 0
        for _, size in ctl.inputs:
            args.append(f"&inst->u[{at}]")
            at += size
        at = 0
        for _, size in ctl.outputs:
            args.append(f"&inst->y[{at}]")
            at += size
        return f"{n}_step({', '.join(args)})"

    kind_list = ", ".join(str(kinds[v.causality]) for v in variables) or "0"
    slot_lines = "\n".join(f"  inst->slot[{k}] = {s};" for k, s in enumerate(slots))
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


def _link_flags(name: str, suffix: str) -> list[str]:
    """Name the library by itself (not its path) and strip local symbols."""
    if sys.platform == "darwin":
        return [f"-Wl,-install_name,@rpath/{name}{suffix}", "-Wl,-x"]
    return [f"-Wl,-soname,{name}{suffix}", "-s"]


def _compile(
    compiler: str,
    sources: Mapping[str, bytes],
    name: str,
    suffix: str,
    timeout_s: float,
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
        done = subprocess.run(
            argv, cwd=root, capture_output=True, text=True, timeout=timeout_s
        )
        if done.returncode != 0:
            raise ToolchainError(
                f"compiling the FMU binary of {name} failed ({done.returncode}):\n"
                f"{done.stderr[-2000:]}"
            )
        return (root / f"{name}{suffix}").read_bytes()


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
) -> FmuExport:
    """Write an FMI 2.0 co-simulation FMU of a built step, and its manifest.

    Args
    ----
    source
        A :func:`jaxility.build_function` host build of a
        :func:`~jaxility.lowering.discrete_step`; or the
        :class:`~jaxility.lowering.DiscreteStep`, or a jaxonomy system (then
        ``input_shapes``), built here for the host into ``out_dir/build``.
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

    Returns
    -------
    FmuExport

    Raises
    ------
    TargetError
        ``source`` is not a step or a host build of one; ``out_dir`` is not
        empty; names repeat or are not C identifiers; there is no period.
    CoverageError
        A jaxonomy system that does not become a step function: one with
        continuous state is refused with the reason (discretise it first).
    ToolchainError
        The host compiler is missing or the compile fails.
    """
    from .builder_function import _host_compiler_version
    from .firmware import _api_header, _api_source, controller_of
    from .manifest import SCHEMA_VERSION_V0, Manifest

    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise TargetError(f"{out} is not an empty directory")
    folder, suffix = _platform()
    build = _step_build(source, out, input_shapes, name)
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
    guid = _guid(ctl, variables)
    compiled = {
        f"{ctl.kernel}.c": ctl.c_source,
        f"{ctl.name}_api.c": _api_source(ctl).encode(),
        f"{ctl.name}/{ctl.name}.h": _api_header(ctl).encode(),
        WRAPPER_C: _wrapper_source(ctl, variables, guid).encode(),
    }
    if ctl.c_header is not None:
        compiled[f"{ctl.kernel}.h"] = ctl.c_header
    compiler = build.target.toolchain.detect_command[0]
    version = _host_compiler_version(build.target)
    binary = _compile(compiler, compiled, ctl.name, suffix, timeout_s)
    listed = sorted(rel for rel in compiled if rel.endswith(".c")) if sources else []
    members = {
        "modelDescription.xml": _model_description(
            ctl, variables, guid, listed
        ).encode(),
        f"binaries/{folder}/{ctl.name}{suffix}": binary,
    }
    if sources:
        members.update({f"sources/{rel}": data for rel, data in compiled.items()})
    payload = _zip(members)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{ctl.name}.fmu"
    path.write_bytes(payload)
    manifest = Manifest(
        schema_version=SCHEMA_VERSION_V0,
        source_attestation_handle=build.manifest.content_hash(),
        toolchain_versions={build.target.toolchain.name: version, "fmi": FMI_VERSION},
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
    )


__all__ = ["FmuExport", "FmuVariable", "export_fmu"]
