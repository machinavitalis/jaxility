# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Generated controllers as code that drops into existing firmware.

:func:`jaxility.build_function` builds a controller's C; this module packages
that C for the project it will run in, behind one small C API that every
package shares (``include/<name>/<name>.h``)::

    <name>_t ctl;                 /* the state, parameters and work arrays */
    <name>_init(&ctl);            /* once: the state at its initial value */
    <name>_step(&ctl, in..., out...);   /* every <NAME>_PERIOD_S seconds */
    <name>_reset(&ctl);           /* back to the initial state */

``<name>_step`` reads one sample of each input, writes each output (held until
the next step) and advances the state; it allocates nothing and calls only
the generated function and ``memcpy``. Three packages:

* :func:`export_host_package` — a CMake package: a static library, the
  header, a config a host project finds with ``find_package(<name>)``, and a
  sample host project (``example/``) that calls the controller at its rate or
  step-locked over a file of inputs;
* :func:`export_ros2_package` — an ``ament_cmake`` package whose node runs the
  step on a wall timer at the controller's rate, its inputs taken from the
  topics and fields a :class:`TopicMap` names, its outputs published the same
  way;
* :func:`export_px4_module` — a PX4 work-queue module scheduled at the
  controller's rate, its inputs read from uORB topics and its outputs
  published to them, mapped the same way.

The generated C is the build's own (its bytes unchanged, its
``manifest.json`` copied beside it), and every package carries a
``jaxility.lock.json`` of every file's BLAKE3. The ROS 2 and PX4 packages
need their toolchains to build (``colcon`` with ROS 2, the PX4 tree); see
``KNOWN_GAPS.md`` ("Firmware packages: ROS 2 and PX4 generated, not built").
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import blake3

from .errors import TargetError

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_FIELD = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\[[0-9]+\])?(\.[A-Za-z_][A-Za-z0-9_]*(\[[0-9]+\])?)*$"
)
_ROS_TYPE = re.compile(r"^([a-z][a-z0-9_]*)/msg/([A-Z][A-Za-z0-9]*)$")
_UORB_TOPIC = re.compile(r"^[a-z][a-z0-9_]*$")
_RESERVED = frozenset(
    """auto break case char const continue default do double else enum extern
    float for goto if inline int long register restrict return short signed
    sizeof static struct switch typedef union unsigned void volatile while
    ctl arg res status next_state msg this""".split()
)
"""Names a signal cannot take: C keywords and the step function's own names."""
LOCK_FILENAME = "jaxility.lock.json"


# ---------------------------------------------------------------------------
# The controller behind the API.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Controller:
    """What the packages need from a built controller (see :func:`controller_of`)."""

    name: str
    """The package and C API prefix."""
    kernel: str
    """The generated C function's name."""
    c_source: bytes
    """The generated C, as built."""
    c_header: bytes | None
    state_size: int
    initial_state: tuple[float, ...]
    inputs: tuple[tuple[str, int], ...]
    """``(name, size)`` of each input after the state."""
    params: tuple[tuple[str, tuple[float, ...]], ...]
    """``(name, values)`` of each run-time parameter, after the inputs."""
    outputs: tuple[tuple[str, int], ...]
    """``(name, size)`` of each output after the next state."""
    period_s: float
    sizes: tuple[int, int, int, int]
    """The generated function's ``sz_arg``, ``sz_res``, ``sz_iw``, ``sz_w``."""
    manifest_json: bytes | None = None
    manifest_hash: str | None = None


def _size(shape: Sequence[int], what: str) -> int:
    if len(shape) > 1:
        raise TargetError(
            f"{what} has shape {tuple(shape)}: the firmware API takes scalars "
            "and vectors; reshape the signal into a vector in the step"
        )
    return int(math.prod(shape))


def _names(
    given: Sequence[str] | None, count: int, prefix: str, what: str
) -> list[str]:
    names = list(given) if given is not None else [f"{prefix}{k}" for k in range(count)]
    if len(names) != count:
        raise TargetError(f"{what}: {count} names needed, got {len(names)}")
    for n in names:
        if not re.match(r"^[a-z_][a-z0-9_]*$", n):
            raise TargetError(
                f"{what}: {n!r} is not a lowercase C identifier ([a-z_][a-z0-9_]*)"
            )
        if n in _RESERVED:
            raise TargetError(
                f"{what}: {n!r} is a C keyword or a name the step function uses"
            )
    if len(set(names)) != len(names):
        raise TargetError(f"{what}: names repeat: {names}")
    return names


def controller_of(
    build: Any,
    *,
    name: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    period_s: float | None = None,
) -> Controller:
    """The controller a package wraps, from a :func:`jaxility.build_function`
    result built from a :func:`~jaxility.lowering.discrete_step` (or the
    :class:`~jaxility.lowering.DiscreteStep` itself, whose C is generated).

    ``input_names`` name the step's inputs after the state, ``output_names``
    its outputs after the next state (defaults ``u0, u1, ...`` and ``y0, y1,
    ...``); ``period_s`` defaults to the step's period.
    """
    from .builder_function import FunctionBuild, generate_c
    from .lowering import DiscreteStep, translate

    if isinstance(build, DiscreteStep):
        import tempfile

        step = build
        cf = translate(step.fn, in_shapes=step.in_shapes, name=name or "controller")
        with tempfile.TemporaryDirectory() as tmp:
            c_path = generate_c(cf, Path(tmp))
            c_source = c_path.read_bytes()
            header = c_path.with_suffix(".h")
            c_header = header.read_bytes() if header.is_file() else None
        manifest_json = manifest_hash = None
    elif isinstance(build, FunctionBuild) and isinstance(build.source, DiscreteStep):
        step, cf = build.source, build.function
        c_source = build.c_path.read_bytes()
        header = build.c_path.with_suffix(".h")
        c_header = header.read_bytes() if header.is_file() else None
        manifest_json = build.manifest_path.read_bytes()
        manifest_hash = build.manifest.content_hash().hex()
    else:
        raise TargetError(
            f"{type(build).__name__}: a firmware package wraps a build_function "
            "result built from a discrete_step, or the DiscreteStep itself"
        )
    pkg = name or cf.name
    if not _NAME.match(pkg):
        raise TargetError(
            f"package name {pkg!r} must be lowercase [a-z][a-z0-9_]* (ROS 2's rule)"
        )
    n_in = len(step.in_shapes) - 1 - len(step.param_names)
    in_shapes = step.in_shapes[1 : 1 + n_in]
    out_shapes = cf.output_shapes[1:]
    ins = _names(input_names, n_in, "u", "input_names")
    outs = _names(output_names, len(out_shapes), "y", "output_names")
    period = step.period if period_s is None else float(period_s)
    if period is None or not period > 0:
        raise TargetError(
            "the controller has no sample period (a stateless law): pass period_s"
        )
    if not all(math.isfinite(v) for v in step.initial_state.ravel()):
        raise TargetError("the controller's initial state is not finite")
    fn = cf.fn
    return Controller(
        name=pkg,
        kernel=cf.name,
        c_source=c_source,
        c_header=c_header,
        state_size=_size(step.in_shapes[0], "the state"),
        initial_state=tuple(float(v) for v in step.initial_state.ravel()),
        inputs=tuple((n, _size(s, f"input {n!r}")) for n, s in zip(ins, in_shapes)),
        params=tuple(
            (p, tuple(float(x) for x in v.ravel()))
            for p, v in zip(step.param_names, step.param_values)
        ),
        outputs=tuple((n, _size(s, f"output {n!r}")) for n, s in zip(outs, out_shapes)),
        period_s=float(period),
        sizes=(
            int(fn.sz_arg()),
            int(fn.sz_res()),
            int(fn.sz_iw()),
            int(fn.sz_w()),
        ),
        manifest_json=manifest_json,
        manifest_hash=manifest_hash,
    )


def _banner(ctl: Controller, comment: str = "c") -> str:
    from . import __version__

    lines = [
        f"Generated by Jaxility v{__version__} for the controller {ctl.name}.",
        f"Source manifest hash: {ctl.manifest_hash or 'none (not from a build)'}",
        "DO NOT EDIT MANUALLY. Regeneration replaces this file.",
    ]
    if comment == "c":
        return "/* " + "\n * ".join(lines) + "\n */\n"
    if comment == "xml":
        return "<!-- " + " ".join(lines) + " -->\n"
    return "".join(f"# {line}\n" for line in lines)


def _literal(values: Sequence[float]) -> str:
    return ", ".join(repr(float(v)) for v in values) or "0.0"


def _api_header(ctl: Controller) -> str:
    up = ctl.name.upper()
    n_state = max(ctl.state_size, 1)
    period_us = round(ctl.period_s * 1e6)
    lines = [
        _banner(ctl),
        f"#ifndef {up}_H",
        f"#define {up}_H",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f"/** Sample period: call {ctl.name}_step once every {up}_PERIOD_S seconds. */",
        f"#define {up}_PERIOD_S ({ctl.period_s!r})",
        f"#define {up}_PERIOD_US ({period_us})",
        f"#define {up}_STATE_SIZE ({ctl.state_size})",
    ]
    for n, size in ctl.inputs:
        lines.append(f"#define {up}_{n.upper()}_SIZE ({size}) /**< input {n} */")
    for n, size in ctl.outputs:
        lines.append(f"#define {up}_{n.upper()}_SIZE ({size}) /**< output {n} */")
    lines += [
        "",
        "/** The controller: its state, its parameters and the generated",
        " * function's work arrays. Allocate one (static or on the stack) per",
        f" * controller instance; {ctl.name}_init fills it. */",
        "typedef struct {",
        f"  double state[{n_state}];",
    ]
    for p, values in ctl.params:
        lines.append(
            f"  double param_{p}[{max(len(values), 1)}]; /**< run-time parameter */"
        )
    lines += [
        f"  long long int iw[{max(ctl.sizes[2], 1)}];",
        f"  double w[{max(ctl.sizes[3], 1)}];",
        f"}} {ctl.name}_t;",
        "",
        "/** Set the state to its initial value and every parameter to its",
        " * value in the model. Call once before the first step. Returns 0. */",
        f"int {ctl.name}_init({ctl.name}_t *ctl);",
        "",
        "/** One sample: read each input, write each output (to hold until the",
        " * next step) and advance the state. Returns 0, or the generated",
        " * function's non-zero status (the state is then left unchanged). */",
    ]
    args = [f"{ctl.name}_t *ctl"]
    args += [f"const double {n}[{s}]" for n, s in ctl.inputs]
    args += [f"double {n}[{s}]" for n, s in ctl.outputs]
    lines.append(f"int {ctl.name}_step({', '.join(args)});")
    lines += [
        "",
        "/** Put the state back to its initial value (parameters are kept). */",
        f"void {ctl.name}_reset({ctl.name}_t *ctl);",
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        f"#endif /* {up}_H */",
        "",
    ]
    return "\n".join(lines)


def _api_source(ctl: Controller) -> str:
    sz_arg, sz_res, _, _ = ctl.sizes
    n_state = max(ctl.state_size, 1)
    args = [f"{ctl.name}_t *ctl"]
    args += [f"const double {n}[{s}]" for n, s in ctl.inputs]
    args += [f"double {n}[{s}]" for n, s in ctl.outputs]
    body = [
        _banner(ctl),
        "#include <string.h>",
        "",
        f'#include "{ctl.name}/{ctl.name}.h"',
        "",
        "/* The generated function (its own header declares it the same way). */",
        f"extern int {ctl.kernel}(const double **arg, double **res, long long int *iw,",
        "                  double *w, int mem);",
        "",
        f"static const double {ctl.name}_initial_state[{n_state}] = "
        f"{{{_literal(ctl.initial_state)}}};",
    ]
    for p, values in ctl.params:
        body.append(
            f"static const double {ctl.name}_default_{p}[{max(len(values), 1)}] = "
            f"{{{_literal(values)}}};"
        )
    body += [
        "",
        f"void {ctl.name}_reset({ctl.name}_t *ctl) {{",
        f"  (void)memcpy(ctl->state, {ctl.name}_initial_state, sizeof ctl->state);",
        "}",
        "",
        f"int {ctl.name}_init({ctl.name}_t *ctl) {{",
        "  (void)memset(ctl, 0, sizeof *ctl);",
        f"  {ctl.name}_reset(ctl);",
    ]
    for p, _ in ctl.params:
        body.append(
            f"  (void)memcpy(ctl->param_{p}, {ctl.name}_default_{p}, "
            f"sizeof ctl->param_{p});"
        )
    body += [
        "  return 0;",
        "}",
        "",
        f"int {ctl.name}_step({', '.join(args)}) {{",
        f"  const double *arg[{sz_arg}] = {{0}};",
        f"  double *res[{sz_res}] = {{0}};",
        f"  double next_state[{n_state}];",
        "  int status;",
        "  arg[0] = ctl->state;",
    ]
    for k, (n, _) in enumerate(ctl.inputs):
        body.append(f"  arg[{1 + k}] = {n};")
    for k, (p, _) in enumerate(ctl.params):
        body.append(f"  arg[{1 + len(ctl.inputs) + k}] = ctl->param_{p};")
    body.append("  res[0] = next_state;")
    for k, (n, _) in enumerate(ctl.outputs):
        body.append(f"  res[{1 + k}] = {n};")
    body += [
        f"  status = {ctl.kernel}(arg, res, ctl->iw, ctl->w, 0);",
        "  if (status == 0) {",
        "    (void)memcpy(ctl->state, next_state, sizeof ctl->state);",
        "  }",
        "  return status;",
        "}",
        "",
    ]
    return "\n".join(body)


def _controller_files(ctl: Controller) -> dict[str, bytes]:
    files = {
        f"include/{ctl.name}/{ctl.name}.h": _api_header(ctl).encode(),
        f"src/{ctl.name}_api.c": _api_source(ctl).encode(),
        f"src/{ctl.kernel}.c": ctl.c_source,
    }
    if ctl.c_header is not None:
        files[f"src/{ctl.kernel}.h"] = ctl.c_header
    if ctl.manifest_json is not None:
        files["manifest.json"] = ctl.manifest_json
    return files


def _write(
    out: Path, files: Mapping[str, bytes]
) -> tuple[Path, tuple[tuple[str, str], ...]]:
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise TargetError(f"{out} is not an empty directory")
    lock = tuple(
        (rel, blake3.blake3(data).hexdigest()) for rel, data in sorted(files.items())
    )
    for rel, data in files.items():
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (out / LOCK_FILENAME).write_text(
        json.dumps({"files": dict(lock)}, indent=2, sort_keys=True) + "\n"
    )
    return out, lock


@dataclass(frozen=True)
class FirmwarePackage:
    """A written package (see the ``export_*`` functions)."""

    root: Path
    name: str
    header: Path
    """``include/<name>/<name>.h``: the C API."""
    files: tuple[tuple[str, str], ...]
    """``(relative path, BLAKE3 hex)`` of every file, as in ``jaxility.lock.json``."""
    controller: Controller = field(repr=False)


# ---------------------------------------------------------------------------
# The CMake host package.
# ---------------------------------------------------------------------------


def _host_cmake(ctl: Controller) -> str:
    n = ctl.name
    return f"""{_banner(ctl, "cmake")}cmake_minimum_required(VERSION 3.16)
project({n} VERSION 1.0.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library({n} STATIC src/{ctl.kernel}.c src/{n}_api.c)
add_library({n}::{n} ALIAS {n})
set_target_properties({n} PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                      POSITION_INDEPENDENT_CODE ON)
target_include_directories({n}
  PUBLIC $<BUILD_INTERFACE:${{CMAKE_CURRENT_SOURCE_DIR}}/include>
         $<INSTALL_INTERFACE:${{CMAKE_INSTALL_INCLUDEDIR}}>
  PRIVATE ${{CMAKE_CURRENT_SOURCE_DIR}}/src)
if(NOT WIN32)
  target_link_libraries({n} PRIVATE m)
endif()

install(TARGETS {n} EXPORT {n}Targets
        ARCHIVE DESTINATION ${{CMAKE_INSTALL_LIBDIR}})
install(DIRECTORY include/ DESTINATION ${{CMAKE_INSTALL_INCLUDEDIR}})
install(EXPORT {n}Targets NAMESPACE {n}::
        DESTINATION ${{CMAKE_INSTALL_LIBDIR}}/cmake/{n})
configure_package_config_file(cmake/{n}Config.cmake.in
  ${{CMAKE_CURRENT_BINARY_DIR}}/{n}Config.cmake
  INSTALL_DESTINATION ${{CMAKE_INSTALL_LIBDIR}}/cmake/{n})
write_basic_package_version_file(${{CMAKE_CURRENT_BINARY_DIR}}/{n}ConfigVersion.cmake
  COMPATIBILITY ExactVersion)
install(FILES ${{CMAKE_CURRENT_BINARY_DIR}}/{n}Config.cmake
              ${{CMAKE_CURRENT_BINARY_DIR}}/{n}ConfigVersion.cmake
        DESTINATION ${{CMAKE_INSTALL_LIBDIR}}/cmake/{n})
"""


def _host_example_cmake(ctl: Controller) -> str:
    n = ctl.name
    return f"""{_banner(ctl, "cmake")}cmake_minimum_required(VERSION 3.16)
project({n}_host LANGUAGES C)

# The installed package: configure with -DCMAKE_PREFIX_PATH=<its install prefix>.
find_package({n} 1.0.0 EXACT REQUIRED CONFIG)

add_executable({n}_host main.c)
set_target_properties({n}_host PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
target_link_libraries({n}_host PRIVATE {n}::{n})
"""


def _host_example_main(ctl: Controller) -> str:
    n, up = ctl.name, ctl.name.upper()
    per_in = sum(s for _, s in ctl.inputs)
    per_out = sum(s for _, s in ctl.outputs)
    decl = [f"  double {name}[{size}];" for name, size in (*ctl.inputs, *ctl.outputs)]
    reads = [
        f"    if (fread({name}, sizeof(double), {size}, in) != {size}) break;"
        for name, size in ctl.inputs
    ]
    writes = [
        f"    if (fwrite({name}, sizeof(double), {size}, out) != {size}) return 4;"
        for name, size in ctl.outputs
    ]
    call = ", ".join(["&ctl", *(name for name, _ in (*ctl.inputs, *ctl.outputs))])
    return (
        _banner(ctl)
        + f"""/*
 * A sample host project for {n}: it calls the controller at its rate.
 *
 *   {n}_host <inputs.bin> <outputs.bin> [--paced]
 *
 * inputs.bin holds one record per step: the inputs in order
 * ({", ".join(f"{name}[{size}]" for name, size in ctl.inputs) or "none"}),
 * {per_in} little-endian doubles. Each step's outputs
 * ({", ".join(f"{name}[{size}]" for name, size in ctl.outputs) or "none"}),
 * {per_out} doubles, are appended to outputs.bin. Without --paced the steps
 * run back to back (step-locked); with it, one every {up}_PERIOD_S seconds.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "{n}/{n}.h"

static void wait_period(void) {{
  struct timespec period;
  period.tv_sec = (time_t)({up}_PERIOD_US / 1000000L);
  period.tv_nsec = (long)(({up}_PERIOD_US % 1000000L) * 1000L);
  (void)nanosleep(&period, NULL);
}}

int main(int argc, char **argv) {{
  {n}_t ctl;
  FILE *in, *out;
  long steps = 0;
  int paced = argc > 3 && strcmp(argv[3], "--paced") == 0;
{chr(10).join(decl)}
  if (argc < 3) {{
    fprintf(stderr, "usage: %s inputs.bin outputs.bin [--paced]\\n", argv[0]);
    return 2;
  }}
  in = fopen(argv[1], "rb");
  out = fopen(argv[2], "wb");
  if (in == NULL || out == NULL) return 3;
  (void){n}_init(&ctl);
  for (;;) {{
{chr(10).join(reads)}
    if ({n}_step({call}) != 0) return 5;
{chr(10).join(writes)}
    steps++;
    if (paced) wait_period();
  }}
  (void)fclose(in);
  (void)fclose(out);
  printf("%ld steps\\n", steps);
  return 0;
}}
"""
    )


def export_host_package(
    build: Any,
    out_dir: Path | str,
    *,
    name: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    period_s: float | None = None,
) -> FirmwarePackage:
    """Write a CMake package of the controller and a sample host project.

    ``out_dir`` gets ``CMakeLists.txt`` (the static library ``<name>`` and its
    install rules), ``include/<name>/<name>.h`` (the API in the module
    docstring), ``src/`` (the generated C as built and the API's C),
    ``cmake/<name>Config.cmake.in`` (so an installed package is found by
    ``find_package(<name>)``), ``example/`` (a host project that links
    ``<name>::<name>`` and steps it over a file of inputs, step-locked or at
    its rate), ``manifest.json`` of the build and ``jaxility.lock.json``::

        cmake -S <out_dir> -B build && cmake --build build
        cmake --install build --prefix <prefix>
        cmake -S <out_dir>/example -B host -DCMAKE_PREFIX_PATH=<prefix>
        cmake --build host

    ``build`` and the naming arguments are as for :func:`controller_of`.

    Raises
    ------
    TargetError
        ``build`` is not a build of a step; a name is not a lowercase C
        identifier; a signal is not a scalar or vector; ``out_dir`` is not
        empty.
    """
    ctl = controller_of(
        build,
        name=name,
        input_names=input_names,
        output_names=output_names,
        period_s=period_s,
    )
    files = _controller_files(ctl)
    files["CMakeLists.txt"] = _host_cmake(ctl).encode()
    files[f"cmake/{ctl.name}Config.cmake.in"] = (
        f"{_banner(ctl, 'cmake')}@PACKAGE_INIT@\n"
        f'include("${{CMAKE_CURRENT_LIST_DIR}}/{ctl.name}Targets.cmake")\n'
        f"check_required_components({ctl.name})\n"
    ).encode()
    files["example/CMakeLists.txt"] = _host_example_cmake(ctl).encode()
    files["example/main.c"] = _host_example_main(ctl).encode()
    root, lock = _write(Path(out_dir), files)
    return FirmwarePackage(
        root=root,
        name=ctl.name,
        header=root / f"include/{ctl.name}/{ctl.name}.h",
        files=lock,
        controller=ctl,
    )


# ---------------------------------------------------------------------------
# Topic maps.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalMap:
    """Where one controller signal comes from or goes to."""

    signal: str
    topic: str | None
    """The ROS 2 topic (``/motor/speed``) or the uORB topic
    (``vehicle_local_position``); ``None`` for a constant input."""
    type: str | None
    """The ROS 2 message type (``std_msgs/msg/Float64``); ``None`` for uORB
    (the topic names its message) and for a constant."""
    fields: tuple[str, ...]
    """One field path per element of the signal (``data``, ``twist.linear.x``,
    ``control[0]``)."""
    value: tuple[float, ...] = ()
    """For a constant input: its value per element."""
    scale: float = 1.0
    """Units: an input is ``scale`` times the field (rpm to rad/s:
    ``2 pi / 60``); an output's field is ``scale`` times the output (volts to a
    normalised command: ``1 / 12``)."""


@dataclass(frozen=True)
class TopicMap:
    """How a controller's inputs and outputs map to a middleware's topics.

    Read from the JSON file the user writes (:func:`load_topic_map`)::

        {
          "rate_hz": 1000,
          "inputs": {
            "reference": {"topic": "/speed/setpoint",
                          "type": "std_msgs/msg/Float64", "field": "data"},
            "speed": {"topic": "/motor/speed",
                      "type": "std_msgs/msg/Float64", "field": "data"},
            "offset": {"value": 0.0}
          },
          "outputs": {
            "voltage": {"topic": "/motor/voltage",
                        "type": "std_msgs/msg/Float64", "field": "data"}
          }
        }

    A signal of several elements gives ``"fields"`` (one path per element)
    instead of ``"field"``; ``"scale"`` converts units (see
    :attr:`SignalMap.scale`). For PX4 the topic is a uORB topic name and there
    is no ``"type"``. Every input must be mapped (to a topic or a constant
    ``"value"``); an output may be left out (it is not published).
    ``rate_hz`` defaults to the controller's rate.
    """

    inputs: tuple[SignalMap, ...]
    outputs: tuple[SignalMap, ...]
    rate_hz: float | None = None


def _signal_map(signal: str, spec: Any, middleware: str, what: str) -> SignalMap:
    if not isinstance(spec, Mapping):
        raise TargetError(
            f"topic map: {what} {signal!r} must be an object, got {spec!r}"
        )
    if "value" in spec:
        if what != "input":
            raise TargetError(f"topic map: output {signal!r} cannot be a constant")
        raw = spec["value"]
        values = tuple(float(v) for v in (raw if isinstance(raw, list) else [raw]))
        return SignalMap(signal=signal, topic=None, type=None, fields=(), value=values)
    if "field" in spec and "fields" in spec:
        raise TargetError(f"topic map: {what} {signal!r} gives both field and fields")
    fields = tuple(spec["fields"]) if "fields" in spec else (spec.get("field", ""),)
    for path in fields:
        if not isinstance(path, str) or not _FIELD.match(path):
            raise TargetError(
                f"topic map: {what} {signal!r} has the field {path!r}; a field is a "
                "path like data, twist.linear.x or control[0]"
            )
    scale = spec.get("scale", 1.0)
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale == 0
    ):
        raise TargetError(
            f"topic map: {what} {signal!r} has the scale {scale!r}; a scale is a "
            "finite, non-zero number"
        )
    topic = spec.get("topic")
    if middleware == "ros2":
        if not isinstance(topic, str) or not re.match(
            r"^/?[A-Za-z_~][A-Za-z0-9_/~]*$", topic
        ):
            raise TargetError(f"topic map: {what} {signal!r} has no valid ROS 2 topic")
        msg_type = spec.get("type")
        if not isinstance(msg_type, str) or not _ROS_TYPE.match(msg_type):
            raise TargetError(
                f"topic map: {what} {signal!r} needs a ROS 2 message type like "
                f"std_msgs/msg/Float64, got {msg_type!r}"
            )
    else:
        if not isinstance(topic, str) or not _UORB_TOPIC.match(topic):
            raise TargetError(
                f"topic map: {what} {signal!r} needs a uORB topic name like "
                f"vehicle_local_position, got {topic!r}"
            )
        msg_type = None
    return SignalMap(
        signal=signal, topic=topic, type=msg_type, fields=fields, scale=float(scale)
    )


def _scaled(m: SignalMap, expr: str) -> str:
    return expr if m.scale == 1.0 else f"{m.scale!r} * {expr}"


def load_topic_map(
    source: Path | str | Mapping[str, Any], *, middleware: str
) -> TopicMap:
    """Read a :class:`TopicMap` from a JSON file or a mapping.

    ``middleware`` is ``"ros2"`` or ``"px4"`` (which topic and type rules
    apply).
    """
    if middleware not in ("ros2", "px4"):
        raise TargetError(f"middleware is 'ros2' or 'px4', not {middleware!r}")
    if isinstance(source, Mapping):
        data: Any = source
    else:
        path = Path(source)
        if not path.is_file():
            raise TargetError(f"topic map not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise TargetError("a topic map is a JSON object with inputs and outputs")
    unknown = set(data) - {"inputs", "outputs", "rate_hz"}
    if unknown:
        raise TargetError(f"topic map: unknown keys {sorted(unknown)}")
    rate = data.get("rate_hz")
    return TopicMap(
        inputs=tuple(
            _signal_map(k, v, middleware, "input")
            for k, v in dict(data.get("inputs", {})).items()
        ),
        outputs=tuple(
            _signal_map(k, v, middleware, "output")
            for k, v in dict(data.get("outputs", {})).items()
        ),
        rate_hz=None if rate is None else float(rate),
    )


def _checked(ctl: Controller, topics: TopicMap) -> TopicMap:
    sizes_in, sizes_out = dict(ctl.inputs), dict(ctl.outputs)
    for m in topics.inputs:
        if m.signal not in sizes_in:
            raise TargetError(
                f"topic map names the input {m.signal!r}; the controller's inputs "
                f"are {list(sizes_in)}"
            )
        width = len(m.value) if m.topic is None else len(m.fields)
        if width != sizes_in[m.signal]:
            raise TargetError(
                f"topic map: input {m.signal!r} has {sizes_in[m.signal]} elements, "
                f"the map gives {width}"
            )
    for m in topics.outputs:
        if m.signal not in sizes_out:
            raise TargetError(
                f"topic map names the output {m.signal!r}; the controller's outputs "
                f"are {list(sizes_out)}"
            )
        if len(m.fields) != sizes_out[m.signal]:
            raise TargetError(
                f"topic map: output {m.signal!r} has {sizes_out[m.signal]} elements, "
                f"the map gives {len(m.fields)} fields"
            )
    missing = [n for n in sizes_in if n not in {m.signal for m in topics.inputs}]
    if missing:
        raise TargetError(
            f"topic map leaves the inputs {missing} unmapped: give each a topic "
            "and field, or a constant value"
        )
    if topics.rate_hz is not None and not topics.rate_hz > 0:
        raise TargetError(f"topic map: rate_hz must be positive, got {topics.rate_hz}")
    return topics


def _period_ns(ctl: Controller, topics: TopicMap) -> int:
    period = 1.0 / topics.rate_hz if topics.rate_hz else ctl.period_s
    return round(period * 1e9)


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


# ---------------------------------------------------------------------------
# ROS 2.
# ---------------------------------------------------------------------------


def _ros_header(msg_type: str) -> str:
    pkg, name = _ROS_TYPE.match(msg_type).groups()  # type: ignore[union-attr]
    snake = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()
    return f"{pkg}/msg/{snake}.hpp"


def _ros_cpp(msg_type: str) -> str:
    pkg, name = _ROS_TYPE.match(msg_type).groups()  # type: ignore[union-attr]
    return f"{pkg}::msg::{name}"


def _ros_node(ctl: Controller, topics: TopicMap) -> str:
    n = ctl.name
    cls = f"{_camel(n)}Node"
    subscribed: dict[tuple[str, str], list[SignalMap]] = {}
    for m in topics.inputs:
        if m.topic is not None:
            subscribed.setdefault((m.topic, m.type or ""), []).append(m)
    published: dict[tuple[str, str], list[SignalMap]] = {}
    for m in topics.outputs:
        published.setdefault((m.topic or "", m.type or ""), []).append(m)
    headers = sorted({_ros_header(t) for _, t in (*subscribed, *published)})
    members = [f"  {n}_t ctl_{{}};"]
    for name, size in ctl.inputs:
        const = next(m for m in topics.inputs if m.signal == name)
        init = _literal(const.value) if const.topic is None else "0.0"
        members.append(f"  double in_{name}_[{size}] = {{{init}}};")
    ctor = [f"    {n}_init(&ctl_);"]
    for k, ((topic, msg_type), maps) in enumerate(subscribed.items()):
        cpp = _ros_cpp(msg_type)
        members.append(f"  rclcpp::Subscription<{cpp}>::SharedPtr sub_{k}_;")
        body = [
            f"in_{m.signal}_[{j}] = {_scaled(m, f'static_cast<double>(msg->{path})')};"
            for m in maps
            for j, path in enumerate(m.fields)
        ]
        ctor += [
            f'    sub_{k}_ = create_subscription<{cpp}>("{topic}", 10,',
            f"      [this](const {cpp}::ConstSharedPtr msg) {{",
            *(f"        {line}" for line in body),
            "      });",
        ]
    for k, ((topic, msg_type), _) in enumerate(published.items()):
        cpp = _ros_cpp(msg_type)
        members.append(f"  rclcpp::Publisher<{cpp}>::SharedPtr pub_{k}_;")
        ctor.append(f'    pub_{k}_ = create_publisher<{cpp}>("{topic}", 10);')
    period_ns = _period_ns(ctl, topics)
    ctor += [
        f"    timer_ = create_wall_timer(std::chrono::nanoseconds({period_ns}),",
        "      [this]() { step(); });",
    ]
    members.append("  rclcpp::TimerBase::SharedPtr timer_;")
    outs = [f"    double out_{name}[{size}];" for name, size in ctl.outputs]
    call = ", ".join(
        ["&ctl_", *(f"in_{name}_" for name, _ in ctl.inputs)]
        + [f"out_{name}" for name, _ in ctl.outputs]
    )
    pubs = []
    for k, ((_, msg_type), maps) in enumerate(published.items()):
        pubs.append(f"    {_ros_cpp(msg_type)} msg_{k};")
        pubs += [
            f"    msg_{k}.{path} = static_cast<std::remove_reference_t<"
            f"decltype(msg_{k}.{path})>>({_scaled(m, f'out_{m.signal}[{j}]')});"
            for m in maps
            for j, path in enumerate(m.fields)
        ]
        pubs.append(f"    pub_{k}_->publish(msg_{k});")
    return (
        _banner(ctl)
        + f"""//
// The controller {n} as a ROS 2 node: every {period_ns} ns a wall timer
// runs one step on the latest value of each subscribed input and publishes
// the outputs. Topics and fields: config/topics.json.
#include <chrono>
#include <memory>
#include <type_traits>

#include "rclcpp/rclcpp.hpp"
{chr(10).join(f'#include "{h}"' for h in headers)}

extern "C" {{
#include "{n}/{n}.h"
}}

class {cls} : public rclcpp::Node {{
 public:
  {cls}() : Node("{n}") {{
{chr(10).join(ctor)}
  }}

 private:
  void step() {{
{chr(10).join(outs)}
    if ({n}_step({call}) != 0) {{
      RCLCPP_ERROR(get_logger(), "{n}_step failed; outputs not published");
      return;
    }}
{chr(10).join(pubs)}
  }}

{chr(10).join(members)}
}};

int main(int argc, char **argv) {{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<{cls}>());
  rclcpp::shutdown();
  return 0;
}}
"""
    )


def export_ros2_package(
    build: Any,
    out_dir: Path | str,
    *,
    topics: TopicMap | Path | str | Mapping[str, Any],
    name: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    period_s: float | None = None,
    maintainer: tuple[str, str] = ("Maintainer", "maintainer@example.com"),
    license: str = "Proprietary",
) -> FirmwarePackage:
    """Write an ``ament_cmake`` package whose node runs the controller.

    ``out_dir`` gets ``package.xml``, ``CMakeLists.txt`` (the controller as a
    static library, the node ``<name>_node`` linked to ``rclcpp`` and the
    message packages the map uses), ``src/<name>_node.cpp``, the controller's
    C and API (as :func:`export_host_package` writes them),
    ``config/topics.json`` (the map, as read) and ``jaxility.lock.json``.
    ``topics`` is a :class:`TopicMap` or its JSON file (``middleware="ros2"``).
    Put the package in a workspace's ``src/`` and build it with ``colcon
    build``: that needs ROS 2 (Humble or later), which jaxility does not
    install or run.
    """
    ctl = controller_of(
        build,
        name=name,
        input_names=input_names,
        output_names=output_names,
        period_s=period_s,
    )
    tmap = (
        topics
        if isinstance(topics, TopicMap)
        else load_topic_map(topics, middleware="ros2")
    )
    tmap = _checked(ctl, tmap)
    msg_pkgs = sorted(
        {
            _ROS_TYPE.match(m.type).group(1)  # type: ignore[union-attr]
            for m in (*tmap.inputs, *tmap.outputs)
            if m.type
        }
    )
    n = ctl.name
    files = _controller_files(ctl)
    files["src/" + f"{n}_node.cpp"] = _ros_node(ctl, tmap).encode()
    depends = "\n".join(f"  <depend>{p}</depend>" for p in ["rclcpp", *msg_pkgs])
    files["package.xml"] = f"""<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
{_banner(ctl, "xml")}<package format="3">
  <name>{n}</name>
  <version>1.0.0</version>
  <description>
    The controller {n} as a ROS 2 node, stepping every {ctl.period_s!r} s.
  </description>
  <maintainer email="{maintainer[1]}">{maintainer[0]}</maintainer>
  <license>{license}</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
{depends}
  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
""".encode()
    finds = "\n".join(f"find_package({p} REQUIRED)" for p in ["rclcpp", *msg_pkgs])
    links = " ".join(["rclcpp::rclcpp", *(f"${{{p}_TARGETS}}" for p in msg_pkgs)])
    files[
        "CMakeLists.txt"
    ] = f"""{_banner(ctl, "cmake")}cmake_minimum_required(VERSION 3.8)
project({n} LANGUAGES C CXX)

find_package(ament_cmake REQUIRED)
{finds}

add_library({n}_controller STATIC src/{ctl.kernel}.c src/{n}_api.c)
set_target_properties({n}_controller PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                      POSITION_INDEPENDENT_CODE ON)
target_include_directories({n}_controller
  PUBLIC ${{CMAKE_CURRENT_SOURCE_DIR}}/include
  PRIVATE ${{CMAKE_CURRENT_SOURCE_DIR}}/src)
target_link_libraries({n}_controller PRIVATE m)

add_executable({n}_node src/{n}_node.cpp)
target_compile_features({n}_node PRIVATE cxx_std_17)
target_link_libraries({n}_node {n}_controller {links})

install(TARGETS {n}_node DESTINATION lib/${{PROJECT_NAME}})
install(FILES config/topics.json DESTINATION share/${{PROJECT_NAME}}/config)

ament_package()
""".encode()
    files["config/topics.json"] = (
        json.dumps(_map_json(tmap), indent=2) + "\n"
    ).encode()
    root, lock = _write(Path(out_dir), files)
    return FirmwarePackage(
        root=root,
        name=n,
        header=root / f"include/{n}/{n}.h",
        files=lock,
        controller=ctl,
    )


def _map_json(tmap: TopicMap) -> dict[str, Any]:
    def one(m: SignalMap) -> dict[str, Any]:
        if m.topic is None:
            return {"value": list(m.value)}
        doc: dict[str, Any] = {"topic": m.topic, "fields": list(m.fields)}
        if m.type:
            doc["type"] = m.type
        if m.scale != 1.0:
            doc["scale"] = m.scale
        return doc

    doc: dict[str, Any] = {
        "inputs": {m.signal: one(m) for m in tmap.inputs},
        "outputs": {m.signal: one(m) for m in tmap.outputs},
    }
    if tmap.rate_hz is not None:
        doc["rate_hz"] = tmap.rate_hz
    return doc


# ---------------------------------------------------------------------------
# PX4.
# ---------------------------------------------------------------------------


def _px4_sources(ctl: Controller, tmap: TopicMap) -> tuple[str, str]:
    n = ctl.name
    cls = f"{_camel(n)}Module"
    subs: dict[str, list[SignalMap]] = {}
    for m in tmap.inputs:
        if m.topic is not None:
            subs.setdefault(m.topic, []).append(m)
    pubs: dict[str, list[SignalMap]] = {}
    for m in tmap.outputs:
        pubs.setdefault(m.topic or "", []).append(m)
    includes = "\n".join(
        f"#include <uORB/topics/{t}.h>" for t in sorted({*subs, *pubs})
    )
    members = [f"  {n}_t _ctl{{}};"]
    for name, size in ctl.inputs:
        const = next(m for m in tmap.inputs if m.signal == name)
        init = _literal(const.value) if const.topic is None else "0.0"
        members.append(f"  double _in_{name}[{size}]{{{init}}};")
    members += [f"  uORB::Subscription _sub_{t}{{ORB_ID({t})}};" for t in subs] + [
        f"  uORB::Publication<{t}_s> _pub_{t}{{ORB_ID({t})}};" for t in pubs
    ]
    period_us = round(_period_ns(ctl, tmap) / 1000)
    hpp = f"""{_banner(ctl)}#pragma once

#include <type_traits>

#include <px4_platform_common/module.h>
#include <px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp>
#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
{includes}

extern "C" {{
#include "{n}/{n}.h"
}}

// The controller {n} as a PX4 work-queue module, run every {period_us} us.
// Topics and fields: topics.json.
class {cls} : public ModuleBase<{cls}>, public px4::ScheduledWorkItem {{
 public:
  {cls}();
  ~{cls}() override = default;

  static int task_spawn(int argc, char *argv[]);
  static int custom_command(int argc, char *argv[]);
  static int print_usage(const char *reason = nullptr);

  bool init();

 private:
  void Run() override;

{chr(10).join(members)}
}};
"""
    reads = []
    for t, maps in subs.items():
        reads += [
            "  {",
            f"    {t}_s msg{{}};",
            f"    if (_sub_{t}.copy(&msg)) {{",
            *(
                f"      _in_{m.signal}[{j}] = "
                f"{_scaled(m, f'static_cast<double>(msg.{path})')};"
                for m in maps
                for j, path in enumerate(m.fields)
            ),
            "    }",
            "  }",
        ]
    outs = [f"  double out_{name}[{size}];" for name, size in ctl.outputs]
    call = ", ".join(
        ["&_ctl", *(f"_in_{name}" for name, _ in ctl.inputs)]
        + [f"out_{name}" for name, _ in ctl.outputs]
    )
    writes = []
    for t, maps in pubs.items():
        writes += [
            "  {",
            f"    {t}_s msg{{}};",
            *(
                f"    msg.{path} = static_cast<std::remove_reference_t<"
                f"decltype(msg.{path})>>({_scaled(m, f'out_{m.signal}[{j}]')});"
                for m in maps
                for j, path in enumerate(m.fields)
            ),
            "    msg.timestamp = hrt_absolute_time();",
            f"    _pub_{t}.publish(msg);",
            "  }",
        ]
    cpp = f"""{_banner(ctl)}#include "{n}_module.hpp"

#include <drivers/drv_hrt.h>
#include <px4_platform_common/log.h>

{cls}::{cls}() : ScheduledWorkItem(MODULE_NAME, px4::wq_configurations::rate_ctrl) {{}}

bool {cls}::init() {{
  {n}_init(&_ctl);
  ScheduleOnInterval({period_us});
  return true;
}}

void {cls}::Run() {{
  if (should_exit()) {{
    ScheduleClear();
    exit_and_cleanup();
    return;
  }}
{chr(10).join(reads)}
{chr(10).join(outs)}
  if ({n}_step({call}) != 0) {{
    PX4_ERR("{n}_step failed; outputs not published");
    return;
  }}
{chr(10).join(writes)}
}}

int {cls}::task_spawn(int argc, char *argv[]) {{
  {cls} *instance = new {cls}();
  if (instance != nullptr) {{
    _object.store(instance);
    _task_id = task_id_is_work_queue;
    if (instance->init()) {{
      return PX4_OK;
    }}
  }} else {{
    PX4_ERR("alloc failed");
  }}
  delete instance;
  _object.store(nullptr);
  _task_id = -1;
  return PX4_ERROR;
}}

int {cls}::custom_command(int argc, char *argv[]) {{
  return print_usage("unknown command");
}}

int {cls}::print_usage(const char *reason) {{
  if (reason != nullptr) {{
    PX4_WARN("%s\\n", reason);
  }}
  PRINT_MODULE_DESCRIPTION("The generated controller {n}, run every {period_us} us.");
  PRINT_MODULE_USAGE_NAME("{n}", "controller");
  PRINT_MODULE_USAGE_COMMAND("start");
  PRINT_MODULE_USAGE_DEFAULT_COMMANDS();
  return 0;
}}

extern "C" __EXPORT int {n}_main(int argc, char *argv[]) {{
  return {cls}::main(argc, argv);
}}
"""
    return hpp, cpp


def export_px4_module(
    build: Any,
    out_dir: Path | str,
    *,
    topics: TopicMap | Path | str | Mapping[str, Any],
    name: str | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    period_s: float | None = None,
) -> FirmwarePackage:
    """Write a PX4 module that runs the controller on a work queue.

    ``out_dir`` gets ``CMakeLists.txt`` (``px4_add_module``), ``Kconfig``,
    ``<name>_module.hpp`` / ``.cpp`` (a ``ScheduledWorkItem`` on the
    ``rate_ctrl`` queue, scheduled at the controller's rate: it copies the
    mapped uORB fields into the inputs, steps, and publishes the outputs with
    a timestamp), the controller's C and API, ``topics.json`` and
    ``jaxility.lock.json``. ``topics`` maps signals to uORB topics and fields
    (``middleware="px4"``). Copy the directory to ``src/modules/<name>`` in a
    PX4 tree and enable ``CONFIG_MODULES_<NAME>``: that needs the PX4 tree and
    its toolchain, which jaxility does not fetch or run.
    """
    ctl = controller_of(
        build,
        name=name,
        input_names=input_names,
        output_names=output_names,
        period_s=period_s,
    )
    tmap = (
        topics
        if isinstance(topics, TopicMap)
        else load_topic_map(topics, middleware="px4")
    )
    tmap = _checked(ctl, tmap)
    n = ctl.name
    hpp, cpp = _px4_sources(ctl, tmap)
    files = _controller_files(ctl)
    files[f"{n}_module.hpp"] = hpp.encode()
    files[f"{n}_module.cpp"] = cpp.encode()
    files["CMakeLists.txt"] = f"""{_banner(ctl, "cmake")}px4_add_module(
	MODULE modules__{n}
	MAIN {n}
	INCLUDES
		include
		src
	SRCS
		{n}_module.cpp
		{n}_module.hpp
		src/{ctl.kernel}.c
		src/{n}_api.c
	DEPENDS
		px4_work_queue
)
""".encode()
    files["Kconfig"] = f"""menuconfig MODULES_{n.upper()}
	bool "{n}"
	default n
	---help---
		The generated controller {n}, run every {ctl.period_s!r} s.
""".encode()
    files["topics.json"] = (json.dumps(_map_json(tmap), indent=2) + "\n").encode()
    root, lock = _write(Path(out_dir), files)
    return FirmwarePackage(
        root=root,
        name=n,
        header=root / f"include/{n}/{n}.h",
        files=lock,
        controller=ctl,
    )


__all__ = [
    "Controller",
    "FirmwarePackage",
    "LOCK_FILENAME",
    "SignalMap",
    "TopicMap",
    "controller_of",
    "export_host_package",
    "export_px4_module",
    "export_ros2_package",
    "load_topic_map",
]
