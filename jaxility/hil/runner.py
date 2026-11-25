# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Target runners — execute a HIL-instrumented artifact, return its trace.

A :class:`TargetRunner` is the transport seam between the host harness
and wherever the deployed artifact actually runs. The harness does not
care *how* the artifact executes — only that, given a cycle count and a
seed, it returns the artifact's raw stdout trace (parsed downstream by
:mod:`jaxility.hil.trace`). Three runners ship today:

* :class:`LocalRunner` — runs a host-native binary as a subprocess. The
  everywhere-available path (CI, dev box) for validating the harness and
  the codegen logic without hardware.
* :class:`ContainerRunner` — runs a cross-built Linux binary in a local
  container image (the cross toolchain's), off the board: a container on
  the build host, not the target, as its ``where`` says.
* :class:`SshRunner` — runs a binary already present on a remote target
  over SSH. The real-silicon path: the Raspberry Pi 5 launch target, or
  any reachable Cortex-A box. :meth:`SshRunner.deploy_binary` ships a
  locally-built (cross-compiled, T-034) artifact to the target first.

Both honour the loud-failure rule (invariant 7): a non-zero exit, a
timeout, or a transport error raises :class:`~jaxility.errors.HILError`
rather than returning a partial trace. Subprocess calls go through
``subprocess.run`` directly, matching the existing toolchain wrappers
(``jaxility.builder_cross``); the planned central ``subprocess_runner``
(PATTERNS §2.1) is not wired yet.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..errors import HILError
from ..toolchain_image import image_id, image_platform, in_image

if TYPE_CHECKING:
    from .cosim import StepConnection

DEFAULT_TIMEOUT_S = 30.0
"""Default wall-clock budget for a single target run."""


@runtime_checkable
class TargetRunner(Protocol):
    """Runs a HIL artifact for ``n_steps`` cycles and returns raw stdout."""

    @property
    def label(self) -> str:
        """Human-readable identity of the transport (for the HIL report)."""

    def run(self, *, n_steps: int, seed: int) -> str:
        """Execute the artifact and return its captured stdout trace."""


ScheduledChange = tuple[int, str, tuple[float, ...]]
"""``(at_step, name, value)`` of a parameter change a runner will apply."""


def _schedule(
    changes: list[ScheduledChange], name: str, value: object, at_step: int
) -> None:
    if not name.isidentifier():
        raise HILError(f"parameter name {name!r} is not an identifier")
    if at_step < 0:
        raise HILError(f"at_step must be >= 0, got {at_step}")
    import numpy as np

    flat = tuple(float(v) for v in np.asarray(value, dtype=np.float64).ravel())
    if not flat:
        raise HILError(f"parameter {name!r} needs at least one value")
    changes.append((int(at_step), name, flat))


def _no_parameter_channel(changes: list[ScheduledChange], label: str) -> None:
    if changes:
        raise HILError(
            f"{label}: {len(changes)} parameter change(s) are scheduled, but a "
            "trace run has no parameter channel; run a step server (a "
            "jaxility.build_tunable controller) with jaxility.hil.run_with_plant, "
            "which applies them at their steps and records them."
        )


def _check(completed: subprocess.CompletedProcess[str], *, what: str) -> str:
    """Return stdout, or raise HILError with stderr context on failure."""
    if completed.returncode != 0:
        raise HILError(
            f"{what} exited {completed.returncode}. stderr:\n"
            f"{completed.stderr.strip() or '(empty)'}"
        )
    return completed.stdout


@dataclass(frozen=True)
class LocalRunner:
    """Run a host-native HIL binary as a local subprocess."""

    executable: Path
    timeout_s: float = DEFAULT_TIMEOUT_S
    xcp_a2l: Path | None = None
    """The build's A2L: a parameter set while it runs then goes over XCP on
    TCP, by the A2L's address, rather than the stdio channel's ``set``."""
    parameter_changes: list[ScheduledChange] = field(
        default_factory=list, compare=False, repr=False
    )
    """Parameter changes :meth:`set_parameter` scheduled, as
    ``(at_step, name, value)``."""

    @property
    def label(self) -> str:
        return f"local:{self.executable}"

    def set_parameter(self, name: str, value: object, *, at_step: int = 0) -> None:
        """Set tunable parameter ``name`` to ``value`` at cycle ``at_step``.

        Applied by :func:`jaxility.hil.run_with_plant` over the step server's
        parameter channel (the controller's parameter struct, see
        :func:`jaxility.build_tunable`), and recorded in the run; the binary,
        and so the artifact hash, does not change.
        """
        _schedule(self.parameter_changes, name, value, at_step)

    def open(self) -> StepConnection:
        """Start the executable as a step server; see :class:`StepConnection`
        (over XCP for its parameters when :attr:`xcp_a2l` names the A2L)."""
        from .cosim import StepConnection

        exe = Path(self.executable)
        if not exe.exists():
            raise HILError(f"HIL executable not found: {exe}")
        return StepConnection(
            [str(exe)],
            label=self.label,
            timeout_s=self.timeout_s,
            xcp_a2l=self.xcp_a2l,
        )

    def run(self, *, n_steps: int, seed: int) -> str:
        _no_parameter_channel(self.parameter_changes, self.label)
        exe = Path(self.executable)
        if not exe.exists():
            raise HILError(f"HIL executable not found: {exe}")
        argv = [str(exe), str(n_steps), str(seed)]
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise HILError(
                f"local HIL run timed out after {self.timeout_s}s: {shlex.join(argv)}"
            ) from exc
        return _check(completed, what=f"local HIL run {shlex.join(argv)}")


@dataclass(frozen=True)
class ContainerRunner:
    """Run a cross-built Linux HIL binary in a local container image.

    The image (the cross toolchain's, ``JAXILITY_TOOLCHAIN_IMAGE``) is
    already on this machine and is never pulled; the binary's directory is
    mounted at its own path and the container has no network
    (:func:`jaxility.toolchain_image.in_image`). A binary that loads a shared
    object finds it through its rpath, inside that directory
    (:func:`jaxility.hil.cross_build_controller_hil_binary` puts the build's
    own beside it).

    The machine is a Linux container on this build host, not the target:
    :attr:`where` says so, and :func:`jaxility.hil.run_hil` copies it into
    the report. On an Arm host an arm64 image runs natively; elsewhere it
    runs under emulation.
    """

    executable: Path
    image: str
    target_family: str | None = None
    """The target the binary was built for (``"cortex-a76"``), named in
    :attr:`where` as the machine it did not run on."""
    timeout_s: float = DEFAULT_TIMEOUT_S
    parameter_changes: list[ScheduledChange] = field(
        default_factory=list, compare=False, repr=False
    )
    """Parameter changes :meth:`set_parameter` scheduled; a trace run has no
    parameter channel, so any is refused."""

    @property
    def label(self) -> str:
        return f"container:{self.image}:{self.executable}"

    @property
    def where(self) -> str:
        """Where the binary runs, in words: the image's container on this
        build host, and not the target."""
        target = f"a {self.target_family}" if self.target_family else "the target"
        return (
            f"the {self.image} image's {image_platform(self.image)} container "
            f"on this build host, not {target}"
        )

    def set_parameter(self, name: str, value: object, *, at_step: int = 0) -> None:
        """Schedule a parameter change; :meth:`run` refuses it, as
        :meth:`LocalRunner.run` does."""
        _schedule(self.parameter_changes, name, value, at_step)

    def open(self) -> StepConnection:
        """Start the executable as a step server in the image's container,
        over the container's stdin and stdout (``docker run -i``, no pull, no
        network); see :class:`StepConnection`."""
        from .cosim import StepConnection

        exe = Path(self.executable).absolute()
        if not exe.exists():
            raise HILError(f"step server not found: {exe}")
        image_id(self.image)
        argv = in_image(self.image, [str(exe)], mounts=(exe.parent,), interactive=True)
        return StepConnection(argv, label=self.label, timeout_s=self.timeout_s)

    def run(self, *, n_steps: int, seed: int) -> str:
        _no_parameter_channel(self.parameter_changes, self.label)
        exe = Path(self.executable).absolute()
        if not exe.exists():
            raise HILError(f"HIL executable not found: {exe}")
        image_id(self.image)
        argv = in_image(
            self.image, [str(exe), str(n_steps), str(seed)], mounts=(exe.parent,)
        )
        try:
            completed = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            raise HILError(
                f"container HIL run timed out after {self.timeout_s}s: "
                f"{shlex.join(argv)}"
            ) from exc
        return _check(completed, what=f"container HIL run in {self.image}")


@dataclass(frozen=True)
class SshRunner:
    """Run a HIL binary already present on a remote target over SSH.

    ``host`` is any destination ``ssh`` understands (``user@host``, or a
    ``~/.ssh/config`` alias). ``remote_executable`` is an absolute path
    on the target. ``ssh_opts`` are extra ``ssh`` flags (e.g. a
    ``BatchMode=yes`` / ``ConnectTimeout`` pair); they default to a
    non-interactive, fail-fast set so a missing key never hangs the run.
    """

    host: str
    remote_executable: str
    ssh_opts: tuple[str, ...] = (
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
    )
    timeout_s: float = DEFAULT_TIMEOUT_S
    parameter_changes: list[ScheduledChange] = field(
        default_factory=list, compare=False, repr=False
    )
    """Parameter changes :meth:`set_parameter` scheduled."""

    @property
    def label(self) -> str:
        return f"ssh:{self.host}:{self.remote_executable}"

    def set_parameter(self, name: str, value: object, *, at_step: int = 0) -> None:
        """Set tunable parameter ``name`` to ``value`` at cycle ``at_step``.

        As :meth:`LocalRunner.set_parameter`, over SSH.
        """
        _schedule(self.parameter_changes, name, value, at_step)

    def open(self) -> StepConnection:
        """Start the remote executable as a step server over SSH."""
        from .cosim import StepConnection

        argv = ["ssh", *self.ssh_opts, self.host, shlex.quote(self.remote_executable)]
        return StepConnection(argv, label=self.label, timeout_s=self.timeout_s)

    def run(self, *, n_steps: int, seed: int) -> str:
        _no_parameter_channel(self.parameter_changes, self.label)
        remote_cmd = f"{shlex.quote(self.remote_executable)} {int(n_steps)} {int(seed)}"
        argv = ["ssh", *self.ssh_opts, self.host, remote_cmd]
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise HILError(
                f"ssh HIL run timed out after {self.timeout_s}s on {self.host}"
            ) from exc
        return _check(completed, what=f"ssh HIL run on {self.host}")

    @classmethod
    def deploy_binary(
        cls,
        host: str,
        local_executable: Path,
        *,
        remote_dir: str,
        ssh_opts: tuple[str, ...] = (
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
        ),
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> SshRunner:
        """Ship a locally-built target binary to ``host`` and return a runner.

        Used by the cross-compiled deployment path (T-034): the artifact
        is built on the host for the target ABI, copied over, made
        executable, and then run via :meth:`run`. ``scp`` and the
        ``chmod`` go through the same loud-failure discipline as the run.
        """
        local = Path(local_executable)
        if not local.exists():
            raise HILError(f"local HIL binary to deploy not found: {local}")
        remote_path = f"{remote_dir.rstrip('/')}/{local.name}"
        # scp uses -O (legacy protocol) implicitly on modern clients; the
        # default sftp path is fine here. Keep the same non-interactive opts.
        scp_argv = ["scp", *ssh_opts, str(local), f"{host}:{remote_path}"]
        try:
            scp = subprocess.run(
                scp_argv, capture_output=True, text=True, timeout=timeout_s
            )
            _check(scp, what=f"scp HIL binary to {host}")
            chmod_argv = [
                "ssh",
                *ssh_opts,
                host,
                f"chmod +x {shlex.quote(remote_path)}",
            ]
            chmod = subprocess.run(
                chmod_argv, capture_output=True, text=True, timeout=timeout_s
            )
            _check(chmod, what=f"chmod HIL binary on {host}")
        except subprocess.TimeoutExpired as exc:
            raise HILError(
                f"deploying HIL binary to {host} timed out after {timeout_s}s"
            ) from exc
        return cls(
            host=host,
            remote_executable=remote_path,
            ssh_opts=ssh_opts,
            timeout_s=timeout_s,
        )
