# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Every ``Target`` profile by name, and what each one can do today.

The command line takes a target by name (``--target pi5``); this module is
the one lookup it and the Python API use. :func:`target_status` says, per
target, which build lanes reach it and whether HIL parity has run on it, so
``jaxility targets`` reports what the code does rather than what the profile
describes.
"""

from __future__ import annotations

from .extended_targets import EXTENDED_TARGETS
from .host import HOST_TARGETS, current_host_target
from .mock import MOCK_TARGETS
from .models import Target
from .pi5 import PI5

ALL_TARGETS: dict[str, Target] = {
    **HOST_TARGETS,
    PI5.name: PI5,
    **EXTENDED_TARGETS,
    **MOCK_TARGETS,
}
"""Every target profile, by its ``--target`` name (``host`` is an alias)."""


def is_host(target: Target) -> bool:
    """The build host itself: acados compiles with the host compiler."""
    return target.name in HOST_TARGETS


def is_mock(target: Target) -> bool:
    """A mock profile: a Python stub toolchain, for tests only."""
    return target.name in MOCK_TARGETS


def is_bare_metal(target: Target) -> bool:
    """No MMU (Cortex-M class): no OS, no acados runtime."""
    return not target.memory.has_mmu


def resolve_target(name: str | Target) -> Target:
    """Return the target called ``name`` (``"host"`` is the current host).

    Raises
    ------
    KeyError
        ``name`` is not a target; the message lists the names.
    """
    if isinstance(name, Target):
        return name
    if name == "host":
        return current_host_target()
    try:
        return ALL_TARGETS[name]
    except KeyError:
        raise KeyError(
            f"unknown target {name!r}; targets: host, {', '.join(sorted(ALL_TARGETS))}"
        ) from None


def target_status(target: Target) -> str:
    """One line: which lanes build for ``target`` and whether HIL has run on it."""
    if is_mock(target):
        return "mock: Python stub toolchain, for tests only"
    if is_host(target):
        return "host: OCP and fixed-law builds, HIL parity on the host"
    if target.name == PI5.name:
        return (
            "supported: OCP build (cross-built acados), HIL parity and benchmark "
            "on a Raspberry Pi 5"
        )
    if is_bare_metal(target):
        return (
            "experimental: fixed-law C compiles with the pinned toolchain; no OCP "
            "runtime (KNOWN_GAPS 'OCP controllers on bare-metal Cortex-M'), no HIL"
        )
    from ..builder_cross import cflags_for_family
    from ..errors import TargetError

    try:
        cflags_for_family(target.family)
    except TargetError:
        return "experimental: profile only; no cross-compile flags yet, no HIL"
    return "experimental: OCP cross-compile flags only, no HIL"


__all__ = [
    "ALL_TARGETS",
    "is_bare_metal",
    "is_host",
    "is_mock",
    "resolve_target",
    "target_status",
]
