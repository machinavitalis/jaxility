# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility targets [--detail]``: every target, its toolchain and its status."""

from __future__ import annotations

import json
import sys
from typing import Any


def _row(target: Any, *, detail: bool) -> dict[str, Any]:
    from ..builder_cross import verify_toolchain_installed
    from ..errors import ToolchainError
    from ..targets import is_mock, target_status

    row: dict[str, Any] = {
        "name": target.name,
        "family": target.family,
        "status": target_status(target),
        "toolchain": f"{target.toolchain.name} {target.toolchain.version}",
    }
    if detail:
        row["profile"] = target.model_dump(mode="json")
        row["profile_hash_hex"] = target.hash_hex
        if is_mock(target):
            row["toolchain_installed"] = None
        else:
            try:
                row["toolchain_installed"] = verify_toolchain_installed(target)
            except ToolchainError as exc:
                row["toolchain_installed"] = False
                row["toolchain_problem"] = str(exc)
    return row


def run_targets(*, detail: bool) -> int:
    """Print the target list as JSON on stdout (PATTERNS §8.2); exit ``0``.

    ``--detail`` adds each full profile, its hash, and whether its pinned
    toolchain is installed here (the detected version, or ``false`` and why).
    """
    from ..targets import ALL_TARGETS, current_host_target

    rows = [_row(t, detail=detail) for t in ALL_TARGETS.values()]
    payload = {"host": current_host_target().name, "targets": rows}
    print(json.dumps(payload, indent=2), file=sys.stdout)
    return 0


__all__ = ["run_targets"]
