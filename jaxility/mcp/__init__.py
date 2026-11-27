# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""FastMCP server exposing the command line and the API as agent tools.

The MCP server (:mod:`jaxility.mcp.server`) wraps the CLI (ADR-013): build,
verify, bench, hil, targets, coverage and build-urdf each run the command
line of that name. ``build_function`` and ``export_fmu``, which have no
command line, run the Python API in a worker process
(:mod:`jaxility.mcp.worker`). Stable ``@<type>[<hash>]`` handles follow the
Jaxterity pattern; the source robot's ``attestation_handle`` becomes
``@robot[<hash>]`` at the MCP boundary.
"""
