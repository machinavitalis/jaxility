# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Top-level CLI.

The CLI is the canonical surface (ADR-013). The Python API exists and is
documented but the docs lead with the CLI. The ``jaxility`` console entry
point is wired in pyproject.toml ``[project.scripts]`` and dispatches
through :func:`main` below.

Live subcommands:

* ``jaxility build <robot> --target <name> [--template <name>]`` — build a
  zoo controller and write its ``manifest.json``.
* ``jaxility verify <manifest> [--artifact <file>]`` — verify an
  attestation manifest (and the artifact's hash against it).
* ``jaxility targets [--detail]`` — every target, its toolchain and status.
* ``jaxility hil <robot> --target <host|pi5>`` — step-locked HIL parity.
* ``jaxility bench <robot> --target <host|pi5>`` — solve-time benchmark.
* ``jaxility coverage [--target <family>]`` — the coverage matrix.
* ``jaxility build-urdf <file>`` — a joint-space regulator from a URDF/MJCF.
* ``jaxility mcp serve`` — launch the FastMCP server.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the ``jaxility`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="jaxility",
        description=(
            "Jaxility — open-source compiler from JAX-trained robotics to Arm "
            "silicon, with signed attestation manifests."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    mcp = sub.add_parser("mcp", help="Model Context Protocol server commands.")
    mcp_sub = mcp.add_subparsers(dest="mcp_command", required=True)
    mcp_sub.add_parser("serve", help="Run the Jaxility MCP server on stdio.")

    verify = sub.add_parser(
        "verify",
        help=(
            "Verify a Jaxility attestation manifest against schema v0. "
            "Emits a structured ChainReport on stdout (PATTERNS §8.2)."
        ),
    )
    verify.add_argument(
        "manifest",
        type=Path,
        help="Path to the manifest JSON file to verify.",
    )
    verify.add_argument(
        "--artifact",
        dest="artifact",
        type=Path,
        default=None,
        help=(
            "The deployed artifact file; verification also checks its BLAKE3 "
            "against the manifest's artifact_content_hash."
        ),
    )
    verify.add_argument(
        "--expected-hash",
        dest="expected_hash",
        default=None,
        help=(
            "Hex-encoded BLAKE3 digest that an out-of-band source claims "
            "this manifest produces (e.g. a benchmark-registry entry). "
            "When supplied, verification fails on mismatch — which is how "
            "tampering is detected at the OSS hash-chain level."
        ),
    )

    coverage = sub.add_parser(
        "coverage",
        help=(
            "Print the JAX-op coverage matrix as Markdown (invariant 7). "
            "Optionally filtered to a single target family."
        ),
    )
    coverage.add_argument(
        "--target",
        dest="target_family",
        default=None,
        help=(
            "Restrict the table to this target (``pi5``) or family "
            "(``mock-cortex-a``, ``cortex-a76``). "
            "Default emits every family."
        ),
    )

    build = sub.add_parser(
        "build",
        help=(
            "Build a zoo robot's controller for a target and write its "
            "manifest.json (read by ``jaxility verify``). Hosts build the OCP "
            "solver with acados; Cortex-A targets cross-build it with the "
            "pinned Arm toolchain; bare-metal targets are refused (no OCP "
            "runtime). See ``jaxility targets``."
        ),
    )
    build.add_argument(
        "zoo_name",
        help="Zoo entry name (see ``jaxility.zoo.available()``).",
    )
    build.add_argument(
        "--target",
        dest="target_name",
        default="host",
        help=(
            "Target name: ``host`` (auto-detects darwin/linux), "
            "``host-darwin``, ``host-linux``, ``pi5``, ``cortex-m4``, ... "
            "(``jaxility targets`` lists them). Default ``host``."
        ),
    )
    build.add_argument(
        "--template",
        dest="template",
        default=None,
        help=(
            "Controller template: ``LQR``, ``TrackingMPC``, ``WBC`` or "
            "``CentroidalMPC`` (any case). Default: the zoo entry's own."
        ),
    )
    build.add_argument(
        "--work-dir",
        dest="work_dir",
        default=None,
        help=(
            "Directory the build writes generated C, binaries and "
            "manifest.json into. Defaults to "
            "``~/.cache/jaxility/builds/<robot>/<target>/``."
        ),
    )

    build.add_argument(
        "--project",
        dest="project",
        default=None,
        help=(
            "Also write a self-contained C project here (host builds): the "
            "generated sources, acados' headers and libraries, a Makefile "
            "with relative paths, a lock of every file and its own manifest."
        ),
    )

    targets = sub.add_parser(
        "targets",
        help="List every target profile with its toolchain pin and status.",
    )
    targets.add_argument(
        "--detail",
        action="store_true",
        help=(
            "Add each full profile, its hash, and whether its pinned toolchain "
            "is installed on this host."
        ),
    )

    hil = sub.add_parser(
        "hil",
        help=(
            "Step-locked HIL parity: build the controller, run its closed-loop "
            "binary on the target, compare every cycle with the host reference. "
            "Emits the HILReport as JSON."
        ),
    )
    hil.add_argument(
        "robot",
        help="``cartpole``, or a built bundle's directory (``bundle.json``).",
    )
    hil.add_argument(
        "--target",
        dest="target_name",
        default="host",
        help=(
            "``host`` (local binary; the host stand-in for the Pi 5 gate) or "
            "``pi5`` (built and run on a tethered Pi 5 via "
            "``JAXILITY_HIL_SSH_HOST``; with no board named and "
            "``JAXILITY_TOOLCHAIN_IMAGE`` naming the Pi 5's compiler image, "
            "built and run in that image's container, the report saying so). "
            "Default ``host``."
        ),
    )
    hil.add_argument("--steps", dest="n_steps", type=int, default=40)
    hil.add_argument("--seed", dest="seed", type=int, default=0)
    hil.add_argument("--work-dir", dest="work_dir", default=None)

    build_urdf = sub.add_parser(
        "build-urdf",
        help=(
            "Build a deployable artifact directly from a fixed-base URDF/MJCF "
            "(T-124): Pinocchio-generated rigid-body dynamics + a joint-space "
            "regulation controller, with a signed manifest. Host target only."
        ),
    )
    build_urdf.add_argument(
        "source",
        help="Path to a fixed-base URDF or MJCF description file.",
    )
    build_urdf.add_argument(
        "--format",
        dest="source_format",
        choices=["urdf", "mjcf"],
        default=None,
        help="Description format. Default: inferred from the file extension.",
    )
    build_urdf.add_argument(
        "--backend",
        dest="backend",
        choices=["auto", "pinocchio-casadi", "jaxility-aba"],
        default="auto",
        help=(
            "Dynamics backend. ``jaxility-aba`` is pip-only (Pinocchio parses, "
            "jaxility emits the CasADi ABA); ``pinocchio-casadi`` needs a "
            "CasADi-enabled Pinocchio. ``auto`` prefers the native path when "
            "available. Default ``auto``."
        ),
    )
    build_urdf.add_argument(
        "--target",
        dest="target_name",
        default="host",
        help="Target identifier (``host`` / ``host-darwin`` / ``host-linux``).",
    )
    build_urdf.add_argument(
        "--horizon",
        dest="horizon_steps",
        type=int,
        default=20,
        help="OCP discretisation horizon length N. Default 20.",
    )
    build_urdf.add_argument(
        "--time-horizon",
        dest="time_horizon_s",
        type=float,
        default=1.0,
        help="OCP prediction horizon in seconds. Default 1.0.",
    )
    build_urdf.add_argument(
        "--state-cost",
        dest="state_cost",
        type=float,
        default=1.0,
        help="Uniform diagonal state-cost weight for the regulation task.",
    )
    build_urdf.add_argument(
        "--input-cost",
        dest="input_cost",
        type=float,
        default=0.1,
        help="Uniform diagonal input-cost weight for the regulation task.",
    )
    build_urdf.add_argument(
        "--work-dir",
        dest="work_dir",
        default=None,
        help="Directory acados writes generated C and binaries into.",
    )

    bench = sub.add_parser(
        "bench",
        help=(
            "Benchmark a controller's per-cycle solve time, jitter, and "
            "memory on a target (T-035). Emits a BenchRecord as JSON."
        ),
    )
    bench.add_argument(
        "robot",
        help="``cartpole``, or a built bundle's directory (``bundle.json``).",
    )
    bench.add_argument(
        "--target",
        dest="target_name",
        default="host",
        help=(
            "``host`` (local subprocess; a smoke check) or ``pi5`` (build + "
            "run on a tethered Pi 5 via ``JAXILITY_HIL_SSH_HOST``). "
            "Default ``host``."
        ),
    )
    bench.add_argument("--cycles", dest="n_cycles", type=int, default=1000)
    bench.add_argument("--warmup", dest="n_warmup", type=int, default=100)
    bench.add_argument("--seed", dest="seed", type=int, default=0)
    bench.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Write the BenchRecord JSON here (default stdout).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``jaxility`` console script.

    Args
    ----
    argv : list[str] | None
        Argument vector excluding the program name. ``None`` uses ``sys.argv``.

    Returns
    -------
    int
        Process exit code (PATTERNS §8.3): ``0`` success, ``2`` invalid
        arguments, ``40`` manifest error.
    """
    args = build_parser().parse_args(argv)

    if args.command == "mcp" and args.mcp_command == "serve":
        from ..mcp.server import serve

        serve()
        return 0

    if args.command == "verify":
        from ..manifest.verify import verify_cli

        return verify_cli(args.manifest, args.expected_hash, args.artifact)

    if args.command == "coverage":
        from ..lowering.coverage import COVERAGE_TABLE, coverage_markdown
        from ..targets import ALL_TARGETS, resolve_target

        family = args.target_family
        if family == "host" or family in ALL_TARGETS:
            family = resolve_target(family).family  # a target name, as SKILL.md shows
        print(coverage_markdown(family), end="")
        declared = sorted({e.target_family for e in COVERAGE_TABLE.values()})
        if family is not None and family not in declared:
            print(
                f"\nNo rows are declared for family {family!r}. The declared rows "
                f"({', '.join(declared)}) describe the translator, whose handlers "
                "do not vary by target."
            )
        return 0

    if args.command == "build":
        from .build_cmd import run_build

        return run_build(
            zoo_name=args.zoo_name,
            target_name=args.target_name,
            work_dir=args.work_dir,
            template=args.template,
            project=args.project,
        )

    if args.command == "targets":
        from .targets_cmd import run_targets

        return run_targets(detail=args.detail)

    if args.command == "hil":
        from .hil_cmd import run_hil_cmd

        return run_hil_cmd(
            robot=args.robot,
            target_name=args.target_name,
            n_steps=args.n_steps,
            seed=args.seed,
            work_dir=args.work_dir,
        )

    if args.command == "build-urdf":
        from .build_urdf_cmd import run_build_urdf

        return run_build_urdf(
            source=args.source,
            source_format=args.source_format,
            backend=args.backend,
            target_name=args.target_name,
            work_dir=args.work_dir,
            horizon_steps=args.horizon_steps,
            time_horizon_s=args.time_horizon_s,
            state_cost=args.state_cost,
            input_cost=args.input_cost,
        )

    if args.command == "bench":
        from .bench_cmd import run_bench

        return run_bench(
            robot=args.robot,
            target_name=args.target_name,
            n_cycles=args.n_cycles,
            n_warmup=args.n_warmup,
            seed=args.seed,
            out=args.out,
        )

    # argparse's required subparsers make this unreachable today, but a
    # defined return keeps the type-checker happy and survives future
    # commands.
    return 2
