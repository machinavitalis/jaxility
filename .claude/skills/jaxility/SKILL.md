# Jaxility Skill

You are using Jaxility, the open-source compiler from JAX-trained
robotics to Arm silicon. This file is your operating manual. Read it
before suggesting any Jaxility code.

## What Jaxility does

Jaxility takes a calibrated robot from Jaxterity (plus optionally a
trained policy) and produces a binary that runs on a target Arm-based SoC at
the required cycle time, with a signed attestation manifest binding the
build to its source.

It is the deployment layer at the base of a larger JAX-native stack — for where
it sits and what feeds it, see `AGENTS/CONTEXT.md`.

## When to use Jaxility

Use it when the user is:

- Deploying a calibrated Jaxterity `Robot` to embedded hardware.
- Cross-compiling an MPC, LQR, WBC, or centroidal controller.
- Deploying a JAX-trained policy to a Cortex-A or Cortex-M chip.
- Composing a model-based controller with a learned policy at the
  runtime layer.
- Verifying that a deployed binary's provenance matches its claimed
  source.
- Benchmarking a controller-policy combination across Arm-based SoCs.

## When NOT to use Jaxility

- **Training policies.** Use K-Sim, RSL-RL, LeRobot, or the user's
  training stack. Jaxility deploys; it does not train.
- **Calibrating a robot.** Use Jaxterity's `sysid` recipes. Jaxility
  consumes the calibrated robot.
- **Simulating a robot.** Use Jaxonomy or Jaxterity directly.
- **Deploying to x86, NVIDIA Jetson, or RISC-V.** A later phase; not
  supported yet.
- **Generic C/C++ codegen from JAX.** Jaxility is robotics-shaped. For
  generic JAX → embedded code, point the user at JAX's MLIR
  pipelines or at IREE.
- **Fleet management, OTA updates, hosted compilation.** That's the
  `jaxility-enterprise` package. Out of scope for the OSS library.

## Decision tree for the typical workflow

When the user asks for help with Jaxility, route through this tree:

1. **Does the user have a `CalibratedRobot` from Jaxterity?**
   - Yes → continue.
   - No → first calibrate the robot with Jaxterity. Jaxility cannot
     deploy an uncalibrated robot (the attestation chain breaks).

2. **What target SoC?**
   - Raspberry Pi 5 (Cortex-A76) → fully supported at v0.1; launch target.
   - Other Arm-based SoCs → check `jaxility targets`; most are
     "experimental" until HIL parity passes.
   - Non-Arm (x86, Jetson, RISC-V) → a later phase; explain and stop.

3. **What controller?**
   - LQR (Cartpole-class) → `jaxility.templates.LQR`.
   - Trajectory-tracking MPC (quadrotors: zoo `crazyflie`, `x500`) →
     `jaxility.templates.TrackingMPC`.
   - Task-space WBC (manipulator-class) →
     `jaxility.templates.WBC`.
   - Centroidal MPC (humanoid-class) →
     `jaxility.templates.CentroidalMPC`.
   - Custom dynamics → write a template; this is more advanced.

4. **Is there a learned policy on top?**
   - No → straight acados-only build.
   - Yes → use the dual-path runtime; declare a `CompositionPlan`
     specifying rate, safety envelope, and fallback behavior.

5. **What's the user actually trying to do right now?**
   - "Build a binary" → `jaxility build`.
   - "Check that a binary matches its source" → `jaxility verify`.
   - "Measure performance" → `jaxility bench`.
   - "Run hardware-in-the-loop" → `jaxility hil`.
   - "See what's supported" → `jaxility targets`,
     `jaxility coverage`.

## Core surface, in order of how often agents will use it

### Building

The canonical operation is the CLI:

```
jaxility build <robot> --target <soc> --template <controller>
```

`<robot>` is a zoo entry (`jaxility.zoo.available()`: closed-form dynamics of
a calibrated robot; MJX-backed dynamics do not lower, ADR-016). `<soc>` is any
name `jaxility targets` lists: the host and Cortex-A profiles build the OCP
controller (Cortex-A cross-builds acados with the pinned Arm toolchain; on a
machine without it, such as macOS on Apple silicon, set
`JAXILITY_TOOLCHAIN_IMAGE` to a local image that holds it and the build runs
there, from a copy of the acados source; acados' cross-built libraries are
cached in `~/.cache/jaxility/deps`, `JAXILITY_DEPS_CACHE` to move it or `off`,
each archive checked against the entry's hash before it is linked; the
manifest's `dep-cache-entry` names the entry, and the build's JSON says whether
it was a hit, `dependency_cache_hit`, so the manifest is the same either way);
bare-metal profiles (`cortex-m4`) are refused for OCP controllers and take a
fixed control law instead (below). The build writes `manifest.json` into
`--work-dir`, and beside it `validation.json`: the controller checked against
its source (the translation validation below, on the host-compiled C; a
Cortex-A build's is the same generated C compiled for the host, and, with
`JAXILITY_TOOLCHAIN_IMAGE` named, the cross-compiled C run in that image's
container, said to be the container's, not the target's). The manifest's
`validation` names that report's hash and whether it passed, outside the
content hash, and `jaxility verify` checks the report against both; the JSON
on stdout carries `validation_path` and `validation_passed`. `--project DIR` also writes a self-contained C project (sources,
acados' headers and libraries, a relative-path Makefile, a lock and its own
manifest); for a Cortex-A target the libraries are the static archives the
build cross-built (each checked against the manifest's `dep-archive:` hash),
the Makefile uses the target's pinned compiler, and `make` also builds the
closed-loop HIL program `<model>_hil` (run it on the board, or in the
toolchain image's container with a `ContainerRunner`). Exit codes: `2` bad name, `10` coverage, `20` toolchain (acados or
the pinned compiler; the message names the variable or install step), `50`
target.

The `x500` entry (a 2 kg quadrotor; nominal values, not calibrated; needs a
jaxterity newer than 1.4.0) has the four rotor thrusts as the solver's
controls, each bounded. Its build also writes `x500_controller.c` and `.h`
beside the solver, which `--project` compiles into the solver library:
`x500_controller_step(c, state, speeds)` takes the 13-element state and
writes four rotor speed commands [rad/s] on every call. The setpoint
(`x500_controller_set_reference`) may be any distance away: the solver tracks
it brought within reach of the vehicle (`X500_CONTROLLER_*` limits in the
header). The solver is not given a vehicle in an upset, tilted past 1.2 rad or
rolling and pitching past 8 rad/s: the fallback law answers at once and hands
back when the vehicle is level and slow again. While the solver flies, `step`
learns the thrust the vehicle has for its weight (`X500_CONTROLLER_LIFT_*`),
which the fallback law uses; it takes the vehicle to be in the air. A solve
whose quadratic program stopped at its iteration limit is not used. The return
is non-zero when there was no solve to use, and `x500_controller_source` then
says whether the command is the last plan, the fallback law (level, brake,
descend) or, with no usable state, the hover speed (KNOWN_GAPS "The `x500`
controller"). Generated code, exercised in simulation only.

The Python API mirror:

```python
from jaxility import build
bundle = build(
    robot="cartpole",               # a zoo entry
    target="pi5",                   # Cortex-A76 profile
    template="LQR",
    template_options={"Q": Q_matrix, "R": R_matrix},
)
```

`bundle` carries the artifact (the binary bytes and build log), the
manifest, the host solver, and `manifest_path`. The manifest references the
source robot's attestation handle, so the chain is intact.
`jaxility.api.build_spec(dynamics, spec, target=..., ...)` does the same for
dynamics and a template spec of your own. A jaxonomy plant becomes those
dynamics with `dyn = jaxility.lowering.continuous_dynamics(plant,
input_shapes=...)`, then `translate(dyn.fn, in_shapes=dyn.in_shapes)`.

A fixed control law (a PI, an LQR gain, a `discrete_step` controller) needs
no acados: `jaxility.build_function(fn, target="cortex-m4", out_dir=...)`
generates its C, compiles it with the target's pinned toolchain (or the host
compiler) and writes `manifest.json`; `jaxility.build_host(fn, work_dir=...)`
returns the host build as a callable, and `.run_steps(x0, inputs)` steps it.

### Verification

```
jaxility verify <manifest_path> --artifact <binary>
```

Walks the hash chain from the deployed binary up through the manifest
to the source robot's attestation handle: with `--artifact`, the binary's
BLAKE3 must match the manifest. Returns 0 on a valid chain, 40 on a
manifest error.

### Into existing firmware

`jaxility.firmware.export_host_package(build, "pkg", name="speed_ctl",
input_names=(...), output_names=(...))` turns a `build_function` build of a
`discrete_step` into a CMake package: a static library and
`include/speed_ctl/speed_ctl.h` with `speed_ctl_init`, `speed_ctl_step`
(one sample, every `SPEED_CTL_PERIOD_S`) and `speed_ctl_reset`; install it
and a host project finds it with `find_package(speed_ctl)` and links
`speed_ctl::speed_ctl` (`pkg/example/` is one).
`export_ros2_package(build, "ros", topics="topics.json", ...)` writes an
`ament_cmake` package whose node maps topics and fields to the inputs and
outputs; `export_px4_module(build, "px4", topics=...)` a PX4 module on uORB
topics. Those two are generated, not built here: they need ROS 2 or a PX4
tree.

### As an FMU, run-only

`jaxility.fmu.export_fmu(build, "fmu", input_names=(...),
output_names=(...))` writes `fmu/<name>.fmu`, an FMI 2.0 co-simulation FMU
whose binary is the build's C compiled for this host, and `fmu/manifest.json`
attesting it (`jaxility verify fmu/manifest.json --artifact fmu/<name>.fmu`).
Any FMI 2.0 master runs it at its period (`DefaultExperiment` `stepSize`; a
step of several periods holds the inputs): set the inputs of a sample, read
its outputs (the build's), then `doStep` to the next. The recipient needs no
Python. By
default it holds only `modelDescription.xml` and the binary; `sources=True`
adds the C. A stateless law has no period: pass `period_s`. A continuous
jaxonomy plant is integrated at the step you state:
`export_fmu(plant, "fmu", input_shapes=((),), step_s=1e-3, method="rk4")`
(the step is the FMU's period; `"euler"` is the other method). Its parity
against the engine's own run over `parity_steps` steps with
`parity_inputs` held is `fmu.parity` and `fmu/parity.json`; a step that
does not hold the plant within `tolerance` plus `rel_tolerance` of each
output's peak (`1e-6` each by default) is refused naming one that does. Each port's unit comes from the model.
`platforms=("aarch64-linux",)` adds a binary for aarch64 Linux beside the
host's (the pinned aarch64 compiler, in the toolchain image when it is not on
`PATH`), under `binaries/linux64/` (FMI 2.0's folder for 64-bit Linux on
any instruction set, where FMPy on aarch64 Linux loads it; so not beside a
`"linux64"` x86_64 one); `fmu.platforms` lists each binary
with its compiler and where it was built. `jaxility.fmu.run_fmu_in_image(path,
inputs)` steps that binary in the image's container (set the inputs, read the
outputs, `doStep`, each row), and `platform_parity(fmu, "aarch64-linux")`
holds a plant's to the engine's run as the export held the host's.
`"linux64"` needs `x86_64-linux-gnu-gcc` on `PATH`.
`fmi_version="3.0"` writes an FMI 3.0 co-simulation FMU instead (FMI 2.0 is
the default): each binary under its platform tuple (`"aarch64-linux"`,
`"x86_64-linux"`, the host's `"aarch64-darwin"`; `jaxility.fmu.TUPLES`), so
one FMU carries both Linux binaries; FMI 2.0's names (`"linux64"`) are refused
there. `jaxility.fmu.run_fmu(path, inputs)` steps the host's binary through
jaxility's own FMI master in C, either version.

For a host build, `jaxility.testing.validate_translation(bundle, f, cf,
source_model=..., n_steps=..., dt_s=..., quantities=index_quantities(...))`
returns a `TranslationValidationReport`: the CasADi translation and the
compiled acados C each compared with the JAX source `f`, per-quantity max
errors against the tolerance rows, and the manifest and artifact hashes it
belongs to. Both run over a sweep of initial states (`report.sweep`: the
spec's, then one either side of it along each state; `initial_states=` to
choose), each solved to convergence. The compiled stage compares each step
of the solved trajectory with one step of `f` from the same state, by the
`acados-c-host` rows (round-off, plus the solve's equality residual), so a
wrong model fails it. `report.solve` gives the spec's start's iterations and
residuals; a start that does not converge is not judged and the report not
passed. For a Cortex-A build, `cross_deps=` (the dependency build it linked)
with `JAXILITY_TOOLCHAIN_IMAGE` named adds the `c_cross_compile_target`
stage: the cross-compiled C solves the same sweep in that image's container
and is judged by the target family's rows (`cortex-a76` for the Pi 5); the
stage's `where` says it ran in the container on the build host, not on the
target. Execution on the target is not covered (`stages_not_covered` and
`not_covered_why` name what is not).

### Benchmarking

```
jaxility bench cartpole --target pi5
```

Runs the standardized workload, captures cycle time, jitter, memory,
energy (if measurable). Emits a JSON record committed to the benchmark
database. Reproducibility is the bar.

### Hardware-in-the-loop

```
jaxility hil cartpole --target pi5
```

Runs the source simulation on the host and the deployed binary on the
target, step-locked, comparing every state at every cycle (`--target host`
runs the same check on the host; `pi5` needs `JAXILITY_HIL_SSH_HOST`, or off
the board `JAXILITY_TOOLCHAIN_IMAGE`). The host reference is a library call,
`jaxility.hil.ocp_closed_loop_reference`. Off the board, with the toolchain
image named and no board, `--target pi5` builds the controller for the Pi 5
in the image and runs its HIL binary
(`jaxility.hil.cross_build_controller_hil_binary`) in that image's container
(`jaxility.hil.ContainerRunner`); `report.where` says it ran in a container on
the build host, not on the Pi.
A failed quantity names its first violating step, the largest error and
whether the error grows.

Both commands also take a built bundle's directory in place of `cartpole`
(`jaxility hil ./build --target host`): the directory `jaxility build` or
`jaxility.build_function` wrote, described by its `bundle.json`
(`jaxility.bundle_dir`). An OCP build's `hil` runs its closed loop against
the host closed loop of its own solver and dynamics; a fixed law's (a
`discrete_step` build) steps the built C over a seeded input sequence, the
state fed back, against the function the build saved; `bench` times either.
`--target` must be the build's (`host`, or `pi5`: the board, or the toolchain
image off it). What the directory lacks is refused by name, exit 2: no
`bundle.json`, a file it names that is gone, a host build asked for the Pi 5,
a function with no state fed back (`bench` times it, `hil` does not). Compare signals of your own with
`compare(..., tolerances={"voltage": Tolerance(abs_tol=..., rel_tol=...)})`.

A plant outside the controller's binary:
`jaxility.build_tunable(discrete_step(pid, ..., params=("kp", "ki")), ...)`
builds a step server whose parameters live in one struct (with an A2L file
beside the manifest); `jaxility.hil.run_with_plant(runner, PlantProcess(f),
...)` steps it against a plant in its own process (a `JaxonomyPlant`), with
named signals, `Fault`s at stated times, per-step timing in the
`BenchRecord`, and `runner.set_parameter("kp", 3.0, at_step=k)` applied and
recorded at run time. `RealTimePlant(f, period_s=dt)` in place of `PlantProcess(f)` compiles the
plant's step once and paces it by the wall clock: `record.realtime` lists each
tick's lateness, the overruns and the missed deadlines (on this machine; a
board's I/O is not wired). Its clock starts once the step server has answered
(`record.realtime.server_ready_ns`); `wall_period_s=` paces the ticks slower
than real time, each still one `period_s` of the plant, for a transport that
cannot keep the controller's own rate. `build_tunable(..., target="pi5")` cross-builds the
step server for the Pi 5, in the toolchain image when `JAXILITY_TOOLCHAIN_IMAGE`
names it; its `runner()` runs the server in that image's container
(`ContainerRunner.open`, over the container's stdin), and `record.where` says
so: the container's numbers, not a Cortex-A76's.

Over XCP: the step server started with `--xcp-tcp <port>` (0 for any) is
also an XCP slave on 127.0.0.1 (it says `xcp <port>` on stderr), addressed by
the build's A2L (`jaxility.xcp.parameter_map(a2l)`: each parameter at its
offset, the outputs from `0x10000`). `XcpMaster("127.0.0.1", port)` connects,
reads and writes a parameter by address (`read_doubles`, `write_doubles`)
and samples the outputs after each step (`start_daq`, `read_dto`).
`build.runner(xcp=True)` gives `run_with_plant` a runner whose
`set_parameter(..., at_step=)` changes go over XCP (a host build's; the
record's `parameter_changes[i].transport` says so).
`jaxility.xcp.session(build, inputs, change=("ki", 120, (3.0,)))` runs a
scripted session beside the stdio channel and records both channels'
answers, on the host or, for a Pi 5 build, in the toolchain image's
container.

In the deployed loop: `jaxility.tunable.deploy_tunable(build, out_dir,
xcp=True, hold_inputs=(...))` builds the controller for the runtime's deploy
loop (inputs held, as a board's I/O is not wired) and a runtime and launcher
with XCP (off by default); `dep.argv(xcp_port=0)` runs it, answering XCP
between steps at the build's A2L addresses (`dep.a2l_path`, with the loop's
step count). `jaxility.xcp.deployed_session(dep, change=("kp", (0.075,)))`
downloads a gain while it runs and records the DAQ list before and after,
on the host or, for a Pi 5 build, in the toolchain image's container.

### MCP tools (when running under MCP)

The `jaxility.mcp` server (`jaxility mcp serve`, stdio) exposes `ping` and
tools that are the command line of the same name: `build(robot,
target="host", template=None, work_dir=None, project=None)`,
`verify(manifest, artifact=None, expected_hash=None)`, `bench(robot,
target="host", cycles=1000, warmup=100, seed=0)`, `hil(robot, target="host",
steps=40, seed=0)` (`robot` a zoo name, or a build's directory for `bench`
and `hil`), `targets(detail=False)`, `coverage(target=None)` (its Markdown in
`stdout`) and `build_urdf(source, ...)` with `jaxility build-urdf`'s flags.
Two run the Python API in a worker process: `build_function(fn, out_dir,
target="host", in_shapes=None, ..., max_iterations=None)` and
`export_fmu(source, out_dir, ...)`, the function an importable reference
(`package.module:attr`, or a factory with `factory=true`). Each runs in a
process of its own and answers `{"ok", "exit_code", "result", "notes",
"reason"}`: `result` is the command line's (or the API's) JSON, and a refusal
is its reason with its exit code (2, 10, 20, 30, 40, 50, 60, 70 as above).
Every tool reports its stages as MCP progress and log messages. A call may set
`toolchain_image`, `deps_cache`, `ssh_host` or `remote_acados` for itself
(the variables `JAXILITY_TOOLCHAIN_IMAGE`, `JAXILITY_DEPS_CACHE`,
`JAXILITY_HIL_SSH_HOST`, `JAXILITY_HIL_ACADOS` for that call alone), where the
tool's command reads it; everything else is the server's environment.

## Three-package chain

The chain Jaxility participates in:

```
telemetry → CalibratedRobot.attestation_handle → Manifest.source_handle
         (Jaxterity)                          (Jaxility)
                  → Artifact.manifest_hash → Binary.embedded_hash
                                          (deployed)
```

When the user asks "is this binary actually from this telemetry?",
`jaxility verify` walks the chain and answers yes or no. Do not
short-circuit any step of this chain. Do not silently regenerate any
hash.

## What you must NOT do

- **Modify the manifest after a build.** Manifests are immutable;
  changes require rebuilds.
- **Run a build with a missing toolchain.** The target loader
  validates toolchain presence at startup; if it fails, do not work
  around it. Point the user at the install docs.
- **Suggest a target without HIL coverage for production deployment.**
  Profile-only and host-only targets are "experimental"; flag this
  clearly.
- **Bypass the equivalence check.** Every build runs it; suggesting
  the user disable it is wrong. Failures mean the codegen broke; fix
  the build, not the check.
- **Re-implement parts of acados, CasADi, LiteRT, or vendor SDKs.**
  Use them as designed. If they fall short, upstream the fix.
- **Use floats for timestamps or for hashed payloads.** Integer
  microseconds-since-epoch; canonical JSON.
- **Mix in target-specific Python imports in user-facing code.** Use
  the `--target` flag; let Jaxility dispatch.

## Fixed point, static checks, placement

- **No FPU:** `jaxility.lowering.to_fixed_point(step, recorded=..., word_length=16,
  word_lengths={"state": 32})` gives a Q format per signal (a word length per
  named input or output), integer-only C (`.c_source`), a bit-accurate
  model (`.step_int`) and an error bound (`.error_bound_over(n)`);
  `jaxility.build_fixed_point(fx, target="cortex-m4", out_dir=...)` builds it
  and records the formats in the manifest.
  `jaxility.lowering.propose_word_lengths(step, tolerances={"voltage": 0.01},
  n_steps=400, recorded=...)` chooses 16 or 32 bits per signal so the run
  bound meets each tolerance (`.word_lengths`, `.bounds`, `.controller`);
  `build_fixed_point(proposal, ...)` also records the certified bounds. A
  tolerance no word lengths meet raises `FixedPointBoundError`: `.bounds`
  over the run at 32 bits and `.certified_steps`, the longest run that holds.
- **Checks on the C:** `jaxility.lowering.check_generated_c(path)` runs the
  checkers the host has and names each finding's checker and rule. In a build,
  `build_function(..., static_check=True, justifications={...})` fails on an
  unjustified finding and records the results in the manifest. A justification is keyed by rule
  (`"-Wunused-parameter"`) or names one finding
  (`"-Wmissing-prototypes:pi_step.c:141"`, whichever compiler reports it).
- **Cores:** `jaxility.schedule.place(diagram, cores=2, step_times={"controller":
  bench_record})` places the model's periodic blocks with rate-monotonic
  response-time analysis and names any deadline missed. A step time measured
  in C on the host: `jaxility.bench.bench_step(build_function(step,
  target="host", ...), n_steps=10_000)` (a warm loop; best, median and worst
  pass per step; not a WCET) returns the `BenchRecord`. A `target="pi5"`
  build on a machine without the pinned cross compiler (macOS on Apple
  silicon) compiles in a local image when `JAXILITY_TOOLCHAIN_IMAGE` names
  one (`docker build -f docker/cross-aarch64.Dockerfile -t
  jaxility-cross-aarch64 .`), and `bench_step` times it in that image
  (`runner_label` `container:<image>`, not the board);
  `build.run_steps(x0, inputs)` steps its own bytes there and returns the
  states and outputs, as a host build's does, for step-locked parity. With
  `pinned={"estimator": 0, "controller": 1}`, `buses=[Bus(cores=(0, 1),
  latency_s=20e-6, bandwidth_bytes_per_s=1e6)]` and
  `chains=[Chain(name="loop", tasks=("estimator", "controller"),
  deadline_s=2.5e-3, message_bytes=64)]`, each chain gets its worst
  end-to-end latency (`placement.chains`, `.chain_misses` with the reason),
  each bus its load (`placement.buses`).

## Coverage and limits

The lowering pipeline supports a subset of JAX:

**Supported:** `+`, `-`, `*`, `/`, `**`, `jnp.sin`, `jnp.cos`,
`jnp.tan`, `jnp.exp`, `jnp.log`, `jnp.sqrt`, `jnp.where` (static
predicates only), matrix multiplication, static-index slicing, and
`jnp.prod` / `jnp.sum` / `jnp.max` / `jnp.min` over a static number of
terms (jaxonomy's `Product`, `SumOfElements`, `MinMax`).

**Not supported (yet):** `lax.cond` over traced predicates,
`lax.while_loop`, dynamic shapes, dynamic indexing, custom
`jax.custom_vjp` not in the equivalence-validated set.

`jaxility coverage --target <soc>` prints the current matrix: for a real
target, a row per primitive the translator lowers and a refused row per kind
of refusal. `find_unsupported(fn, in_shapes=..., target_family=...)` names
each operation that does not lower with its block (through `discrete_step`
for a controller, `continuous_dynamics` for a template's plant) and its row
(`UnsupportedOp.row`), before any build.
If the user hits a coverage error, the error message names the op and
suggests either (a) a smoothing approximation, (b) a different
template that doesn't need that op, or (c) waiting for a future
release.

## Supported targets at v0.1

| Target          | SoC           | Status         | Notes                          |
|-----------------|---------------|----------------|--------------------------------|
| `pi5`           | Cortex-A76    | Supported      | Full HIL; launch target        |
| Other Arm-based | Various       | Expanding      | Check `jaxility targets`       |

Use `jaxility targets --detail` to see the full matrix at any moment.

## Three-package safety chain

Jaxility's safety story is collective, not local:

- **Jaxonomy** ensures the simulation is mathematically correct.
- **Jaxterity** ensures the robot model is calibrated against real
  telemetry.
- **Jaxility** ensures the deployed binary matches the simulated
  model and carries proof of how it was built.

A user deploying without all three (e.g., simulating in MuJoCo,
hand-translating to acados, deploying without Jaxility) loses the
chain. When advising users, the chain is the value proposition:
piecewise replacement gives up the property.

## Pitfalls & idioms (from consumer sessions)

- **The OSS signer has no signature — that's healthy.** `HashChainSigner.sign`
  returns `None`; integrity comes from the BLAKE hash chain, so
  `verify_manifest(...).signature_status == "absent"` is the *expected* state
  (cryptographic signing is an enterprise add-on). Don't assert `"verified"`.
  `verify_manifest` compares the *recomputed chain hash*
  (`report.recomputed_content_hash_hex`), not the artifact payload hash.
- **A fixed feedback law deploys without acados.** acados is only needed for the
  OCP templates (`lqr`, `tracking_mpc`, …). A smooth fixed law (e.g. an FOC PI +
  decoupling loop) lowers straight through CasADi: `translate(jax_fn,
  in_shapes=..., target_family="cortex-m4")` returns a `CasadiFunction`, and
  `jaxility.build_function(cf, target="cortex-m4", out_dir=...)` writes its C,
  cross-compiles it with the pinned `arm-none-eabi-gcc` and writes the
  manifest. `cf.primitives_used` records the operations that were lowered.
- **Reductions don't lower — unroll them.** `translate` rejects `reduce_*`
  primitives, so `jnp.sum(forces, axis=0)` (and `mean`/`prod`/`max`) fails.
  Write a fixed-size unrolled version (`f0 + f1`, static slices `u[0:3]` — not
  `reshape`) for the deploy path; keep the `jnp.sum` form for
  planning/simulation.
- **Don't gate acados on `import acados_template`.** The Python package can
  import while the compiled library is unconfigured. Probe the real
  prerequisites with `jaxility.acados_env.ensure_acados()`, which raises a
  `ToolchainError` naming what is missing (and is what the builders call).
- **Deploy a *calibrated* control law so recalibration moves the artifact.**
  `Robot.attestation_handle` is a property (BLAKE3 over model + params); build
  the manifest with `source_attestation_handle=bytes.fromhex(handle)` so
  recalibration changes both the handle and the artifact hash, and
  `verify_manifest` chains them (no stale-binary pairing).

## When to escalate to the human

- **Coverage error on an op the user thinks should work.** Could be a
  bug in the coverage table, could be a real limit. Escalate.
- **Equivalence check fails on a build that "should" work.** A
  generated binary diverges from the source simulation. This is a
  serious bug; never advise the user to suppress the check.
- **HIL divergence in a production-like scenario.** Stop and escalate.
- **Manifest verification fails on an artifact the user trusts.**
  Either the chain is broken (real bug) or the user's trust is
  misplaced (their problem). Either way, human decision.
- **Any deployment in safety-critical contexts** (robotic surgery,
  automotive, aerospace). Jaxility's manifests are evidence, not
  certification. Always make this clear.
- **Adding a new target.** This is a later-roadmap task with a defined
  series (profile → host equivalence → runtime → HIL → benchmark).
  Don't add a target as part of a build session.

## Where to find more

- `AGENTS/CONTEXT.md` — the contributor-facing architectural
  orientation.
- `AGENTS/PATTERNS.md` — coding conventions.
- `AGENTS/DECISIONS.md` — ADRs.
- `AGENTS/TOOLCHAINS.md` — toolchain version pinning policy.
- `CLAIMS.md` — what Jaxility actually does, measured.
- `KNOWN_GAPS.md` — what it does not do.
- `examples/` — a few end-to-end examples; not every zoo robot has one.
- `jaxility/targets/` — the `Target` profiles: cores, flags, pinned toolchain.
