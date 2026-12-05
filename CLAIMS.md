# What Jaxility claims today

> **Maintainer note (the doc-drift rule).** This file, `KNOWN_GAPS.md`,
> and the `README.md` quick-reference table form a single
> three-document contract. Any PR that **closes a gap in code** must
> move text from `KNOWN_GAPS.md` into this file in the same PR; any PR
> that **opens a new capability** must add a row here. Pin bumps,
> target-profile changes, coverage-table additions, and family-flag
> additions all require corresponding edits in this file. The
> anti-drift tests in `test/unit/test_top_level_docs.py` enforce
> *some* of the rule (target enumeration, pin-string match, key
> phrases) but cannot catch a gap closing without an agent moving
> the text. See [`AGENTS/CONTEXT.md`](AGENTS/CONTEXT.md) §"Contract
> docs and the doc-drift rule" for the full governance.

Jaxility is the JAX→Arm-based robotics deployment compiler. This document is
the **load-bearing list of things the library promises to do** at the
current version. If you build on top of Jaxility, you can rely on
every claim here being under test. For the symmetric list — what
Jaxility explicitly **does not** do — see
[`KNOWN_GAPS.md`](KNOWN_GAPS.md).

Stage in the roadmap: the runtime, HIL, 1 kHz bench,
and the attested cross-compiled artifact are all green on a real Pi 5;
the learned-policy lane (JAX → ONNX → LiteRT/ExecuTorch, quantization,
dual-path composition + demo on a real Pi 5) has landed. Every claim
below is backed by a green test in `test/unit/` unless explicitly marked
otherwise.

## Architecture

- **Three-package stack.** Jaxility consumes calibrated robots from
  [Jaxterity](https://github.com/machinavitalis/jaxterity), which sits
  on [Jaxonomy](https://github.com/machinavitalis/jaxonomy). All three
  are versioned independently and pinned at the package boundary.
- **JAX → CasADi → acados → embedded C** (ADR-001). CasADi is the
  symbolic boundary between JAX traces and acados; ADR-001 documents
  why and what alternatives were rejected.
- **Data over subclasses for Targets** (ADR-003). A new SoC is a new
  `Target(...)` row, not a new class. Capability-keyed dispatch
  (PATTERNS §5.2) reads `target.supports(...)`; it never tests
  `target.name == ...`.

## What we translate from JAX

The translator (`jaxility.lowering.translate`) accepts JAX functions
built from the **smooth-op subset acados consumes**. The supported
op set is declared in `jaxility/lowering/coverage.py` and enforced
at trace time — there is no silent fallback (invariant 7).

**Supported at float64 on `mock-cortex-a` (and the mirroring mock
float32 / cortex-m rows):**

- Arithmetic: `add`, `sub`, `mul`, `div`, `pow`, `jnp.square`.
- Transcendentals: `jnp.sin`, `jnp.cos`, `jnp.tan`, `jnp.exp`,
  `jnp.log`, `jnp.sqrt`, `jnp.tanh`, `jnp.sinh`, `jnp.cosh`,
  `jnp.arcsin`, `jnp.arccos`, `jnp.arctan`, `jnp.arctan2`,
  `jnp.arcsinh`, `jnp.arccosh`, `jnp.log1p`, `jnp.expm1`,
  `jax.nn.sigmoid` — each within `1e-15` relative of JAX
  (`test/unit/test_coverage_report.py`).
- Saturation: `max` / `min` (`jnp.maximum`, `jnp.minimum`, `jnp.clip`)
  and `jnp.abs`. They match JAX on either side of each bound and at it,
  on NaN, infinities and signed zeros, with JAX's derivative at a tie,
  and a saturated controller's compiled C holds its limit
  (`test/unit/test_lowering_saturation.py`).
- Casts: float to integer truncates toward zero, saturates and maps NaN
  to 0 as XLA does; float to bool, widening casts and casts of constants
  match JAX exactly; a cast to a narrower integer wraps as JAX does, its
  value exact below 2^53; a cast that would round is refused by name
  (`test/unit/test_lowering_casts.py`).
- The NaN handling of `max` / `min` and of a float-to-integer cast uses
  no double as a Boolean and no `float` infinity: the C builds with
  `-Werror=float-conversion -Werror=double-promotion` on the host
  compiler and the pinned Cortex-M one
  (`test/unit/test_nan_guard_warnings.py`).
- Linear algebra: `matmul`.
- Reductions: `jnp.prod` (`reduce_prod`, jaxonomy's `Product` block) over a
  static number of terms, bit-exact with JAX over one axis of up to 32
  terms and within rounding beyond; a cart-pole drawn with seven `Product`
  blocks takes the `lqr` template over its own plant, builds for the host
  and passes both host stages of the translation validation
  (`test/unit/test_lowering_product.py`). `jnp.sum`, `jnp.max` and `jnp.min`
  (jaxonomy's `SumOfElements`, `MinMax`) likewise, NaN propagating through
  `max` / `min` as in JAX (`test/unit/test_lowering_static_rewrites.py`).
- Static rewrites: `iota` (a constant), static `pad` (`jnp.pad`,
  `jnp.diag`), `gather` at constant indices (`jnp.take`, `x[index_array]`,
  a `Product` with a divisor) and `copy`, each equal to JAX; a gather at a
  traced or out-of-range index is refused by name in the OCP lane
  (`test/unit/test_lowering_static_rewrites.py`). In the step lane a gather at
  a traced index into a table of rank 2 or 3 (`jnp.choose`, `jnp.take`, an
  index past either end clamped), `argmax` (ties to the first, a NaN the
  largest), `jnp.any` and `jnp.all`, and a `lax.scan` of fixed length give
  JAX's values bit for bit, run op by op
  (`test/unit/test_lowering_tables_and_loops.py`).
- jaxonomy's public plants: `CartPole`, `Pendulum`, `PlanarQuadrotor`,
  `VanDerPol` and the quadcopter, through `continuous_dynamics`, lower for
  every target family and match JAX to `1e-14` relative; `Acrobot`,
  `QubeServoModel` and `Battery` name what they still refuse by block
  (`test/unit/test_public_plant_coverage.py`).
- Indexing: `slice[static]`, `dynamic_slice[static]`, `split`; an index
  held as an array folds its negative-index check (`compare[static]`) and
  slices statically; a cartpole LQR whose force goes through jaxonomy's
  `Demultiplexer` (a static slice) lowers, builds and matches the
  closed-loop simulation to `1e-9` N; a comparison of a traced value, and
  the `jnp.where` on it, are still named
  (`test/unit/test_lowering_constant_index.py`).
- Shapes: `reshape` in JAX's row-major order; every handler's result is
  checked against its JAX shape, and a mismatch is refused
  (`test/unit/test_lowering_casts.py`).
- Control: `jnp.where[static]` (predicate is a compile-time constant,
  element-wise for a constant mask) and `lax.cond[static]` (a branch
  index known at trace time).

**One attempt names every unsupported operation.** When `translate`
refuses a function, its `CoverageError` lists every operation that does
not lower, with a count and the source line JAX recorded for each, in
`CoverageError.unsupported`; `jaxility.lowering.find_unsupported` returns
the same list without building (`test/unit/test_coverage_report.py`).

**Every real target has its rows, generated from the lowering.** Each family
of a non-mock target profile (`host-darwin`, `host-linux`, `cortex-a76` and
the other Cortex-A families, `cortex-m4`, `ethos-u55`, `ethos-u65`,
`qualcomm-iq10`, `apple-silicon`) has a supported row per primitive the
translator's handlers lower (keyed as `CasadiFunction.primitives_used` names
them) and a refused row per kind of refusal, at float64 and float32; the rows
follow the handlers (a handler added changes them), and `jaxility coverage
--target cortex-m4` prints them. For a jaxonomy law with a dead band, a floor,
a `while_loop` and a narrowing cast, `find_unsupported` names every operation
with its block and its row (`UnsupportedOp.row`), and each row is a refused
entry of the Cortex-M4, Cortex-A76 and host tables; every primitive a lowered
law uses is a supported entry of its target's table
(`test/unit/test_coverage_real_targets.py`).

**jaxonomy discrete controllers lower.**
`jaxility.lowering.discrete_step(system, input_shapes=...)` turns a
jaxonomy discrete-time block, or a one-rate diagram of them, into a pure
`step(state, *inputs, *params)` built from jaxonomy's public API, which
`translate` lowers. A `PIDController2DOF`, plain and saturated with
anti-windup, matches a jaxonomy simulation sample for sample to `1e-12`
through CasADi and through its compiled C, and a PID → gain →
zero-order-hold diagram does through CasADi
(`test/unit/test_discrete_step.py`). A law holding a block with
zero-crossing events but no state or mode (a hard limit, jaxonomy's
`DeadZone`) is taken and matches the simulation to `1e-12`; a `Relay` reading
the step's input directly is refused by its name path; and an operation that does not
lower names its block (`UnsupportedOp.block`, e.g. `law.dead_zone`)
(`test/unit/test_discrete_step_events.py`). A diagram at several rates
lowers as one step at the fastest, a tick count in its state deciding each
slower rate's sample hits (`DiscreteStep.clock`): a two-rate and a
three-rate cascade (a 1 ms current loop, a 5 ms speed loop and a 20 ms
supervisor, every crossing through a `ZeroOrderHold` or `UnitDelay` at the
slower rate) give the float64 bits of jaxonomy's simulation at every one of
1,200 samples through CasADi, and the two-rate one through its compiled C,
whose manifest `jaxility verify` passes. The simulation is run op by op;
compiled, it differs from itself by up to 4.4e-16, since XLA fuses some of
its operations. A block that reads the time gets it from the count, and
jaxonomy's `UnitDelay`, whose first update is at `t = dt`, waits for its start
count, each bit for bit; a crossing with no rate transition at the slower rate
is refused naming both blocks (`test/unit/test_discrete_step_multirate.py`).
A controller's branches lower in the step lane: a PI whose gain switches with
its error's size (as `jnp.where` and as `lax.cond`), a relay built of `Switch`
blocks and a `UnitDelay`, and a three-mode logic switched on its state give
the float64 values of jaxonomy's simulation, run op by op, at every one of
1,200 samples through CasADi, and the first (as `jnp.where`), the relay and
the mode logic through their compiled C, whose manifests `jaxility verify`
passes; a one-rate step that reads a hold's output carries it, as the
simulation does. The OCP lane refuses the same branch, naming acados's need
for smooth dynamics (`test/unit/test_step_lane_branches.py`). A selected float
keeps its bits, a `-0.0` included, through CasADi and through compiled C
(`test/unit/test_lowering_tables_and_loops.py`). jaxonomy's `StateMachine`,
sampled and traced, lowers as a switch on its state: a two-state heater chart
and a four-state tank chart (each state's exits in their order, two actions on
an exit, actions that compute from the input and the outputs) give the float64
values of jaxonomy's simulation, run op by op, at every one of 1,200 samples
through CasADi and through their compiled C, whose manifests `jaxility verify`
passes; so does jaxonomy's `Relay` fed by a `ZeroOrderHold`, its crossings
tested at the samples, while one on the step's input or on the time is
refused (`test/unit/test_step_lane_charts.py`). A `lax.while_loop` with a
static bound lowers in the step lane: a controller that solves its command by
Newton's method each sample (`u**3 + 2u = r`, its loop bounded by its own
counter) gives the float64 values of jaxonomy's simulation, run op by op, at
every one of 1,200 samples through CasADi and through its compiled C, whose
manifest `jaxility verify` passes; given a bound by the caller instead, the
same solve stops there and flags the sample it cut short; a loop with no bound
is refused (`test/unit/test_step_lane_loops.py`). A PI whose error passes
through an algebraic loop that jaxonomy solves implicitly (`ImplicitLoopSolve`,
Newton's method each sample with a 1x1 linear solve) lowers too: at every one
of 1,200 samples, through CasADi and through its compiled C, it gives the bits
of its step's jaxpr run one operation at a time, and is within 1e-15 of
`simulate` (a command spanning 3.7), whose Newton loop XLA runs compiled with
a fused multiply-add (same file). What it refuses is in
`KNOWN_GAPS.md`.

The lowering attaches an `implementation_hint`, a numerical-grade
label (`ulp-bounded`, `approximate`), and a per-op `suggestion`
string to every supported row. The same table records every op the
translator deliberately **does not** accept — see `KNOWN_GAPS.md` for
that side.

**Robot dynamics that lower.** Three zoo robots ship a closed-form
`jax_dynamics_factory` that translates to CasADi, sourced from the
calibrated Robot so calibration propagates into the deployed plant
(one model, one truth): `cartpole` (4-state analytical, LQR),
`crazyflie` (T-110; 13-state Newton-Euler floating base) — both matching
their MJX reference to ~ULP — and `so100` (T-111; a Featherstone
**Articulated Body Algorithm** for the serial 6-DoF arm). ABA is the
lowerable route for a manipulator, whose `M(q)⁻¹` is outside the
smooth-op subset: it computes `q̈` in O(n) from spatial matmuls and
scalar reciprocals. so100 is validated to **manipulator grade** against
MJX (`~1e-5` rel), not ULP — an inherent floor for an independent
recursive algorithm vs MuJoCo's `cinert` CRB (see `KNOWN_GAPS.md`).

All three **build end-to-end** on the host — `jaxility build {cartpole,
crazyflie, so100} --target host` produces a real artifact: cartpole via LQR,
so100 via a joint-space WBC (T-024), and crazyflie via a hover-regulating
tracking MPC (T-110b; the quaternion is penalized in the tangent sense, valid
near identity — large-attitude geodesic cost is a documented follow-on).

**A quadrotor commanded at its rotors (`x500`).** Jaxterity's X500 (nominal
values, not calibrated; newer than jaxterity 1.4.0) is a fourth closed-form
entry: the Crazyflie entry's rigid-body equations behind the X500's rotor
geometry, with the four rotor thrusts as the solver's controls, each bounded
between zero and `k_f · max_speed²`. All of this is generated code exercised
in simulation.

- The lowered dynamics agree with Jaxterity's `thrust_dynamics` and drag-free
  `rotor_dynamics` at hover and ten random states within `1e-9`, and the
  thrusts of Jaxterity's allocation give back a hover, roll, pitch and yaw
  demand — `test/unit/test_jaxterity_chain.py`.
- The generated C controller (state in, four rotor speed commands out), run
  against `rotor_dynamics` (rotor drag included; no motor lag, no noise) at
  50 Hz: holds hover; recovers from 0.3 m and 10° off to within 5 cm in
  1.5 s; a 1 m step in x and in z is within 5 % in 1.5 s with under 2 %
  overshoot; a demand no rotor set can meet reaches 0 or the highest speed
  and passes neither — `test/unit/test_x500_controller.py`.
- It takes a setpoint at any distance: the tracked reference is brought within
  reach of the state by named limits (1 m of position, and limits on
  velocity, tilt, heading and body rate). Steps of 10, 20 and 50 m ahead and
  10 m up and down arrive with no failed solve, height lost and overshoot
  under 2 cm, tilt under 35° — `test/unit/test_x500_controller.py`.
- It does not run the solver on a vehicle in an upset (tilted past 1.2 rad, or
  rolling and pitching past 8 rad/s), and no call of an upset is answered from
  the last plan: the law that needs no solver answers, and gives the solver
  back once level, turning slowly and no longer falling fast, or a second
  after the first two. In simulation, from rest rolled or pitched 90° to 180°
  it is within 5° of level from 2 s on with under 2 m of height lost, changing
  path once. Hover, the steps and the wind cases never leave the solver —
  `test/unit/test_x500_controller.py`.
- In simulation, of 200 random tumbles (up to 8 rad/s about each body axis and
  3 m/s along each world axis) the worst loses under 7 m of height and nine in
  ten under 3.3 m, all level from 4.5 s on; spins of 15, 18 and 21 rad/s in
  roll, pitch or both lose under 2.5 m and are level from 3 s on; upsets yawing
  at 8, 12 and 18 rad/s with up to 12 rad/s of roll and pitch and 80° of tilt
  lose under 4.5 m — `test/unit/test_x500_controller.py`.
- While the solver flies it learns the thrust the vehicle has for its weight
  (0.6 to 1 of nominal), and the law without a solver asks accordingly. In
  simulation, knocked from a hover to 150° with 75, 70 and 65 % of the nominal
  thrust, it loses under 2.8, 4.15 and 7.7 m of height (nominal vehicle: under
  2 m), and with 0.5 kg more under 1.75 m; steps of up to 3 m on 65 % and with
  the 0.5 kg never leave the solver. Short of thrust, a vehicle still yawing is
  held from the solver for up to 2 s, and four upsets drawn at random that
  yawed, on 65 and 70 %, lose under 4 to 11 m —
  `test/unit/test_x500_controller.py`.
- A solve whose quadratic program stopped at its iteration limit (which acados
  reports as a success), or whose answer is not a number, is not used —
  `test/unit/test_x500_controller.py`.
- Holding its setpoint in a steady wind of 3, 6 or 12 m/s, it takes up the
  offset: within 2 cm from 6, 6 and 9 s on in simulation —
  `test/unit/test_x500_controller.py`.
- It writes a command on every call. With no solve, the status says so and the
  command is the last plan for 10 calls (none in an upset, above), then a law
  that needs no solver and that, in simulation, levels the vehicle, brakes and
  descends at 0.7 m/s; the solver's command returns with the first solve that
  succeeds — `test/unit/test_x500_controller.py`.
- `jaxility build x500 --target host --project DIR` carries the controller in
  the project — `test/unit/test_cli_zoo_build.py`.
- A `pi5` build's project compiles with the pinned toolchain in its image and
  the controller answers there; the container is not a Cortex-A76 and nothing
  has run on a board — `test/hil/test_x500_in_image.py` (skips without the
  local image).

## What we generate

- **acados OCP**. `jaxility.lowering.build_ocp(dynamics, spec)` takes
  a translated `CasadiFunction` and an `OcpTemplateSpec` and produces
  an `AcadosOcp` ready for `AcadosOcpSolver`.
- **Four problem templates** wired end-to-end (T-022..T-025):
  - **LQR** — finite-horizon discrete LQR with linearised dynamics.
  - **TrackingMPC** — reference-following MPC with quadratic stage
    cost + terminal cost.
  - **WBC (weighted)** — weighted whole-body controller; task
    priorities expressed as relative cost weights.
  - **Centroidal MPC (single-contact)** — single-contact phase
    centroidal MPC.

## What we build

- **Host build path** (`jaxility.build_for_target`): runs the
  acados-generated C through the host's compiler and produces a
  shared library wrapped in a content-addressed `Artifact` with a
  chain-linked `Manifest`. Works on macOS (Darwin) and Linux x86_64
  hosts.
- **The command line matches `SKILL.md`.** `jaxility build <robot> --target
  <name> [--template <name>]` takes every target profile and writes the
  `manifest.json` that `jaxility verify` reads (`--artifact` also checks the
  binary's hash); `jaxility targets` and `jaxility hil` exist; `from jaxility
  import build` takes the arguments the manual passes; from a shell with no
  acados environment the build finds acados or names the variable that fixes
  it. Evidence: `test/unit/test_cli_matches_skill.py`.
- **Self-contained OCP C project** (`jaxility.export_project`, `jaxility build
  --project`). A copy of the project in another directory builds with `make`
  and its example solver runs, with no acados environment; the Makefile has
  no absolute path; the manifest records every vendored library and the header
  tree by BLAKE3. Evidence: `test/unit/test_project_export.py` (host). A
  Pi 5 build's project (`export_project(..., deps=)`) vendors the static
  archives its build cross-built from the pinned source (ADR-018), each
  checked against the BLAKE3 the build's manifest records (`dep-archive:`),
  and builds with the Pi 5's pinned compiler and flags; a copy builds in the
  toolchain image's container from its own files with the network off, and
  its closed-loop HIL program there is step-locked with the host reference
  by the `cortex-a76` × `float64` rows (largest error 1.8e-15 on the MSD
  LQR's control over 40 steps), in the container, not on a Cortex-A76.
  Evidence: `test/hil/test_project_export_in_image.py` (slow tier).
- **A lowered function's C in one call** (`jaxility.build_function`,
  `jaxility.build_host`). Host builds load as a callable matching the CasADi
  function to 1e-15 and step a `discrete_step` PID like its JAX step to
  1e-12; Cortex-M4 builds are deterministic ELF32 ARM objects; a host
  library built from the same inputs in two directories is byte-identical
  (it names itself by `@rpath`, not by its path) and loads from wherever it
  is copied; each build writes a manifest `jaxility verify` accepts.
  Evidence: `test/unit/test_build_function.py`.
- **A host-project package** (`jaxility.firmware.export_host_package`). A
  `discrete_step` speed controller built with `build_function` becomes a
  CMake package (a static library, `include/<name>/<name>.h` with
  `<name>_init` / `<name>_step` / `<name>_reset`, a config `find_package`
  finds); built, installed and found here with plain CMake, its sample host
  project run step-locked over 400 steps (the 12 V limit reached) matches the
  JAX step within the host `float64` `actuator_torque` row (`1e-10` abs,
  `1e-9` rel), and the SIL lane's library; paced, it runs one step per
  period; `reset` restores the initial state; the package holds the built C
  byte for byte, its manifest and a lock of every file. Evidence:
  `test/unit/test_firmware_packages.py`.
- **A ROS 2 package and a PX4 module, generated**
  (`jaxility.firmware.export_ros2_package`, `export_px4_module`). From a
  topic map the user writes (JSON), every input is read from its topic's
  field (or held at a stated constant) and every mapped output published to
  its field, at the controller's rate or the map's; the mapping is checked
  field by field and a bad map is refused by what is wrong. They are not
  built (see `KNOWN_GAPS.md`). Evidence: `test/unit/test_firmware_packages.py`.
- **A compiled FMU, run-only by default** (`jaxility.fmu.export_fmu`). A DC
  motor's discrete speed PI and the cartpole's LQR, each built with
  `build_function`, become FMI 2.0 co-simulation FMUs that FMPy (a master
  that is not jaxility) validates, loads and steps: the PI in closed loop
  against the motor over 600 steps (the 12 V limit reached), the LQR under
  FMPy's own `simulate_fmu` over a recorded closed-loop run; both match the
  build's own step within the host `float64` `actuator_torque` row, and
  exactly. The default FMU's members are `modelDescription.xml` and one
  binary that exports only `fmi2*` functions, with no source, model document,
  Python or internal block name; with `sources=True` the C is there and a
  binary rebuilt from it runs the same steps. The same build gives the same
  FMU bytes; its manifest's artifact is the `.fmu`, which `jaxility verify
  --artifact` checks. Evidence: `test/unit/test_fmu_export.py`.
- **A continuous plant as an FMU, its integration stated**
  (`export_fmu(plant, step_s=..., method=...)`,
  `jaxility.lowering.integrated_step`, `PlantParity`). A mass-spring-damper
  drawn in blocks, integrated with RK4 at a fixed 10 ms step, becomes an FMU
  whose `modelDescription.xml` states the method and step and carries each
  port's unit from the model (declared on the block behind the port, or
  derived by its own unit rules: the spring's force in N); its parity against
  the engine's own run (rtol `1e-10`) over 1,000 steps with the force held is
  the export's report, each output within `1e-6` plus `1e-6` of its peak, and
  FMPy's run of it is within `1e-6` of the engine. A step that cannot hold the
  plant within its bound is refused naming one that does (`0.0625 s` for a
  refused `0.25 s`); a plant given no step, or with a sampled block, is
  refused by name. Evidence: `test/unit/test_fmu_plant.py`.
- **One FMU, a binary for aarch64 Linux beside the host's**
  (`export_fmu(..., platforms=("aarch64-linux",))`, `FmuExport.platforms`,
  `run_fmu_in_image`, `platform_parity`). The same generated C compiled with
  the pinned aarch64 Linux compiler in the toolchain image, under
  `binaries/linux64/` (FMI 2.0's folder for 64-bit Linux, where FMPy on
  aarch64 Linux loads it; FMPy lists the FMU as runnable there), the manifest
  naming the compiler and the image; FMPy validates the FMU. Stepped in the image's linux/arm64 container by an
  FMI 2.0 master in C (not on a board): the DC motor's speed PI, over its
  600-step closed loop's inputs, matches the build's own step exactly (within
  the host `float64` row, as the host binary); the mass-spring-damper plant's
  binary is within the export's bound of the engine's run, 8.9e-12 on
  position as the host binary. A platform jaxility does not build for is
  refused by name; `linux64` without an x86_64 Linux compiler says which it
  needs. Evidence: `test/hil/test_fmu_in_image.py` (slow tier).
- **An FMI 3.0 FMU, each binary under its platform tuple**
  (`export_fmu(..., fmi_version="3.0")`, `run_fmu`). The same binary behind
  the FMI 3.0 co-simulation functions, its description to FMI 3.0's schema
  (FMPy validates it), the host's binary under `binaries/aarch64-darwin/` and
  the aarch64 Linux one under `binaries/aarch64-linux/`, where FMPy's FMI 3.0
  loader on aarch64 Linux looks. The DC motor's speed PI over its 600-step
  closed loop: through jaxility's own FMI 3.0 master in C on this host, and
  through FMPy's FMI 3.0 slave, the build's voltages bit for bit; its aarch64
  Linux binary in the image's linux/arm64 container (not a board), exact (max
  error 0). The mass-spring-damper's FMI 3.0 binary steps as its FMI 2.0 one,
  bit for bit, and its aarch64 Linux one is within the export's bound of the
  engine's run (velocity 5.1e-12, as the host's). FMI 2.0's export is
  unchanged byte for byte. Asking for both Linux binaries is accepted; the
  x86_64 one without `x86_64-linux-gnu-gcc` on `PATH` is refused naming it,
  before anything is compiled. Evidence: `test/unit/test_fmu3_export.py`,
  `test/hil/test_fmu3_in_image.py` (slow tier).
- **Fixed point** (`jaxility.lowering.to_fixed_point`,
  `jaxility.build_fixed_point`). A PI with stated ranges and jaxonomy's
  saturated `PIDController2DOF` with recorded ranges run in closed loop at 16
  and 32 bits within the stated error bound of the float controller over a
  200-step input sequence; the generated C includes only `<stdint.h>`, has no
  floating-point type, is bit-exact with the Python model, compiles for a
  Cortex-M0 with no soft-float helper, and its formats are in the manifest.
  Word lengths can differ per signal: the PID with its state at 32 bits and
  the rest at 16 stays within its bound over 400 steps, its mixed `int32_t` /
  `int16_t` C bit-exact with the model. Evidence:
  `test/unit/test_fixed_point.py`, `test/unit/test_build_checks.py`.
- **Word lengths proposed for a stated precision**
  (`jaxility.lowering.propose_word_lengths`). For a tolerance of 12/1024 V
  on the limited PID's voltage it widens the state and the reference to 32
  bits and leaves the rest at 16; the certified run bound (0.29 mV over 400
  steps) is within the tolerance, the measured error of each scenario of the
  suite (two sines and a step) is within the bound, no widened signal can be
  narrowed and keep it, an unreachable tolerance is refused with the 32-bit
  bound, and `build_fixed_point` records the bound in the manifest. A
  stateless controller (a cartpole LQR with a 20 N limit, whose
  `discrete_step` state has no elements) gets 16 bits for every signal for
  a 0.05 N tolerance, with a certified bound of 0.012 N over 300 steps that
  the measured error of a closed-loop run stays within; its empty state
  needs no range and has no format in the manifest, and it builds for the
  host (its C bit-exact with the model) and for a Cortex-M4. A 1 kHz PI with
  back-calculation anti-windup is certified at the same tolerance over a
  3,000-sample run (its state at 32 bits, its voltage at 16), its run bound
  growing by a fixed amount a step, and its integer run stays within the
  bound. A linear state whose elements feed each other is bounded by its
  own loop across steps: a damped rotation (spectral radius 0.99, ranges of
  ±20) within 143 LSBs at 32 bits over 3,000 steps (the integer run's worst
  12 over 300 steps from 144 starts), certified at 16 bits for 0.2; a
  resonant controller with a limited output within 5 to 7 times its
  integer run's error at 16 bits over 3,000 samples, where the
  element-by-element bound reached its formats' limits. Through a clip on the
  state's way back (the same controller with back-calculation anti-windup)
  the state is bounded in a quadratic norm that contracts at every vertex of
  the clip, within 108 times the integer run's worst at 16 bits, against its
  format's limit element by element; the back-calculation PI's bound is the
  element-by-element one, step for step. Evidence:
  `test/unit/test_word_length_proposal.py`,
  `test/unit/test_fixed_point_stateless.py`,
  `test/unit/test_fixed_point_run_bound.py`,
  `test/unit/test_fixed_point_vector_state.py`.
- **Checks on the generated C** (`jaxility.lowering.check_generated_c`,
  `build_function(..., static_check=...)`). The checkers the host has run
  (`clang --analyze`, GCC `-fanalyzer`, strict warnings from both compilers;
  `cppcheck` and `clang-tidy` when installed, else reported skipped); planted
  null dereferences, uninitialized reads, shadowing and narrowing are named
  with their checker and rule; an unjustified finding fails the build, and a
  justification covers a rule or names one finding, whichever compiler
  reports it; each checker's name and version and every finding are in the
  manifest. Evidence: `test/unit/test_static_check.py`,
  `test/unit/test_build_checks.py`, `test/unit/test_static_check_by_finding.py`.
- **Structural cross-compile wrapper** (T-031,
  `jaxility.builder_cross`): composes a deterministic `compiler_argv`
  for the deployment target's toolchain. Verifies the binary against
  `Target.toolchain.version_regex`.
  - **Cortex-M lane (`arm-none-eabi-gcc 15.2.1`)** runs locally and
    in CI. End-to-end tests compile hand-rolled C sources to a
    Cortex-M4 (and Ethos-U55 host) ELF `.o`: each source to its own
    object, partial-linked into one; acados' hosted `main_*.c` is left
    out. An OCP controller is refused for a bare-metal target before
    anything compiles, naming the `KNOWN_GAPS.md` section
    (`test/unit/test_cross_compile_bare_metal.py`).
  - **aarch64-linux lane (`aarch64-none-linux-gnu-gcc 15.2.1`)** runs in CI
    (Linux x86_64 runners install the archive; cached per release).
    End-to-end tests compile a hand-rolled C source to an ELF `.so`
    per SoC. On Apple Silicon dev hosts the tests skip locally — Arm
    does not ship a darwin-arm64 host build of this chain in 15.2.Rel1.
  - `_FAMILY_CFLAGS` carries A-profile rows (`-shared -fPIC` → `.so`) for
    the whole aarch64-linux lane — `cortex-a76` (Pi 5), `cortex-a55`,
    `cortex-a78`, `cortex-a710`, `neoverse-n1`, and `qualcomm-iq10` (T-114;
    its MPC codegen targets the A78-class host) — all sharing one toolchain
    and differing only by `-mcpu`; plus M-profile rows (`-c` → relocatable
    `.o`) for `cortex-m4`, `ethos-u55`, `ethos-u65`.
- **Dependency cross-build orchestrator** (T-031 follow-up, ADR-018,
  `jaxility.builder_deps`): cross-builds the acados / blasfeo / hpipm
  static archives **from source** for an Arm target — never vendored
  binary blobs — via a CMake toolchain file
  (`cmake/toolchains/aarch64-none-linux-gnu.cmake`),
  `-DBUILD_SHARED_LIBS=OFF`, and a per-family blasfeo `TARGET`
  (`ARMV8A_ARM_CORTEX_A76` for the Pi 5). `cross_build_for_target(...,
  deps=...)` links the controller against the produced archives and
  records each archive's BLAKE3 hash in the manifest under
  `dep-archive:<name>` for provenance. The install is cached
  (`JAXILITY_DEPS_CACHE`) by the pinned toolchain (and its image's id), the
  acados source's hash and the target's flags; a hit is copied in and each
  archive checked against the entry's own hash before it is linked (one that
  no longer matches is rebuilt, not linked). The manifest names the entry
  (`dep-cache-entry`, in the content hash) and not whether it was a hit, which
  the build says (`BuildBundle.dependency_cache`, `dependency_cache_hit` in the
  command line's JSON): a build from the cache writes the manifest a build from
  source does. A Pi 5 cart-pole build in the toolchain image: 32.3 s from
  source, 4.1 s from the cache, the two manifests the same but for the build's
  time. Evidence:
  `test/unit/test_builder_deps_cache.py` (the timed build in the slow tier). The plan layer (configure/build
  argv, link-arg grouping, include dirs) is deterministic and verified
  on every host; the real cross-build + end-to-end link is a Tier-B
  test that runs where the aarch64 toolchain **and** an acados source
  tree are present (the `cross-deps` CI job; not the standing per-PR
  gate). Pi 5 / aarch64 only — bare-metal Cortex-M archives are T-052.
  See [`KNOWN_GAPS.md`](KNOWN_GAPS.md) "Linker gap" for the exact
  verification boundary.

## On-target C runtime (T-032 / T-052)

- **Runtime source tree** (`runtime-c/`):
  - `arena.c` — bump-pointer no-malloc arena enforcing invariant 4
    / PATTERNS §4.1 (no dynamic allocation after init). Portable C99;
    runs on every target.
  - `cycle_posix.c` — `clock_gettime(CLOCK_MONOTONIC)` + `clock_nanosleep`
    cycle scheduler with drift correction and jitter accumulation.
    Cortex-A targets (Pi 5 / PREEMPT_RT Linux).
  - `dcache_aarch64.c` — `DC CIVAC` + `DSB ISH` + `IC IVAU` + `ISB`
    sequence closing the PI5 quirk
    `d-cache-clean-required-for-codegen-buffers`. Cache-line size read
    from `CTR_EL0` at runtime.
  - `dcache_thumb.c` — `DSB` + `ISB` barrier sequence for Cortex-M
    (no separate I/D caches on M3/M4).
  - `rt_posix.c` (T-032) — PREEMPT_RT control-thread placement:
    `jx_rt_pin_to_core` (sched_setaffinity to one core),
    `jx_rt_set_realtime_priority` (SCHED_FIFO via pthread), and
    `jx_rt_configure` (both, in order). Cortex-A / Linux only; off
    Linux every call returns `JX_RT_ERR_UNSUPPORTED`, and EPERM is
    surfaced distinctly as `JX_RT_ERR_PRIVILEGE` (loud failure,
    invariant 7). This is the helper named in the PI5 quirk
    `preempt-rt-soft-not-hard`; placement removes the
    scheduler-contention jitter class but PREEMPT_RT remains *soft*
    real-time.
  - `deploy_posix.c` (T-032) — the deployment launcher
    (`jx_deploy_run`, ABI in `jaxility_runtime/deploy.h`): dlopen()s
    the cross-compiled controller `.so`, resolves the three-symbol
    controller ABI (`jx_controller_init/step/period_ns`), threads the
    arena into the controller's `init`, and drives its `step` from the
    cycle scheduler at the controller-declared period. RT placement is
    best-effort; setup failures return distinct negative
    `JX_DEPLOY_ERR_*` codes. Cortex-A / POSIX only. The host test
    (`test_deploy.c`) drives this against a fake controller `.so` end
    to end without hardware.
- **Host arena unit tests** (`runtime-c/test/test_arena.c`, 12 tests)
  run via the host `cc` against the same source. The Python test
  driver compiles and runs them on every dev host. The `cycle_posix`,
  `dcache`, and `rt_posix` (T-032) sources have companion host tests
  compiled + run the same way — `rt_posix` exercises the real Linux
  path on CI and the unsupported branch on macOS.
- **Build orchestrator** (`jaxility.runtime.c_runtime`):
  - `plan_runtime_build(target, work_dir)` composes deterministic
    compile + ar argv tuples per source.
  - `build_runtime_archive(target, work_dir)` runs the plan and
    returns a `RuntimeArchive` carrying the path plus a BLAKE3
    content hash. Output: `libjaxility_runtime_<family>.a`.
- **Real archives produced**:
  - **Cortex-M lane** (local + CI with `arm-none-eabi-gcc`):
    `libjaxility_runtime_cortex-m4.a` containing `arena.o` +
    `dcache_thumb.o` as ARM EABI5 relocatables.
  - **Pi 5 lane** (CI with `aarch64-none-linux-gnu-gcc`):
    `libjaxility_runtime_cortex-a76.a` containing `arena.o` +
    `cycle_posix.o` + `dcache_aarch64.o` + `rt_posix.o` +
    `deploy_posix.o` as aarch64 ELF relocatables.
- **Deployment launcher build** (`jaxility.runtime.deploy`,
  `plan_deploy_launcher` / `execute_deploy_launcher`): cross-links
  `deploy_main.c` against the runtime archive into `jx_deploy_<family>`
  (`-rdynamic -ldl -pthread`), the binary that dlopen()s the controller
  on the Pi. Plan layer is deterministic + tested everywhere; the real
  cross-link is Tier-B (aarch64 toolchain on CI). Cortex-A only —
  Cortex-M deployment is a different mechanism (T-052).

## Targets (14 profiles)

The full known set is round-tripped through canonical JSON and
verified for hash distinctness (invariant 5):

| Profile | Family | Toolchain | NPU | Realtime |
|---|---|---|---|---|
| `MOCK_CORTEX_A` | mock-cortex-a | mock | — | SOFT, PREEMPT_RT |
| `MOCK_CORTEX_M` | mock-cortex-m | mock | — | HARD, cyclic |
| `HOST_DARWIN` | host-darwin | clang | — | NONE |
| `HOST_LINUX` | host-linux | gcc | — | NONE |
| `PI5` | cortex-a76 | aarch64-none-linux-gnu-gcc 15.2.1 | — | SOFT, PREEMPT_RT |
| `CORTEX_A55` | cortex-a55 | aarch64-none-linux-gnu-gcc 15.2.1 | — | SOFT, PREEMPT_RT |
| `CORTEX_A78` | cortex-a78 | aarch64-none-linux-gnu-gcc 15.2.1 | — | SOFT, PREEMPT_RT |
| `CORTEX_A710` | cortex-a710 | aarch64-none-linux-gnu-gcc 15.2.1 | — | SOFT, PREEMPT_RT |
| `NEOVERSE_N1` | neoverse-n1 | aarch64-none-linux-gnu-gcc 15.2.1 | — | SOFT, PREEMPT_RT |
| `CORTEX_M4` | cortex-m4 | arm-none-eabi-gcc 15.2.1 | — | HARD, cyclic |
| `ETHOS_U55` | ethos-u55 | arm-none-eabi-gcc 15.2.1 | Ethos-U55 (0.5 TOPS @ INT8) | HARD, cyclic |
| `ETHOS_U65` | ethos-u65 | arm-none-eabi-gcc 15.2.1 | Ethos-U65 (1.0 TOPS @ INT8) | HARD, cyclic |
| `QUALCOMM_IQ10` | qualcomm-iq10 | aarch64-none-linux-gnu-gcc 15.2.1 | Hexagon (≈12 TOPS @ INT8) | SOFT, PREEMPT_RT |
| `APPLE_SILICON` | apple-silicon | clang 15.0.0 | ANE (pending OQ-4) | NONE |

Adding a target is filling out one `Target(...)` row. The `Target`
abstraction is `frozen=True` + `extra="forbid"`; mutation is impossible
and unknown fields are an error.

## Manifests

- **Schema v0** (`jaxility.manifest`). All payload models are Pydantic
  v2 `frozen=True` / `extra="forbid"`. PATTERNS §3.4 governs schema
  versioning.
- **Canonical JSON** (`canonical_dumps`). Stable across hosts: equal
  Python values produce byte-identical bytes — that property is what
  makes the manifest's content hash reproducible. The byte form is
  specified in `docs/canonical_bytes.md` (NFC strings, code-point key
  order, floats as shortest round-trip strings, bytes as `{"$b16"}`,
  numpy arrays as `{"$nd"}` with large arrays digested, no `repr()`) and
  pinned by 48 shared vectors plus 6 rejected inputs in
  `test/unit/canonical_hash_vectors.json`, run by
  `test/unit/test_canonical_hash_vectors.py` under both `blake3` and the
  `blake2b-256` fallback; `canonical_handle` returns `blake3:<hex>`.
- **BLAKE3 hash chain** (ADR-005). Every Artifact records a
  `content_hash` over its payload + a `source_manifest_hash` linking
  it to the upstream manifest.
- **HexBytes serialisation** (review fix). Bytes fields
  round-trip through JSON as lowercase hex via
  `PlainSerializer(when_used="json")`; canonical and content-payload
  encodings agree.
- **Detected toolchain versions** (A6). `Manifest.toolchain_versions`
  carries `{target.toolchain.name, "acados-template",
  "acados-library", "casadi"}`. Detection in
  `jaxility.manifest.toolchain_detect` raises `ToolchainError` on
  missing packages and returns a self-explaining
  `library-unknown:<reason>` marker (never silent `"unknown"`) when
  the local acados source tree is absent. Pinned upstreams are
  importable constants (`JAXILITY_ACADOS_TEMPLATE_PIN`,
  `JAXILITY_ACADOS_LIBRARY_PIN`).
- **Cross-toolchain integrity status** (T-112). Every cross-build records
  `toolchain-integrity:<binary>` in `Manifest.toolchain_versions` via
  `resolve_toolchain_integrity`: `sha256:<hex>` when the pin carries a real
  hash and the installed binary matches, or `"unverified"` when the pin is
  the `UNVERIFIED_SHA256` sentinel. A pinned hash that does **not** match
  the installed binary aborts the build (`ToolchainError`) — the attestation
  never silently implies a toolchain check that did not happen. (No shipped
  Arm pin carries a real hash yet — see `KNOWN_GAPS.md`.)
- **Verification** (`jaxility verify`): cryptographically validates
  the chain end-to-end and surfaces the upstream Jaxterity attestation
  handle.

## Equivalence

- **Host equivalence harness** (T-027). Compares the source JAX
  dynamics against the compiled controller's solver step. Tolerances
  are calibrated to engineering-grade — acados sub-stepping precludes
  ULP-grade parity at the host level. Per-template tolerances live in
  `jaxility.testing.tolerances`.
- **Tolerances stated per signal; a row for every family.**
  `compare(..., tolerances=...)` and `run_hil` compare a controller's own
  signals under bounds the caller states; every target profile's family has
  rows (unmeasured ones mirror `cortex-a76`); a failed report names the first
  violating step, the largest error and its trend, not a guessed cause.
  Evidence: `test/unit/test_equivalence_tolerances.py`.
- **Translation-validation report**
  (`jaxility.testing.validate_translation` →
  `TranslationValidationReport`). For a host build, compares two stages
  against the JAX source over the solved OCP's controls: the CasADi
  translation (`jax_to_casadi`, ERK4, `jax-casadi` × `float64` ULP rows)
  and the compiled acados C (`casadi_to_acados_c_host`: each step of its
  solved trajectory against one step of the source from the same state,
  integrated as acados integrates, by the `acados-c-host` × `float64` rows,
  `1e-14` absolute plus the solve's equality residual, set from what the
  compiled C achieves over the tests' controllers). Both run over a sweep of
  initial states (the spec's, then one either side of it along each state),
  each solved to convergence. The report records the initial states, controls and step,
  per-quantity max errors against the tolerance rows used, the toolchain
  versions, and the source-model, attestation, manifest and artifact
  hashes; it lists on-target execution as not covered, and the
  cross-compiled C too unless a toolchain image is named. The compiled stage is judged on a converged solve: the solve is
  iterated until acados' residuals are within the solver's own tolerances,
  and the report states the iterations and residuals (`report.solve`); a
  solve that does not converge leaves that stage unjudged and the report
  not passed. Evidence: `test/unit/test_translation_validation.py`
  (mass-spring-damper LQR, one real-time iteration; a source with a 25 %
  stiffness error fails every stage; a cart-pole drawn in blocks steered from 0.4 rad off
  upright to hanging passes both stages on a converged solve; a solve cut
  short is reported unjudged with its residuals) and
  `test/unit/test_translation_validation_templates.py` (every shipped
  template's host build passes over its sweep). `jaxility build` writes the
  report as `validation.json` beside the manifest, which names its hash and
  whether it passed (outside the content hash; the report binds to it), and
  `jaxility verify` checks the report against both. Evidence:
  `test/unit/test_build_writes_validation.py` (the cart-pole built for the
  host; a changed report fails verify, exit 40; CasADi-generated dynamics
  judged with the translation stage not covered).
- **A Cortex-A build's cross-compiled C judged in its toolchain image**
  (`validate_translation(..., cross_deps=)`, the `c_cross_compile_target`
  stage, `StageResult.where`, `StageResult.sweep`; report schema v2). With
  `JAXILITY_TOOLCHAIN_IMAGE` named, the C cross-compiled for the target (the
  build's own shared object, checked against the manifest's artifact hash)
  solves the host stage's sweep in that image's container, each start
  iterated to convergence as on the host, and each step of each solved
  trajectory is compared with one step of the source by the target family's
  rows (`cortex-a76` × `float64` for the Pi 5) plus its solves' equality
  residual. The stage says it is the container's on the build host, not a
  Cortex-A76's; with no image named it is not covered, with why. `jaxility
  build --target pi5` writes it into `validation.json`. Evidence:
  `test/hil/test_translation_validation_in_image.py` (slow tier: the
  mass-spring-damper LQR built for the Pi 5 in the image passes, the
  container's controls within 7e-16 of the host's with the same iterations;
  a 25 % stiffness error fails the stage; with no image named it is not
  covered and the report stays v1).

## Hardware-in-the-loop on real silicon (T-033 / T-034 / T-035)

- **Step-locked HIL harness** (`jaxility.hil`). `run_hil` drives a
  deployed artifact through a `TargetRunner` (`LocalRunner` or
  `SshRunner`), parses its per-cycle JSON-Lines trace, and compares it
  to the host reference under the documented tolerances — the same
  equivalence surface as T-027 (invariant 6). Malformed traces fail
  loudly (`HILError`), never silently.
- **The acados Cartpole controller runs on a real Raspberry Pi 5 /
  Cortex-A76** and passes step-locked HIL parity against the host
  reference at `cortex-a76 × float64`, measured to ~1e-15 (ULP)
  cross-architecture. `jaxility.hil.controller` generates the closed-loop
  binary; `build_controller_on_target` builds it on the Pi.
- **The Pi 5 build's HIL parity off the board** (`jaxility.hil.ContainerRunner`,
  `cross_build_controller_hil_binary`). The cartpole OCP controller
  cross-built for the Pi 5 in the local toolchain image runs its closed-loop
  HIL binary, linked against the build's own shared object, in that image's
  arm64 container, and passes step-locked parity against the host reference
  at `cortex-a76 × float64` (~5e-15 over 40 steps); `HILReport.where` says
  the container on the build host, not a Cortex-A76. Evidence:
  `test/hil/test_hil_in_image.py` (skips without Docker, the image and an
  acados source tree).
- **The robot-rooted launch demo runs on the Pi 5** (Jaxterity T-102): a
  controller built **from a calibrated Robot** — dynamics via
  `jaxterity.zoo.cartpole.reduced_params`, manifest rooted on the robot's real
  `attestation_handle` — is shipped, built natively on the Cortex-A76, and
  verified on-Pi (HIL parity + ~103 µs mean solve, meets 1 kHz).
  `examples/cartpole_end_to_end.py` (with `JAXILITY_HIL_SSH_HOST`);
  `test/hil/test_robot_on_pi.py`.
- **HIL from the command line and a library reference.** `jaxility hil
  cartpole --target host` runs step-locked parity and prints the `HILReport`;
  `--target pi5` with no board and the toolchain image named builds the
  controller for the Pi 5 in the image and passes the same parity in its
  container, `where` saying so;
  `jaxility.hil.ocp_closed_loop_reference` is the host reference (it matches
  the generated binary under the `cortex-a76` × `float64` rows, and a planted
  plant mismatch fails). Evidence: `test/unit/test_cli_matches_skill.py`,
  `test/unit/test_build_function.py`. Past the cart-pole, `jaxility hil` and
  `jaxility bench` take a built bundle's directory (`bundle.json`): the DC
  motor's discrete PI (a fixed law, its state fed back) and the
  mass-spring-damper LQR (an OCP) pass parity and are timed from their
  directories on the host, and built for the Pi 5 in the toolchain image, in
  its container; what a directory lacks is refused by name. Evidence:
  `test/unit/test_cli_bundle_dir.py` (the image's route in the slow tier).
- **Live tuning** (`jaxility.build_tunable`, `LocalRunner.set_parameter`).
  The parameters are one C struct (no gain is a literal in the generated C);
  the A2L file's offsets equal the compiler's `offsetof`; a change made at a
  stated cycle takes effect in the next output, is recorded in the run, and
  leaves the artifact hash as the manifest states. Evidence:
  `test/unit/test_live_tuning.py`.
- **An agent drives build, verify, bench and HIL over MCP**
  (`jaxility mcp serve`, `jaxility.mcp.server.build_server`). FastMCP's own
  client lists the five tools and calls them: `verify` answers as the
  command line (the same report), a refusal is the command line's with its
  exit code (a tampered manifest 40, a robot not in the zoo 2, the Pi 5's HIL
  with neither board nor image 60), `hil` and `bench` run a build's
  directory (the DC motor's PI, its parity passed), and the cartpole built
  through `build` is verified through `verify`. Evidence:
  `test/unit/test_mcp_tools.py`.
- **An agent lists targets, reads coverage and builds from a URDF, a function
  or an FMU over MCP, with progress** (`jaxility.mcp.server.targets`,
  `coverage`, `build_urdf`, `build_function`, `export_fmu`). `targets` and
  `coverage` answer as the command line; `build_function` builds a factory's
  step to the manifest the API writes in-process, hash for hash, and
  `export_fmu` its FMU, each verified through `verify`; every call reports its
  stages (start, each program it runs, end, a heartbeat) as progress; a call
  past the time limit is killed with the programs it started; and a call's
  `toolchain_image` reaches its own process alone. Evidence:
  `test/unit/test_mcp_tools.py`, `test/unit/test_mcp_api_tools.py`.
- **Live tuning over XCP on TCP** (`--xcp-tcp`, `jaxility.xcp.XcpMaster`,
  `session`, `parameter_map`). The step server is also an ASAM XCP slave
  for the subset a calibration tool needs (CONNECT, GET_STATUS, SET_MTA,
  UPLOAD, SHORT_UPLOAD, DOWNLOAD and one dynamic DAQ list sampled at each
  step), its addresses the build's own A2L's. Driven by jaxility's master
  beside the harness's stdio channel on the DC motor's PI over 300 steps,
  every answer is that channel's: each gain read by address equals its
  `get`, each DAQ sample the step's own reply (bit for bit), and `ki`
  downloaded by address at a step gives the run a `set` at that step gives;
  a write outside the struct, an address out of range and a command left out
  are refused with XCP's codes. `build.runner(xcp=True)` makes a run against
  the plant process take its scheduled gain changes over XCP: the run is the
  stdio channel's to the bit, and `ParameterChange.transport` says which
  carried it. On the host's step server, and on the Pi 5's
  in the toolchain image's container, the master run by the image's own
  Python over the container's loopback (no network). Evidence:
  `test/unit/test_xcp.py` (the container's: slow tier).
- **XCP in the deployed loop, built with it** (`deploy_tunable(...,
  xcp=True)`, `build_runtime_archive(..., xcp=True)`,
  `plan_deploy_launcher(..., xcp=True)`, `jaxility.xcp.deployed_session`).
  The runtime's deploy loop, built with XCP, runs the DC motor PI's tunable
  controller through the deploy ABI (its inputs held) and answers the same
  subset between steps: `kp` downloaded while it runs reaches the next step,
  every DAQ sample before the download's answer showing the old gain and
  every one after it the new, and each sample's voltage the step's own for
  the gain it shows (the host build's step server replaying the run): bit for
  bit on this host; for the Pi 5's runtime archive and launcher, built with
  the pinned aarch64 compiler in the toolchain image and run in its
  linux/arm64 container (not on a board), error 0. Off by default: the
  default plans name no XCP source or define, the default Pi 5 archive holds
  no XCP symbol, and a launcher built without it refuses `--xcp-tcp`.
  Evidence: `test/unit/test_runtime_xcp.py`,
  `test/hil/test_runtime_xcp_in_image.py` (slow tier).
- **A plant in a separate process** (`jaxility.hil.run_with_plant`,
  `PlantProcess`, `JaxonomyPlant`, `Fault`). A controller's step server
  against a jaxonomy DC-motor simulation in another process matches the same
  loop run in one process to 1e-9; faults hit the named signals at exactly the
  stated steps; the `BenchRecord` carries each step's time. Evidence:
  `test/unit/test_plant_process.py`.
- **A plant paced by the wall clock, every missed deadline recorded**
  (`jaxility.hil.RealTimePlant`). The plant's RK4 step is compiled once in its
  own process (a period's advance in microseconds, against tens of
  milliseconds for a `jaxonomy.simulate` period) and paced by the clock;
  against the controller's step server every tick, overrun and missed
  deadline is recorded, and the plant's outputs equal its compiled step's
  under the commands it applied (the DC motor paced at 1 kHz, the cart-pole's
  LQR at 100 Hz). Its clock starts after the step server's first answer, so
  a server slow to start (a freshly linked binary's first exec, checked by
  macOS) is not counted as missed deadlines: with a start longer than the
  whole run the loop still closes. With `wall_period_s` the ticks are paced
  slower than real time, each still one period of the plant, its outputs the
  compiled step's at the controller's period. No rate is claimed kept: on
  the loaded host measured, none was (`KNOWN_GAPS.md`). Evidence:
  `test/unit/test_realtime_plant.py`. A Pi
  5 build's step server (`build_tunable(..., target="pi5")`), cross-built in
  the toolchain image, runs in its container against the same plant
  (`ContainerRunner.open`), every tick accounted for and the plant's outputs
  its compiled step's, `where` naming the container, not a Cortex-A76.
  Evidence: `test/unit/test_step_server_in_image.py` (slow tier).
- **Rates mapped to cores** (`jaxility.schedule.place`, `rates_of`). A
  model's periodic blocks (from a jaxonomy diagram) and their measured step
  times (`BenchRecord`) are placed on cores with rate-monotonic response-time
  analysis; the verdict and response times match a hand-worked example, and an
  unschedulable set names the task and the deadline it misses. Evidence:
  `test/unit/test_schedule.py`.
- **Chains across cores, on stated buses** (`jaxility.schedule.Bus`,
  `Chain`, `place(pinned=, buses=, chains=)`). Tasks pinned to two cores
  and a chain between them on a bus of stated latency and bandwidth get the
  chain's worst end-to-end latency from the first task's sample (its
  response, each later task's period and response, each hop's latency and
  the bus's queue), matching hand-worked examples, with
  each bus's load; a chain over its deadline, or unbounded (a task that
  misses, two cores no bus links, a bus that cannot deliver between two
  sends), is named with the reason. Evidence:
  `test/unit/test_schedule_chains.py`.
- **A step time measured in C on the host** (`jaxility.bench.bench_step`). A
  host `build_function` build of a cartpole LQR and of a DC motor's speed PI
  is timed by a C harness linked against the built library: a warm loop of
  2000 steps per pass, five passes, the state fed back and each step waiting
  on the last. The `BenchRecord` holds each pass's time per step, its manifest
  hash and the build's target; the loop ends on the state stepping the library
  from Python reaches, and `place` takes both records. A host measurement, not
  a WCET. Evidence: `test/unit/test_step_bench.py`.
- **A Pi 5 build of a lowered function from a local toolchain image**
  (`JAXILITY_TOOLCHAIN_IMAGE`). With the pinned `aarch64-none-linux-gnu-gcc
  15.2.1` only in a local image (`docker/cross-aarch64.Dockerfile`), a
  `build_function(..., target="pi5")` compiles in it, never pulling, into an
  AArch64 shared object whose bytes and manifest are the same from two build
  directories; the manifest records the compiler's version and the image's
  id. `bench_step` runs a speed PI built so in an arm64 Linux container of
  that image, and the loop ends on the host build's state within 1e-12;
  `FunctionBuild.run_steps` steps it there over 1,800 samples that reach its
  output limit, and every state and output is the host build's within
  1e-12. `jaxility.build("cartpole", target="pi5", template="lqr")`
  builds the OCP controller there in one call: acados, blasfeo and hpipm
  cross-built in the image from a copy of the acados source, which is left
  byte-for-byte as it was, the AArch64 shared object linked there, the same
  bytes and manifest from two build directories, and a manifest with the
  image's id and the three archives' hashes that `jaxility verify` accepts. A container on the build host, not the Pi 5.
  Evidence: `test/unit/test_toolchain_image.py`,
  `test/unit/test_builder_deps.py` (skip without Docker and the image).
- **Benchmark harness** (`jaxility.bench`, `jaxility bench cartpole
  --target pi5`). Times the bare acados solve on the target and emits a
  `BenchRecord` (min/mean/p50/p99/σ, jitter, peak RSS, `meets_1khz`)
  tied to the source manifest hash. Cartpole LQR on the Pi 5 meets the
  1 kHz budget with margin (max 265 µs at 2.4 GHz, native gcc build).
- **Attested cross-compiled artifact** (T-037). The controller is also built
  with the **pinned Arm GNU 15.2.Rel1** toolchain in a reproducible Docker
  container (`docker/cross-aarch64.Dockerfile`,
  `scripts/cross_build_attested_pi5.sh`), linking cross-built static
  acados/blasfeo/hpipm. Its manifest records `aarch64-none-linux-gnu-gcc
  15.2.1` + the dep-archive hashes (invariant 3) and verifies; on the Pi it
  passes the same HIL parity (~1e-15) and benchmarks faster + tighter than the
  native build (mean 87 µs / max 121 µs).

## Learned-policy export

- **JAX policy → ONNX** (T-040, `jaxility.policy.export_policy_to_onnx`).
  Walks the policy jaxpr and emits a self-contained ONNX `ModelProto` over the
  **smooth-MLP subset**: dense layers (`dot_general` → `MatMul`), biases
  (`add`), and smooth activations (`tanh`, `logistic`/sigmoid, `relu` via
  `max`). Call-like primitives (`pjit` / `jit` / `custom_jvp_call`) are
  transparent boundaries. The accepted op set is `SUPPORTED_PRIMITIVES`;
  anything else raises a structured `CoverageError` (invariant 7 — no silent
  mis-export). Exports are **single-observation** (unbatched), the on-target
  inference shape. Bit-exact parity against ONNX Runtime on flax MLPs is under
  test. The `[policy]` extra pulls `onnx` / `onnxruntime` / `flax`.
- **ONNX → LiteRT** (T-041, `jaxility.policy.litert`). Orchestrates the
  ONNX → TF → TFLite conversion (`onnx2tf`) — the priority on-device path — and
  `litert_parity` checks the converted `.tflite` against ONNX Runtime under the
  LiteRT interpreter. Verified end to end in the `[litert]` env: a flax MLP →
  ONNX → LiteRT matches ONNX to ~7e-8 (float32 ULP). **ONNX → ExecuTorch**
  (`jaxility.policy.executorch`) is the parallel path (ONNX → torch →
  ExecuTorch) with the same export interface. Both converters are **external
  toolchains Jaxility orchestrates, not vendors** — gated behind the
  `[litert]` / `[executorch]` extras; absent the extra the export raises a
  structured `ToolchainError` (invariant 7, the acados pattern), and the
  conversion tests self-skip while the loud-failure path is tested everywhere.
- **Quantization recipes** (T-042, `jaxility.policy.quantize`). Post-training
  quantization through `onnx2tf`: `float16`, `dynamic_int8` (int8 per-channel
  weights, float activations), and `static_int8` (full-integer, with a
  representative-dataset calibration). Each recipe carries a documented
  degradation budget (`QUANT_TOLERANCE`), and `quantization_parity` checks the
  quantized model against the float32 policy under it — a quantization that
  degrades beyond budget fails loudly. Measured on a smooth MLP: float16
  ≈ 3.4e-4, dynamic_int8 ≈ 7.6e-3. `static_int8` fails loudly if the converter
  produces no integer model (no silent float fallback).
- **Dual-path composition** (T-043, `jaxility.compose`). A declarative
  `CompositionPlan` (ADR-002) binds the high-rate acados MPC and the lower-rate
  learned policy: the two periods, the `ArbitrationMode` (`residual` /
  `policy_primary`), the named `SafetyEnvelope` (state + actuator boxes,
  invariant 8), and the fallback policy. `arbitrate(...)` is the reference
  one-step decision: it falls back to the constraint-respecting MPC control on a
  policy timeout or a state-envelope breach, and **always clamps the final
  command into the envelope** — there is no path by which the learned policy
  drives the actuator outside it. The safety surface is the plan, not buried
  code, so it is readable + testable.
- **Dual-path Cartpole demo on real silicon** (T-044,
  `jaxility.compose.codegen`). `generate_dual_path_hil_source` emits a C binary
  that closes the loop with acados MPC + an embedded MLP policy
  (`MLPPolicy.from_flax`) combined by the T-043 arbiter, and the T-033 harness
  validates it: the **composition runs on a real Raspberry Pi 5 / Cortex-A76**
  and matches the host reference to ~ULP, and the **fallback is exercised in
  HIL** — forcing a policy timeout drops the command to the clamped MPC, while
  the policy genuinely changes the command when not falling back. The MLP
  forward is embedded in C; the LiteRT runtime path is validated separately
  (T-041).
- **Dual-path attestation** (T-045, `jaxility.compose.attest_dual_path`). A
  `DualPathAttestation` binds the controller's `Manifest` hash, the policy
  artifact's BLAKE3, and the `CompositionPlan` hash into one verifiable
  `content_hash` — so the attestation covers **both** deployed artifacts plus
  the safety surface. Recalibrating the robot, retraining the policy, or
  changing the envelope each moves the attestation.

## Coverage and equivalence as first-class concepts

- The coverage table is the source of truth for what the lowering
  pipeline emits. `assert_supported(op, dtype, target_family)` raises
  a structured `CoverageError` with the documented suggestion when
  the row is unsupported — no silent default.
- The equivalence tier consumes the same `(dtype, target_family)` key
  the coverage tier produces, so the two stay in lockstep.

## Errors

- `jaxility.errors.JaxilityError` is the root. Every library error
  derives from it (PATTERNS §6.1). Never `RuntimeError`,
  `ValueError`, or `AssertionError`. Subclasses cover Coverage,
  Artifact, Manifest, Target, Toolchain, Bench, HIL, Equivalence.

## Reproducibility

- **Deterministic builds** (invariant 5). Same inputs produce
  byte-identical manifests *and* byte-identical artifact content
  hashes. The cross-compile plan's `compiler_argv` is sorted /
  composed deterministically for the same reason.

## What runs on every CI

GitHub Actions: `lint + types + tests` on Python 3.11 / 3.12 on
Ubuntu, with Jaxterity and Jaxonomy installed from PyPI as declared
dependencies, plus the macOS local dev path.

---

For anything you would expect to find here and don't — see
[`KNOWN_GAPS.md`](KNOWN_GAPS.md). Gaps are explicit and pointed-at;
silence is a bug.
