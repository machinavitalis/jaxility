# Changelog

All notable changes to Jaxility are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

Entries describe user-visible changes, grouped by area. Pure internal refactors
live in commits, not here.

---

## [1.3.0] - 2026-12-07

The X500 release: a quadrotor joins the zoo with its rotors as the controls.

### Zoo

- **`jaxility build x500`: a quadrotor with its rotors as the controls.** Four
  bounded rotor thrusts (TrackingMPC, `host`, `pi5`) and an `x500_controller.c`
  that limits any setpoint, commands on every call (`x500_controller_source`),
  trims out a push, rights upsets (tilt or body rate) without the solver, at
  the thrust it has learned the vehicle has, and distrusts unfinished solves.
  Nominal values, not calibrated, simulation only; needs jaxterity 1.5.

### Packaging

- **`jaxterity` floors at `>=1.5`**, the first release with the X500 zoo entry.

---

## [1.2.0] - 2026-11-28

The step-lane release: jaxonomy controllers with charts, bounded loops,
implicit loop solves and several rates lower to C as one step, alongside fixed
point with error bounds, FMU export, live tuning and MCP tools for the API.

### Command line and build

- **MCP tools for targets, coverage, URDF builds, functions and FMUs**
  (`jaxility.mcp.server.targets`, `coverage`, `build_urdf`, `build_function`,
  `export_fmu`; `jaxility.mcp.worker`). The API tools import a function by
  reference (`package.module:attr`) in a worker process and answer with its
  paths, manifest and hashes. Every tool reports its stages as MCP progress and
  log messages, and takes `toolchain_image`, `deps_cache`, `ssh_host` or
  `remote_acados` for that call alone.
- **A cache of acados' cross-built libraries** (`JAXILITY_DEPS_CACHE`,
  `jaxility.builder_deps.dep_cache_key`, `BuildBundle.dependency_cache`). A
  Cortex-A build takes acados, blasfeo and hpipm from the cache when the pinned
  toolchain, the acados source and the target's flags match, each archive
  checked against the entry's hash before it is linked; the manifest names the
  entry, and the build says whether it was a hit, so a build from the cache
  writes the manifest a build from source does. A Pi 5 build in the toolchain
  image: 32.3 s from source, 4.1 s from the cache.
- **`jaxility build` writes the translation-validation report**
  (`validation.json`, `jaxility.api.write_validation`,
  `Manifest.validation` / `ValidationRecord`). The build checks the
  controller against its source over the default sweep and writes the report
  beside the manifest; the manifest names its hash and whether it passed,
  outside the content hash, and `jaxility verify` checks it
  (`validation_matches`). Dynamics generated as CasADi are judged against the
  CasADi function, the translation stage said not covered.
- **`jaxility build` reaches every target** (`jaxility build`,
  `jaxility.build`). `--target` takes any profile (`pi5`, `cortex-m4`, ...),
  `--template` picks the controller, and the build writes the `manifest.json`
  `jaxility verify` reads; `verify --artifact` checks the binary against it.
  `jaxility.api.build_spec` builds your own dynamics and spec for any target.
- **`jaxility targets [--detail]`** lists every profile with its toolchain
  pin, whether that toolchain is installed, and what reaches it today.
- **acados found from a plain shell** (`jaxility.acados_env.ensure_acados`).
  The install is resolved from `JAXILITY_ACADOS_DIR`, `ACADOS_SOURCE_DIR` or
  the installed `acados_template`, its libraries loaded; a missing piece is a
  `ToolchainError` naming the variable and install step (exit 20).
- **Self-contained OCP project** (`jaxility.export_project`,
  `jaxility build --project DIR`). The generated sources with acados' headers
  and libraries copied in, a Makefile with relative paths, a lock of every
  file, and a manifest recording each vendored file. A Cortex-A build's
  project (`export_project(..., deps=)`, `ProjectExport.hil_name`) carries
  the static archives its build cross-built, each checked against the
  manifest's `dep-archive:` hash, a Makefile for the target's pinned
  compiler, and the closed-loop HIL program, so it builds and runs its
  parity in the toolchain image with nothing else.
- **A lowered function built in one call** (`jaxility.build_function`,
  `jaxility.build_host`). Generates, compiles (host, Cortex-A or bare-metal)
  and attests a translated function, writing `manifest.json`; on the host it
  returns a callable `HostFunction` with `run_steps`.

- **Code that drops into existing firmware** (`jaxility.firmware`).
  `export_host_package` writes a `discrete_step` controller's build as a
  CMake package (a static library, a header with `<name>_init` /
  `<name>_step` / `<name>_reset`, a `find_package` config and a sample host
  project); `export_ros2_package` and `export_px4_module` generate an
  `ament_cmake` node and a PX4 work-queue module from a topic map of topics,
  fields and unit scales (`load_topic_map`). The ROS 2 and PX4 packages are
  not built here.
- **A compiled FMU to share a model run-only** (`jaxility.fmu.export_fmu`).
  A host `build_function` build of a `discrete_step` (or the step, or a
  discrete jaxonomy system) becomes an FMI 2.0 co-simulation FMU whose binary
  is the build's own C, compiled for this host, with its fixed communication
  step and its variables' causality, variability, units and start values; it
  holds no source, model document or Python unless `sources=True`. Its
  `manifest.json` attests the `.fmu` and chains to the build's manifest.
- **An FMU for Linux** (`export_fmu(..., platforms=("aarch64-linux",
  "linux64"))`, `FmuExport.platforms`, `FmuBinary`,
  `jaxility.fmu.run_fmu_in_image`, `platform_parity`). One FMU carries a
  binary per platform, the same C compiled with each platform's compiler:
  `aarch64-linux` with the pinned aarch64 Linux compiler, in the toolchain
  image when it is not on `PATH`; `linux64` with `x86_64-linux-gnu-gcc`.
  Either goes under `binaries/linux64/` (`jaxility.fmu.FOLDERS`), FMI 2.0's
  one 64-bit Linux folder, where an FMI 2.0 master on aarch64 Linux loads it.
  An aarch64 Linux binary runs in the image's container through an FMI 2.0
  master in C, a plant's held to the engine's run by the export's bound.
- **An FMI 3.0 co-simulation export** (`export_fmu(..., fmi_version="3.0")`,
  `jaxility.fmu.TUPLES`, `FMI_VERSIONS`, `FmuExport.fmi_version`,
  `jaxility.fmu.run_fmu`). Each binary goes under its platform tuple
  (`binaries/aarch64-darwin/`, `binaries/aarch64-linux/`,
  `binaries/x86_64-linux/`), so one FMU carries both 64-bit Linux binaries;
  the description is FMI 3.0's and the binary exports every `fmi3*` function.
  FMI 2.0 stays the default, unchanged. `run_fmu` steps the host's binary
  through jaxility's own FMI 2.0 or 3.0 master in C.
- **A continuous plant as an FMU** (`export_fmu(plant, step_s=,
  method=)`, `jaxility.lowering.integrated_step`, `IntegratedStep`,
  `jaxility.fmu.PlantParity`). A jaxonomy plant is integrated at a fixed
  step with RK4 or explicit Euler, stated in `modelDescription.xml`; its
  parity against the engine's own run is the export's report
  (`fmu.parity`, `parity.json`), and a step that does not hold the plant
  within its bound (`tolerance` plus `rel_tolerance` of each output's
  peak) is refused naming one that does.
- **An FMU's ports carry the model's units.** Each input and output takes
  the unit declared on it or on the block behind it, or derived by
  jaxonomy's unit rules (an unnamed derived unit gets its SI name, else its
  base units).

### HIL and live tuning

- **A Pi 5 step server in the toolchain image** (`build_tunable(...,
  target="pi5")`, `ContainerRunner.open`, `CosimRecord.where`). The step
  server is cross-built with the Pi 5's pinned compiler, in its image when the
  compiler runs from one, and runs in that image's container over its stdin
  against a plant (`run_with_plant`, a `RealTimePlant` too); the record says
  it is the container's, not a Cortex-A76's.
- **`jaxility hil` and `jaxility bench` take a built bundle's directory**
  (`jaxility hil DIR --target host|pi5`, `jaxility.bundle_dir`). Each build
  writes `bundle.json` and its dynamics or function in CasADi's format; an
  OCP build's closed loop and a fixed law's fed-back step run and are timed
  from the directory, on the host or the Pi 5 (the board, or the toolchain
  image off it), and what the directory lacks is refused by name (exit 2).
- **Rates mapped to cores** (`jaxility.schedule.place`, `rates_of`). Takes a
  model's rates (or a jaxonomy system), each task's measured step time (a
  `BenchRecord`) and a core count; returns a placement with per-core load,
  worst-case response times from rate-monotonic analysis, and the deadline
  each task would miss.
- **Chains across cores, on buses** (`jaxility.schedule.Bus`, `Chain`,
  `place(pinned=, buses=, chains=)`). Pin tasks to cores, state the buses
  between cores (latency, bandwidth) and the chains of tasks that feed each
  other with their deadlines; the placement gives each bus's load and each
  chain's worst end-to-end latency (`placement.chains`), and names a chain
  over its deadline or without a bound, with the reason (`chain_misses`).

- **A step time measured in C** (`jaxility.bench.bench_step`). A host
  `build_function` build of a step is linked into a timing harness that runs a
  warm loop of a stated number of steps, several passes, the state fed back and
  each step waiting on the last; the `BenchRecord` gives the best, median and
  worst pass's time per step (`solve.min_ns`, `p50_ns`, `max_ns`) and
  `schedule.place` takes it. A measurement on the build host, not a WCET; no
  tunable build is needed.
- **A Pi 5 build from a local toolchain image** (`JAXILITY_TOOLCHAIN_IMAGE`,
  `jaxility.toolchain_image`). When a target's pinned compiler is not on
  `PATH` (Arm ships no macOS build of `aarch64-none-linux-gnu-gcc`), its
  version check and compiles run in the named local image, never pulled;
  `build_function` and `build_fixed_point` record the image's id
  (`toolchain-image:<compiler>`), and `bench_step` times such a Cortex-A
  build in that image (`runner_label` `container:<image>`), which is not the
  target.
- **The Pi 5's OCP controller built in one call from a local image**
  (`jaxility build --target pi5`, `jaxility.build`, `build_cross_deps`).
  With `JAXILITY_TOOLCHAIN_IMAGE` set and the compiler not on `PATH`,
  acados, blasfeo and hpipm are cross-built in the image from a copy of the
  acados source, which is only read, and the controller links there; the
  manifest records the image beside the dependency archives.
- **A Pi 5 OCP controller's HIL parity in its toolchain image**
  (`jaxility.hil.ContainerRunner`, `cross_build_controller_hil_binary`,
  `HILReport.where`). The controller's closed-loop HIL binary is built with
  the pinned compiler, linked against the cross-built shared object itself,
  and `run_hil` runs it in the local image's container (never pulled, no
  network); the report says where it ran: a container on the build host,
  not a Cortex-A76.
- **`jaxility hil --target pi5` off the board.** With no board named
  (`JAXILITY_HIL_SSH_HOST`) and the Pi 5's toolchain image named
  (`JAXILITY_TOOLCHAIN_IMAGE`), the command builds the controller for the Pi 5
  in the image and runs its step-locked parity in the image's container; the
  report's `where` says it is the container's, not a Cortex-A76's. With
  neither it exits 60, naming both.
- **A cross-built step stepped in its toolchain image**
  (`FunctionBuild.run_steps`, `jaxility.stepping.run_steps_in_image`). A Pi 5
  build whose compiler runs from `JAXILITY_TOOLCHAIN_IMAGE` steps its own
  bytes there over an input sequence, the state fed back, and returns the
  states and outputs as `HostFunction.run_steps` does, for parity off the board.

- **`jaxility hil cartpole --target host|pi5`** runs step-locked HIL parity
  and prints the `HILReport`; the host reference is a library call,
  `jaxility.hil.ocp_closed_loop_reference`.
- **MCP tools for build, verify, bench and HIL** (`jaxility mcp serve`,
  `jaxility.mcp.server.build`, `verify`, `bench`, `hil`). Each is the
  command line of its name, run in a process of its own: its JSON result,
  its exit code, and its reason when it refuses.
- **Live tuning over XCP on TCP** (`<server> --xcp-tcp <port>`,
  `jaxility.xcp.XcpMaster`, `jaxility.xcp.session`, `parameter_map`). A
  tunable build's step server is also an XCP slave on 127.0.0.1: connect,
  status, a parameter's upload and download by address, and one DAQ list
  sampled at each step, addressed by the build's A2L (each parameter a
  `CHARACTERISTIC` at its offset, each output, state element and input a
  `MEASUREMENT`); jaxility's master drives it, on the host or in the
  toolchain image's container. `TunableBuild.runner(xcp=True)`
  (`LocalRunner.xcp_a2l`) makes `run_with_plant` set and read the gains over
  XCP, and `ParameterChange.transport` says which channel carried a change.
- **XCP in the deployed loop, behind a build option**
  (`jaxility.tunable.deploy_tunable`, `TunableDeployment`,
  `build_runtime_archive(..., xcp=True)`, `plan_deploy_launcher(...,
  xcp=True)`, `jaxility.xcp.deployed_session`). Built with `xcp=True`, the
  runtime's deploy loop is also an XCP on TCP slave (`--xcp-tcp <port>`)
  over the controller's memory, answering between steps, so a gain changed
  while it runs reaches the next step; off by default. `deploy_tunable`
  builds a tunable build's controller for the deploy loop (inputs held).
- **Live tuning** (`jaxility.build_tunable`, `LocalRunner.set_parameter`,
  `SshRunner.set_parameter`). A controller's parameters live in one C struct,
  an A2L file describing it is written beside the manifest, and a change made
  while it runs is recorded in the run without moving the artifact hash.
- **A plant in its own process** (`jaxility.hil.run_with_plant`,
  `PlantProcess`, `JaxonomyPlant`, `Fault`). A controller's step server runs
  against a plant process over a pipe, with named signals, faults at stated
  times, and a `BenchRecord` whose `step_ns` holds each step's time.
- **A plant paced by the wall clock, every missed deadline recorded**
  (`jaxility.hil.RealTimePlant`, `RealTimeRecord`, `CosimRecord.realtime`).
  The plant's fixed-step integration is compiled once (jitted) in its own
  process and paced by the wall clock; `run_with_plant` against it records
  each tick's lateness, its step's time, the command it applied and every
  overrun and missed deadline, and the plant's outputs are its compiled
  step's under those commands. The clock starts once the step server has
  answered a first `ping` (`StepConnection.ping`,
  `RealTimeRecord.server_ready_ns`), so a slow server start is not counted as
  missed deadlines; `RealTimePlant(..., wall_period_s=)` paces the ticks
  slower than real time, each still one period of the plant
  (`RealTimeRecord.wall_period_s`), for a transport that cannot keep the
  controller's own rate.

### Lowering

- **A held output's first sample, as the simulation takes it**
  (`discrete_step`, `DiscreteStep.held_outputs`). A hold or another held block
  output whose first value the step's own context inferred is inferred again
  from the first sample's inputs, as a context made with its sources infers
  it, so a step's first output matches `simulate` when its first input is not
  zero (a one-rate step's state ends in a first-sample flag).
- **A loop solved implicitly as a step** (`lu`, `triangular_solve`,
  `custom_linear_solve[step]`; refusal rows `linear_solve[n x n]`,
  `linear_solve[ocp]`). In the step lane a linear solve of one unknown lowers,
  its LU the matrix and its triangular solve `b * (1 / a)` as XLA computes it,
  so a controller whose algebraic loop jaxonomy solves implicitly
  (`ImplicitLoopSolve`, Newton's method each sample) builds to C. A system of
  more unknowns is refused by name.
- **A loop with a static bound as a step** (`translate(..., max_iterations=)`,
  `discrete_step(..., max_iterations=)`, `build_function(..., max_iterations=)`,
  `CasadiFunction.flags`). In the step lane a `lax.while_loop` lowers when its
  iterations have a bound: proven from a counter in the loop tested against a
  constant, or given by the caller. It runs up to the bound, each iteration
  applied while its condition holds; a caller's bound reached with the condition
  still true is flagged (`loop_bound_reached`), never run past. A Newton solve
  inside a controller matches jaxonomy's simulation bit for bit over 1,200
  steps, as does its built C. A loop with no bound is refused, saying how to
  give one.
- **A jaxonomy chart as a step** (`discrete_step`, `translate(..., lane="step")`).
  A `StateMachine` with a sample time and its guards and actions traced
  (`accelerate_with_jax`) lowers as a switch on its state, each exit's guard
  tested in its order: the step lane takes a gather or `dynamic_slice` at a
  traced index (`gather[step]`), `argmax` and `argmin`, `jnp.any` and
  `jnp.all`, a `lax.scan` of fixed length (unrolled), values of rank 3 on the
  way, and a function's forward under its own derivative rule. A two-state and
  a four-state chart match jaxonomy's simulation, run op by op, bit for bit
  over 1,200 steps, as does their built C.
- **A relay on a sample** (`discrete_step`). jaxonomy's `Relay`, and any block
  whose zero-crossing guards read only what the samples hold (fed by a
  `ZeroOrderHold`), lowers: its crossings are tested across each sample's
  update, as jaxonomy's own handler does, and its mode is carried in the step's
  state. It matches the simulation bit for bit, as does its C. One whose guard
  reads the time or the step's input directly is refused, naming which.
- **A controller's branches in the step lane** (`translate(..., lane="step")`,
  `discrete_step`, `build_function`). `jnp.where`, `lax.cond` and `select_n` on
  a traced predicate, and the comparisons and Booleans that make it, lower to
  CasADi's `if_else` in a step function built as plain C, so a Switch
  controller, a relay and a mode logic lower; each matches jaxonomy's simulation,
  run op by op, bit for bit over 1,200 steps, as does its built C. The OCP lane
  still refuses them (acados needs smooth dynamics). `lax.clamp` and a cast to a
  narrower integer (JAX's wrap) lower too.
- **A multi-rate controller as one step** (`discrete_step`, `SampleClock`,
  `DiscreteStep.clock`). A jaxonomy diagram with blocks at several rates
  lowers as one step at the fastest rate, a tick count in its state deciding
  each slower rate's sample hits; a rate crossing without a `ZeroOrderHold` or
  `UnitDelay` at the slower rate is refused with both blocks named
  (`jaxonomy[rate-crossing]`), and a rate that is no whole multiple of the
  fastest is too (`jaxonomy[rate-ratio]`). It matches jaxonomy's simulation,
  run op by op, bit for bit over 1,200 steps, as does its built C.
- **The time from the tick count** (`discrete_step`). An update or output that
  reads the time gets `t = k * dt` from the count, and an event that starts
  after `t = 0` (jaxonomy's `UnitDelay`) waits for its start count, where both
  were refused.
- **Fixed point** (`jaxility.lowering.to_fixed_point`). A controller (a JAX
  step or a `discrete_step`) gets a Q format per signal for a 16- or 32-bit
  word from stated or recorded ranges, integer-only C, a bit-accurate Python
  model, and an error bound against the float controller, per step and over a
  run (`error_bound_over`); `manifest_entries()` records the formats.
- **A word length per signal** (`to_fixed_point(..., word_lengths=...)`).
  Inputs and outputs take 16 or 32 bits by name (a fed-back state's width
  follows its input), intermediates take the widest word they read, and the C,
  the model, the bounds and the manifest follow each signal's format; so an
  integrator state can be 32 bits and the rest 16.
- **Word lengths proposed for a stated precision**
  (`jaxility.lowering.propose_word_lengths`, `WordLengthProposal`). Given a
  tolerance per output and a run length, it chooses 16 or 32 bits per input
  and output so the run bound certifies each tolerance; `build_fixed_point`
  takes the proposal and records the bounds (`fixed-point-bound:<output>`).
- **Fixed point takes a controller with no state** (`to_fixed_point`,
  `propose_word_lengths`, `build_fixed_point`). The zero-size state
  `discrete_step` gives a stateless law (an LQR with a limit) needs no range
  (its `in_ranges` entry may be `None`) and has no format in the manifest;
  conversion no longer fails inside numpy on it.
- **Checks on the generated C** (`jaxility.lowering.check_generated_c`).
  Runs the checkers the host has (`clang --analyze`, GCC `-fanalyzer`, strict
  warnings; `cppcheck` / `clang-tidy` if installed, else reported skipped),
  records each finding with the checker's name and version
  (`manifest_entries()`), and `assert_clean()` fails on an unjustified one.
  `build_function(..., static_check=...)` runs them before compiling and
  writes the results into the manifest; `jaxility.build_fixed_point` builds a
  fixed-point controller and records its formats.
- **Stateless event blocks in `discrete_step`.** A block with zero-crossing
  events but no state or mode (jaxonomy's `DeadZone`) is taken; one with
  state or a mode is refused by its name path. `UnsupportedOp.block` names
  the diagram block an unsupported operation comes from.

- **NaN guards clean under float warnings.** The C that `max` / `min` and
  a float-to-integer cast lower to builds with `-Wfloat-conversion` and
  `-Wdouble-promotion` as errors: NaN is detected by comparisons, with no
  double used as a Boolean and no `float` `INFINITY`.
- **A jaxonomy plant as an OCP's dynamics, refusals naming their blocks**
  (`jaxility.lowering.continuous_dynamics`, `ContinuousDynamics`). A model or
  a diagram with continuous state becomes the `f(x, u)` a template takes,
  with its initial state and each state's block name; when `translate`
  refuses it, each `UnsupportedOp.block` names the block the operation comes
  from. Discrete state, a reset or a mode, and a clock in the plant are
  refused by name.
- **Products lower, so a plant drawn with `Product` blocks takes an OCP
  template.** `reduce_prod` (`jnp.prod`, jaxonomy's `Product`) over a static
  number of terms is a chain of multiplications, for every target family:
  bit-exact with JAX over one axis of up to 32 terms, within rounding beyond.
  A product over a number of terms known only at run time is still refused.
- **Sums, maxima, padding and constant gathers lower.** `reduce_sum`,
  `reduce_max` and `reduce_min` over a static number of terms (`jnp.sum`,
  `jnp.max`, `jnp.min`; jaxonomy's `SumOfElements` and `MinMax`), `iota`,
  static `pad` (`jnp.pad`, `jnp.diag`), `gather` at constant indices
  (`jnp.take`, `x[index_array]`, a `Product` with a divisor) and `copy` (the
  `Slice` block), so jaxonomy's quadcopter model lowers. A gather at a
  traced index is refused under `dynamic_slice[traced]`.
- **Constant comparisons fold.** A comparison (`lt`, `le`, `gt`, `ge`,
  `eq`, `ne`) whose operands are known at trace time folds to its result,
  with the `select_n` it feeds, so an index held as an array lowers to a
  static slice. A comparison of a traced value is still named, as is the
  `jnp.where` on it.
- **Saturation lowers.** `max` / `min` (`jnp.maximum`, `jnp.minimum`,
  `jnp.clip`) and `jnp.abs` translate to CasADi `fmax` / `fmin` / `fabs`,
  so a controller's limits are in the generated C. NaN, signed zeros and
  the derivative at a tie match JAX.
- **More element-wise ops.** `jnp.tanh`, `sinh`, `cosh`, `arcsin`,
  `arccos`, `arctan`, `arctan2`, `arcsinh`, `arccosh`, `log1p`, `expm1`,
  `square` and `jax.nn.sigmoid` lower, each within `1e-15` of JAX; so do
  `jnp.split` and a `lax.cond` / `lax.switch` with a constant index.
- **Coverage rows for every real target** (`COVERAGE_TABLE`,
  `jaxility coverage --target cortex-m4`, `UnsupportedOp.row`). Each family of
  a non-mock target profile has a supported row per primitive the translator
  lowers and a refused row per kind of refusal, generated from the
  translator's handlers so the table follows the lowering; each operation
  `find_unsupported` names carries the row it falls under
  (`coverage.REFUSAL_ROWS`, now with `lax.scan`, `compare[traced]`,
  `primitive[no handler]` and `operands[unsupported]` for every family).
- **Every unsupported op in one error.** `CoverageError.unsupported` lists
  each operation `translate` cannot lower as an `UnsupportedOp`, with its
  source line; `jaxility.lowering.find_unsupported` returns the same list
  without building.
- **jaxonomy controllers as step functions.**
  `jaxility.lowering.discrete_step` turns a jaxonomy discrete block or a
  one-rate discrete diagram into `step(state, *inputs, *params)` for
  `translate`, matching a jaxonomy simulation sample for sample.

### Equivalence

- **A Cortex-A build's cross-compiled C judged in its toolchain image**
  (`validate_translation(..., cross_deps=)`, `jaxility.testing.cross_sweep`,
  `StageResult.where` / `sweep`). With `JAXILITY_TOOLCHAIN_IMAGE` named, the
  `c_cross_compile_target` stage solves the sweep with the build's own
  cross-compiled shared object in that image's container and compares each
  step with the source by the target family's rows, said to be the
  container's, not the target's; `jaxility build` writes it for a Pi 5
  build. Report schema v2 when the stage runs; a report without it is v1 and
  keeps its hash.
- **A wrong model fails the compiled stage** (`validate_translation`,
  `report.sweep`, `initial_states=`, new `acados-c-host` × `float64` rows).
  The compiled acados C is compared step by step with one step of the source
  from the same state, integrated as acados integrates, by rows set from what
  the compiled C achieves plus the solve's equality residual, over a sweep of
  initial states each solved to convergence. A source with a 25 % stiffness
  error now fails every stage; every shipped template still passes. Report
  schema v1 (`sweep`, `not_covered_why`).
- **Tolerances per signal** (`compare(..., tolerances=...)`, `run_hil`). A
  caller states the bound for a signal the table does not name (`"speed"`,
  `"voltage"`); every target profile's family has rows, the unmeasured ones
  mirroring `cortex-a76` and saying so.
- **Translation-validation report.** `jaxility.testing.validate_translation`
  checks a host build against its JAX source stage by stage (CasADi
  translation, compiled acados C) and returns a
  `TranslationValidationReport`: compared inputs, per-quantity max errors
  against the tolerance rows, toolchain versions, and the source-model,
  attestation, manifest and artifact hashes. New `jax-casadi` × `float64`
  tolerance rows.
- **The compiled stage is judged on a converged solve**
  (`validate_translation(..., max_iterations=)`, `report.solve`,
  `SolveRecord`). The acados solve is iterated until its residuals are
  within the solver's own tolerances, and the report states the iterations
  and residuals, so a nonlinear plant's `lqr` build is no longer judged on
  one real-time iteration from a zero guess. A solve that does not converge
  leaves that stage unjudged, with its residuals, and the report not
  passed.

### Attestation & provenance

- **Canonical bytes, specified.** `docs/canonical_bytes.md` writes down
  the byte form under every content hash — NFC-normalised strings,
  object keys sorted by code point, floats as shortest round-trip
  strings, bytes as `{"$b16": hex}`, numpy arrays as `{"$nd": ...}`
  (inlined up to 64 finite elements, else a digest of their
  little-endian bytes), NaN/Infinity rejected, `repr()` never hashed —
  with 48 shared test vectors in `test/unit/canonical_hash_vectors.json`
  that any implementation can run verbatim. `canonical_dumps` now
  enforces the NFC, key and array rules and rejects non-string keys and
  lone surrogates; `canonical_handle` returns a `blake3:<hex>` handle
  (`blake2b-256` available as a fallback). Hashes of existing manifests
  and target profiles are unchanged.

### Changed

- **A selected float keeps its sign** (`select_n[step]`, `cond[step]`, the
  sample-hit forms). A branch that selects `-0.0` gives `-0.0`, where CasADi's
  `if_else` gave `+0.0`: the select puts the selected side's sign back with
  `copysign`. A step with a branch on a float builds to different C.
- **A one-rate step carries the block outputs it reads** (`DiscreteStep.held_outputs`).
  Where the next sample reads a block's held output before rewriting it (a hold
  read by the block after it), the step's state now holds the context's held
  outputs with its discrete state, as the simulation does; it read the first
  context's at every sample. A step whose blocks rewrite their outputs first
  is unchanged.
- **A word length that breaks the tolerance is given up at once**
  (`propose_word_lengths`). Each step's bound is the running maximum, so a
  trial that breaks a tolerance at a step is not bounded over the rest of the
  run; the proposal, its bounds and its refusals are the same. A PI's
  proposal over 3000 steps: 24.5 s to 12.7 s.
- **A justification names a finding** (`check_generated_c`,
  `build_function(..., justifications=...)`, `StaticFinding.location`). A key
  `"<rule>:<file>:<line>"` justifies the finding at that line whichever
  compiler reports it, so each finding can carry its own sentence; the
  checker's own key and the rule-wide forms are unchanged.
- **A Cortex-A OCP controller links, the same from any directory**
  (`cross_build_for_target`, `link_args_for_prefix`). The include roots take
  blasfeo's and hpipm's own `include/` (hpipm includes `<blasfeo_target.h>`
  bare), acados' example `main_*.c` programs stay out of the shared object,
  as for bare metal, and the generated sources' directory is mapped out of
  the bytes (`-ffile-prefix-map`), so acados' asserts do not carry it.
- **The acados source is only read, on either route** (`build_cross_deps`,
  `execute_dep_build`). With the cross compiler on `PATH`, the dependency
  build configures a copy of the acados source under its build directory, as
  the image route does, so a source tree that is the host's own acados
  install keeps its `lib/link_libs.json` and blasfeo's target header.
- **A value's error is capped by its format** (`error_bound_over`,
  `propose_word_lengths`). A fixed-point value stays inside its format, so
  its error is at most the format's reach from its range: a back-calculation
  PI whose anti-windup term is recorded at zero is bounded by a fixed amount
  a step, not a fixed factor, and its bounds and proposals are tighter.
- **A linear state's error is carried by its own loop** (`error_bound_over`,
  `propose_word_lengths`). Where every operation from a fed-back state to
  its next value is linear in it, the run bound carries the state's error
  by the loop's own map across steps and takes the tighter of that and the
  element-by-element bound: a damped rotation (spectral radius 0.99) is
  bounded at 2.1e-6 over 3,000 steps at 32 bits, not 53.7, and certifies at
  16 bits. Bounds and proposals of such controllers are tighter; a loop
  through a limit, as the back-calculation PI's, is unchanged.
- **A limit on a state's way back is carried across steps**
  (`error_bound_over`, `propose_word_lengths`). A `clip`, `min`, `max` or
  `abs` scales its error by a factor of at most one, so the loop's map lies
  between its vertices'; when one quadratic norm contracts at all of them the
  state is bounded in that norm across steps. A resonant controller with
  back-calculation anti-windup is bounded at 0.0135 at 16 bits, not 1.56; the
  back-calculation PI, an integrator inside its limit, is unchanged.
- **A refused tolerance names the run that holds**
  (`propose_word_lengths`, `jaxility.errors.FixedPointBoundError`). When no
  word lengths meet a tolerance over `n_steps`, the refusal gives each
  output's bound over that run at 32 bits (`bounds`) and the longest run the
  tolerances hold over (`certified_steps`), and suggests both as numbers. It
  is a `CoverageError` with the same `op`, as before.
- **A plant's refused blocks are rows** (`continuous_dynamics`). A refusal
  for discrete state, a reset or a mode carries one `UnsupportedOp` per
  block in `CoverageError.unsupported`, its `block` the name path, as
  `translate`'s refusals do; it carried none before.
- **A sampled block in a plant is refused** (`continuous_dynamics`). A
  block with a periodic update and no state of its own (jaxonomy's
  `ZeroOrderHold`) is named under `jaxonomy[discrete-state]`; `f(x, u)`
  passed its input straight through before, with no hold.
- **A jitted function with its own constants translates.** `translate` and
  `find_unsupported` bind the constants a `jit` body closes over (jaxonomy's
  quadcopter has one); they raised a bare `KeyError` before.
- **A host library's bytes no longer depend on its build directory**
  (`jaxility.build_function`, `build_fixed_point`). On macOS the library's
  install name is `@rpath/lib<name>.dylib` (on Linux its `SONAME` is
  `lib<name>.so`) instead of the absolute path it was written to, so the same
  inputs built in two directories give the same bytes and the same manifest.
  Artifact hashes of earlier macOS host builds change; loading the library by
  its path is unaffected, and a program linked against it needs an rpath to
  its directory.
- **Equivalence suggestions report the measurement.** A failed quantity's
  `suggestion` gives the first violating step, the largest error, how many
  steps exceed the bound and whether the error grows; it no longer guesses a
  cause from the quantity's name.
- **OCP builders check acados first.** `build_for_target` and
  `cross_build_for_target` raise `ToolchainError` before code generation when
  acados is not usable; the manifest's `acados-library` comes from the tree
  the build loads.
- **Runners refuse a trace run with parameter changes scheduled**
  (`LocalRunner.run`, `SshRunner.run`): a trace has no parameter channel.
- **Smaller changes.** `Tolerance.grade` and `rationale` default to
  `"approximate"` and `"stated by the caller"`; `jaxility coverage --target`
  takes a target name as well as a family.
- **Casts follow JAX.** A float-to-integer cast truncates, saturates and
  maps NaN to 0 instead of passing the value through; a narrowing float
  cast, a narrowing integer cast and integer `div` raise `CoverageError`.
- **Shapes follow JAX.** `reshape` is row-major (rank-2 reshapes were
  column-major); a squeezed row and a size-1 broadcast keep their JAX
  shape; a handler result with the wrong shape, or a handler that fails,
  raises `CoverageError` rather than a bare `ValueError` / `RuntimeError`.
- **Bare-metal cross-compiles per source.** For Cortex-M / Ethos-U
  targets `plan_cross_compile` compiles each source to its own object
  (`CrossCompilePlan.compile_steps`) and partial-links them into the one
  `.o`, leaving out acados' hosted `main_*.c`. `cross_build_for_target`
  refuses these targets with a `TargetError` before code generation.

### Packaging & CI

- **Jaxonomy is a direct dependency** (`jaxonomy>=3.6,<4`), and `jaxterity`
  floors at `>=1.3`. Jaxility imports jaxonomy itself, and the diagrams the
  step lane lowers (implicit loop solves, multi-output chart actions) need 3.6.
- **Python 3.11 or newer**, the floor of the Jaxterity releases Jaxility
  depends on.

---

## [1.1.0] - 2026-07-22

The generator release: rigid-body dynamics compiled from a robot description
instead of hand-written per topology, and the zoo's first branched robot.

### Dynamics generator — URDF/MJCF → CasADi

- **`generate_dynamics(path)`.** Forward dynamics for any fixed-base
  URDF/MJCF as a `CasadiFunction`, with two backends behind `backend="auto"`:
  `pinocchio-casadi` (native Pinocchio CasADi bindings, when importable) and
  `jaxility-aba` (pip-only: Jaxility emits a CasADi Articulated Body Algorithm
  over Pinocchio's parsed parent-index tree — general trees, multi-child
  branches, revolute + prismatic joints). Gravity, joint armature, and joint
  damping carry across; floating-base descriptions (`nq != nv`) are rejected
  loudly. Verified against numeric `pin.aba` to ~3e-16 on serial and branched
  robots; generated SO-100 dynamics match the MJX reference to ~3e-9. New
  `[rbd]` extra installs the parser wheel (`pin`).
- **MuJoCo tree source.** `generate_dynamics(..., tree_source="mujoco")`
  builds the tree from a compiled MuJoCo model instead of Pinocchio's MJCF
  parser: reads `dof_armature`/`dof_damping` directly (the MJCF parser zeroes
  armature — dominant on light distal joints) and folds fixed appendage bodies
  into their moving ancestor.
- **Op-level audit trail.** Generated graphs populate the manifest's
  `primitives_used` with the CasADi ops actually emitted (`casadi:sin`,
  `casadi:mul`, …), so a graph that never came from a jaxpr still carries an
  audit trail. Pinocchio's version is recorded in `toolchain_versions` as
  generated-dynamics provenance; `build_for_target` gained an
  `extra_toolchain_versions` merge parameter.
- **`jaxility build-urdf <path>`.** One command from a robot description to an
  attested artifact: `generate_dynamics` → joint-space regulation OCP →
  `build_for_target`. The manifest's source handle is the BLAKE3 hash of the
  description bytes.

### Robot zoo — three new robots end-to-end

- **Unitree G1 (`unitree_g1`) — the first branched robot.** Fixed-base,
  29-DoF, all-hinge humanoid; dynamics come from
  `generate_dynamics(tree_source="mujoco")` with zero hand-written dynamics
  code, validated against the unconstrained rigid-body reference to ~1.7e-7.
  Builds a 58-state / 29-input WBC joint-space regulation OCP end-to-end.
  `ZooDeploymentConfig` gained a `casadi_dynamics_factory` hook so
  `jaxility build` honors generator-sourced dynamics ahead of the
  JAX-translate path.
- **Crazyflie (`crazyflie`).** Closed-form Newton–Euler quadrotor dynamics
  (13-state floating base, thrust/moment inputs) sourced from the calibrated
  Robot; matches the MJX reference to ~1e-13. Ships a hover tracking-MPC
  template (quaternion penalized in the tangent sense).
- **SO-100 (`so100`).** The zoo's first manipulator: Featherstone Articulated
  Body Algorithm dynamics from the calibrated spatial tree — no `M(q)⁻¹`
  solve, so it stays inside the lowerable subset. Manipulator-grade fidelity
  (~1e-5 relative vs MJX; a representational floor of independent-recursion
  vs MuJoCo's CRB, not a bug). Ships a WBC joint-space regulation template.
- Zoo status: **4 of 5 entries build real artifacts** (cartpole, crazyflie,
  so100, unitree_g1); `berkeley_humanoid_lite` remains a stub.

### Lowering completeness

- `broadcast_in_dim`: rank-1→2 row/column broadcasts and scalar→vector
  materialization into matmul.
- `dot_general`: numpy-constant operands and 1D·1D inner products (`aᵀ@b`).
- Implicit broadcasting in `add`/`sub`/`mul`/`div` (outer-product shapes).

### Targets — aarch64-linux family broadened

- `cortex-a55`, `cortex-a78`, `cortex-a710`, `neoverse-n1`, and
  `qualcomm-iq10` now cross-compile end-to-end alongside `cortex-a76`
  (per-family `-mcpu` cflags), with plan-level tests everywhere and real-ELF
  compile tests where the toolchain is present.

### Attestation & provenance

- **Toolchain integrity is enforced in the build path.**
  `cross_build_for_target` verifies the cross-toolchain binary against a real
  SHA-256 pin (hard-fail on mismatch) or records
  `toolchain-integrity:<binary> = "unverified"` in the manifest — loud, never
  silent.
- **Byte-deterministic dependency archives.** Each cross-built `.a` is
  normalized with `objcopy --enable-deterministic-archives` before hashing, so
  identical inputs yield byte-identical archives and stable
  `dep-archive:<name>` manifest hashes.

### Packaging & CI

- `import jaxility.policy` no longer requires `onnx`: the import is lazy and
  export fails at call time with a structured `ToolchainError` unless the
  `[policy]` extra is installed.
- The `jaxterity` dependency now floors at `>=1.1` — the first Jaxterity
  wheel that ships its package data (the 1.0.x wheels contained only
  `.py` files, so every zoo robot failed to load from a PyPI install) — and
  `pip install jaxility` resolves a working stack.
- CI gate (lint + types + tests) green on Python 3.10 / 3.11 / 3.12.

---

## [1.0.0] - 2026-07-11

The initial public release, grouped by theme.

### Lowering — JAX → CasADi → acados

- **JAX → CasADi translator.** Walks `jax.make_jaxpr` and dispatches each
  primitive to a CasADi handler over a **smooth-op subset**: arithmetic, smooth
  elementwise (`sin`/`cos`/`tan`/`exp`/`log`/`sqrt`), shape ops,
  `dot_general`/`matmul`, `slice[static]`, `dynamic_slice[static]`, and
  `jnp.where[static]` (folds via `select_n`-with-literal). `jit`/`pjit` recurse
  transparently. `cond`/`while_loop`/`scan`/`dynamic_slice[traced]`/traced
  `select_n` are rejected with a structured `CoverageError` (invariant 7 — no
  silent mis-lowering). Pendulum, cartpole, and planar-quadrotor all translate
  bit-exact-modulo-ULP.
- **CasADi → acados OCP builder.** `OcpTemplateSpec` (Pydantic v2: horizon,
  time, costs, references, optional box bounds, solver options).
  `build_ocp(dynamics, spec) -> AcadosOcp` assembles a `LINEAR_LS` OCP from the
  translator's preserved `sx_inputs`/`sx_outputs` (so acados compiles the
  explicit ODE function without "free variable" errors). Cartpole LQR solves to
  status 0 end-to-end.
- **Host build path.** `HOST_DARWIN` / `HOST_LINUX` `Target` profiles +
  `current_host_target()`. `build_for_target(...) -> BuildBundle` runs acados'
  generate + compile, locates the `.dylib`/`.so`, and packages it into a
  content-addressed `Artifact` with a chain-linked `Manifest`. CLI:
  `jaxility build <zoo_name> [--target host]` with structured JSON exit errors.
- **Host equivalence.** Cartpole LQR and Cartpole TrackingMPC pass the
  equivalence check between the acados-solved trajectory and a JAX RK4 forward
  integration, under engineering-tight bounds documented in
  `test/EQUIVALENCE.md`.

### Control & MPC templates

- **LQR** (`jaxility.templates.lqr`) — derives `nx`/`nu` from the translated
  dynamics, fills sensible defaults (`Q_terminal = 10 × Q`), threads box bounds
  and solver options.
- **TrackingMPC** — thin layer over `lqr` for the time-varying-reference
  pattern; `set_reference_trajectory(solver, traj)` pushes per-stage `yref`.
- **WBC** — `WBCTask` (Pydantic v2) + `wbc(dynamics, tasks, ...)` weighted-
  combination factory. Ships a **weighted** (not strictly hierarchical)
  formulation; the null-space-projection variant is a later enhancement.
  Upstream gap flagged: Jaxterity has no Task DSL yet, so `WBCTask` is the
  Jaxility-side placeholder.
- **Centroidal MPC** — `centroidal_mpc` over `lqr` with centroidal-state /
  wrench naming. Single-contact, 6-state simplification; multi-contact +
  angular-momentum bookkeeping is a later enhancement.

### Learned-policy deployment lane

- **JAX policy → ONNX export** (`jaxility.policy.export_policy_to_onnx`). Walks
  the policy jaxpr and emits a self-contained ONNX `ModelProto` over the
  **smooth-MLP subset**: dense (`dot_general` → `MatMul`), bias (`add`), smooth
  activations (`tanh`, `logistic`, `relu`). Coverage-gated via
  `SUPPORTED_PRIMITIVES`; anything else raises a structured `CoverageError`.
  `PolicyOnnxModel` carries the ONNX bytes + provenance. Bit-exact vs ONNX
  Runtime on flax MLPs. New `[policy]` extra (onnx / onnxruntime / flax).
  CNN/RNN handlers are the next increment; transformers deferred to v0.2.
- **ONNX → LiteRT / ExecuTorch.** `jaxility.policy.litert` orchestrates
  ONNX → LiteRT (`.tflite`) via `onnx2tf` (the priority on-device path);
  `litert_parity` checks it against ONNX Runtime — a flax MLP → ONNX → LiteRT
  matches ONNX to **~7e-8** (float32 ULP). `jaxility.policy.executorch` is the
  parallel ONNX → torch → ExecuTorch (`.pte`) path with the same interface. Both
  converters are **orchestrated, not vendored** — behind the `[litert]` /
  `[executorch]` extras; absent the extra, export raises a structured
  `ToolchainError`.
- **Quantization recipes** (`jaxility.policy.quantize`). Post-training
  quantization through `onnx2tf`: `float16`, `dynamic_int8` (int8 per-channel
  weights + float activations), and `static_int8` (full-integer, needs a
  `representative_data` calibration batch). Each recipe has a documented
  degradation budget (`QUANT_TOLERANCE`) checked by `quantization_parity`.
  Verified in `[litert]` on a smooth MLP: **float16 ≈ 3.4e-4, dynamic_int8 ≈
  7.6e-3** vs float32. `static_int8` fails loudly if the converter produces no
  integer model (no silent float fallback).
- **Dual-path runtime composition** (`jaxility.compose`). The declarative
  contract binding the high-rate acados MPC and the lower-rate learned policy.
  `CompositionPlan` carries the two periods, the `ArbitrationMode` (`residual` /
  `policy_primary`), the named `SafetyEnvelope` (state + actuator boxes,
  invariant 8), and the fallback policy. `arbitrate(...)` is the reference
  one-step decision the on-target C runtime mirrors: it falls back to the
  constraint-respecting MPC control on a policy timeout or a state-envelope
  breach, and **always clamps the final command into the envelope** — no path
  lets the learned policy drive the actuator outside it. Kept tooling-agnostic.
- **Dual-path Cartpole demo on real silicon.**
  `jaxility.compose.codegen.generate_dual_path_hil_source` emits a C binary that
  closes the loop with acados MPC + an **embedded MLP policy**
  (`MLPPolicy.from_flax`, the forward pass codegen'd to C) combined by the
  arbiter. The **dual-path composition runs on a real Raspberry Pi 5 /
  Cortex-A76** and matches the host reference to ~ULP, and the **fallback is
  exercised in HIL** (forcing the policy timeout drops the command to the
  clamped MPC; the policy genuinely changes the command otherwise).
- **Dual-path real-time cost benchmark.**
  `jaxility.compose.generate_dual_path_bench_source` times the *composed*
  control cycle (acados solve + embedded MLP + arbiter + clamp). On the Pi 5
  (2.4 GHz, n=5000): dual-path mean **97.9 µs** / p99 129 µs vs single-path
  99.7 / 135 — the learned-path + arbiter overhead is within run-to-run noise,
  so the composed loop meets 1 kHz with the same ~4.6× margin as single-path.
- **Dual-path attestation.** `jaxility.compose.attest_dual_path` →
  `DualPathAttestation` binds the acados controller's `Manifest` hash, the
  policy artifact's BLAKE3, and the `CompositionPlan` hash into one verifiable
  `content_hash`, covering **both** deployed artifacts plus the safety surface.
  Any of the three changing (recalibrate / retrain / re-envelope) moves the
  attestation.

### Embedded targets & on-device runtime

- **Raspberry Pi 5 / Cortex-A76 `Target` profile** — the first real target.
- **Cross-compilation with a pinned toolchain.** The **Arm GNU 15.2.Rel1**
  toolchain is pinned for the aarch64 lane. `jaxility.builder_deps` cross-builds
  the acados / blasfeo / hpipm static archives **from source** (ADR-018) via
  `cmake/toolchains/aarch64-none-linux-gnu.cmake` (`-DBUILD_SHARED_LIBS=OFF`,
  `-DBLASFEO_TARGET=ARMV8A_ARM_CORTEX_A76`); `cross_build_for_target(...,
  deps=...)` links the controller against them and records each archive's
  BLAKE3 hash in the manifest (`dep-archive:<name>`). `docker/cross-aarch64.Dockerfile`
  + `scripts/cross_build_attested_pi5.sh` give a reproducible cross-build. The
  cross-compiled artifact records `aarch64-none-linux-gnu-gcc 15.2.1` + the dep
  hashes and verifies; on the Pi it passes the same HIL parity (~1e-15) and
  benchmarks **faster + tighter** than the native build (mean 87 µs / max 121 µs
  vs 98 / 265). glibc is a measured non-issue (artifact references only
  `GLIBC ≤ 2.34` ≤ the Pi's 2.36). Prebuilt binary archives are **never**
  vendored.
- **On-target C runtime** (`runtime-c/`). A byte-deterministic `.a` archive
  built per family. `rt_posix.c` provides PREEMPT_RT control-thread placement
  (`jx_rt_pin_to_core` / `jx_rt_set_realtime_priority` / `jx_rt_configure`;
  Cortex-A / Linux only — `JX_RT_ERR_UNSUPPORTED` elsewhere, `EPERM` surfaced as
  `JX_RT_ERR_PRIVILEGE`). `deploy_posix.c` (`jx_deploy_run`) is the on-target
  glue: it `dlopen()`s the cross-compiled controller `.so`, resolves the
  three-symbol controller ABI (`jx_controller_init` / `_step` / `_period_ns`),
  threads the bump arena into init, places the thread for RT, and drives the
  step from the cycle scheduler. Distinct negative `JX_DEPLOY_ERR_*` codes for
  each setup failure.

### Hardware-in-the-loop & benchmarking

- **HIL harness** (`jaxility.hil`). A deployed artifact runs on the target and
  emits a per-cycle JSON-Lines trace; the harness parses it and compares against
  the host reference under the documented `(target_family, dtype, quantity)`
  tolerances, so HIL parity routes through the same equivalence surface as every
  other check (invariant 6). `run_hil(...) -> HILReport`; `TargetRunner` with
  `LocalRunner` (subprocess) and `SshRunner` (runs a binary on a tethered
  target; `deploy_binary` ships a cross-built artifact over); `StateSchema` /
  `parse_trace` / `CARTPOLE_SCHEMA` are the self-describing trace contract,
  where every malformed / misaligned / miscounted trace is a loud `HILError`.
- **acados controller HIL binary** (`jaxility.hil.controller`). Generates and
  builds a closed-loop binary around the real acados controller (OCP control +
  an acados ERK *sim* over the same CasADi-from-JAX dynamics), emitting the
  trace each cycle. `CARTPOLE_LQR_SCHEMA` is the nx=4 trace schema. Measured
  host-vs-host divergence ~1e-14.
- **Runs on real Cortex-A76 silicon.** `build_controller_on_target` ships the
  host-generated acados C to a tethered Pi 5 and builds it natively;
  `test/hil/test_on_pi_controller.py` asserts step-locked parity against the
  host reference — measured **~1e-15 (ULP)**, cross-architecture (macOS-arm64
  host ↔ Pi-aarch64).
- **Benchmark harness** (`jaxility.bench`). `BenchRecord` / `SolveTiming`
  structured per-cycle stats (min/mean/p50/p99/σ, jitter, peak RSS,
  `meets_1khz`), tied to the source manifest hash. `generate_controller_bench_source`
  times the bare `acados_solve` with `CLOCK_MONOTONIC` after warm-up; CLI
  `jaxility bench cartpole --target {host,pi5}`. Measured on the Pi 5
  (performance governor, 2.4 GHz, n=5000): **mean 98 µs, p50 96 µs, p99 134 µs,
  max 265 µs, σ 7.4 µs, RSS 5.9 MiB — meets 1 kHz with ~3.8× worst-case
  margin.** Energy is not measured (no on-board sensor; out of scope).

### Cartpole end-to-end & robot-rooted dynamics

- **Cartpole closed-form dynamics fitted from the Robot.** `jaxility/zoo/cartpole`'s
  `_dynamics_factory` no longer hand-hardcodes `(g, mc, mp, L)` — it reads them
  from the upstream Jaxterity Robot via `jaxterity.zoo.cartpole.reduced_params(robot)`,
  so calibrating a mass or length propagates into the lowered binary: the
  attestation handle and the deployed closed-form dynamics move together
  ("one model, one truth", at the parameter level). ADR-016 stands — the
  deployed plant is the closed-form, not MJX. Byte-identical for the
  uncalibrated zoo robot.
- **`examples/cartpole_end_to_end.py`** — the integrated launch pipeline:
  calibrated Jaxterity Robot → export → acados LQR controller → host build →
  closed-loop HIL parity → solve-time bench → attestation manifest. The
  controller is built **from the robot**, so recalibrating the pole moves the
  compiled artifact (nominal vs 2× mass → the artifact hash and source handle
  both change). When `JAXILITY_HIL_SSH_HOST` names a tethered Pi 5, the script
  also ships the controller to the board, compiles it natively, and verifies
  **on-Pi HIL parity + a 1 kHz bench** (solve mean ~103 µs / max ~175 µs).

### Foundation — attestation, manifest, coverage

- **Equivalence-check protocol + tolerance policy.** `jaxility.testing.compare(...)`
  returns an `EquivalenceReport` with per-quantity divergence and a structured
  suggestion on failure. `TOLERANCE_TABLE` + `test/EQUIVALENCE.md` are the
  contract; tests cross-check the two stay in sync. A violation requires both
  the abs and rel bounds to be exceeded at the same step.
- **`Target` abstraction** (ADR-003). Frozen Pydantic v2 model (`name`,
  `family`, `schema_version`, `toolchain`, `vector_extensions`, `npu`, `memory`,
  `realtime`, `vendor_sdk_paths`, `quirks`); `.hash` is BLAKE3 over the
  canonical-JSON encoding. Ships `MOCK_CORTEX_A` / `MOCK_CORTEX_M` and bundles
  `jaxility.manifest.canonical_dumps`.
- **Manifest schema v0 + signing + verify** (ADR-005, ADR-008). `Manifest` with
  the eight chain fields; `HexBytes` annotated type for bytes-as-hex JSON
  round-trips; `Signer` Protocol with the OSS `HashChainSigner` (unsigned hash
  chain); `verify_manifest` returns a `ChainReport` with an optional
  out-of-band `expected_content_hash` for tamper detection. CLI `jaxility verify
  <manifest> [--expected-hash <hex>]`, exit codes 0 / 2 / 40. The build
  timestamp is factored *out* of the hashed payload, so identical builds at
  different times stay byte-identical (invariant 5).
- **Coverage declaration + `CoverageError`.** The `(op, dtype, target_family) →
  CoverageEntry` table the lowering gates every op against; `assert_supported`
  raises a structured `CoverageError` on unsupported combinations and unknown
  keys. CLI `jaxility coverage [--target <family>]` emits the matrix as
  Markdown. Seeds the `JaxilityError` hierarchy.
- **`Artifact` + write-once content-addressed cache.** Frozen Pydantic v2
  (`payload`, `content_hash` verified against `blake3(payload)` at construction,
  `source_manifest_hash`, `target_profile_hash`, `build_log`). `BuildLogEntry`
  uses a relative `offset_us`, not wall-clock (invariant 5). `ArtifactCache` is
  a write-once store at `~/.cache/jaxility/artifacts/<hash>/`;
  `JAXILITY_CACHE_ROOT` relocates the root.
- **End-to-end mock lowering pipeline.** `jaxility.testing.mock_lower(...)`
  composes the contracts into a Python-only build producing a `MockArtifactBundle`
  (`Artifact` + `Manifest` + `.simulate()`). `Source` Protocol + `MockSource`
  form the duck-typed interface. Confirms invariant 5 end-to-end: same source +
  target + dtype + n_steps → byte-identical artifact regardless of build
  timestamp.
- **Jaxterity attestation-chain integration** (invariant 2). `JaxteritySource`
  wraps a real `jaxterity.robot.Robot` and exposes the `Source` Protocol. The
  full chain (`Robot.attestation_handle` → manifest → `artifact.source_manifest_hash`
  → `manifest.content_hash`) verifies end-to-end; mutating any of the four
  canonical handle inputs changes the artifact hash; tampering with
  `source_attestation_handle` is caught by `verify_manifest(expected_content_hash=...)`.
  A `require_calibration_state` gate lets production callers refuse uncalibrated
  robots.
- **Reference robot zoo.** `jaxility.zoo` registry + four entries — `cartpole`
  (LQR, `mock-cortex-a`, real), `so100` (WBC, `mock-cortex-a`, real),
  `crazyflie` (TrackingMPC, `mock-cortex-m`, `float32`, **stub**), and
  `berkeley_humanoid_lite` (CentroidalMPC, `mock-cortex-a`, **stub**). Each
  mock-builds end-to-end with a verifying manifest and a distinct artifact hash;
  each README documents source, license, upstream status, and remaining work.

### Packaging, CLI, MCP & docs

- **Repository skeleton.** `pyproject.toml` with the core deps (`jaxterity`,
  `casadi>=3.7,<3.8`, `pydantic>=2.6`, `cryptography`, `blake3`) and the
  optional-extras surface (`[acados]`, `[litert]`, `[executorch]`, `[fvp]`,
  `[bench]`, `[targets-cortex-m]`, `[targets-cortex-a]`, `[targets-qualcomm]`,
  `[policy]`, `[mcp]`, `[dev]`, `[all]`). Subpackages under `jaxility/`; `test/`
  with a smoke suite; `runtime-c/` for the MISRA-aware on-target C runtime.
- **CLI dispatcher** (`jaxility/cli`) — `verify` / `coverage` / `build` /
  `bench` / `mcp serve`.
- **MCP scaffold** (`jaxility/mcp/server.py`) — FastMCP server with a `TOOLS`
  source-of-truth registry that wraps the CLI (ADR-013).
- **Claude Code skill** — `.claude/skills/jaxility/SKILL.md` with a root
  `SKILL.md` symlink keeping it discoverable.
- **Continuous integration.** GitHub Actions installs Jaxility with `--no-deps`
  plus an explicit dev-tools list (ADR-015), since the upstream packages are
  private; structural cross-compile, Tier-B Cortex-M, and Tier-B Pi 5 jobs run
  per PR, and a `cross-deps` job (`workflow_dispatch` + weekly) exercises the
  real aarch64 cross-build.
- **Contract docs.** README support table + lowering diagrams;
  [`CLAIMS.md`](CLAIMS.md) / [`KNOWN_GAPS.md`](KNOWN_GAPS.md) ledger kept
  symmetric with anti-drift tests; `AGENTS/` orientation set including the
  upstream license analysis (CasADi LGPL flagged) and the toolchain-pinning
  policy.

### Fixed

- **Arena absolute-address alignment.** `runtime-c/src/arena.c`
  (`jx_arena_alloc_aligned`) now aligns the *absolute* address `base + used`
  rather than the offset `used` alone, so an alignment request stronger than the
  base buffer's own alignment no longer returns an under-aligned pointer.
  Surfaced on the Pi 5, where the runtime's static buffer landed at
  `addr % 64 == 16`; the host had silently masked it. It matters because the
  arena backs acados working memory and `dcache_aarch64.c` operates at 64-byte
  cache-line granularity. A regression test constructs the exact
  `addr % 64 == 16` condition so it fails on every platform if the bug returns.
- **Loud-failure hardening across the contract surfaces.** The manifest,
  coverage, artifact-cache, and equivalence surfaces were hardened so no
  uncovered or mismatched path passes silently: the full `JaxilityError`
  hierarchy (`EquivalenceError`, `ManifestError`, `TargetError`, `SourceError`,
  `HILError`, `BenchmarkError`, `ToolchainError`, `CoverageError`,
  `ArtifactError`) is present and importable; the per-build coverage gate fires
  unconditionally on an empty `(family, dtype)`; `ArtifactCache.load` verifies
  the stored hash; `verify_manifest` catches an unknown signer and returns a
  structured report; hex parsing rejects embedded whitespace; hashed records
  carry `schema_version`; and the TOCTOU window in `ArtifactCache.store` is
  closed. This closed all findings (11 major + 5 minor) from the first skeptical
  review pass.
