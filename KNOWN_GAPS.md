# Known gaps

> **Maintainer note (the doc-drift rule).** This file is half of a
> two-document symmetric contract with [`CLAIMS.md`](CLAIMS.md);
> the `README.md` quick-reference table is the third leg. **When a
> gap closes in code, the PR that closes it must delete (or rewrite)
> the entry below AND add the corresponding claim to `CLAIMS.md` AND
> bump the README row if the gap was reflected there.** Anti-drift
> tests in `test/unit/test_top_level_docs.py` enforce structural
> rules (target enumeration, cross-references, key phrases) but
> cannot catch a closed gap that nobody moves. See
> [`AGENTS/CONTEXT.md`](AGENTS/CONTEXT.md) §"Contract docs and the
> doc-drift rule" for the full governance.
>
> Phrases this file uses for not-yet-implemented work — "pending",
> "deferred", "still out of scope", "queued", "not yet" — are the
> grep targets future agents use to find candidate gaps when they
> ship a capability. If your PR resolves one of those phrases,
> delete it.

This document is the symmetric counterpart to [`CLAIMS.md`](CLAIMS.md):
the list of things Jaxility **explicitly does not do** at this
version. Every gap is documented with a pointer to where the gap is
codified — a coverage row, an ADR, a task ID — so a downstream
consumer never has to guess what's a bug vs. what's deliberate.

Stage in the roadmap: the Pi 5 runtime/HIL/bench lane
and the learned-policy lane have both landed.

The rule (PATTERNS §6, invariant 7): every gap below is announced
loudly at the boundary that would have used the missing capability.
There are no silent defaults. If you exercise a path that lands in a
gap, you get a structured error naming the documented workaround.

---

## JAX-side translation gaps

These are surfaces the coverage table (`jaxility/lowering/coverage.py`)
explicitly marks unsupported, for every target family (the real targets'
rows are generated from the translator's handlers). Every row carries a
`suggestion` field naming the documented workaround, and every operation
`find_unsupported` names carries its row (`UnsupportedOp.row`). The grades of
the real targets' rows were measured against JAX on the build host only; on
another target the C library computes the transcendental functions.

### MJX-driven Robot dynamics

Calibrated robots from [Jaxterity](https://github.com/machinavitalis/jaxterity)
that expose their dynamics through MJX (MuJoCo JAX) **do not flow
through the JAX → CasADi translator**.

Why: tracing the cartpole MJX ode surfaces 34 distinct primitives
across 2,375 jaxpr equations, including an unconditional `while_loop`
(constraint solver) plus several primitives with no handler.
Smoothing was rejected for prohibitive unroll cost, accuracy
degradation during contact phases, and upstream coordination cost.

**Documented in:** `AGENTS/DECISIONS.md` ADR-016.
**Coverage row:** `lax.while_loop` (suggestion names MJX explicitly).
**Workaround:** per-robot **closed-form** dynamics function. The zoo
entries in `jaxility/zoo/` follow this contract: `cartpole` uses an
analytical four-state model, `crazyflie` (T-110) a 13-state Newton-Euler
floating-base model (both matching the MJX reference to ~ULP), `x500` the
same rigid body with its four rotor thrusts as controls, and
`so100` (T-111) a Featherstone **Articulated Body Algorithm** — a
manipulator needs `M(q)⁻¹`, which the coverage table has no solve for,
and ABA computes `q̈` in O(n) using only spatial matmuls and scalar
reciprocals, so it lowers. All three lower to CasADi. The scalars/spatial
tree are sourced from the calibrated Robot (not hardcoded), so
calibration propagates to the deployed dynamics even though the
*structure* is a closed form, not MJX. Joint damping/friction remain
sim-only by design.

**so100 fidelity is manipulator-grade, not ULP** (`~1e-5` rel vs MJX,
tested at a `1e-4` bound). An *independent* ABA and MuJoCo's internal
`cinert` CRB diverge by ~1e-6 on this featherweight arm (distal inertias
~1e-5) — a deterministic representational floor, not a bug or round-off.
The flyers hit ULP because they are well-conditioned with explicit closed
forms; recursive manipulator dynamics inherently cannot.

The closed-form dynamics **lower** *and* both robots now build end-to-end:
`jaxility build so100` (WBC, T-024) and `jaxility build crazyflie` (hover
tracking MPC, T-110b) produce real host artifacts. **Remaining OCP-template
gap:** crazyflie's tracking MPC penalizes quaternion error in the
Euclidean/tangent sense — correct for hover / small attitude, but a geodesic
quaternion cost is needed for aggressive large-attitude maneuvers; and so100's
WBC uses a single joint-space regulation task pending the Jaxterity Task DSL.

### `lax.while_loop` in the OCP lane, or with no static bound

Dynamic iteration counts are not consumed by acados' OCP formulation, so the
OCP lane refuses a `while_loop`. The step lane (a step function built as plain
C) lowers one whose iteration count has a static bound, as a While Iterator
with a maximum runs: a bound proven from the loop (a counter in its carry,
counted up from a constant by a constant step, tested against a constant in a
conjunct of its condition, `i < N`), or given by the caller (`max_iterations=`
to `translate`, `discrete_step` or `build_function`). It runs up to the bound,
each iteration applied while the condition holds. A loop bounded by its own
counter stops exactly as JAX's does. One bounded by the caller and stopped
there with its condition still true does not run on: a flag output after the
function's own says so at that sample (`CasadiFunction.flags`,
`loop_bound_reached`), and the step's values there are the bound's iterations',
not the loop JAX would have run to its end.

In the step lane, still: a loop with no bound is refused
(`lax.while_loop[unbounded]`), saying how to give one; a counter is proven only
from an `add` of a constant and a comparison with a constant in the loop's own
condition (not through a `jit` inside it); the C has no `for` and `break` of its
own but the loop unrolled to its bound, each iteration a select on the
condition, so its time is the bound's at every sample, and its code grows with
the bound (at most 10,000 iterations).

A loop jaxonomy solves implicitly (`ImplicitLoopSolve`) is such a loop, bounded
by its own counter (`max_iterations`), and lowers in the step lane when it has
one unknown. Its step matches the step's own jaxpr run one operation at a time,
not `simulate` bit for bit: `lax.custom_root` traces the engine's solve, so the
simulation runs its Newton loop compiled, even under `jax.disable_jit()`, and
XLA's CPU backend fuses a multiply and an add in it (`r - 0.2 e**3` there). The
step and its C round each operation once, as C99 does, and stay within 1e-15
of the simulation over 1,200 samples (a command spanning 3.7). Each algebraic cycle is solved by its own
Newton loop: a block that reads the loop's signal on several inputs makes
several cycles, which the engine nests, and the unrolled C grows with the
product of their bounds; one input per cycle (`Power(3)`, not a `Product` of
three copies) keeps one loop.

**Coverage rows:** `lax.while_loop` (the OCP lane), `lax.while_loop[unbounded]`
(the step lane); `while[step]` lowers.
**Workaround:** in an OCP's dynamics, bound the loop statically (Python
`range`) or fold the loop body into the OCP horizon. For MJX-emitted
while_loops (constraint solver), supply a closed-form per-robot dynamics
function instead of going through MJX. In a step function, count the loop's
iterations or pass `max_iterations=`.

### `lax.cond` / `jnp.where` over **traced** predicates, in the OCP lane

Non-smooth branches do not survive the CasADi → acados pipeline, so the OCP
lane (dynamics an OCP's solver differentiates; `translate`'s default lane)
refuses them. The step lane (a step function built as plain C:
`discrete_step`, `build_function`, `translate(..., lane="step")`) lowers
`jnp.where`, `lax.cond` and `select_n` on a traced predicate, and the
comparisons, remainder and Booleans that make it, to CasADi's `if_else`, which
takes the selected side's value exactly (`cond[step]`, `select_n[step]`, ...).
In either lane a branch on a step's tick count alone lowers (`cond[sample-hit]`;
see "jaxonomy systems as step functions").

A selected float keeps its bits, a `-0.0` included: CasADi's SX has no
two-sided conditional (its `if_else`, short-circuited or not, adds the side
not selected as a zero), so the select puts the selected side's sign back with
`copysign`. In the step lane, still: a constant `-0.0` the step gives without a
traced branch selecting it comes out `+0.0` (SX stores a constant zero without
its sign); CasADi simplifies as it builds (`x - x` to 0, `0 * x` to 0, wrong for
an infinity or a NaN); both sides are lowered, as C compiles both, so an
operation that does not lower is refused on a side the step never takes; an
`and` or `or` of integers (bitwise) is refused; a loop whose count is traced
(`lax.while_loop`) is refused; and a step with a branch on a signal has no
fixed-point form (`fixed-point[select_n]`).

The step lane also takes what a traced chart steps through: a gather or
`dynamic_slice` at a traced index into a value of static shape (a select over
the elements it can reach, the index clamped as JAX clamps it, or the slice
filled in fill mode), `argmax` and `argmin` (the first extreme, a NaN the
extreme), `reduce_or` and `reduce_and`, a `lax.scan` of fixed length
(unrolled: its body is copied into the C once per iteration, so a long scan
makes long code), values of rank 3 on the way (element by element), and a
function's forward under its own derivative rule (`custom_jvp_call`,
`custom_vjp_call`). Still refused there: a gather with batching dimensions
(`gather[batching]`), and an operation on a rank-3 value other than element
moves, element-wise operations, reductions, gathers and searches. The OCP lane
refuses them all (`dynamic_slice[traced]`, `lax.scan`, the primitive).

**Coverage rows:** `lax.cond[traced]`, `jnp.where[traced]`, `compare[traced]`,
`dynamic_slice[traced]`, `lax.scan` (the OCP lane); `cond[step]`,
`select_n[step]`, the comparisons' `[step]` rows, `gather[step]`,
`dynamic_slice[step]`, `argmax[step]`, `reduce_or[step]` and `scan[step]` (the
step lane).
**Workaround:** in an OCP's dynamics, a smoothing approximation
(sigmoid/softmax with a named sharpness factor; mirrors Jaxterity invariant 6)
or dynamics restructured to avoid the conditional; a controller's branch
belongs in the step lane.

### `dynamic_slice` over **traced** start indices

Traced start indices require a CasADi conditional at every load; this
exits the smooth-op subset.

**Coverage row:** `dynamic_slice[traced]`.
**Workaround:** use `jax.lax.dynamic_slice` with literal start indices
(supported via the `dynamic_slice[static]` row, A1) or rewrite as a
plain `operand[a:b]` slice.

### Dynamic array shapes

Incompatible with embedded codegen.

**Coverage row:** `dynamic_shape`.
**Workaround:** fix the shape at trace time, or move the dynamic-shape
code outside the lowered region.

### Narrowing casts and integer arithmetic

The lowering holds every value in double precision. A cast is lowered
only where that reproduces JAX: a float-to-integer cast truncates toward
zero, saturates at the type's bounds and maps NaN to 0, as XLA does; a cast
to a narrower integer type wraps as JAX does (exact below 2^53, as every
integer the double holds). Refused by name instead: a float cast narrower
than the trace dtype (`convert_element_type[float64->float32]` in a float64
trace) and integer `div` (JAX rounds toward zero). Integer `add`/`sub`/`mul`
run in double: exact below 2^53, and JAX's wrap-around on overflow is not
reproduced.

**Coverage rows:** `convert_element_type[narrowing]`, `div[integer]`.
**Workaround:** trace at `dtype="float32"` for single-precision
arithmetic, or divide in floating point and cast the quotient.

### Non-smooth operations that do lower

`max` and `min` (`jnp.maximum`, `jnp.minimum`, `jnp.clip`, `lax.clamp`) and
`jnp.abs` lower to CasADi `fmax`/`fmin`/`fabs`, so a controller's saturation is in
the generated C. NaN propagates and the derivative at a tie (0.5 to each
operand) is JAX's. Inside an OCP's dynamics, cost or constraints they are
kinks, which Newton-type solvers see as a discontinuous gradient; the
coverage rows carry this as a known issue. The sign of a zero result from
zeros of opposite sign follows the C library.

**Coverage rows:** `max`, `min`, `clamp`, `jnp.abs`.
**Workaround (inside an OCP):** a smooth approximation with a named
sharpness factor.

### `jnp.arctanh`

Not lowered: XLA's `atanh` differs from C's by up to ~4e-15 relative,
beyond the `1e-15` bar the other element-wise rows meet.
**Workaround:** `0.5 * (jnp.log1p(x) - jnp.log1p(-x))`, which lowers.

### jaxonomy systems as step functions

`jaxility.lowering.discrete_step` turns a jaxonomy discrete-time block, or
a diagram of blocks, into `step(state, *inputs, *params)` that `translate`
lowers. A diagram at several rates is one step at the fastest rate, by the
single-tasking norm: a tick count kept as the state's last element
(`DiscreteStep.clock`) decides each slower rate's sample hits, an update or
output that reads the time gets `t = k * dt` from the count, and an event
that starts after `t = 0` (jaxonomy's `UnitDelay` first updates at `t = dt`)
waits for its start count. It refuses, naming each case: continuous state
(`jaxonomy[continuous-state]`), zero-crossing events on a block with state or
a mode (`jaxonomy[zero-crossing]`, naming the block's path; a block with
neither, such as `DeadZone`, gives the same outputs at every sample and is
taken), a signal that crosses rates with no rate transition at the slower
rate (`jaxonomy[rate-crossing]`, naming both blocks: a `ZeroOrderHold` at the
slower rate takes a fast signal to a slower block, a `UnitDelay` at the
slower rate a slow signal to a faster one, or jaxonomy's `RateTransition`; a
hold at the faster rate is none, and a memoryless block takes the fastest
rate it reads), a period or offset that is no whole multiple of the fastest
period (`jaxonomy[rate-ratio]`: one step at the fastest rate cannot hit it),
and a step with a tick count from a context whose time is not 0
(`jaxonomy[start-time]`). Input shapes come from the caller (jaxonomy ports
carry none). Parameters are fixed at their context values unless named in
`params=`. A one-rate step's state is the discrete state flattened in
`ravel_pytree` order (`DiscreteStep.unravel` maps it back); a step with a
tick count holds the whole context state (each block's held outputs too) and
then the count. When `translate` refuses the step, each operation names its
block (`UnsupportedOp.block`), found by tracing each block alone with its
inputs held; two blocks of one kind that hold the same operation are both
named (`a or b`).

A block's branches (a `Switch`, a mode, a hysteresis) lower in the step lane
(see "`lax.cond` / `jnp.where` over traced predicates"), and so does jaxonomy's
`StateMachine` with a sample time and its guards and actions traced
(`accelerate_with_jax`): a switch on its state, each exit's guard tested in its
order, as chart code generation emits it. Still refused: a chart whose guards
run in Python (`accelerate_with_jax=False`: `pure_callback`); a chart on zero
crossings (no sample time), whose guards read its input between samples.

A block whose zero crossings switch a state or a mode lowers on a sample: its
guards read only what the samples hold (jaxonomy's `Relay` fed by a
`ZeroOrderHold` or a discrete block), so in the simulation it switches at the
samples, and the step tests its crossings across each sample's update as
jaxonomy's own handler does, its mode carried in the step's state. One whose
guards read the time or the step's input directly switches between samples
and is refused (`jaxonomy[zero-crossing]`, naming what it reads). A one-rate
step whose next sample reads a block's held output before rewriting it (a
hold read by the block after it) holds the context's held outputs with its
discrete state, as the simulation does (`DiscreteStep.held_outputs`). A held
output whose first value the step's own context inferred (no default given) is
inferred again from the first sample's inputs, as a context made with its
sources infers it; one from a context the caller gives keeps that context's
value.

A step with a tick count computes every rate's update at every tick and
keeps the one its hit selects (a CasADi `if_else`), so its time is its
worst case at every tick, not only at the ticks where every rate hits. The
count is a float64, exact for 2^53 ticks; the time follows jaxonomy's
integer time at its default scale (1e-12 s), as its simulations up to about
25 hours long do. Such a step has no fixed-point form yet
(`fixed-point[multi-rate]`). Each rate as its own task, preempting the
slower ones, is `jaxility.schedule`'s model, not this step's.

**Workaround:** put a `ZeroOrderHold` or `UnitDelay` at the slower rate on
each crossing; make every period a whole multiple of the fastest, or lower
each rate's subsystem as its own step.

### jaxonomy plants as OCP dynamics

`jaxility.lowering.continuous_dynamics` turns a jaxonomy plant (a model, or
a diagram of blocks around an `Integrator`) into the `f(x, u)` an OCP
template takes: `x` the continuous state flattened in `ravel_pytree` order,
`u` the input ports flattened one after the other. It refuses, naming each
case: no continuous state (`jaxonomy[no-continuous-state]`), a block with
discrete state, which `f(x, u)` would hold fixed (`jaxonomy[discrete-state]`,
naming the blocks; a sampled block with no state of its own, such as a
`ZeroOrderHold`, likewise), zero-crossing events on a block with state or a mode,
which can reset or switch it (`jaxonomy[zero-crossing]`; an `Integrator`
with limits or a reset, say), and derivatives that read the time
(`jaxonomy[time-varying]`). Parameters are fixed at their context values.
When `translate` refuses the dynamics, each operation names its block
(`UnsupportedOp.block`), found as for `discrete_step`; a plain function
closed over the same diagram names none.

**Workaround:** take the sampled blocks out of the plant (a template
replaces the controller's blocks), remove or smooth a reset, limits or mode,
and feed a time-varying source in as an input port.

### Plants in jaxonomy's public models

Through `continuous_dynamics`, jaxonomy's `CartPole`, `Pendulum`,
`PlanarQuadrotor`, `VanDerPol` and quadcopter lower for every target
family, as does a plant drawn with `Product`, `MinMax`, `SumOfElements` and
`Slice` blocks. These still do not, each operation named with its block:

- **A linear solve or inverse** (`Acrobot` and `QubeServoModel`, whose
  derivatives call `jnp.linalg.inv` / `solve`; the `MatrixInversion`
  block): `lu` and `custom_linear_solve` are refused in the OCP lane
  (`linear_solve[ocp]`), and `stop_gradient` has no handler there. LU
  factorisation pivots on the values, so it is not a static rewrite. The step
  lane solves a system of one unknown only (`linear_solve[n x n]` refuses a
  larger one): a solve written for CasADi rounds differently from XLA's, so it
  would match within a tolerance, not bit for bit.
  **Workaround:** write the inverse of a small matrix in closed form (the
  adjugate over the determinant, for the 2 x 2 mass matrix of these models),
  or for a chain of bodies the articulated-body algorithm the `so100` zoo
  entry uses.
- **Interpolation in a table** (`Battery`'s `jnp.interp`; the
  `LookupTable1d` block): the search for the interval is a `lax.scan` with
  traced comparisons (`lt_to`, `lt`, `gt`) and the `jnp.where` on them.
  **Workaround:** for fixed breakpoints, write the table as clipped ramps,
  `fp[0] + sum(slope_i * clip(x - xp[i], 0, xp[i+1] - xp[i]))`, which lowers
  through `max` / `min` and matches `jnp.interp` to rounding, including the
  clamping outside the table.
- **Rounding** (the `Quantizer` block): `round` and `stop_gradient` have
  no handler; a quantiser is not smooth. **Workaround:** leave the
  quantisation out of the plant an OCP steers, or smooth it.
- **`CompactEV`** is refused as a plant: it holds discrete state
  (`jaxonomy[discrete-state]`), and its derivatives also round, combine
  Booleans (`and`, `or`) and branch on traced values (`lax.cond[traced]`).
  **Workaround:** a reduced continuous model of the drive for the OCP.

---

## Template gaps

### Hierarchical WBC

The **weighted** WBC template ships; tasks are expressed as
relative cost weights, not strict hierarchies. Hierarchical WBC
(QP-staged priorities) is planned.

**Workaround for now:** if you need a strict task priority, scale the
high-priority cost weight up by enough orders of magnitude that the
weighted solution converges to the hierarchical one. We do not promise
the convergence is exact.

### Multi-contact Centroidal MPC

**Single-contact** centroidal MPC ships. The contact-phase
schedule has length 1; the controller cannot plan a heel-strike or a
toe-off. Multi-contact lands later.

---

## The `x500` controller

`jaxility build x500` generates a rotor speed controller from nominal values
that are **not calibrated**. It has been exercised in simulation only: it has
not run on a board, driven a motor or flown.

- **The limits are on what is tracked, not on the vehicle.** The setpoint is
  brought within reach of the present state; nothing constrains the state, so
  a push or a bad start is not bounded in tilt or speed. The horizontal and
  vertical parts are limited separately, so a slanted move is not a straight
  line. The defaults were chosen in simulation on nominal values.
- **The plan after a failed solve is not fed back.** For up to 10 calls (0.2 s
  at 50 Hz) it is played as solved, on the assumption that `step` is called
  every `X500_CONTROLLER_PERIOD_S`.
- **What the fallback does not do.** It holds neither position nor heading,
  has no integral action (wind carries it; rotor drag at 10 m/s added 3° to
  its braking tilt), and does not limit the height it loses while righting. It
  knows no ground: it keeps descending and never stops the motors. It trusts
  the state; with an unusable one and no plan left, `step` commands the hover
  speed on all four rotors, which steers nothing. It turns back the short way
  to level except past 90° in a fast roll or pitch: a rule chosen by trying
  values in simulation, not the quickest turn.
- **An upset still costs height.** Of 200 random tumbles in simulation a tenth
  lose over 2.9 m, the worst 6 m: mostly the fall they start with and gather
  while turning, which the rotors take time to stop. The numbers are for the
  upsets tested (up to 8 rad/s about each axis and 3 m/s along each, and yaw to
  18 rad/s with up to 12 of roll and pitch); no test covers faster ones, nor an
  upset with the motors' lag, delay, sensor noise or gusts.
- **Less thrust than nominal still costs height.** The law learns the thrust
  for the weight and uses what there is, but rotors at 65 % of nominal lift only
  1.1 times the weight: in simulation an upset from 150° lost 1.2 m at nominal,
  2.7 m with 75 % of the thrust, 4.0 m with 70 % and 7.5 m with 65 %.
- **The thrust estimate takes time and assumptions.** It is nominal until the
  solver has flown for a second or two: a cold start straight into an upset on
  65 % of the thrust lost 12 m. It takes the vehicle to be in the air (stepped
  while standing on the ground, it learns from what is commanded there) and
  `step` to be called every `X500_CONTROLLER_PERIOD_S`. It is one number for
  four rotors, so one weak rotor is not what it describes. No test covers it
  with motor lag, delay, sensor noise, gusts, or a load hung off the centre of
  mass.
- **The solver does not know the thrust.** Only the law without a solver uses
  the estimate. Of 600 random states in simulation (tilted any way, up to 8
  rad/s of roll and pitch, 3 of yaw and 2 m/s per axis), 16 on 65 % of the
  thrust and 7 on 70 % are still falling after 8 s, and 71 and 15 lose over
  10 m. Several of those still falling never trip the guard: the solver, on
  nominal values, flies them throughout and the fall runs on. No test holds
  these counts.
- **The guard looks at tilt and roll and pitch rate only.** Not at yaw rate,
  speed or position: a vehicle level and not turning is given to the solver
  however fast it falls. Nothing detects the ground.
- **The guard trusts the attitude it is given.** An estimator that is wrong
  about which way is up is believed.
- **The trim for a steady push is not a wind estimate.** It shifts the
  tracked position by at most 0.3 m on each axis (6 m/s of wind took 0.15 m in
  simulation, 12 m/s 0.29 m) and learns only after 1 s of holding one setpoint
  within 0.5 m and below 0.1 m/s: not on the move, nor while the setpoint
  keeps changing. What it learned is kept after the wind changes, until it
  holds again, and it builds up in a vehicle held short of its setpoint. Gusts
  and sensor noise were not tried.
- **Not in the controller's model:** the motors' speed lag, rotor drag, wind,
  the battery, idle speed, sensor noise and estimation delay.
- **Its closed-loop numbers are one host's.** The solve time on a Pi 5 has not
  been measured.
- **jaxterity 1.4.0 does not have the robot.** The entry needs a newer one; its
  tests skip without it, and the released-jaxterity CI does not run them.

## Build / deployment gaps

### Real-hardware execution in *standing CI*

Real-hardware execution itself is **no longer a gap**: the acados Cartpole
controller runs on real Pi 5 / Cortex-A76 silicon — native and
pinned-cross-compiled — with step-locked HIL parity and a 1 kHz benchmark, and
the robot-rooted launch demo (Jaxterity T-102) runs there too. See
[`CLAIMS.md`](CLAIMS.md) §"Hardware-in-the-loop on real silicon".

**What remains:** the on-silicon HIL/bench tests are **opt-in** — they need a
tethered board (`JAXILITY_HIL_SSH_HOST`) and self-skip in the hardware-free
per-PR CI. There is no standing *automated* hardware gate; the silicon runs are
operator-driven.

### Tier B of T-031 — closed (both lanes live)

**Cortex-M lane.** `arm-none-eabi-gcc 15.2.1` runs locally on the dev
host (Homebrew `gcc-arm-embedded`) and on CI runners.
`verify_toolchain_installed(CORTEX_M4)` matches the pin; the end-to-end
real-compile test produces an ELF `.o` for Cortex-M4. The
`_FAMILY_CFLAGS` table carries rows for `cortex-m4`, `ethos-u55`, and
`ethos-u65` (the M55 host inside each Ethos pairing). An M-profile plan
compiles each source to its own object (`CrossCompilePlan.compile_steps`)
and partial-links them (`-r`) into one relocatable object the
deployment runtime project links into its final ELF (linker scripts +
startup files are T-052's surface). acados' hosted `main_*.c` examples
are left out of a bare-metal plan.

**Pi 5 lane.** Arm GNU `aarch64-none-linux-gnu-gcc 15.2.1` runs on
**CI Linux x86_64 runners** (installed via the
`arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu.tar.xz`
archive). Arm does **not** ship a darwin-arm64 host build of this
chain in 15.2.Rel1 — that's a real upstream constraint, not a
Jaxility decision — so on Apple Silicon dev hosts the Pi 5 Tier-B
tests skip locally and run only in CI. The CI step
`.github/workflows/ci.yml`/`Install Arm GNU aarch64-linux toolchain
(15.2.Rel1)` does the install; a cache key keyed on the release name
keeps it cheap. `test_real_aarch64_detect_matches_pin` and
`test_real_aarch64_compile_minimal_cortex_a76` exercise detection
and a real ELF shared-object compile, respectively.

**Linker gap (Pi 5 / aarch64 lane — closed in code; CI-verification
pending).** The cross-build orchestrator `jaxility.builder_deps`
(ADR-018, T-031 follow-up) cross-builds the acados / blasfeo / hpipm
static archives **from source** for an Arm target via a CMake toolchain
file (`cmake/toolchains/aarch64-none-linux-gnu.cmake`), and
`cross_build_for_target(..., deps=...)` links the controller against
them — producing a real ELF shared object instead of dying at link.
The Tier-B test `test_cross_build_for_target_links_with_deps` proves
this end-to-end when both the aarch64 toolchain **and** an acados
source tree are present. **Still pending:** the standing CI gate does
not provision an acados source checkout, so the per-PR run skips the
real cross-build; the `cross-deps` `workflow_dispatch` job exercises it
on demand. Promoting that to a blocking gate is queued behind T-034.

**Cortex-M (`arm-none-eabi`) lane — still open.** See "OCP controllers
on bare-metal Cortex-M" below.

**Archive byte-determinism — closed (T-113).** Upstream acados/blasfeo
invoke `ar` without the deterministic (`D`) flag, so their `.a` archives
embed build member timestamps/uid/gid. `execute_dep_build` now normalizes
each archive with `objcopy --enable-deterministic-archives` before hashing,
so a rebuild from identical inputs yields byte-identical archives — the
`dep-archive:<name>` manifest hashes are reproducible, not merely recorded.
Verified by the Tier-B `test_build_cross_deps_is_byte_deterministic`
(builds twice, asserts equal hashes). *Object-level* determinism of the
individual `.o` members (compiler-embedded) is not separately claimed; the
archive-metadata source of drift — the documented one — is closed.

**Local dev gap on Apple Silicon (Pi 5 lane).** No darwin-arm64 host
build of `aarch64-none-linux-gnu-gcc` is published by Arm, so the
aarch64 dep cross-build cannot run on Apple Silicon dev hosts.
Workarounds for local iteration: (a) cross-compile inside an aarch64
Linux Docker container, or (b) push to a feature branch and let CI
exercise the test. Option (b) is the recommended path; the Tier-B tests
light up automatically wherever the toolchain + acados source are
present. With a local image of the pinned compiler named
(`JAXILITY_TOOLCHAIN_IMAGE`), a lowered function (`build_function`,
`build_fixed_point`) builds there, `bench_step` times it in that image and
`FunctionBuild.run_steps` steps it there for parity; an OCP controller
(`jaxility build --target pi5`) builds there in one call, acados, blasfeo
and hpipm cross-built in the image from a copy of the acados source, the
same bytes from any build directory, and its closed-loop HIL binary,
linked against that shared object, runs its step-locked parity there
(`jaxility.hil.ContainerRunner`). A
pinned toolchain SHA-256 is checked only on `PATH`. A time or a parity
measured in the container is the build host's Apple silicon running arm64
Linux, not a Cortex-A76: the Pi 5's timing and parity are measured on the
board, and the OCP controller cross-built so has not been run there.

**Tracked in:** `jaxility.builder_deps`; ADR-018; the
`extra_link_args` / `deps=` seam in `plan_cross_compile` /
`cross_build_for_target`; the CI `cross-deps` job; this section.

### OCP controllers on bare-metal Cortex-M

An OCP controller links the acados, HPIPM and BLASFEO libraries, and no
bare-metal (`arm-none-eabi`) build of them exists: they are out of scope
for ADR-018 (hosted-ABI aarch64 only) and are T-052, materially harder (no
OS/malloc; newlib + embedded blasfeo config). `cross_build_for_target`
refuses a bare-metal target (one without an MMU: `cortex-m4`, `ethos-u55`,
`ethos-u65`) before code generation, and `plan_cross_compile` refuses a
bare-metal plan whose sources include acados' solver glue, each with a
`TargetError` naming this section.

**Workaround:** code that needs no acados runtime cross-compiles for these
targets through `plan_cross_compile` (a translated control law's
generated C, or a `discrete_step` controller's); the OCP lane is Cortex-A.

### Pi 5 runtime layer — partial

The first runtime ingredients landed in `runtime-c/`: the no-malloc
arena, the POSIX cycle scheduler with drift correction, and the
D-cache / I-cache coherence sequence (`DC CIVAC` + `IC IVAU` + `ISB`)
closing the PI5 quirk `d-cache-clean-required-for-codegen-buffers`.
The Python build orchestrator (`jaxility.runtime.c_runtime`) produces
`libjaxility_runtime_cortex-a76.a` on CI Linux runners (verified by
`test_build_real_pi5_runtime_archive`).

**PREEMPT_RT thread-affinity helpers — landed (T-032).** `rt_posix.c`
provides `jx_rt_pin_to_core` / `jx_rt_set_realtime_priority` /
`jx_rt_configure`, host-tested on CI Linux (real path) and macOS
(unsupported branch), and built into `libjaxility_runtime_cortex-a76.a`.
Calling them at the right point in the on-Pi deployment loop is part of
the deployment-glue work still pending below.

**Deployment launcher — landed (T-032).** `deploy_posix.c`
(`jx_deploy_run`, ABI in `jaxility_runtime/deploy.h`) dlopen()s the
controller `.so`, threads the arena into it, and drives it from the
cycle loop; `jaxility.runtime.deploy.plan_deploy_launcher` cross-links
the `jx_deploy_<family>` launcher binary against the runtime archive.
The host test exercises the dlopen / arena-threading / cycle wiring end
to end without hardware. **Still pending:** the controller side of the
ABI — the thin shim that implements `jx_controller_init/step/period_ns`
over acados `acados_create` / `acados_solve` / `acados_get` — is
generated alongside the controller C in T-034, not here; and the
launcher's real cross-link + on-Pi run is HIL-validated in T-033.

**Still out of scope (next runtime PRs):** GPIO bring-up for the
Cartpole hardware; GICv2 IRQ priority tuning (PI5 quirk
`gicv2-irq-priority-needs-tuning`); the final link that combines the
launcher + controller `.so` + runtime archive against
acados / blasfeo / hpipm (the cross-built static archives now exist via
`jaxility.builder_deps` / ADR-018 — see the "Linker gap" entry above;
what remains is threading the runtime `.a` into the same link).

**XCP in the loop, behind a build option.** Built with `xcp=True`, the
runtime archive (`libjaxility_runtime_<family>_xcp.a`) and the launcher
(`jx_deploy_<family>_xcp`) carry an XCP on TCP slave (`xcp_tcp.c`,
`jaxility_runtime/xcp.h`) that the loop answers between steps; the controller
exports `jx_controller_xcp_segments`. `deploy_tunable` builds a tunable
build's controller against the deploy ABI, its inputs held. Run on this host
and in the toolchain image's container (not on a Pi 5).

**Tracked in:** T-032 follow-up PRs; PI5 quirks
`gicv2-irq-priority-needs-tuning` and `preempt-rt-soft-not-hard`;
the `extra_link_args` seam in `plan_cross_compile`.

### HIL parity

**Harness landed (T-033); generated-artifact parity still pending.** The
step-locked HIL harness now exists and runs on real Cortex-A76 silicon:
`jaxility.hil.run_hil` drives a deployed artifact through a
`TargetRunner` (`LocalRunner` subprocess, or `SshRunner` to a tethered
Pi 5), parses its per-cycle JSONL trace (`jaxility.hil.parse_trace`),
and compares it against the host reference under the documented
`cortex-a76` × `float32` tolerances (`test/EQUIVALENCE.md`). It is
validated end to end on the launch hardware against a deterministic
fixture (`test/hil/fixtures/cartpole_hil.c`).

**Generated controller HIL — on host (T-034 slice 1).** The real acados
Cartpole controller is now HIL-validated *on the host*:
`jaxility.hil.controller` generates + builds a closed-loop binary (acados
OCP control + acados sim plant) that passes step-locked parity against the
host reference (acados control + JAX ERK4 plant) under `cortex-a76` ×
`float64`, measured to ~1e-14 (ULP). This is the host stand-in for the
on-silicon gate.

**Generated controller HIL — on real silicon (T-034 / T-035).** The acados
Cartpole controller now runs **on the Pi 5**: `build_controller_on_target`
ships the generated C and builds it natively on the Pi, and
`test/hil/test_on_pi_controller.py` asserts step-locked parity vs the host
reference at `cortex-a76` × `float64` — measured ~1e-15 (ULP). The
benchmark (`jaxility bench cartpole --target pi5`) measures the solve at
mean 98 µs / max 265 µs, meeting 1 kHz.

**Off the board, in the toolchain image.** The same controller cross-built
for the Pi 5 in the local image (`jaxility build --target pi5`) runs its
closed loop in that image's arm64 container:
`cross_build_controller_hil_binary` links the generated HIL `main` against
the build's own shared object, and `run_hil` with a `ContainerRunner` passes
step-locked parity at `cortex-a76` × `float64` against the host reference,
measured to ~5e-15 over 40 steps. The report's `where` names the container
on the build host; the numbers on the Cortex-A76 need the board. The
command line's `jaxility hil cartpole --target pi5` does the same when no
board is named and the image is (`JAXILITY_TOOLCHAIN_IMAGE`); with neither it
exits 60 naming both.

**Attested artifact — DONE (T-037).** The controller is now also built with
the **pinned Arm GNU 15.2.Rel1** toolchain in a Docker container
(`docker/cross-aarch64.Dockerfile` + `scripts/cross_build_attested_pi5.sh`),
linking acados/blasfeo/hpipm cross-built as static archives. Its manifest
records `aarch64-none-linux-gnu-gcc 15.2.1` + the dep-archive BLAKE3 hashes
(invariant 3) and verifies. Deployed to the Pi, it passes the same HIL parity
(~1e-15) and benchmarks *faster + tighter* than the native build (mean 87 µs
/ max 121 µs vs 98 / 265 µs). The glibc concern proved a non-issue — the
artifact references only `GLIBC ≤ 2.34` (≤ the Pi's 2.36), so it loads
dynamically with no static-libc workaround needed.

### Translation-validation report — no stage on the target

`validate_translation` covers the CasADi translation and the acados C
compiled for the build host. For a Cortex-A build with a toolchain image
named (`JAXILITY_TOOLCHAIN_IMAGE`), it also covers the C cross-compiled for
the target, run in that image's container on the build host
(`c_cross_compile_target`, judged by the target family's rows): the stage is
the container's, not a Cortex-A76's, so a difference only the target's own
cores or libraries would make is not seen there. With no image named that
stage is not covered, with why. Execution on the target is never covered
(`on_target_execution`; on-target parity is the HIL harness, Cartpole only).
The compiled stage judges by the `acados-c-host` rows (`1e-14` absolute
plus the solve's equality residual), set from what the compiled C achieves
over the tests' controllers, so a source with a 25 % stiffness error fails
it as well as `jax_to_casadi`. It mirrors a 4-stage ERK and its sub-steps
only; another integrator (IRK, GNSF) leaves the stage not covered, with why.
Its bound carries the solve's own equality residual: a translation error
smaller than the residual the solve converged to is not seen (the tests'
solves reach 1e-15 to 7e-12; acados' default tolerance is `1e-6`). The sweep
of initial states is the spec's and one either side of it along each state,
the others warm from the spec's solve, not a covering of the state space.
`jaxility build` writes the report as `validation.json` beside the manifest,
which names its hash and verdict; a Cortex-A build's compiled stage is the
same generated C compiled for the host (the host-side solver), and its
cross-compiled shared object is judged by the cross stage only when the
image is named. The build compares the first half of the state
(rounded up) as positions and the rest as velocities; the rows of both are
the same, so the split labels the report and does not change its verdict.
The compiled stage needs solves that converge: each is iterated to acados' own
tolerances (an `SQP_RTI` solver one iteration per call, warm from the last)
within `nlp_solver_max_iter` (100 by default, or `max_iterations=`). A start
that does not converge is not judged and the report not passed; a failed
solve (NaN, a failed QP) raises `EquivalenceError` at the spec's own start
and marks another start not judged.

### What the command line reaches per target

`jaxility build --target <name>` takes every profile. A Cortex-A profile
(`pi5`, ...) checks its pinned Arm GNU toolchain, cross-builds acados'
libraries from source in the work directory (ADR-018) unless the dependency
cache holds them (`JAXILITY_DEPS_CACHE`, default `~/.cache/jaxility/deps`,
`off` to disable), then cross-compiles. The cache's key covers the pinned
toolchain's name and version (its SHA-256 pin is still `unverified`, below)
and, in the toolchain image, the image's id; the acados source the build
reads; the toolchain file and the configure flags. It does not cover the host's
`cmake` when the build runs on the host (the image's own runs in the image).
Measured, the cart-pole for the Pi 5 in the toolchain image: 32.3 s from
source at a load of 15 to 19, 4.1 s from the cache at 18.5 to 18.8, on 12
cores. Arm ships no
darwin-arm64 host build of that toolchain, so on Apple-silicon Macs the build
stops with exit `20` naming it (unless `JAXILITY_TOOLCHAIN_IMAGE` names a local
image of it); the end-to-end command-line cross build is not
exercised by a test that runs without the toolchain. Bare-metal profiles are
refused for OCP controllers (exit `50`, the section above); `apple-silicon`
has no cross-compile flags (below). `jaxility hil` and `jaxility bench` take
`cartpole` or a built bundle's directory (`bundle.json`): an OCP build's or a
fixed law's, for the host or the Pi 5 (the board, or its toolchain image off
it); a bare-metal build, or a Cortex-A profile other than the Pi 5, is refused.
A fixed law with no state fed back is timed, not stepped. A Pi 5 fixed law's
`hil` runs in the image only (on the board it is not wired). The OCP's HIL
comparison names the first half of the state (rounded up) positions, the rest
velocities, under the `cortex-a76` × `float64` rows; a fixed law's state and
outputs are compared under that family's `joint_position` row.

### MCP server: the command line and two API calls

`jaxility mcp serve` (stdio) has a tool for each command line (`build`,
`verify`, `bench`, `hil`, `targets`, `coverage`, `build_urdf`) and for
`build_function` and `export_fmu`, run in a worker process. `build_tunable`,
`jaxility.xcp`, `run_with_plant` and the firmware exports have no tool; the
`hil` tool takes no `--work-dir`, `bench` no `--out`. An API
tool's function is an importable reference (`package.module:attr`), from the
server's working directory and Python path, or a factory taking no arguments;
an argument that is not JSON (a `Target`, a `FunctionBuild`) reaches the API
only through what a factory returns. Progress is the process's stderr lines,
each program it starts and a heartbeat, with no total; a stage that prints
nothing is not reported. A call sets four variables for itself
(`JAXILITY_TOOLCHAIN_IMAGE`, `JAXILITY_DEPS_CACHE`, `JAXILITY_HIL_SSH_HOST`,
`JAXILITY_HIL_ACADOS`), as variables since the command line has no flag for
them; acados' location stays the server's. The time limit, an hour, is not
set per call; at the limit the process group is killed, but a container it
started through docker is not stopped. The tests run on the host target; the
Pi 5's board and image are reached through a tool only as refusals.

### Self-contained project: host libraries not rebuilt

`export_project` (`jaxility build --project`) copies acados' headers and the
host's shared libraries into a host build's project and links them through a
loader-relative rpath; those libraries are the local install's build,
recorded by BLAKE3, not rebuilt from the pinned source as the cross path's
archives are. A Cortex-A build's project carries the static archives that
build cross-built (ADR-018) and builds with the target's pinned compiler; it
has been built and its parity run only in the toolchain image's container on
this host (the network off, from the project's own files), not on a Pi 5.
A bare-metal target has no OCP project.

### Firmware packages: ROS 2 and PX4 generated, not built

`export_ros2_package` writes an `ament_cmake` package (a node on an
`rclcpp` wall timer) and `export_px4_module` a PX4 work-queue module
(`px4_add_module`, uORB subscriptions and publications); neither has been
built or run: this host has no ROS 2 (`colcon`, `ament`, `rclcpp`) or PX4
tree, and none is fetched. The tests check the topic mapping in the
generated code field by field, and the controller library inside both is
the host package's, which is built and run. Field paths are not checked
against the message definitions (that needs the message packages), an
indexed field of a ROS 2 sequence must already have the element, and the
API takes scalar and vector signals only (`double`). Only
`build_function` builds of a `discrete_step` are packaged; a fixed-point or
an OCP controller is not.

### FMU export: FMI 2.0 and 3.0 co-simulation, for this host and aarch64 Linux

`jaxility.fmu.export_fmu` writes co-simulation only, FMI 2.0 by default or
FMI 3.0 (`fmi_version="3.0"`): no model exchange (a step function has no
derivatives to expose) and no scheduled execution. The binary
is built for the build host (`darwin64` or `linux64`) with its compiler, and
`platforms=` adds `aarch64-linux` (the pinned aarch64 Linux compiler, in the
toolchain image) and `linux64` (`x86_64-linux-gnu-gcc` on `PATH`); any other
platform, and a build for a target other than the host, is refused. Run so
far: the macOS binary on this host, and the aarch64 Linux one in the toolchain
image's linux/arm64 container through jaxility's own FMI 2.0 master in C (not
FMPy, not a board). The `linux64` binary has not been built: this machine has
no x86_64 Linux compiler (the toolchain image builds for aarch64 only, and
nothing is downloaded), so a `linux64` FMU from jaxility is untested. FMI 2.0
names 64-bit Linux `linux64` whatever its instruction set, and an FMI 2.0
master on aarch64 Linux (FMPy's) loads its binary from `binaries/linux64/`,
so the aarch64 binary sits there: an FMU carries an x86_64 or an aarch64
Linux binary, not both (asking for both is refused by name, and a Linux
build host's own binary already has the folder, so it adds neither), and an
x86_64 Linux master finds an aarch64 binary there and cannot load it. It takes `build_function` builds of a
`discrete_step` or an `integrated_step` (Real scalars and vectors; a
fixed-point or an OCP controller is not exported). The
communication step is a whole number of the step's period (the inputs held
over it); a master cannot save or restore its state (`canGetAndSetFMUstate`
is false) or ask for directional derivatives, and a parameter's unit is not
carried. A port's unit is the model's: declared on the port or the block
behind it, or derived by jaxonomy's unit rules; a derived unit with no SI
name is written in base units (`kg.m.s-2`), and the description carries no
`BaseUnit` exponents. Run-only means no source and no model document: the
machine code still holds the model's constants, and a disassembler reads
it; the FMU is not encrypted or obfuscated.

A continuous plant is integrated at one fixed step with an explicit method
(`rk4` or `euler`), the inputs held over each step: no implicit or variable
step, so a stiff plant needs a small step, and nothing is located between
steps (a reset, a mode or a sampled block is refused by name, as
`continuous_dynamics` refuses them). The step is the caller's to state, a
whole number of nanoseconds: a plant has no sample time of its own. Its
parity is measured against the engine's run over one input held constant
(zero by default) from the model's initial state, not over the master's
inputs, each output bound by an absolute tolerance plus one relative to its
peak over the run (so an unstable plant is held to its digits, not to an
absolute distance it cannot keep). A step that holds it is searched among
divisors of the refused step, down to a thousandth, by the step's JAX run
rather than its C.

FMI 3.0 (`fmi_version="3.0"`) carries over everything above, with these
differences. Each binary sits under its platform tuple
(`binaries/aarch64-darwin/`, `binaries/aarch64-linux/`, `binaries/x86_64-linux/`),
so one FMU can carry both 64-bit Linux binaries; FMI 2.0's names
(`linux64`, `darwin64`) are refused there. The description has `Float64`
variables (a vector port still one scalar per element, not an FMI 3.0 array),
an `instantiationToken` and the independent `time` (its value reference after
the others, which are FMI 2.0's), and no `SourceFiles`: with `sources=True`
the C is listed in `sources/buildDescription.xml`. The binary exports every
FMI 3.0 function; those of model exchange, scheduled execution, event mode,
clocks, intermediate update, the FMU state and derivatives refuse with the
reason logged (`hasEventMode`, `providesIntermediateUpdate`,
`canGetAndSetFMUState`, `providesDirectionalDerivatives` and
`providesAdjointDerivatives` are false). Run so far: the host's binary
through jaxility's own FMI 3.0 master in C and through FMPy's FMI 3.0 slave,
and the aarch64 Linux one through jaxility's master in the toolchain image's
linux/arm64 container (not FMPy there, not a board). FMPy's
`supported_platforms()` helper does not list `aarch64-linux` (it knows x86_64
and i686 Linux only), though its FMI 3.0 loader opens
`binaries/<its platform tuple>/`. The `x86_64-linux` binary needs
`x86_64-linux-gnu-gcc` on `PATH`, which this machine does not have: an FMI 3.0
FMU with both Linux binaries has not been built, and asking for one is refused
naming the compiler before anything is compiled.

### Live tuning: an XCP subset on the step server and, built with it, the deployed loop

`build_tunable` puts a `discrete_step` controller's named parameters
(`params=`, as `double`) in one struct; its A2L addresses each member at its
offset (XCP's segment 0, and by `SYMBOL_LINK`) and each output, state element
and input as a `MEASUREMENT`. The step server with `--xcp-tcp` is an XCP slave
for: CONNECT, DISCONNECT, GET_STATUS, SYNCH, SET_MTA, UPLOAD, SHORT_UPLOAD,
DOWNLOAD, GET_DAQ_PROCESSOR_INFO and one dynamic DAQ list (FREE_DAQ,
ALLOC_DAQ, ALLOC_ODT, ALLOC_ODT_ENTRY, SET_DAQ_PTR, WRITE_DAQ,
SET_DAQ_LIST_MODE, START_STOP_DAQ_LIST, START_STOP_SYNCH), one ODT sampled
after each step. Left out, refused as `ERR_CMD_UNKNOWN`: GET_COMM_MODE_INFO,
GET_ID, SET_REQUEST, GET_SEED and UNLOCK (nothing is protected), the
calibration pages (SET_CAL_PAGE, GET_CAL_PAGE, COPY_CAL_PAGE: one page, the
RAM), SHORT_DOWNLOAD, MODIFY_BITS, BUILD_CHECKSUM, the block modes
(DOWNLOAD_NEXT, DOWNLOAD_MAX, UPLOAD in blocks), static DAQ, more than one DAQ
list or ODT, timestamps, prescalers (accepted, not applied), STIM, GET_DAQ_CLOCK
and every PROGRAM_* command; XCP on CAN, UDP and SxI. It listens on 127.0.0.1
only, one master at a time, and its A2L carries no `IF_DATA XCP` (the port is
the server's to say). The same subset is in the deployed runtime only when
it is built with XCP (`xcp=True`: `build_runtime_archive`,
`plan_deploy_launcher`, `deploy_tunable`; off by default, and the default
archive and launcher carry no XCP code): the launcher's `--xcp-tcp <port>`
then serves the controller's segments (the tunable build's A2L addresses,
and the loop's step count at `0x40000`), answering in the loop's own thread
before each step and sampling the DAQ list after it, so a value downloaded
reaches the next step whole and never one running. Commands queued behind a
step wait for the next tick, so a master's answer can take up to a period.
The deployed controller's inputs are held at the build's values
(`hold_inputs`): a board's I/O is not wired. A board's XCP on its network has
not been run: the deployed loop has run on this host and in the toolchain
image's linux/arm64 container, its master over the container's loopback,
not on a Cortex-A76. Proved on
the host's server and on the Pi 5's in the toolchain image's container, its
master in the image's Python over the container's loopback. A run against a
plant (`run_with_plant`) takes its changes over XCP on a host build only: a
container's loopback is reached from inside it (the image runs with no
network), so a Pi 5 build's is the scripted `jaxility.xcp.session`.

### Plant in a separate process: host-tested

`run_with_plant` is tested on the host: the controller's step server as a
local process, the plant as a Python process over a pipe. The same server
over `SshRunner.open()` is the hardware-in-the-loop path; it has not been run
against a board. A `JaxonomyPlant` advances with one `jaxonomy.simulate` call
per period (52 ms for a DC motor and 107 ms for a cart-pole, median, on this
Apple-silicon host), so the loop against it is lock-step, not real time.

A `RealTimePlant` is paced by the wall clock: the plant's RK4 step is compiled once
in its own process (jitted: 3.5 to 3.9 us a period, median; the same step
lowered to C and called from Python 15 to 19 us), and each tick's lateness,
step time, applied command, overruns and missed deadlines are recorded. What
it keeps is the host's load's. On this 12-core host at a load average of 24
to 42, other work running, no rate tried was kept: the DC motor's PI at 1 kHz
missed 913 of 2,000 deadlines and overran 389 ticks (lateness 73 ms at the
99th percentile), at 200 Hz 125 of 400 and 50; the cart-pole's LQR at 100 Hz
missed 40 to 46 of 500 and overran 8 to 17; at a load of 12 to 16 the motor's
PI kept 20 Hz and 10 Hz and missed at 50 Hz and above (the table below). The
tick's own work is 18 us at the median; the tails are the scheduler's, the
plant process descheduled for tens of milliseconds though it runs at macOS's
user-interactive QoS (a real-time class needs privilege). The timing tier (`pytest -m timing`)
judges both rates on a quiet host. The clock starts after the step server's
first answer (`RealTimeRecord.server_ready_ns`), which no tick counts: a
freshly linked server's first start, which macOS checks, took 2.2 s while
other fresh binaries were being linked and run (a load of 22), against 7 to
24 ms on later starts. A board's I/O (a bus, a serial line, GPIO) is not
wired: the plant and the step server meet in shared memory and pipes on this
machine.

A Pi 5 build's step server (`build_tunable(step, target="pi5")`) runs off the
board only in the toolchain image's container (`ContainerRunner.open`, the
container's stdin and stdout); on the board it is not wired. The co-simulation
record's `where` says it is the container's, not a Cortex-A76's. Its round
trip is the transport's, and no transport the container offers here keeps
1 kHz. Measured on this 12-core host at a load of 12 to 16, other work
running, with the DC motor's speed PI: 3,000 back-to-back steps per transport,
then runs against the motor paced by the wall clock, three at each of 1 kHz,
500, 250, 200, 100, 50, 20 and 10 Hz, each at least 100 ticks. A rate is kept
when its three runs had no missed deadline and no overrun.

| Transport | Round trip, median | 99th percentile | Fastest rate kept |
|---|---|---|---|
| The container's stdin and stdout (`docker run -i`, no network) | 0.43 to 0.58 ms | 2.2 to 7.4 ms | 10 Hz |
| A TCP port published from the container (a bridge network) | 0.24 to 0.50 ms | 1.6 to 6.1 ms | 20 Hz |
| A Unix socket on the bind mount | not offered: macOS cannot connect to a socket made inside Docker's VM | | |
| The host's own step server, for comparison | 9 to 18 us | 31 to 40 us | 20 Hz |

At 1 kHz the container's stdin missed 237 to 1,435 of 2,000 commands, a TCP
port 235 to 1,414, the host's own server 130 to 1,138: at this load the
host's scheduling costs ticks too. The step server stays on the container's
stdin: a TCP port keeps one rate more but puts the container on a network,
and neither comes near 1 kHz. `RealTimePlant(..., wall_period_s=)` runs a
controller at its own period over a slower clock (a 1 kHz controller paced
at 10 Hz runs at a hundredth of real time), so its loop can be judged where
the transport keeps up; that says nothing of its timing at 1 kHz. The
container's numbers say nothing of the Pi 5's.

### Fixed point: what converts

`to_fixed_point` takes add, subtract, multiply, division by a constant,
max/min (limits), abs, squares, constant matrix products and static reshapes;
division by a signal, traced `cond` / `where`, comparisons and integer casts
are refused by name (so jaxonomy's `clamping` anti-windup does not convert;
`back_calc` does). The error bound is rigorous but can be loose: it holds
while every float signal stays inside its analyzed range (stated, or recorded
over the inputs given) and does not see a plant's stability. Constants round
to nearest; values past a range saturate at the format's limit (the range
widened to a power of two), not at the stated bound. The C uses `int64_t`
products, which a Cortex-M0 computes with integer helpers. Word lengths are 16
or 32 bits, set per input and output (`word_lengths=`); an intermediate takes
the widest word it reads, and an array signal has one format for all its
elements (a state vector's format is set by its widest element).
`propose_word_lengths` chooses them for a stated tolerance per output, but
only between 16 and 32 bits for inputs and outputs, by a greedy narrowing from
every signal at 32: the result is one no single signal can be narrowed from,
not the fewest bits overall, and its certificate is the run bound above, with
the same premise (the float signals stay inside their analyzed ranges).
Within a step, correlated errors cancel and a value's error is capped by its
format, so a 1 kHz PI with back-calculation anti-windup whose recorded run
never saturates is bounded by a fixed amount a step (about 34 µV at 32 bits
over 3,000 samples). Between steps a fed-back state's error is carried by
the loop's own map where every operation from the state to the fed-back
output is linear in it (a state-space controller, an observer, a filter), so
a loop that contracts is bounded a block of steps at a time: a damped
rotation (spectral radius 0.99, ranges of ±20) stays within 143 LSBs at 32
bits over 3,000 steps, the integer run's worst 12 LSBs. A state whose way
back passes a `clip`, a `min`, a `max` or an `abs` (at most 8 of them) is
carried by the loop's maps at their vertices, each a factor of at most one:
when one quadratic norm contracts at every vertex (verified by Cholesky
factorizations with a margin for their rounding), the state is bounded in
that norm across steps, a resonant controller with back-calculation
anti-windup within 108 times its integer run's worst at 16 bits (0.0135
against 1.56 element by element). That norm is coarser than the linear
loop's block bound (about `1 / (1 - rho)` of a step's own error). A loop
that does not contract at a vertex (the back-calculation PI, an integrator
while its command is inside the limit), a product of signals on the way
back, or a state of more than 16 elements keeps the element-by-element
bound, which can grow by a factor a step though the loop contracts. The
linear block bound looks for a contracting block of at most 512 steps; a
slower loop keeps the element-by-element bound. A refused tolerance states the
whole run's bound and the longest run that holds (`FixedPointBoundError`).

### Static checks: the host's checkers only

`check_generated_c` runs the compilers' analyzers and strict warnings, and
`cppcheck` / `clang-tidy` only when installed (they are not shipped or
fetched). No coding-standard rule set is checked. CasADi's generated C
draws `-Wunused-parameter` and `-Wmissing-prototypes` findings (its entry
points and their header), which a build must justify, by rule or finding by
finding.

### Placement: cores, buses and chains, by bounds

`jaxility.schedule.place` assigns periodic tasks to cores (pinned, or first
fit by utilization; rate-monotonic priorities, response-time analysis with
deadlines at most the period). A bus is a point-to-point link of stated
latency and bandwidth, first in, first out; its messages are counted once
each (the bound holds only while the bus delivers one of each between two
sends of every producer on it, which is checked), with no priorities,
arbitration, framing overhead or shared medium among more than two cores. A
chain's latency, from the first task's sample, is the sum-of-periods bound
for unsynchronised tasks reading the last value: safe, and loose for tasks
whose releases are aligned; the wait of a change for the first sample, data
age, logical execution time and time-triggered offsets are not modelled. On
a core, blocking, release jitter and context-switch cost are not modelled;
execution times are a
`BenchRecord`'s `solve.max_ns` (the worst measured cycle of a run against a
plant, or the worst pass of `bench_step`'s warm loop on the build host), not
a WCET analysis. `bench_step` times host builds only: a pass's time per step
averages its steps, and the host is not the target.

### Tolerance rows of families with no HIL

Every target family has equivalence rows, but only `cortex-a76`'s were
measured (on a Pi 5). The other Arm families' rows (`cortex-a55`, `cortex-m4`,
...) copy them and say so in their `rationale`; each is re-derived when its
HIL lands. A caller can state a tighter bound per signal (`tolerances=`).

### Extended target families in `_FAMILY_CFLAGS`

The whole **aarch64-linux lane now cross-compiles** (T-114): `_FAMILY_CFLAGS`
carries A-profile rows for `cortex-a76`, `cortex-a55`, `cortex-a78`,
`cortex-a710`, `neoverse-n1`, and `qualcomm-iq10` — they share one toolchain
and differ only by `-mcpu`, each with a real ELF `.so` Tier-B compile test.

**Still missing** `_FAMILY_CFLAGS` cross-compile rows:
- **Apple Silicon** (`apple-silicon`) — cross-Apple-Silicon dispatch needs the
  Universal2 / clang refinement noted under "Apple clang version regex".
- **Bare-metal Cortex-M beyond `cortex-m4`** and the **NPU codegen** families
  (Ethos-U, Hexagon) are separate lanes, not a missing cflags row — see the
  Cortex-M (T-052) and NPU-codegen gaps.

Calling `plan_cross_compile` for a family without a row still raises
`TargetError("no cross-compile cflags registered for target family ...")`
naming the table to extend (loud-fail keeps it from shipping by accident).

---

## Manifest / toolchain pin gaps

### Real `acados` ToolchainPin

**Closed (A6).** `Manifest.toolchain_versions` now records
`"acados-template"` and `"acados-library"` separately via the
detection in `jaxility.manifest.toolchain_detect`. Pinned upstreams
are importable constants
(`JAXILITY_ACADOS_TEMPLATE_PIN`, `JAXILITY_ACADOS_LIBRARY_PIN`).
The `acados_template` Python interface's silent `"unknown"` fallback
is gone; detection raises `ToolchainError` when the package is
missing, and the C-library detection returns a self-explaining
`library-unknown:<reason>` marker when the local source tree is
absent — never a silent placeholder.

### Arm GNU toolchain SHA-256 not yet pinned

PI5 and all extended Arm toolchain pins carry the `UNVERIFIED_SHA256`
sentinel (`expected_sha256="unverified"`) — no real archive/binary hash
is pinned yet, so toolchain-acquisition integrity is **not enforced**.

What T-112 *did* close: the cross-build no longer silently implies the
toolchain was checked. `cross_build_for_target` calls
`resolve_toolchain_integrity`, which records
`toolchain-integrity:<binary>` in the manifest as `"unverified"` (loud,
not silent) and — the moment a real SHA-256 is pinned — verifies the
installed binary and **hard-fails the build on a mismatch**. So the
verified path is wired and enforced; what remains is pinning the actual
hashes (host-specific per Arm release) for the shipped targets.

**Tracked in:** `resolve_toolchain_integrity` / `verify_toolchain_integrity`
(`jaxility.builder_cross`); PI5 + extended-targets pins.

### Apple clang version regex

`APPLE_SILICON.toolchain.version_regex` matches the Apple-clang
banner, not LLVM upstream. Cross-Apple-Silicon dispatch (Universal2
shells) will need refinement before macOS becomes a real deployment
target.

---

## Learned-policy lane

Later-roadmap work; in progress (T-040 landed).

- **JAX → ONNX export** (T-040) — **landed for the smooth-MLP subset.**
  `jaxility.policy.export_policy_to_onnx` handles dense layers
  (`dot_general` → `MatMul`), biases, and smooth activations (`tanh` /
  `sigmoid` / `relu`). **Still out of scope here:** basic CNN/RNN ops
  (conv, pooling, GRU/LSTM cells) — the next T-040 increment; and
  **transformers** (attention, layernorm), deferred to v0.2. Exports are
  single-observation (unbatched); a batched export path is not wired.
  Unsupported primitives raise `CoverageError` (no silent mis-export).
- **ONNX → LiteRT / ExecuTorch** (T-041) — **landed.** LiteRT
  (`jaxility.policy.litert`, `onnx2tf` → `.tflite`) is the priority path and is
  parity-verified (~7e-8 vs ONNX in the `[litert]` env); ExecuTorch
  (`jaxility.policy.executorch`) is the parallel path with the same interface.
  The converters are external toolchains gated behind the `[litert]` /
  `[executorch]` extras (the acados pattern). **Still out of scope here:**
  ExecuTorch parity is verified only where its (heavy) torch+executorch tooling
  is installed; a per-target op-coverage table beyond the smooth-MLP set lands
  with the CNN/RNN handlers (T-040).
- **Quantization recipes** with parity tests (T-042) — **landed.**
  `jaxility.policy.quantize` ships `float16` / `dynamic_int8` (verified ~3.4e-4
  / ~7.6e-3 vs float32) and `static_int8` (full-integer, representative-dataset
  calibration). Each has a documented degradation budget; parity checks against
  it. **Still out of scope here:** `static_int8` full-integer output is
  model-dependent (onnx2tf skips it for some small MLPs) — the recipe fails
  loudly rather than falling back; broad static-int8 coverage + on-target int8
  benchmarks are the follow-up.
- **Dual-path runtime composition** (acados MPC + learned policy,
  T-043) — **landed.** `jaxility.compose.CompositionPlan` + `arbitrate`
  declare the rates, arbitration mode, named `SafetyEnvelope`, and fallback;
  the arbiter always clamps into the envelope and falls back to the MPC on
  timeout / envelope breach (invariant 8). **Still out of scope here:** the
  on-target C arbiter (T-044 mirrors this reference in the runtime), and the
  ADR-017 L4CasADi embedded-learned-function sub-lane (Proposed; not adopted —
  the composition is tooling-agnostic).
- **Cartpole dual-path demo on Pi 5** (T-044) — **landed.**
  `jaxility.compose.codegen` emits a C binary (acados MPC + embedded MLP policy
  + T-043 arbiter); the **composition runs + HIL-matches on a real Pi 5** and
  the **fallback is exercised in HIL** (host). **Still out of scope here:** the
  on-Pi run embeds the MLP forward in C (not the LiteRT runtime — that path is
  T-041), and the policy is a small fixed MLP, not a trained one (training is
  upstream, out of Jaxility scope per CONTEXT).

The `NPUFamily.APPLE`, `NPUFamily.QUALCOMM`, `NPUFamily.ETHOS_U55`,
`NPUFamily.ETHOS_U65` *labels* exist on the extended target rows; the
**codegen** for any of them does not.

### Prior art: L4CasADi for embedded-learned-function MPC

For the distinct case of an MPC whose cost-to-go, terminal value, or
contact-dynamics block is itself a learned model evaluated *inside*
the OCP each SQP iteration, **[L4CasADi](https://github.com/Tim-Salzmann/l4casadi)**
is the closest prior art. It compiles PyTorch models into C++ shared
libraries that acados loads via the
`ocp.solver_options.model_external_shared_lib_dir` /
`...shared_lib_name` external-function hook, handles
Jacobian/Hessian generation, and has solved the CMake + scikit-build
packaging surface. MIT-licensed, v2 just shipped, 575★, actively
maintained.

**Status in Jaxility:** ADR-017 (Proposed) records the integration
shape — depend on or vendor L4CasADi rather than re-deriving its
FFI seam from scratch — and routes the JAX side through
`JAX → ONNX → torch (or direct torch alongside JAX) → L4CasADi → acados`.
Implementation gates on owner approval of ADR-017.

L4CasADi's source restriction is PyTorch-only. The standalone
learned-policy lane (T-040..T-042; policy runs *alongside* the
acados controller, not embedded in the OCP) is unaffected and
still goes JAX → ONNX → LiteRT/ExecuTorch.

---

## Open questions still pending

These are tracked in `AGENTS/DECISIONS.md` as `OQ-*` rows. They block
specific later work but do not affect the shipped structural
claims:

- **OQ-4** — Apple Neural Engine programming interface (non-CoreML
  codegen path). `APPLE_SILICON.npu.peak_tops` is conservatively 0.0
  until this resolves.

OQ-1..OQ-3 and OQ-5 are closed by their respective ADRs. OQ-6 was
closed by ADR-015 (CI install via `--no-deps`).

---

## What is *not* a gap

For clarity, these are **not** gaps — they are deliberate design
decisions:

- **Data-only Targets** (no per-Target subclasses) is ADR-003. Adding
  a new SoC is a `Target(...)` row, never a class.
- **CasADi as the JAX → acados bridge** is ADR-001. CasADi is the
  symbolic boundary, not a deferred decision.
- **BLAKE3 hash chain** for the manifest is ADR-005, not an
  artefact of `hashlib` being unavailable.
- **`extra="forbid"` + `frozen=True`** on every Pydantic model is the
  loud-fail invariant 7, not paranoia.
- **No silent fallback in the coverage table** is invariant 7.
  `assert_supported` raises `CoverageError`; it never returns a
  best-guess answer.

If something in this list reads like a bug to you, file an issue —
the doc is wrong, not the code.

---

For the **load-bearing list of things Jaxility does guarantee**, see
[`CLAIMS.md`](CLAIMS.md).
