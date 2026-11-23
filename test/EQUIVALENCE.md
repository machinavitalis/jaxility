# Jaxility — Numerical equivalence contract

This document is the human-readable tolerance contract for the
numerical equivalence check (invariant 1, `AGENTS/CONTEXT.md`). The
machine-readable source of truth is
[`jaxility/testing/tolerances.py`](../jaxility/testing/tolerances.py)
(`TOLERANCE_TABLE`); the tests in
[`test/unit/test_equivalence.py`](unit/test_equivalence.py) assert the
two stay in sync.

If you change a tolerance — loosening or tightening — the change
travels through PR review with a justification in the `rationale`
field of the `Tolerance` row *and* a corresponding line in this file.
There are no magic numbers (`PATTERNS §7.4`).

## Lookup key

The tolerance lookup is `(target_family, dtype, quantity)`:

- **`target_family`** — the SoC family identifier
  (`mock-cortex-a`, `mock-cortex-m`, `cortex-a76`, `cortex-m7`, ...).
  Lookup is exact. Every Cortex-A76 deployment shares the
  `cortex-a76` family bounds.
- **`dtype`** — `"float32"` or `"float64"`. `float32` is the
  embedded-default precision and gets correspondingly looser bounds
  than `float64`.
- **`quantity`** — the trajectory key
  (`joint_position`, `joint_velocity`, `actuator_torque`, ...).

A miss raises `KeyError`. Adding a quantity is a deliberate
table entry, not a silent default.

## Grades

The `grade` field on a `Tolerance` documents the *intent* of the bound:

| Grade           | Meaning                                                                                                            |
|-----------------|--------------------------------------------------------------------------------------------------------------------|
| `bit-exact`     | Bit-identical floats. Used only for content hashes and integer-coded quantities; not for floating-point quantities. |
| `ulp-bounded`   | Within a small ULP count of the source. Embedded-default for properly-implemented codegen on a single precision.    |
| `approximate`   | Engineering-tolerance level. Used for cross-precision comparisons (source `float64` vs. candidate `float32`).       |

## Mock-target entries (mock targets only)

The mock-target rows cover only the mock targets. Real-target entries
land with the corresponding target profile.

### `mock-cortex-a` × `float64`

The mock pipeline (T-015) runs at `float64` by default; bounds
are tight because the candidate just wraps the source JAX in a
function-call interface.

| Quantity            | abs_tol   | rel_tol   | Grade         | Rationale                                                                                |
|---------------------|-----------|-----------|---------------|------------------------------------------------------------------------------------------|
| `joint_position`    | `1e-12`   | `1e-10`   | `ulp-bounded` | Mock pipeline wraps source JAX in float64; mirrors JAX's own jit ULP envelope.           |
| `joint_velocity`    | `1e-10`   | `1e-9`    | `ulp-bounded` | Velocities accumulate one integration step of position error; one OOM looser than position. |
| `actuator_torque`   | `1e-10`   | `1e-9`    | `ulp-bounded` | Actuator outputs are linear in state at the mock layer; same envelope as joint_velocity. |

### `mock-cortex-a` × `float32`

Cross-precision (source at `float64`, candidate at `float32`); looser
to reflect single-precision rounding accumulation.

| Quantity            | abs_tol  | rel_tol  | Grade         | Rationale                                                                                 |
|---------------------|----------|----------|---------------|-------------------------------------------------------------------------------------------|
| `joint_position`    | `1e-5`   | `1e-4`   | `approximate` | float32 candidate vs. float64 source; reflects single-precision rounding accumulation.    |
| `joint_velocity`    | `1e-4`   | `1e-3`   | `approximate` | float32 velocity inherits one extra integration step of float32 noise.                    |
| `actuator_torque`   | `1e-4`   | `1e-3`   | `approximate` | float32 actuator outputs; matches velocity bound at mock scale.                           |

### `mock-cortex-m` × `float32`

Embedded-default precision. Bounds are identical to `mock-cortex-a` ×
`float32` because the *mock* layer does not introduce target-specific
drift; the divergence between Cortex-A and Cortex-M shows up at the
real-codegen layer.

| Quantity            | abs_tol  | rel_tol  | Grade         | Rationale                                                                       |
|---------------------|----------|----------|---------------|---------------------------------------------------------------------------------|
| `joint_position`    | `1e-5`   | `1e-4`   | `approximate` | Identical to mock-cortex-a float32; mock layer does not differentiate yet.      |
| `joint_velocity`    | `1e-4`   | `1e-3`   | `approximate` | Matches mock-cortex-a float32 joint_velocity; mock target does not differentiate. |
| `actuator_torque`   | `1e-4`   | `1e-3`   | `approximate` | Matches mock-cortex-a float32 actuator_torque; mock target does not differentiate. |

## Host build path entries

The host build path (T-026) runs the full JAX → CasADi → acados pipeline
and produces a real shared library. Equivalence is checked against a
JAX-side ERK4 forward simulation. Both backends compute at `float64`,
but they do not agree to ULP because acados defaults to multiple ERK
sub-steps per OCP stage while the JAX reference does a single ERK4
step. The bound is therefore **engineering-tight**, not ULP-tight, on
the host build path.

Tightening to ULP is a **T-027 follow-up**: configure the JAX
integrator to mirror acados' sub-step count and the bound drops to the
single-step round-off envelope. The HIL gate (T-033) replaces
the JAX reference with a sim-locked target run, at which point the
relevant comparison is "did codegen drift between host and target",
not "did the JAX integrator match the host integrator", and the ULP
envelope returns.

### `host-darwin` × `float64` and `host-linux` × `float64`

Identical rows for the two host families because the host build does
not distinguish darwin from linux at the dynamics layer.

| Quantity            | abs_tol   | rel_tol  | Grade         | Rationale                                                                                              |
|---------------------|-----------|----------|---------------|--------------------------------------------------------------------------------------------------------|
| `joint_position`    | `1e-2`    | `3e-1`   | `approximate` | Host build at float64; bound reflects integrator-step mismatch between acados sub-stepping and JAX RK4. |
| `joint_velocity`    | `5e-2`    | `5e-1`   | `approximate` | Velocity inherits one extra integration step of integrator-mismatch error; ~5× looser than position.     |
| `actuator_torque`   | `1e-10`   | `1e-9`   | `ulp-bounded` | Controls round-trip through LINEAR_LS cost without passing through the integrator; ULP envelope holds.   |

### `jax-casadi` × `float64` (translation stage)

The `jax_to_casadi` stage of a translation-validation report
(`jaxility.testing.validate_translation`): one ERK4 step of the CasADi
function the JAX dynamics were translated to against one of the JAX source,
from every state of the solved trajectories under its control. Same
arithmetic in another evaluator, so the bound is the `mock-cortex-a` ×
`float64` ULP envelope. Step by step rather than a rollout: over a 20-step
rollout the so100 arm's two evaluators drifted 1.2e-11 apart (rounding
amplified through the plant), where one step from the same state differs by
9.2e-15 at states up to 4.25.

| Quantity            | abs_tol   | rel_tol   | Grade         | Rationale                                                                     |
|---------------------|-----------|-----------|---------------|-------------------------------------------------------------------------------|
| `joint_position`    | `1e-12`   | `1e-10`   | `ulp-bounded` | CasADi translation vs JAX source under one ERK4 integration.                  |
| `joint_velocity`    | `1e-12`   | `1e-10`   | `ulp-bounded` | Same regime as `joint_position`.                                              |
| `actuator_torque`   | `1e-12`   | `1e-10`   | `ulp-bounded` | Both sides get the same control sequence; a difference is a mapping bug.      |

### `acados-c-host` × `float64` (compiled stage)

The `casadi_to_acados_c_host` stage of a translation-validation report: the
acados C compiled for the build host, solved to convergence from each initial
state of a sweep (the spec's, then one either side of it along each state, by
`0.1 * max(1, |x0_i|)`). Each step of its solved trajectory is compared with one
step of the JAX source from the same state under the same control, integrated
as acados integrates (a 4-stage ERK and its sub-steps; any other integrator
leaves the stage not covered, with why). The solved states sit within the
solve's equality residual of the trajectory their controls give, so the report
adds that residual to each row's `abs_tol`; the rows bound what the compiled C
adds beyond it.

Measured over the controllers the tests build, every start of each sweep
judged (the other starts warm from the spec's solve): the mass-spring-damper
LQR (5 starts, the largest residual 2.0e-12), the LQR and the tracking MPC on a
cart-pole (9 each; 5.3e-12, 1.3e-13), the WBC on a 2-DOF manipulator (9;
1.4e-15), the centroidal MPC (13; 1.1e-12), the multi-contact centroidal MPC
(19; 6.8e-12), the drawn cart-pole swing (9; 4.6e-14) and the cart-pole drawn
with products under an SQP solver (9; 2.5e-13). Beyond the residual the
largest difference is 8.9e-16 on velocity (the drawn cart-pole swing, about 4
ULPs at 1), at most 0 on position and the controls: `abs_tol` is about 11
times that, `rel_tol` about 4,500 ULPs for larger states. A source with a 25 %
stiffness error is 3e-5 off on position in one step of the
mass-spring-damper: it fails this stage as well as `jax_to_casadi`. (These
rows replace the host families' engineering-grade rows, `1e-2` absolute,
which that error passed.)

| Quantity            | abs_tol   | rel_tol   | Grade         | Rationale                                                                                     |
|---------------------|-----------|-----------|---------------|-----------------------------------------------------------------------------------------------|
| `joint_position`    | `1e-14`   | `1e-12`   | `ulp-bounded` | Compiled acados C vs the source, one step from the same state; beyond the residual at most 0.  |
| `joint_velocity`    | `1e-14`   | `1e-12`   | `ulp-bounded` | Beyond the solve's residual at most 8.9e-16 (about 4 ULPs at 1): about 11x margin.             |
| `actuator_torque`   | `1e-14`   | `1e-12`   | `ulp-bounded` | Both sides are given the solved controls; a difference is a mapping bug.                       |

## HIL entries (real silicon)

The HIL gate (T-033) runs the deployed artifact on the real target —
the Raspberry Pi 5 / Cortex-A76 launch hardware — and compares it,
step-locked, against the host reference simulation. The candidate
executes at the embedded-default `float32` precision; the host
reference is `float64`. The bound is **engineering-tight**, dominated
by single-precision rounding accumulated over the control horizon, not
by integrator mismatch (the T-033 fixture and its host reference share
the same explicit-Euler recurrence exactly).

These rows are measured against the deterministic HIL fixture
(`test/hil/fixtures/cartpole_hil.c`), which stands in for the generated
acados controller until T-034. When the real shim lands it emits the
same trace contract and these bounds tighten toward the ULP envelope as
the integrators are matched.

### `cortex-a76` × `float32`

| Quantity            | abs_tol  | rel_tol  | Grade         | Rationale                                                                                          |
|---------------------|----------|----------|---------------|----------------------------------------------------------------------------------------------------|
| `joint_position`    | `5e-4`   | `2e-2`   | `approximate` | float32 artifact on Cortex-A76 vs float64 host reference; single-precision accumulation over a few hundred 1 kHz Euler steps on a decaying plant. |
| `joint_velocity`    | `1e-3`   | `2e-2`   | `approximate` | Angular rate carries one extra integration step of float32 noise; ~2× looser than joint_position.   |
| `actuator_torque`   | `5e-3`   | `2e-2`   | `approximate` | Actuator command is a fixed linear gain on the state, so it amplifies the state's float32 error by the gain magnitude. |

### `cortex-a76` × `float64`

The real **acados controller** HIL (T-034). The candidate is the generated
closed-loop binary — acados OCP control + acados sim (ERK) plant, at acados'
native `float64`. The source is the host closed loop: the same acados control
with a JAX ERK4 plant. **Measured host-vs-host divergence is ~1e-14 (ULP)** —
acados' ERK sim integrator matches the JAX ERK4 reference and the Python and C
codegen agree bit-for-bit — so the bound is **ULP-bounded, not engineering
tolerance**. The `1e-9` / `1e-7` envelope sits ~5 orders above the measured
host floor to carry cross-architecture libm (`sin`/`cos`) and FMA-contraction
differences on real Cortex-A76, to be re-confirmed when the on-Pi gate lands
(T-036). A looser bound would hide real codegen divergence. Quantities follow
the nx=4 Cartpole layout (`joint_position`/`joint_velocity` are 2-vectors).

The `c_cross_compile_target` stage of a translation-validation report judges
by these rows too, plus its solves' equality residual: the C cross-compiled
for the Pi 5, solved over the sweep in the toolchain image's linux/arm64
container (not a Cortex-A76), each step against one step of the source. On
the mass-spring-damper LQR (5 starts) the container's solves took the host's
iterations, their controls within 7e-16 of the host's, and the largest
differences were the host stage's: 1.0e-13 on position, 2.0e-12 on velocity
(the solve's equality residual, 2.0e-12), 0 on the controls.

| Quantity            | abs_tol  | rel_tol  | Grade         | Rationale                                                                                          |
|---------------------|----------|----------|---------------|----------------------------------------------------------------------------------------------------|
| `joint_position`    | `1e-9`   | `1e-7`   | `ulp-bounded` | Closed-loop acados controller vs host acados control + JAX ERK4 plant; measured ~1e-14 host-vs-host, bound carries cross-arch libm/FMA margin for Cortex-A76. |
| `joint_velocity`    | `1e-9`   | `1e-7`   | `ulp-bounded` | Same closed-loop ULP regime as joint_position.   |
| `actuator_torque`   | `1e-9`   | `1e-7`   | `ulp-bounded` | Control round-trips through the acados solve without an extra integration step; same ULP regime. |

### Families with no HIL run yet (rows mirror `cortex-a76`)

Every other target profile's family — `cortex-a55`, `cortex-a78`,
`cortex-a710`, `neoverse-n1`, `qualcomm-iq10`, `apple-silicon`,
`cortex-m4`, `ethos-u55`, `ethos-u65` — carries the `cortex-a76` rows at
both `float32` and `float64`, for `joint_position`, `joint_velocity` and
`actuator_torque`, with the same `abs_tol`, `rel_tol` and grade. The
generated C and the IEEE-754 arithmetic at each dtype are the same; nothing
has been measured on these chips (no HIL run on them yet), and each row's
`rationale` says so. A family's rows are re-derived when its HIL lands.

## Tolerances stated by the caller

A comparison of signals the table does not name (a speed controller's
`speed` and `voltage`, say) does not need a table row:
`compare(..., tolerances={"voltage": Tolerance(abs_tol=..., rel_tol=...)})`
(or an `(abs_tol, rel_tol)` pair) states the bound for that comparison, and
`run_hil` takes the same argument. A stated bound replaces the table's row
for that signal; it is recorded on the report (`rationale` "stated by the
caller" unless given).

## Violation rule

A quantity fails the equivalence check when **both** the per-step
absolute and per-step relative errors exceed their tolerances at the
same step:

```
per_step_abs_error > tolerance.abs_tol AND per_step_rel_error > tolerance.rel_tol
```

This avoids two pathologies:

- Pure relative-error overshoot at very small absolute magnitudes
  (e.g., a quantity near zero) — that's numerical noise, not a real
  divergence.
- Pure absolute-error overshoot at very large absolute magnitudes
  (e.g., a quantity in the millions of units) — that's a real
  divergence we *do* want to catch; the relative-error gate is
  permissive at large scale.

The first time step where the conjunction holds is the
`first_violation_step` on the report. A failed quantity's `suggestion`
reports only what the comparison measured: that step and its error against
the bound, the largest error and its step, how many steps exceed the bound,
and whether the error grows, shrinks or holds after the first violation.

## How to add a quantity

1. Decide the `(target_family, dtype, quantity)` it applies to.
2. Add a row to `TOLERANCE_TABLE` in
   [`jaxility/testing/tolerances.py`](../jaxility/testing/tolerances.py)
   with a one-line `rationale`.
3. Add the corresponding row in this document under the right
   subsection (creating the subsection if needed).
4. Run the test suite — the cross-check test enforces parity between
   the table and this document.
5. PR title `T-NNN: extend equivalence contract for <quantity>` so
   review history records the change.

## How to add a target

A new target family in `TOLERANCE_TABLE` is a later-roadmap task. The
review checklist:

- Real bound numbers come from running the lowering pipeline on the
  reference robot zoo and observing the actual drift, not from
  guessing.
- A new family always lands with bounds that are *no looser* than the
  embedded-default `cortex-a76`-equivalent without a documented
  hardware reason in `rationale`.
- The `grade` reflects what the codegen produces, not what we wish it
  produced. Wishful grading is a CI failure.

## Cross-reference

- `AGENTS/CONTEXT.md` invariant 1 — equivalence is a build gate.
- `AGENTS/DECISIONS.md` ADR-007 — equivalence runs on host first,
  target second.
- `AGENTS/PATTERNS.md` §7 — test patterns;
  §7.4 — tolerances from this table.
