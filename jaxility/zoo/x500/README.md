# X500 — Jaxility zoo entry

A 2.06 kg PX4 development quadrotor. **Nominal values, not calibrated.** The
controller is generated code that has been exercised in simulation only; it has
not run on a board or flown.

| Field      | Value                                                       |
|------------|-------------------------------------------------------------|
| Name       | `x500`                                                      |
| Source     | Jaxterity `zoo.x500` (`JaxteritySource.from_robot`)         |
| Needs      | a jaxterity newer than 1.4.0 (1.4.0 has no `zoo.x500`)      |
| Targets    | `host`, `pi5` (`mock-cortex-a` in the registry)             |
| Controller | TrackingMPC, controls = four rotor thrusts, rotor speeds out |
| License    | MIT (this entry); the robot model is BSD-3-Clause (PX4/PX4-gazebo-models, vendored in Jaxterity) |

```bash
jaxility build x500 --target host --project x500_project
```

## Model

```
state   = [ pos(3), quat_wxyz(4), v_world(3), omega_body(3) ]   # 13
control = [ T1, T2, T3, T4 ]                                    # N
```

World z up; body x forward, y left, z up. Rotors in PX4 "Quadrotor X" order:
front-right, rear-left, front-left, rear-right. The rotor geometry turns the
four thrusts into collective thrust and body moments, and the rigid body is the
one the Crazyflie entry uses (closed form, ADR-016). Mass and inertia are read
from the robot. Each thrust is bounded between 0 and `K_F · MAX_SPEED²`
(8.55 N). The input cost is about the hover thrust per rotor. Horizon: 20
stages of 50 ms, one real-time iteration per call.

## Using the controller

The build writes `x500_controller.c` and `.h` beside the solver; a project
(`--project`) compiles them into its solver library.

```c
x500_controller *c = x500_controller_create();
x500_controller_set_reference(c, x_ref);           /* 13 doubles, any distance */
status = x500_controller_step(c, state, speeds);   /* speeds: 4, rad/s */
send_to_motors(speeds);                            /* written on every call */
x500_controller_free(c);
```

### What is tracked

`set_reference` takes any setpoint. On every call the solver tracks that
setpoint brought within reach of the present state, so a far one is approached
at a steady pace. The horizontal and vertical parts are limited separately: a
slanted move is not a straight line.

| Name                            | Default   | Limits, in the tracked reference      |
|---------------------------------|-----------|---------------------------------------|
| `X500_CONTROLLER_REACH_XY_M`    | 1.0 m     | horizontal distance from the vehicle  |
| `X500_CONTROLLER_REACH_UP_M`    | 1.0 m     | distance above the vehicle            |
| `X500_CONTROLLER_REACH_DOWN_M`  | 1.0 m     | distance below the vehicle            |
| `X500_CONTROLLER_SPEED_XY_M_S`  | 2.0 m/s   | the setpoint's horizontal velocity    |
| `X500_CONTROLLER_SPEED_Z_M_S`   | 2.0 m/s   | the setpoint's vertical velocity      |
| `X500_CONTROLLER_TILT_RAD`      | 0.45 rad  | the setpoint's tilt                   |
| `X500_CONTROLLER_YAW_REACH_RAD` | 0.8 rad   | the setpoint's heading from the vehicle's |
| `X500_CONTROLLER_RATE_RAD_S`    | 1.5 rad/s | each of the setpoint's body rates     |

Where the numbers come from: at full speed the rotors lift 34.2 N against a
weight of 20.3 N, so the height can be held up to a tilt of 0.94 rad. A 1 m
reach is flown in simulation with about half of that (0.49 rad, and about
2 m/s); a 2 m reach took 0.86 rad. The tilt and speed limits on the setpoint
itself are set to what such a step uses.

These limit what is tracked. Nothing constrains the vehicle's own speed or tilt.

### A steady push

Wind, or a mass the model has wrong, leaves the vehicle short of its setpoint.
After 1 s of holding (the setpoint's position unchanged, the vehicle within
0.5 m of it and slower than 0.1 m/s), `step` sums the shortfall into the tracked
position (1 /s, at most 0.3 m on each axis). The wait keeps the start of a short
step from being taken for a push. Time is counted in calls of
`X500_CONTROLLER_PERIOD_S`. The sum comes on top of the reach above and is kept
while moving.

### What is not trusted

- **A vehicle in an upset.** The solver is not run on a vehicle tilted past
  `X500_CONTROLLER_GUARD_TILT_RAD` (the body's z axis that far from the world's
  up, at any heading), or rolling and pitching faster than
  `X500_CONTROLLER_GUARD_RATE_RAD_S` (the two rates together; yaw is not
  counted). The return is -1, and the last plan is dropped: the fallback law
  answers from the first such call.
- **A quadratic program stopped at its iteration limit.** acados calls the
  solve a success; the program's own status says otherwise. The return is 2.
- **An answer that is not a number.** The return is -1.

The last two are answered like any failed solve, from the last plan first. An
upset is not, because the plan was solved for a motion the vehicle no longer
has.

The solver is run again once the tilt is under
`X500_CONTROLLER_RESUME_TILT_RAD` and the roll and pitch rates under
`X500_CONTROLLER_RESUME_RATE_RAD_S`, and then as soon as the vehicle sinks no
more than `X500_CONTROLLER_RESUME_SINK_M_S` faster than
`X500_CONTROLLER_DESCENT_M_S`, or after `X500_CONTROLLER_RESUME_WAIT_S` of such
calls, for a fall the law cannot slow.

Short of thrust (the lift below, under `X500_CONTROLLER_RESUME_YAW_LIFT`) there
is one more condition: while the vehicle yaws faster than
`X500_CONTROLLER_RESUME_YAW_RAD_S` it is not given back until
`X500_CONTROLLER_RESUME_YAW_WAIT_S` of such calls. The solver, on nominal
values, spends on stopping the turn thrust that the fall needs.

| Name                                 | Default   |                                  |
|--------------------------------------|-----------|----------------------------------|
| `X500_CONTROLLER_GUARD_TILT_RAD`     | 1.2 rad   | tilted past it, no solve         |
| `X500_CONTROLLER_GUARD_RATE_RAD_S`   | 8.0 rad/s | rolling and pitching past it too |
| `X500_CONTROLLER_RESUME_TILT_RAD`    | 0.6 rad   | to be given back: under this     |
| `X500_CONTROLLER_RESUME_RATE_RAD_S`  | 2.0 rad/s | and under this                   |
| `X500_CONTROLLER_RESUME_SINK_M_S`    | 1.3 m/s   | and sinking at most this faster than the descent |
| `X500_CONTROLLER_RESUME_WAIT_S`      | 1.0 s     | or this long after the first two |
| `X500_CONTROLLER_RESUME_YAW_LIFT`    | 0.9       | short of thrust: lift under this |
| `X500_CONTROLLER_RESUME_YAW_RAD_S`   | 1.0 rad/s | then yawing under this too       |
| `X500_CONTROLLER_RESUME_YAW_WAIT_S`  | 2.0 s     | or this long                     |

### How an upset is recovered

By the fallback law, in stages: stop the turn and level, slow the fall, and
then hand back to the solver, which returns to the setpoint. Besides levelling,
braking and descending, the law:

- pushes up with as much as 1.5 times the weight to slow a fall (at most 3.6 of
  the four rotors' thrust, so that some is left to turn with; more as the
  vehicle gives less, see below);
- past 90°, with the vehicle rolling or pitching away from level faster than
  8 rad/s and yawing under 4 rad/s, goes on round instead of back;
- leads the roll and pitch moments against the yaw rate: without that, a fast
  yaw leaves them behind the turn they ask for.

### The thrust it has

The law's thrusts rest on nominal values. A vehicle with less thrust for its
weight (a parcel on, a tired battery) falls further under them, so while the
solver flies `step` learns the **lift**: the acceleration along the body's z
axis, gravity taken back out, over the one the last command asked for (1 is
nominal). Rotor drag acts across that axis and does not enter. This follows the
hover thrust estimate of flight stacks. An integrator in the law was not used:
the law runs for a second or two, and an integrator would start from nothing
and move during the upset itself.

The law divides the collective and the moments it asks for by the lift, may
then take all four rotors for the collective, and brakes the horizontal speed
only with the thrust the climb leaves over. The solver's commands are not
touched.

| Name                          | Default |                                          |
|-------------------------------|---------|------------------------------------------|
| `X500_CONTROLLER_LIFT_MIN`    | 0.6     | least; below it the weight is not held   |
| `X500_CONTROLLER_LIFT_MAX`    | 1.0     | most: a surplus is not learned           |
| `X500_CONTROLLER_LIFT_TIME_S` | 0.5 s   | the estimate's time constant             |

It starts at 1, so an upset before anything is learned is flown as with no
estimate. It moves only on the call after a solved command and never on a call
in an upset, by at most 0.01 a call at the default period and time constant,
and not on a command under 0.3 of the weight. It takes the vehicle to be in the
air. `LIFT_MIN = LIFT_MAX = 1` switches it off.

### Where the numbers come from

All in simulation, on nominal values, one call every 20 ms.

**Tilt.** With the guard switched off (a tilt above π and a rate no vehicle
reaches), the solver righted the vehicle from rest at tilts up to 140° within
1.3 m of height, and from 145° and more not from every direction, each solve
reporting success. With body rates up to 3 rad/s and speeds up to 2 m/s it lost
at most 2.9 m from tilts up to 120°. The guard, 1.2 rad (69°), is about half
those and about twice the 35° that the largest steps in wind reach. The lower
tilt is above the 25° the fallback stays within when braking.

**Rate.** The largest steps in wind reach 3.7 rad/s of roll and pitch; the
guard is at about twice that. A state thrown sideways at 10 m/s reaches
7.4 rad/s and 76° of tilt: an upset by its tilt.

**What each part is worth**, on 200 random tumbles (any attitude, up to 8 rad/s
about each body axis, 3 m/s along each world axis), height lost:

| The controller                            | nine in ten under | worst |
|-------------------------------------------|-------------------|-------|
| as built                                  | 2.9 m             | 6.1 m |
| without the rate guard                    | 3.2 m             | 6.1 m |
| with the rate guard at 6, at 10 rad/s     | 2.8 m, 3.1 m      | 6.1 m |
| given back without waiting for the fall   | 3.0 m             | 8.6 m |
| collective at most three rotors' thrust   | 4.3 m             | 8.2 m |
| never going on round                      | 2.9 m             | 7.3 m |
| without the lead against yaw              | 3.4 m             | 6.6 m |

The last two matter more elsewhere. Spinning at 15 to 21 rad/s from upright
the worst loses 1.9 m, and 3.9 m if the law never goes on round. Yawing at 8 to
18 rad/s with up to 12 rad/s of roll and pitch and 80° of tilt the worst loses
3.6 m; without the lead some are never levelled and lose over 50 m. A tilt guard anywhere from
1.0 to 1.75 rad leaves the worst tumble as it is and moves the nine in ten by
0.1 m.

**Lift.** Knocked over from a hover, height lost in metres ("under way": 1 s
into a 3 m step):

| Rotors and mass        | 100° | 150° | 180° | 150° under way | 150°, estimate off |
|------------------------|------|------|------|----------------|--------------------|
| 65 % of nominal thrust | 3.1  | 7.5  | 10.1 | 8.0            | 12.1               |
| 70 %                   | 1.7  | 4.0  | 5.4  | 4.2            | 6.2                |
| 75 %                   | 1.2  | 2.7  | 3.7  | 2.9            | 4.1                |
| 85 %                   | 0.8  | 1.6  | 2.3  | 1.8            | 1.9                |
| nominal                | 0.6  | 1.2  | 1.7  | 1.3            | 1.2                |
| 115 %                  | 0.5  | 0.9  | 1.3  | 1.0            | 0.9                |
| 0.5 kg more            | 0.8  | 1.6  | 2.3  | 1.8            | 2.0                |
| 0.5 kg less            | 0.5  | 0.9  | 1.3  | 1.0            | 0.9                |

What is left at 65 % is mostly the rotors: they lift 1.1 times the weight, so
the 3 m/s gathered while turning takes about 5 m to stop. Each part of the law
counts there (150°): with the collective held at 3.6 rotors it lost 10.4 m, with
the moments not divided 9.5 m, braking sideways regardless 7.8 m.

From a cold start on 65 % the estimate reads 0.70 after 1 s and 0.656 after 2 s
(a time constant of 1 s: 0.78 and 0.70; shorter ones wander more under sensor
noise). Without the bound on what one call counts for, a 2 m/s knock drives it
to its floor. Learning a surplus only cost height (150° at 115 %: 1.1 m instead
of 0.9), so it stops at 1.

### When there is no solve

`step` writes four speeds within bounds on every call. It returns 0 for this
call's solve; otherwise -1 or the acados status as above, and
`x500_controller_source` says where the command came from:

| Source     | When                                             | Command |
|------------|--------------------------------------------------|---------|
| `SOLVER`   | the solve succeeded                              | its first thrusts |
| `PLAN`     | the first `PLAN_CALLS` calls with none, in a row | the last solved plan, advanced by `PERIOD_S` per call |
| `FALLBACK` | after that, with no plan yet, or in an upset     | level out, brake, descend |
| `BLIND`    | no usable state and no plan left                 | hover speed on all four |

This is the usual real-time iteration practice: the last plan is the best
guess for a short while, and it is not fed back, so it is given only briefly.
Each call that the solver is given still tries it, and its command is used
again as soon as a solve can be trusted.

| Name                                  | Default  |                                       |
|---------------------------------------|----------|---------------------------------------|
| `X500_CONTROLLER_PERIOD_S`            | 0.02 s   | the period `step` is called at        |
| `X500_CONTROLLER_PLAN_CALLS`          | 10       | calls answered from the plan          |
| `X500_CONTROLLER_FALLBACK_TILT_RAD`   | 0.35 rad | tilt asked for when braking           |
| `X500_CONTROLLER_DESCENT_M_S`         | 0.7 m/s  | descent speed; 0 holds the height     |

To change any of these, define it for the compiler, for instance in the
environment: `CPPFLAGS=-DX500_CONTROLLER_REACH_XY_M=0.5 make` (after
`make clean`).

## What the closed-loop test measures

The project's library against Jaxterity's `rotor_dynamics` (which has rotor
drag; the controller's model does not), one call every 20 ms, no motor lag, no
sensor noise:

- hover held at the hover speeds;
- from 0.3 m off, rolled 10° and moving: within 5 cm from 1.5 s on;
- a 1 m step in x and in z: within 5 % from 1.5 s on, overshoot under 2 %,
  no steady error;
- after settling, no rotor above 95 % or below 25 % of its highest speed;
- steps of 10, 20 and 50 m ahead and 10 m up and down: no failed solve, within
  5 cm by 8, 15, 36, 7 and 7 s, height lost and overshoot under 2 cm, tilt
  under 35°, speed under 2.5 m/s;
- each limit: a setpoint beyond it commands what one at it does;
- in 3, 6 and 12 m/s of wind: within 2 cm of the setpoint from 6, 6 and 9 s
  on; steps of 0.05 to 0.4 m no more than 2 mm past;
- with the solver made to fail: the plan for 10 calls, then the fallback,
  which levels the vehicle, brakes and descends at 0.7 m/s, also from
  inverted, tumbling and 10 m/s; then the solver again;
- hover, the steps and the wind cases above never leave the solver;
- from rest rolled or pitched 90, 120, 150, 170 and 180°: one change of path
  (fallback, then solver), within 5° of level from 2 s on, under 2 m of height
  lost, back at the setpoint;
- knocked to 150° in flight: no command from the plan, level from 2 s on,
  under 2 m of height lost;
- tumbling inverted: one change, under 3 m lost; upright and spinning at
  15 rad/s: one change, level from 2.5 s on, under 2 m lost;
- 200 random tumbles as above: the worst under 7 m lost and nine in ten under
  3.3 m, all level from 4.5 s on, at most three changes of path;
- spins of 15, 18 and 21 rad/s in roll, pitch or both, either way: the fallback
  from the first call, under 2.5 m lost, level from 3 s on, one change;
- yawing at 8, 12 and 18 rad/s with up to 12 rad/s of roll and pitch and 80° of
  tilt: under 4.5 m lost, level from 5 s on, at most five changes;
- rotors giving 70 % of their nominal thrust, knocked to 150° from a cold
  start: the solver is back within 2 s and stops the fall, under 8 m lost;
- the lift learned from a hover on 65, 85 and 115 % of the thrust, with 0.5 kg
  more and less, within 0.003 of its value inside the bounds; also tilted and
  moving; unmoved by velocities no thrust made while in an upset or with no
  solve; moved by 0.01 by a 2 m/s knock;
- knocked from a hover to 100, 150 and 180°, and to 150° under way, on 65, 70,
  75, 85 and 115 % of the thrust and with 0.5 kg more and less: one change of
  path, level from 3.5 s on, the height lost within a few per cent to a third
  over the table above, back within 0.4 m of the setpoint;
- steps of 1 m up and 3 m along on 65 % and with 0.5 kg more never leave the
  solver;
- a cold start into an upset on 70 % commands what the build with the estimate
  off does;
- short of thrust, a yaw past 1 rad/s holds the solver back, 2 s at most, and a
  fall alone no longer than before; four random upsets that yawed, on 65 and
  70 %, lose under 4 to 11 m (50 m or more with no such wait);
- the largest steps and the wind cases stay under 4 rad/s of roll and pitch;
- no iterations left to the quadratic program, and a step made not a number:
  the plan, then the fallback, with 2 and -1 returned.

`test/unit/test_x500_controller.py`; the dynamics and the thrust mapping are
checked against Jaxterity in `test/unit/test_jaxterity_chain.py`.

## Remaining work

1. Wind is not estimated: only the position it costs is learned, while holding.
2. Motor speed lag, rotor drag and the battery are not in the controller's
   model. The lift it learns is used by the law without a solver only.
3. The quaternion error is penalised component by component, which holds near
   level; past the guard it is the fallback law that rights the vehicle.
4. The fallback neither holds a position nor detects the ground.
5. Values calibrated from a vehicle.
6. Running on a board and on a vehicle: neither has been done.
