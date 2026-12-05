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

- **A vehicle tilted too far.** Past `X500_CONTROLLER_GUARD_TILT_RAD` (the
  body's z axis that far from the world's up, at any heading) the solver is not
  run; it is run again once the tilt is under
  `X500_CONTROLLER_RESUME_TILT_RAD`. The return is -1, and here the last plan
  is dropped: the fallback law answers from the first such call.
- **A quadratic program stopped at its iteration limit.** acados calls the
  solve a success; the program's own status says otherwise. The return is 2.
- **An answer that is not a number.** The return is -1.

The last two are answered like any failed solve, from the last plan first. A
tilt trip is not, because the plan was solved for an attitude the vehicle no
longer has: for upsets in flight to 100° to 180° in simulation, playing it for
its 0.2 s lost 3 to 17 m of height, and going to the law at once 0.5 to 1.6 m.
Not every start gains: spinning at 15 or 18 rad/s the plan carried the turn
through and lost about 1.5 m, against up to 5 m; at 21 rad/s it lost 14 m and
more, against under 5 m.

| Name                               | Default |                               |
|------------------------------------|---------|-------------------------------|
| `X500_CONTROLLER_GUARD_TILT_RAD`   | 1.2 rad | past it, no solve             |
| `X500_CONTROLLER_RESUME_TILT_RAD`  | 0.6 rad | under it, the solver again    |

Where the two come from, in simulation with the guard switched off (a value
above π): from rest the solver righted the vehicle from tilts up to 140° within
1.3 m of height, and from 145° and more not from every direction, each solve
reporting success. With body rates up to 3 rad/s and speeds up to 2 m/s it lost
at most 2.9 m from tilts up to 120°. The guard, 1.2 rad (69°), is about half
those and about twice the 35° that the largest steps in wind reach. It also
bounds what a tumble costs: of 200 random ones (up to 8 rad/s on each axis,
3 m/s) all were righted, the worst 10 m down, against 17 to 19 m with the guard
at 1.35 to 1.75 rad. The lower tilt is above the 25° the fallback stays within
when braking, so the solver gets the vehicle back as soon as it is righted.

### When there is no solve

`step` writes four speeds within bounds on every call. It returns 0 for this
call's solve; otherwise -1 or the acados status as above, and
`x500_controller_source` says where the command came from:

| Source     | When                                             | Command |
|------------|--------------------------------------------------|---------|
| `SOLVER`   | the solve succeeded                              | its first thrusts |
| `PLAN`     | the first `PLAN_CALLS` calls with none, in a row | the last solved plan, advanced by `PERIOD_S` per call |
| `FALLBACK` | after that, with no plan yet, or past the tilt guard | level out, brake, descend |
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
- tumbling: inverted and turning, one change, under 3 m lost; upright and
  spinning at 15 rad/s, two changes (solver, fallback, solver), level from
  3.5 s on, under 5 m lost;
- no iterations left to the quadratic program, and a step made not a number:
  the plan, then the fallback, with 2 and -1 returned.

`test/unit/test_x500_controller.py`; the dynamics and the thrust mapping are
checked against Jaxterity in `test/unit/test_jaxterity_chain.py`.

## Remaining work

1. Wind is not estimated: only the position it costs is learned, while holding.
2. Motor speed lag, rotor drag and the battery are not in the controller's
   model.
3. The quaternion error is penalised component by component, which holds near
   level; past the guard it is the fallback law that rights the vehicle.
4. The fallback neither holds a position nor detects the ground.
5. Values calibrated from a vehicle.
6. Running on a board and on a vehicle: neither has been done.
