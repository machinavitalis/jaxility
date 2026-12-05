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
x500_controller_set_reference(c, x_ref);         /* 13 doubles */
if (x500_controller_step(c, state, speeds) == 0)  /* speeds: 4, rad/s */
    send_to_motors(speeds);
x500_controller_free(c);
```

`step` returns non-zero and leaves `speeds` untouched when the state cannot be
used or the solve fails; what the vehicle does then is the caller's decision.

**Give it a setpoint near the vehicle.** Nothing in the controller limits the
setpoint. In simulation a large horizontal step costs height on the way: 0.7 m
for a 10 m step, 1.7 m for 12 m, and 4 m for 15 m, which also passed the
setpoint by 2 m. From 17 m a solve failed.

## What the closed-loop test measures

The project's library against Jaxterity's `rotor_dynamics` (which has rotor
drag; the controller's model does not), one call every 20 ms, no motor lag, no
sensor noise:

- hover held at the hover speeds;
- from 0.3 m off, rolled 10° and moving: within 5 cm from 1.5 s on;
- a 1 m step in x and in z: within 5 % from 1.5 s on, overshoot under 2 %,
  no steady error;
- after settling, no rotor above 95 % or below 25 % of its highest speed.

`test/unit/test_x500_controller.py`; the dynamics and the thrust mapping are
checked against Jaxterity in `test/unit/test_jaxterity_chain.py`.

## Remaining work

1. A setpoint limit in the controller (see above).
2. No integral action: wind gives a steady offset (about 7 cm at 3 m/s and
   14 cm at 6 m/s in simulation).
3. Motor speed lag, rotor drag and the battery are not in the controller's
   model.
4. The quaternion error is penalised component by component, which holds near
   level; a start rolled 179° was not recovered.
5. Values calibrated from a vehicle.
6. Running on a board and on a vehicle: neither has been done.
