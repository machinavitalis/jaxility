# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Plant factories the co-simulation tests start in a separate process.

A ``PlantProcess`` is started with ``spawn``: the child imports this module by
name (pytest puts ``test/unit`` on the path the child inherits).
"""

from __future__ import annotations

import os

import numpy as np

DT = 1e-3
MOTOR_A, MOTOR_B = -20.0, 100.0  # speed' = -20 speed + 100 voltage


def dc_motor_diagram():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jaxonomy
    from jaxonomy import library as lib

    b = jaxonomy.DiagramBuilder()
    motor = b.add(
        lib.LTISystem(
            A=np.array([[MOTOR_A]]),
            B=np.array([[MOTOR_B]]),
            C=np.array([[1.0]]),
            D=np.array([[0.0]]),
            name="motor",
        )
    )
    b.export_input(motor.input_ports[0])
    b.export_output(motor.output_ports[0])
    return b.build(name="plant")


def dc_motor_plant():
    """The motor as a jaxonomy simulation: voltage in, speed out."""
    from jaxility.hil import JaxonomyPlant

    return JaxonomyPlant(
        dc_motor_diagram(),
        input_names=("voltage",),
        output_names=("speed",),
        input_shapes=((1,),),
    )


class _PidReporter:
    """A trivial plant that reports the process it runs in."""

    def reset(self):
        return {"speed": 0.0, "plant_pid": float(os.getpid())}

    def step(self, inputs, dt):
        return {
            "speed": float(np.ravel(inputs["voltage"])[0]),
            "plant_pid": float(os.getpid()),
        }


def pid_reporter():
    return _PidReporter()
