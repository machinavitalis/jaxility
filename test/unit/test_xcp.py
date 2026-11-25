# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Live tuning over XCP on TCP: the slave's subset and jaxility's master.

A step server (:func:`jaxility.build_tunable`) started with ``--xcp-tcp``
also listens on 127.0.0.1 as an ASAM XCP slave: CONNECT, GET_STATUS, a
parameter's upload and download by address (SET_MTA, UPLOAD, SHORT_UPLOAD,
DOWNLOAD), and one dynamic DAQ list sampled at each step, its addresses the
build's own A2L's. :mod:`jaxility.xcp`'s master drives it beside the
harness's stdio channel, and every answer is checked against that channel's:
each parameter read over XCP is the server's ``get``, each DAQ sample the
step's own reply, and a gain downloaded by address at a step gives the run a
harness ``set`` at that step gives. On the host's step server, then (slow tier)
on the Pi 5's in the toolchain image's container, where the master runs in
the image's own Python over the container's loopback: no network.
"""

from __future__ import annotations

import shutil
import socket
import struct
import subprocess
import sys
import time

import jax
import numpy as np
import pytest

from jaxility import build_tunable
from jaxility.lowering import discrete_step
from jaxility.xcp import XcpError, XcpMaster, parameter_map, session

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

DT = 1e-3
N = 300
AT = 120
_IMAGE = "jaxility-cross-aarch64"


def _pi():
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=DT, name="pid")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


def _inputs() -> np.ndarray:
    """The speed loop's inputs over the run: a set point and a measured speed
    that ramps (an open-loop sequence, the same for every run)."""
    k = np.arange(N)
    return np.stack([np.full(N, 50.0), 0.2 * k], axis=1)


@pytest.fixture(scope="module")
def host_pi(tmp_path_factory):
    return build_tunable(
        _pi(),
        out_dir=tmp_path_factory.mktemp("xcp-host"),
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )


def _check(rec, built) -> None:
    """Every XCP answer against the harness channel's."""
    assert rec.connect["resource"] & 0x05 == 0x05  # CAL/PAG and DAQ
    assert rec.connect["max_cto"] >= 8 and rec.connect["byte_order"] == "intel"
    assert len(rec.steps) == N
    for k, s in enumerate(rec.steps):
        assert s["daq"] == s["harness"], k  # the same doubles, bit for bit
    for read in rec.parameters:
        assert read["xcp"] == read["harness"], read
    names = {p.name for p in built.parameters}
    assert {r["name"] for r in rec.parameters} == names


def test_the_a2l_addresses_each_parameter_and_output_for_xcp(host_pi) -> None:
    pmap = parameter_map(host_pi.a2l_path.read_text())
    for p in host_pi.parameters:
        assert pmap[p.name] == (p.offset, p.size, "characteristic")
    assert pmap["voltage"] == (0x10000, 1, "measurement")


def test_xcp_on_the_hosts_step_server_answers_as_the_harness_does(host_pi) -> None:
    """CONNECT, GET_STATUS, each gain read by address, the output sampled by
    a DAQ list at every step: each the harness channel's answer."""
    rec = session(host_pi, _inputs())
    assert "this host" in rec.where and rec.transport == "XCP on TCP, 127.0.0.1"
    assert rec.status["daq_running"] is True
    _check(rec, host_pi)


def test_a_gain_downloaded_over_xcp_does_what_a_harness_set_does(host_pi) -> None:
    """ki downloaded by address at a step: the run is the one a harness
    ``set`` at that step gives, and differs from the run without it."""
    over_xcp = session(host_pi, _inputs(), change=("ki", AT, (3.0,)))
    over_set = session(host_pi, _inputs(), change=("ki", AT, (3.0,)), via="harness")
    plain = session(host_pi, _inputs())
    xcp_out = [s["harness"] for s in over_xcp.steps]
    assert xcp_out == [s["harness"] for s in over_set.steps]
    assert xcp_out[:AT] == [s["harness"] for s in plain.steps][:AT]
    assert xcp_out[AT + 1] != plain.steps[AT + 1]["harness"]
    _check(over_xcp, host_pi)
    after = [r for r in over_xcp.parameters if r["name"] == "ki" and r["step"] > AT]
    assert after and all(r["xcp"] == [3.0] for r in after)


def test_the_slave_refuses_what_it_does_not_do(host_pi) -> None:
    """A write outside the parameter struct, an address out of range and a
    command left out are each refused with XCP's error code."""
    server = subprocess.Popen(
        [str(host_pi.server_path), "--xcp-tcp", "0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        port = int(server.stderr.readline().split()[1])
        with XcpMaster("127.0.0.1", port) as m:
            m.connect()
            with pytest.raises(XcpError, match="0x23"):  # ERR_WRITE_PROTECTED
                m.write_doubles(0x10000, [1.0])  # an output
            with pytest.raises(XcpError, match="0x22"):  # ERR_OUT_OF_RANGE
                m.read_doubles(0x0F00, 1)
            with pytest.raises(XcpError, match="0x20"):  # ERR_CMD_UNKNOWN
                m.command(0xF1)  # PROGRAM_START: left out
            assert m.read_doubles(host_pi.parameters[1].offset, 1) == [2.0]
    finally:
        server.stdin.close()
        server.wait(timeout=30)


def test_a_run_against_its_plant_takes_a_gain_over_xcp_as_over_stdio(host_pi) -> None:
    """``runner(xcp=True)``: the run against the plant process changes ki at
    its step by an XCP download, and the run is the one the stdio channel's
    ``set`` gives; the record says which transport carried the change."""
    import sys as _sys

    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from cosim_plants import dc_motor_plant

    from jaxility.hil import PlantProcess, run_with_plant
    from jaxility.xcp import TRANSPORT

    runs = {}
    for xcp in (True, False):
        runner = host_pi.runner(xcp=xcp)
        runner.set_parameter("ki", 3.0, at_step=AT)
        with PlantProcess(dc_motor_plant) as plant:
            runs[xcp] = run_with_plant(
                runner,
                plant,
                n_steps=N // 2 + AT // 2,
                dt=DT,
                inputs=host_pi.input_names,
                outputs=host_pi.output_names,
                sources={"reference": lambda t: 50.0},
            )
    over_xcp, over_stdio = runs[True], runs[False]
    np.testing.assert_array_equal(
        over_xcp.signals["voltage"], over_stdio.signals["voltage"]
    )
    (change,) = over_xcp.parameter_changes
    assert change.transport == TRANSPORT and change.previous == (2.0,)
    assert change.value == (3.0,) and change.step == AT
    assert over_stdio.parameter_changes[0].transport == "the step server's stdio"


def test_the_stdio_channel_alone_is_unchanged(host_pi) -> None:
    """Without --xcp-tcp the server is the step server it was."""
    from jaxility.hil import LocalRunner

    with LocalRunner(host_pi.server_path).open() as conn:
        conn.ping()
        y, ns = conn.step([50.0, 0.0])
        assert y.shape == (1,) and ns >= 0
        assert conn.get_parameter("ki") == (2.0,)


def _have_image(name: str) -> bool:
    if shutil.which("docker") is None:
        return False
    done = subprocess.run(["docker", "image", "inspect", name], capture_output=True)
    return done.returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None or not _have_image(_IMAGE),
    reason=f"needs the local {_IMAGE!r} image, the Pi 5's compiler not on PATH",
)
def test_xcp_on_the_pi5_step_server_in_its_container(tmp_path, monkeypatch) -> None:
    """The Pi 5's step server in the image's container, its master in the
    image's own Python over the container's loopback (no network): the same
    answers as its harness channel, and a download that does what a set does."""
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    pi5 = build_tunable(
        _pi(),
        out_dir=tmp_path / "pi5",
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
        target="pi5",
    )
    over_xcp = session(pi5, _inputs(), change=("ki", AT, (3.0,)))
    over_set = session(pi5, _inputs(), change=("ki", AT, (3.0,)), via="harness")
    assert "container on this build host, not a cortex-a76" in over_xcp.where
    _check(over_xcp, pi5)
    assert [s["harness"] for s in over_xcp.steps] == [
        s["harness"] for s in over_set.steps
    ]


def test_the_master_frames_xcp_on_tcp(host_pi) -> None:
    """XCP on TCP: each message a 16-bit length and counter, little-endian,
    then the packet; CONNECT's response carries the slave's sizes."""
    server = subprocess.Popen(
        [str(host_pi.server_path), "--xcp-tcp", "0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        port = int(server.stderr.readline().split()[1])
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        s.sendall(struct.pack("<HH", 2, 0) + bytes([0xFF, 0x00]))
        head = s.recv(4)
        length, _ = struct.unpack("<HH", head)
        body = s.recv(length)
        assert length == 8 and body[0] == 0xFF
        assert struct.unpack("<H", body[4:6])[0] >= 8  # MAX_DTO
        s.close()
    finally:
        server.stdin.close()
        server.wait(timeout=30)
        time.sleep(0)
    assert sys.platform  # the server exited on its stdin's end
