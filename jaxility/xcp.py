# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Live tuning over XCP on TCP: jaxility's master for its step server's slave.

A step server from :func:`jaxility.build_tunable`, started with
``--xcp-tcp <port>``, is also an ASAM XCP slave on ``127.0.0.1:<port>``
(it says ``xcp <port>`` on stderr). It answers the subset a calibration tool
needs to tune a running controller and watch it:

* CONNECT, DISCONNECT, GET_STATUS and SYNCH;
* a parameter's upload and download by address: SET_MTA, UPLOAD,
  SHORT_UPLOAD and DOWNLOAD;
* one dynamic DAQ list (GET_DAQ_PROCESSOR_INFO, FREE_DAQ, ALLOC_DAQ,
  ALLOC_ODT, ALLOC_ODT_ENTRY, SET_DAQ_PTR, WRITE_DAQ, SET_DAQ_LIST_MODE,
  START_STOP_DAQ_LIST, START_STOP_SYNCH), one ODT sampled after each step
  (event channel 0), no timestamp.

Its memory is the build's own parameter map (:func:`parameter_map` reads it
from the build's A2L): segment 0 the parameter struct at each member's
offset, writable; 1 the outputs, 2 the state and 3 the inputs, read-only;
address extension 0, Intel byte order, byte granularity. Anything else is
refused with XCP's error code (``ERR_CMD_UNKNOWN`` for a command left out).

:class:`XcpMaster` drives it. :func:`session` runs a scripted session against
a build's step server beside its stdio channel and checks each XCP answer
with that channel's: on the host, or, for a build whose server runs in the
toolchain image, in that image's container with this module run by the
image's own Python over the container's loopback (no network). This module
uses the standard library only, so it runs there as a script.
"""

from __future__ import annotations

import json
import re
import select
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from .errors import HILError as _Base
except ImportError:  # run as a script by a toolchain image's Python: no package
    _Base = Exception  # type: ignore[misc,assignment]

__all__ = [
    "DeployedSession",
    "XcpError",
    "XcpMaster",
    "XcpSession",
    "deployed_session",
    "parameter_map",
    "session",
]

TRANSPORT = "XCP on TCP, 127.0.0.1"


class XcpError(_Base):  # type: ignore[valid-type,misc]
    """A command the slave refused (its error code), or a broken session."""


_ERRORS = {
    0x00: "ERR_CMD_SYNCH",
    0x20: "ERR_CMD_UNKNOWN",
    0x21: "ERR_CMD_SYNTAX",
    0x22: "ERR_OUT_OF_RANGE",
    0x23: "ERR_WRITE_PROTECTED",
    0x29: "ERR_SEQUENCE",
    0x2A: "ERR_DAQ_CONFIG",
    0x30: "ERR_MEMORY_OVERFLOW",
}


class XcpMaster:
    """An XCP-on-TCP master: one connection to one slave.

    Each message is a 16-bit length and a 16-bit counter, little-endian,
    then the packet. A command waits for its response; DAQ packets (DTOs)
    that arrive meanwhile are kept for :meth:`read_dto`.
    """

    def __init__(self, host: str, port: int, *, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._ctr = 0
        self._buf = b""
        self._dtos: list[bytes] = []
        self.max_cto = 8

    # -- framing ------------------------------------------------------------

    def _frame(self) -> bytes:
        deadline = time.monotonic() + self.timeout_s
        while True:
            if len(self._buf) >= 4:
                (length,) = struct.unpack_from("<H", self._buf)
                if len(self._buf) >= 4 + length:
                    packet = self._buf[4 : 4 + length]
                    self._buf = self._buf[4 + length :]
                    return packet
            left = deadline - time.monotonic()
            if left <= 0:
                raise XcpError(f"no XCP message within {self.timeout_s} s")
            self._sock.settimeout(left)
            chunk = self._sock.recv(65536)
            if not chunk:
                raise XcpError("the XCP slave closed the connection")
            self._buf += chunk

    def command(self, *packet: int) -> bytes:
        """Send one command; its positive response's bytes after ``0xFF``.

        Raises :class:`XcpError` with the slave's code on a negative one."""
        data = bytes(packet)
        self._sock.sendall(struct.pack("<HH", len(data), self._ctr) + data)
        self._ctr = (self._ctr + 1) & 0xFFFF
        while True:
            reply = self._frame()
            if reply[:1] == b"\xff":
                return reply[1:]
            if reply[:1] == b"\xfe":
                code = reply[1] if len(reply) > 1 else -1
                raise XcpError(
                    f"command 0x{data[0]:02X} refused: "
                    f"{_ERRORS.get(code, 'error')} (0x{code:02X})"
                )
            self._dtos.append(reply)  # a DAQ packet, read later

    # -- session ------------------------------------------------------------

    def connect(self) -> dict[str, Any]:
        r = self.command(0xFF, 0x00)
        self.max_cto = r[2]
        return {
            "resource": r[0],
            "byte_order": "motorola" if r[1] & 0x01 else "intel",
            "max_cto": r[2],
            "max_dto": struct.unpack_from("<H", r, 3)[0],
            "protocol_layer": r[5],
            "transport_layer": r[6],
        }

    def get_status(self) -> dict[str, Any]:
        r = self.command(0xFD)
        return {"session_status": r[0], "daq_running": bool(r[0] & 0x40)}

    def disconnect(self) -> None:
        self.command(0xFE)

    # -- memory -------------------------------------------------------------

    def set_mta(self, address: int, extension: int = 0) -> None:
        self.command(0xF6, 0, 0, extension, *struct.pack("<I", address))

    def upload(self, n: int) -> bytes:
        return self.command(0xF5, n)[:n]

    def short_upload(self, address: int, n: int, extension: int = 0) -> bytes:
        return self.command(0xF4, n, 0, extension, *struct.pack("<I", address))[:n]

    def download(self, data: bytes) -> None:
        """Write ``data`` at the MTA, in pieces the slave's MAX_CTO holds."""
        step = max(1, self.max_cto - 2)
        for at in range(0, len(data), step):
            piece = data[at : at + step]
            self.command(0xF0, len(piece), *piece)

    def read_doubles(self, address: int, count: int) -> list[float]:
        blob = b"".join(self.short_upload(address + 8 * i, 8) for i in range(count))
        return list(struct.unpack(f"<{count}d", blob))

    def write_doubles(self, address: int, values: Any) -> None:
        self.set_mta(address)
        self.download(struct.pack(f"<{len(values)}d", *values))

    # -- DAQ ----------------------------------------------------------------

    def start_daq(self, entries: list[tuple[int, int]]) -> None:
        """One DAQ list, one ODT, ``entries`` (address, size) sampled after
        each step (event channel 0), started."""
        self.command(0xD6)  # FREE_DAQ
        self.command(0xD5, 0, *struct.pack("<H", 1))  # ALLOC_DAQ 1
        self.command(0xD4, 0, *struct.pack("<H", 0), 1)  # ALLOC_ODT 1
        self.command(0xD3, 0, *struct.pack("<H", 0), 0, len(entries))
        self.command(0xE2, 0, *struct.pack("<H", 0), 0, 0)  # SET_DAQ_PTR
        for address, size in entries:
            self.command(0xE1, 0xFF, size, 0, *struct.pack("<I", address))
        self.command(0xE0, 0x00, *struct.pack("<HHBB", 0, 0, 1, 0))
        self.command(0xDE, 2, *struct.pack("<H", 0))  # select the list
        self.command(0xDD, 1)  # start the selected lists

    def stop_daq(self) -> None:
        self.command(0xDD, 0)

    def pending(self) -> int:
        """DAQ packets received (while waiting for responses) and not read."""
        return len(self._dtos)

    def read_dto(self) -> bytes:
        """The next DAQ packet's data (after its PID)."""
        while not self._dtos:
            reply = self._frame()
            if reply[:1] in (b"\xff", b"\xfe"):
                raise XcpError("a response arrived where a DAQ packet was expected")
            self._dtos.append(reply)
        return self._dtos.pop(0)[1:]

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> XcpMaster:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


_CHARACTERISTIC = re.compile(
    r"/begin CHARACTERISTIC (\w+) \"[^\"]*\" (?:VALUE|VAL_BLK) (0x[0-9A-Fa-f]+)"
    r"(.*?)/end CHARACTERISTIC",
    re.S,
)
_MEASUREMENT = re.compile(
    r"/begin MEASUREMENT (\w+) \"[^\"]*\".*?ECU_ADDRESS (0x[0-9A-Fa-f]+)"
    r"(.*?)/end MEASUREMENT",
    re.S,
)


def _count(block: str) -> int:
    dims = re.search(r"MATRIX_DIM ([\d ]+)", block)
    n = 1
    for d in dims.group(1).split() if dims else []:
        n *= int(d)
    return n


def parameter_map(a2l: str) -> dict[str, tuple[int, int, str]]:
    """``name -> (XCP address, number of doubles, kind)`` from a build's A2L:
    each ``CHARACTERISTIC`` (a parameter) and ``MEASUREMENT`` (an output, a
    state element or an input)."""
    out: dict[str, tuple[int, int, str]] = {}
    for m in _CHARACTERISTIC.finditer(a2l):
        out[m.group(1)] = (int(m.group(2), 16), _count(m.group(3)), "characteristic")
    for m in _MEASUREMENT.finditer(a2l):
        out[m.group(1)] = (int(m.group(2), 16), _count(m.group(3)), "measurement")
    return out


# -- the scripted session (on the host, or as a script in the image) --------


def _ask(server: subprocess.Popen[str], line: str) -> list[str]:
    assert server.stdin is not None and server.stdout is not None
    server.stdin.write(line + "\n")
    server.stdin.flush()
    reply = server.stdout.readline().split()
    if not reply or reply[0] != "ok":
        raise XcpError(f"the step server refused {line.split()[0]!r}: {reply}")
    return reply[1:]


def run_session(
    server_argv: list[str],
    a2l: str,
    inputs: list[list[float]],
    *,
    change: list[Any] | None = None,
    via: str = "xcp",
    every: int = 10,
) -> dict[str, Any]:
    """Run the step server with ``--xcp-tcp 0``, step it over its stdio channel
    with ``inputs``, and over XCP: CONNECT, GET_STATUS, a DAQ list on every
    output, each parameter read by address every ``every`` steps (and at the
    change) beside the channel's ``get``. ``change`` (``[name, step,
    values]``) is downloaded by address at that step (``via="xcp"``) or set
    by the channel (``via="harness"``). Returns the session as JSON-ready data.
    """
    pmap = parameter_map(a2l)
    params = [(n, a, c) for n, (a, c, k) in pmap.items() if k == "characteristic"]
    outputs = [
        (n, a, c)
        for n, (a, c, k) in pmap.items()
        if k == "measurement" and a >> 16 == 1  # the outputs' segment
    ]
    server = subprocess.Popen(
        [*server_argv, "--xcp-tcp", "0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert server.stderr is not None
        ready, _, _ = select.select([server.stderr], [], [], 30.0)
        said = server.stderr.readline().split() if ready else []
        if said[:1] != ["xcp"]:
            raise XcpError(f"the step server did not listen for XCP: {said}")
        rec: dict[str, Any] = {"steps": [], "parameters": []}
        with XcpMaster("127.0.0.1", int(said[1])) as m:
            rec["connect"] = m.connect()
            entries = [(a + 8 * i, 8) for _, a, c in outputs for i in range(c)]
            m.start_daq(entries)
            rec["status"] = m.get_status()
            for k, u in enumerate(inputs):
                if change is not None and k == change[1]:
                    name, values = change[0], [float(v) for v in change[2]]
                    if via == "xcp":
                        m.write_doubles(pmap[name][0], values)
                    else:
                        _ask(server, f"set {name} " + " ".join(map(repr, values)))
                if k % every == 0 or (change is not None and k == change[1] + 1):
                    for name, a, c in params:
                        harness = [float(w) for w in _ask(server, f"get {name}")]
                        rec["parameters"].append(
                            {
                                "step": k,
                                "name": name,
                                "xcp": m.read_doubles(a, c),
                                "harness": harness,
                            }
                        )
                words = _ask(server, "step " + " ".join(repr(float(v)) for v in u))
                y = [float(w) for w in words[:-1]]
                blob = m.read_dto()
                rec["steps"].append(
                    {"harness": y, "daq": list(struct.unpack(f"<{len(y)}d", blob))}
                )
            m.stop_daq()
            m.disconnect()
        return rec
    finally:
        if server.stdin is not None:
            server.stdin.close()
        server.wait(timeout=30)


@dataclass(frozen=True)
class XcpSession:
    """What :func:`session` recorded: XCP's answers beside the channel's."""

    where: str
    """Where the step server (and the master) ran."""
    transport: str
    connect: dict[str, Any]
    status: dict[str, Any]
    steps: list[dict[str, Any]] = field(default_factory=list)
    """Per step: the outputs the channel's ``step`` answered (``harness``) and
    the DAQ list's sample of them after it (``daq``)."""
    parameters: list[dict[str, Any]] = field(default_factory=list)
    """Parameter reads: ``step``, ``name``, over XCP (``xcp``) and by the
    channel's ``get`` (``harness``)."""
    change: tuple[str, int, tuple[float, ...]] | None = None
    via: str = "xcp"


def session(
    build: Any,
    inputs: Any,
    *,
    change: tuple[str, int, tuple[float, ...]] | None = None,
    via: str = "xcp",
    every: int = 10,
    timeout_s: float = 300.0,
) -> XcpSession:
    """A scripted XCP session against ``build``'s step server
    (a :class:`~jaxility.TunableBuild`), checked beside its stdio channel:
    see :func:`run_session`. A host build's server runs here; one whose
    runner is a :class:`~jaxility.hil.ContainerRunner` runs in that image's
    container, with this module run by the image's Python over the
    container's loopback (``--network=none``).

    Raises
    ------
    XcpError
        The server does not listen, or a command is refused.
    """
    rows = [[float(v) for v in row] for row in inputs]
    spec_change = None if change is None else [change[0], change[1], list(change[2])]
    runner = build.runner()
    a2l = Path(build.a2l_path).read_text()
    where_runner = getattr(runner, "where", None)
    if not isinstance(where_runner, str):
        rec = run_session(
            [str(build.server_path)],
            a2l,
            rows,
            change=spec_change,
            via=via,
            every=every,
        )
        where = "the step server and the master on this host"
    else:
        from .toolchain_image import in_image

        here = Path(__file__).resolve()
        server = Path(build.server_path).absolute()
        argv = in_image(
            runner.image,
            ["python3", str(here), "session"],
            mounts=(server.parent,),
            read_only=(here.parent,),
            interactive=True,
        )
        spec = {
            "server": str(server),
            "a2l": a2l,
            "inputs": rows,
            "change": spec_change,
            "via": via,
            "every": every,
        }
        done = subprocess.run(
            argv,
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if done.returncode != 0:
            raise XcpError(
                f"the XCP session in {runner.image} exited {done.returncode}: "
                f"{done.stderr.strip()[-1500:]}"
            )
        rec = json.loads(done.stdout)
        where = (
            f"the step server and the master in {where_runner} (over the "
            "container's loopback, no network)"
        )
    return XcpSession(
        where=where,
        transport=TRANSPORT,
        connect=rec["connect"],
        status=rec["status"],
        steps=rec["steps"],
        parameters=rec["parameters"],
        change=change,
        via=via,
    )


_LOOP_STEPS = 0x40000
"""The deployed loop's step count (a ``uint64``), as its A2L addresses it."""


def run_deployed(
    argv: list[str],
    a2l: str,
    *,
    change: list[Any],
    after: int,
    read_after: int,
    limit: int,
) -> dict[str, Any]:
    """Run a deploy launcher built with XCP (``argv`` without the port) for at
    most ``limit`` steps, and over XCP: CONNECT, GET_STATUS, a DAQ list on the
    loop's step count, the changed parameter and every output; ``after``
    samples, then ``change`` (``[name, values]``) downloaded by address, then
    ``read_after`` more. ``ack_after`` counts the samples received before the
    download's answer. Returns the session as JSON-ready data."""
    import os

    pmap = parameter_map(a2l)
    name, values = change[0], [float(v) for v in change[1]]
    p_addr, p_count, _ = pmap[name]
    outputs = [
        (a, c) for _, (a, c, k) in pmap.items() if k == "measurement" and a >> 16 == 1
    ]
    proc = subprocess.Popen(
        [argv[0], "--xcp-tcp", "0", *argv[1:]],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "JX_DEPLOY_STEPS": str(limit)},
    )
    try:
        assert proc.stderr is not None
        ready, _, _ = select.select([proc.stderr], [], [], 30.0)
        said = proc.stderr.readline().split() if ready else []
        if said[:1] != ["xcp"]:
            raise XcpError(f"the deployed loop did not listen for XCP: {said}")
        rec: dict[str, Any] = {"after": after, "read_after": read_after}
        with XcpMaster("127.0.0.1", int(said[1])) as m:
            rec["connect"] = m.connect()
            entries = [(_LOOP_STEPS, 8)]
            entries += [(p_addr + 8 * i, 8) for i in range(p_count)]
            entries += [(a + 8 * i, 8) for a, c in outputs for i in range(c)]
            m.start_daq(entries)
            rec["status"] = m.get_status()
            blobs = [m.read_dto() for _ in range(after)]
            m.write_doubles(p_addr, values)
            rec["ack_after"] = len(blobs) + m.pending()
            blobs += [m.read_dto() for _ in range(read_after)]
            m.stop_daq()
            m.disconnect()
        n_out = sum(c for _, c in outputs)
        rec["samples"] = []
        for blob in blobs:
            (step,) = struct.unpack_from("<Q", blob)
            doubles = struct.unpack_from(f"<{p_count + n_out}d", blob, 8)
            rec["samples"].append(
                {
                    "step": step,
                    name: list(doubles[:p_count]),
                    "outputs": list(doubles[p_count:]),
                }
            )
        return rec
    finally:
        proc.terminate()
        proc.wait(timeout=30)


@dataclass(frozen=True)
class DeployedSession:
    """What :func:`deployed_session` recorded from the deployed loop."""

    where: str
    """Where the loop (and the master) ran."""
    transport: str
    connect: dict[str, Any]
    status: dict[str, Any]
    samples: list[dict[str, Any]]
    """One DAQ sample per step: ``step`` (the loop's count of steps done),
    the changed parameter's values (under its name) and ``outputs``."""
    after: int
    read_after: int
    ack_after: int
    """How many samples arrived before the download's answer: each has the
    old value; every later one the new."""
    change: tuple[str, tuple[float, ...]]


def deployed_session(
    deployment: Any,
    *,
    change: tuple[str, tuple[float, ...]],
    after: int = 100,
    read_after: int = 200,
    timeout_s: float = 300.0,
) -> DeployedSession:
    """Tune the deployed loop of ``deployment`` (a
    :class:`~jaxility.tunable.TunableDeployment` built with ``xcp=True``)
    over XCP while it runs: see :func:`run_deployed`. A host build's loop runs
    here; a Cortex-A one in its toolchain image's container, with this module
    run by the image's own Python over the container's loopback
    (``--network=none``): not on a board.

    Raises
    ------
    XcpError
        The deployment was built without XCP, the loop does not listen, or
        a command is refused.
    """
    if not deployment.xcp:
        raise XcpError(
            "the deployment was built without XCP: deploy_tunable(..., xcp=True)"
        )
    a2l = Path(deployment.a2l_path).read_text()
    limit = after + read_after + round(4.0 / deployment.period_s)
    argv = deployment.argv()
    target = deployment.build.target
    from .targets import is_host

    spec_change = [change[0], [float(v) for v in change[1]]]
    if target is None or is_host(target):
        rec = run_deployed(
            argv,
            a2l,
            change=spec_change,
            after=after,
            read_after=read_after,
            limit=limit,
        )
        where = "the deployed loop and the master on this host"
    else:
        from .toolchain_image import ENV, image_for, image_platform, in_image

        image = image_for(target.toolchain.name)
        if image is None:
            raise XcpError(
                f"a {target.name} deployment runs on its board, which is not wired "
                f"here; off the board, {ENV} names the image it runs in"
            )
        here = Path(__file__).resolve()
        docker = in_image(
            image,
            ["python3", str(here), "deployed"],
            mounts=(Path(deployment.out_dir),),
            read_only=(here.parent,),
            interactive=True,
        )
        spec = {
            "argv": argv,
            "a2l": a2l,
            "change": spec_change,
            "after": after,
            "read_after": read_after,
            "limit": limit,
        }
        done = subprocess.run(
            docker,
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if done.returncode != 0:
            raise XcpError(
                f"the deployed loop's XCP session in {image} exited "
                f"{done.returncode}: {done.stderr.strip()[-1500:]}"
            )
        rec = json.loads(done.stdout)
        where = (
            f"the deployed loop and the master in the {image} image's "
            f"{image_platform(image)} container on this build host, not a "
            f"{target.family} (over the container's loopback, no network)"
        )
    return DeployedSession(
        where=where,
        transport=TRANSPORT,
        connect=rec["connect"],
        status=rec["status"],
        samples=rec["samples"],
        after=rec["after"],
        read_after=rec["read_after"],
        ack_after=rec["ack_after"],
        change=(change[0], tuple(float(v) for v in change[1])),
    )


def _main(argv: list[str]) -> int:
    """``python3 xcp.py session`` (or ``deployed``): a session spec as JSON on
    stdin, the record as JSON on stdout (how :func:`session` and
    :func:`deployed_session` run in a toolchain image)."""
    if argv[1:] == ["deployed"]:
        spec = json.loads(sys.stdin.read())
        print(
            json.dumps(
                run_deployed(
                    spec["argv"],
                    spec["a2l"],
                    change=spec["change"],
                    after=int(spec["after"]),
                    read_after=int(spec["read_after"]),
                    limit=int(spec["limit"]),
                )
            )
        )
        return 0
    if argv[1:] != ["session"]:
        print("usage: xcp.py session|deployed  (a JSON spec on stdin)", file=sys.stderr)
        return 2
    spec = json.loads(sys.stdin.read())
    rec = run_session(
        [spec["server"]],
        spec["a2l"],
        spec["inputs"],
        change=spec.get("change"),
        via=spec.get("via", "xcp"),
        every=int(spec.get("every", 10)),
    )
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
