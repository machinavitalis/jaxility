# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Jaxterity attestation-chain integration tests (T-016).

End-to-end: load a real Jaxterity zoo robot, run it through the mock
lowering pipeline, confirm the attestation chain from the robot's
handle through the manifest to the artifact is intact, then mutate
each of the four canonical inputs Jaxterity's handle reacts to (URDF,
calibration parameters, telemetry hash, recipe version) and confirm
the artifact hash changes.

If Jaxterity isn't importable the suite skips cleanly; in the bootstrap
environment Jaxterity is installed editable from ~/Dev/jaxterity
so these tests run on every local preflight.
"""

from __future__ import annotations

import pytest

jaxterity = pytest.importorskip("jaxterity")
from jaxterity.zoo import load  # noqa: E402

from jaxility.errors import SourceError  # noqa: E402
from jaxility.manifest import verify_manifest  # noqa: E402
from jaxility.targets import MOCK_CORTEX_A  # noqa: E402
from jaxility.testing import (  # noqa: E402
    JaxteritySource,
    Source,
    compare,
    mock_lower,
)


def _cartpole_source() -> JaxteritySource:
    """Load Jaxterity's Cartpole zoo robot and wrap it as a Source."""
    robot = load("cartpole")
    # Zoo robots are UNCALIBRATED; the deployment compiler will
    # require CALIBRATED in production. We opt in by passing None.
    return JaxteritySource.from_robot(robot, dim=2, require_calibration_state=None)


# ---------------------------------------------------------------------------
# Acceptance 1: chain is intact end-to-end.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_jaxterity_source_satisfies_protocol() -> None:
    """The adapter registers as a Jaxility ``Source`` at runtime."""
    assert isinstance(_cartpole_source(), Source)


@pytest.mark.unit
def test_artifact_manifest_source_handle_matches_robot_handle() -> None:
    """The chain's anchor is the robot's BLAKE3 handle (invariant 2)."""
    robot = load("cartpole")
    source = JaxteritySource.from_robot(robot, require_calibration_state=None)
    bundle = mock_lower(source, MOCK_CORTEX_A)

    # Jaxterity exposes the handle as a hex string; Jaxility stores bytes.
    expected = bytes.fromhex(robot.attestation_handle)
    assert bundle.manifest.source_attestation_handle == expected
    assert bundle.manifest.source_attestation_handle == source.attestation_handle


@pytest.mark.unit
def test_full_chain_links_unbroken() -> None:
    """Every chain hop verifies: robot → source → manifest → artifact."""
    robot = load("cartpole")
    source = JaxteritySource.from_robot(robot, require_calibration_state=None)
    bundle = mock_lower(source, MOCK_CORTEX_A)

    # robot handle == source handle (hex → bytes).
    assert source.attestation_handle == bytes.fromhex(robot.attestation_handle)
    # source handle == manifest source_attestation_handle.
    assert bundle.manifest.source_attestation_handle == source.attestation_handle
    # manifest artifact_content_hash == artifact content_hash.
    assert bundle.manifest.artifact_content_hash == bundle.artifact.content_hash
    # artifact source_manifest_hash == manifest content_hash().
    assert bundle.artifact.source_manifest_hash == bundle.manifest.content_hash()
    # target hash agrees on both ends.
    assert bundle.manifest.target_profile_hash == MOCK_CORTEX_A.hash
    assert bundle.artifact.target_profile_hash == MOCK_CORTEX_A.hash


@pytest.mark.unit
def test_manifest_verifies_under_oss_signer() -> None:
    """The full chain verifies under :class:`HashChainSigner`."""
    bundle = mock_lower(_cartpole_source(), MOCK_CORTEX_A)
    report = verify_manifest(bundle.manifest)
    assert report.ok is True


@pytest.mark.unit
def test_equivalence_passes_on_jaxterity_source() -> None:
    """Mock-lowered Cartpole's bundle simulate matches source simulate."""
    source = _cartpole_source()
    bundle = mock_lower(source, MOCK_CORTEX_A)
    report = compare(
        source.simulate(50),
        bundle.simulate(50),
        target_family="mock-cortex-a",
        dtype="float64",
    )
    assert report.overall_passed is True


# ---------------------------------------------------------------------------
# Acceptance 2: mutating each of the four canonical inputs changes the chain.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_urdf_mutation_changes_artifact_hash() -> None:
    """A different model (cartpole vs so100) → different artifact hash.

    Jaxterity does not expose a Robot.with_urdf mutator (the URDF
    arrives once via the zoo loader); we model "URDF changed" as
    "loaded a different model". Both cartpole and so100 ship in
    jaxterity.zoo.
    """
    cartpole = JaxteritySource.from_robot(
        load("cartpole"), require_calibration_state=None
    )
    so100 = JaxteritySource.from_robot(
        load("so100"), require_calibration_state=None, dim=6
    )

    assert cartpole.attestation_handle != so100.attestation_handle

    bundle_cp = mock_lower(cartpole, MOCK_CORTEX_A)
    bundle_so = mock_lower(so100, MOCK_CORTEX_A)
    assert bundle_cp.artifact.content_hash != bundle_so.artifact.content_hash


@pytest.mark.unit
def test_calibration_parameter_mutation_changes_artifact_hash() -> None:
    """Robot.with_parameters({...}) flips the handle → flips the chain."""
    base = load("cartpole")
    perturbed = base.with_parameters(
        {"cart.mass": base.parameters()["cart.mass"] * 2.0}
    )

    assert base.attestation_handle != perturbed.attestation_handle

    src_base = JaxteritySource.from_robot(base, require_calibration_state=None)
    src_perturbed = JaxteritySource.from_robot(
        perturbed, require_calibration_state=None
    )

    bundle_base = mock_lower(src_base, MOCK_CORTEX_A)
    bundle_perturbed = mock_lower(src_perturbed, MOCK_CORTEX_A)
    assert bundle_base.artifact.content_hash != bundle_perturbed.artifact.content_hash


@pytest.mark.unit
def test_telemetry_hash_mutation_changes_artifact_hash() -> None:
    """Different telemetry-hash provenance → different handle → different chain."""
    base = load("cartpole")
    calibrated_a = base.with_provenance(
        ("phase1-recipe", "v0.0.1", "tel-hash-aaaaaa"),
        calibrated=True,
    )
    calibrated_b = base.with_provenance(
        ("phase1-recipe", "v0.0.1", "tel-hash-bbbbbb"),
        calibrated=True,
    )
    assert calibrated_a.attestation_handle != calibrated_b.attestation_handle

    bundle_a = mock_lower(
        JaxteritySource.from_robot(
            calibrated_a, require_calibration_state="CALIBRATED"
        ),
        MOCK_CORTEX_A,
    )
    bundle_b = mock_lower(
        JaxteritySource.from_robot(
            calibrated_b, require_calibration_state="CALIBRATED"
        ),
        MOCK_CORTEX_A,
    )
    assert bundle_a.artifact.content_hash != bundle_b.artifact.content_hash


@pytest.mark.unit
def test_recipe_version_mutation_changes_artifact_hash() -> None:
    """Different recipe version → different handle → different chain."""
    base = load("cartpole")
    v0 = base.with_provenance(
        ("phase1-recipe", "v0.0.1", "tel-hash-shared"), calibrated=True
    )
    v1 = base.with_provenance(
        ("phase1-recipe", "v0.0.2", "tel-hash-shared"), calibrated=True
    )
    assert v0.attestation_handle != v1.attestation_handle

    bundle_v0 = mock_lower(
        JaxteritySource.from_robot(v0, require_calibration_state="CALIBRATED"),
        MOCK_CORTEX_A,
    )
    bundle_v1 = mock_lower(
        JaxteritySource.from_robot(v1, require_calibration_state="CALIBRATED"),
        MOCK_CORTEX_A,
    )
    assert bundle_v0.artifact.content_hash != bundle_v1.artifact.content_hash


# ---------------------------------------------------------------------------
# Chain "broken on purpose" — verifies clearly that the broken case is broken.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_broken_chain_is_detected() -> None:
    """Replacing ``source_attestation_handle`` flips the recomputed hash."""
    source = _cartpole_source()
    bundle = mock_lower(source, MOCK_CORTEX_A)

    # Round-trip the manifest with the source handle replaced.
    payload = bundle.manifest.model_dump(mode="json")
    payload["source_attestation_handle"] = "00" * 32  # zeros — not the real handle
    from jaxility.manifest import Manifest

    fake = Manifest.model_validate(payload)

    assert fake.source_attestation_handle != source.attestation_handle
    # The recomputed content hash differs from the original — verify with
    # the original's content_hash as the expected value would fail.
    report = verify_manifest(fake, expected_content_hash=bundle.manifest.content_hash())
    assert report.ok is False
    assert "tampered" in report.reason.lower()


# ---------------------------------------------------------------------------
# Calibration-state requirement guard.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_require_calibration_state_enforces_production_invariant() -> None:
    """A production caller may demand the robot be CALIBRATED."""
    robot = load("cartpole")  # zoo loader yields UNCALIBRATED.
    with pytest.raises(SourceError, match="calibration_state"):
        JaxteritySource.from_robot(robot, require_calibration_state="CALIBRATED")


@pytest.mark.unit
def test_require_calibration_state_passes_for_calibrated_robot() -> None:
    """A calibrated robot (with_provenance(..., calibrated=True)) is accepted."""
    base = load("cartpole")
    calibrated = base.with_provenance(
        ("phase1-recipe", "v0.0.1", "tel-hash"), calibrated=True
    )
    source = JaxteritySource.from_robot(
        calibrated, require_calibration_state="CALIBRATED"
    )
    assert source.attestation_handle == bytes.fromhex(calibrated.attestation_handle)


# ---------------------------------------------------------------------------
# Acceptance 3 (T-101): calibration propagates into the *deployed dynamics*,
# not just the attestation handle. ADR-016 lowers a closed-form cartpole, not
# MJX; the closed-form's scalars are sourced from the robot so a recalibration
# moves the lowered plant too — "one model, one truth" at the parameter level.
# ---------------------------------------------------------------------------

# T-101 lands across two repos; Jaxility's consumer wiring needs a Jaxterity
# that exports ``reduced_params`` (it ships first, per the dependency arrow).
# Skip cleanly on an older installed Jaxterity rather than hard-erroring.
_needs_reduced_params = pytest.mark.skipif(
    not hasattr(
        __import__("jaxterity.zoo.cartpole", fromlist=["reduced_params"]),
        "reduced_params",
    ),
    reason="installed jaxterity predates T-101 (no zoo.cartpole.reduced_params)",
)


@_needs_reduced_params
@pytest.mark.unit
def test_reduced_params_source_canonical_constants() -> None:
    """The uncalibrated zoo robot yields exactly the historical hardcode.

    Guards that wiring the closed-form to ``reduced_params`` is behaviour-
    preserving for the shipped robot: ``(g, mc, mp, L) == (9.81, 1.0, 0.1, 0.5)``,
    the constants the closed-form used before T-101.
    """
    from jaxterity.zoo.cartpole import reduced_params

    p = reduced_params(load("cartpole"))
    assert p == pytest.approx({"g": 9.81, "mc": 1.0, "mp": 0.1, "L": 0.5})


@_needs_reduced_params
@pytest.mark.unit
def test_calibration_propagates_into_deployed_dynamics() -> None:
    """Recalibrating a mass moves the lowered closed-form dynamics, not just the
    handle (T-101).

    Before T-101 the closed-form hardcoded ``mp = 0.1``, so doubling the pole
    mass flipped the attestation handle while the deployed plant stayed put — the
    manifest attested to a model that was not the one running. Now the four
    scalars come from the robot via ``reduced_params``, so the same mutation
    moves both.
    """
    import jax.numpy as jnp
    from jaxterity.zoo.cartpole import reduced_params

    from jaxility.zoo.cartpole import _cartpole_ode

    base = load("cartpole")
    heavy = base.with_parameters({"pole.mass": base.parameters()["pole.mass"] * 2.0})

    # Handle moves (the half that already worked).
    assert base.attestation_handle != heavy.attestation_handle

    # Reduced params move: pole mass doubled, the rest unchanged.
    pb, ph = reduced_params(base), reduced_params(heavy)
    assert pb["mp"] == pytest.approx(0.1)
    assert ph["mp"] == pytest.approx(0.2)
    assert (ph["mc"], ph["L"], ph["g"]) == pytest.approx((pb["mc"], pb["L"], pb["g"]))

    # And the *deployed* closed-form dynamics move — the T-101 fix.
    state = jnp.asarray([0.0, 0.3, 0.0, 0.5])
    control = jnp.asarray([1.0])
    dx_base = _cartpole_ode(pb)(state, control)
    dx_heavy = _cartpole_ode(ph)(state, control)
    assert float(jnp.max(jnp.abs(dx_heavy - dx_base))) > 1e-6


# ---------------------------------------------------------------------------
# T-110: Crazyflie closed-form quadrotor dynamics — a second robot end-to-end.
# The deployed plant is a closed form (ADR-016), sourced from the calibrated
# Robot. These prove it is (a) faithful to the MJX reference, (b) coupled to
# calibration, and (c) inside the smooth-op subset (lowers to CasADi).
# ---------------------------------------------------------------------------


def _has_crazyflie_reference() -> bool:
    try:
        from jaxterity.zoo import crazyflie
    except Exception:
        return False
    return hasattr(crazyflie, "thrust_dynamics")


_needs_crazyflie = pytest.mark.skipif(
    not _has_crazyflie_reference(),
    reason="installed jaxterity predates the Crazyflie zoo entry "
    "(no zoo.crazyflie.thrust_dynamics)",
)


@_needs_crazyflie
@pytest.mark.unit
def test_crazyflie_closed_form_matches_mjx_reference() -> None:
    """The deployed closed form reproduces the MJX reference to ~ULP.

    ADR-016 lowers a closed form, not MJX; this guards that the closed form is a
    faithful stand-in for the real (MJX) dynamics of *this* robot, not merely a
    plausible quadrotor — the faithfulness contract the Cartpole entry also meets.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    from jaxterity.zoo import crazyflie

    from jaxility.zoo.crazyflie import _quadrotor_ode, _reduced_params

    reference = crazyflie.thrust_dynamics()
    closed_form = _quadrotor_ode(_reduced_params(crazyflie.load()))

    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(64):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        state = jnp.asarray(
            np.concatenate(
                [
                    rng.normal(size=3),
                    quat,
                    0.5 * rng.normal(size=3),
                    2.0 * rng.normal(size=3),
                ]
            )
        )
        control = jnp.asarray(
            np.concatenate(
                [
                    [crazyflie.hover_thrust() * (1.0 + 0.3 * rng.normal())],
                    1e-4 * rng.normal(size=3),
                ]
            )
        )
        err = float(
            jnp.max(jnp.abs(reference(state, control) - closed_form(state, control)))
        )
        max_err = max(max_err, err)
    assert max_err < 1e-9, f"closed form drifts from MJX by {max_err:g}"


@_needs_crazyflie
@pytest.mark.unit
def test_crazyflie_calibration_propagates_into_deployed_dynamics() -> None:
    """Doubling the vehicle mass moves both the attestation handle and the
    lowered closed-form dynamics — one model, one truth (T-110, mirrors T-101).
    """
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from jaxterity.zoo import crazyflie

    from jaxility.zoo.crazyflie import _quadrotor_ode, _reduced_params

    base = crazyflie.load()
    heavy = base.with_parameters({"cf2.mass": base.parameters()["cf2.mass"] * 2.0})

    # Handle moves (the half that already worked).
    assert base.attestation_handle != heavy.attestation_handle

    pb, ph = _reduced_params(base), _reduced_params(heavy)
    assert ph["m"] == pytest.approx(2.0 * pb["m"])
    assert ph["I"] == pytest.approx(pb["I"])

    # And the *deployed* closed form moves: at identity attitude (rest) a thrust
    # of 2·(base weight) gives +g of vertical accel under the base mass but ~0
    # under the doubled mass.
    state = jnp.zeros(13).at[3].set(1.0)  # identity quaternion (w=1), at rest
    control = jnp.asarray([2.0 * crazyflie.hover_thrust(), 0.0, 0.0, 0.0])
    dx_base = _quadrotor_ode(pb)(state, control)
    dx_heavy = _quadrotor_ode(ph)(state, control)
    assert float(jnp.max(jnp.abs(dx_heavy - dx_base))) > 1e-6


@_needs_crazyflie
@pytest.mark.unit
def test_crazyflie_closed_form_lowers_to_casadi() -> None:
    """The closed form is inside the smooth-op subset acados consumes: it
    translates to a CasADi function (no CoverageError), so Crazyflie is
    end-to-end lowerable, not merely simulatable.
    """
    from jaxility.lowering import CasadiFunction, translate
    from jaxility.zoo.crazyflie import _dynamics_factory

    dynamics, state_shape, control_shape = _dynamics_factory()
    casadi_fn = translate(
        dynamics,
        in_shapes=(state_shape, control_shape),
        dtype="float64",
        target_family="mock-cortex-a",
        name="crazyflie",
    )
    assert isinstance(casadi_fn, CasadiFunction)


# ---------------------------------------------------------------------------
# T-111: SO-100 manipulator dynamics — the first arm, end-to-end. Unlike the
# flyers' explicit closed form, a manipulator needs M(q)⁻¹ (absent from the
# smooth-op subset), so the deployed plant is a Featherstone ABA that lowers to
# CasADi. It is validated to *manipulator grade* against MJX, not ULP: an
# independent recursive algorithm and MuJoCo's internal cinert CRB diverge by
# ~1e-6 on this featherweight arm — a representational floor, not a bug
# (ADR-016). 1e-4 is a comfortable, honest bound; measured ~1e-5.
# X500 (zoo entry): rotor thrusts as the controls
# ---------------------------------------------------------------------------


def _has_x500() -> bool:
    try:
        from jaxterity.zoo import x500
    except Exception:
        return False
    return hasattr(x500, "rotor_dynamics")


_needs_x500 = pytest.mark.skipif(
    not _has_x500(),
    reason="installed jaxterity predates the X500 zoo entry (no zoo.x500)",
)

# Largest absolute difference allowed between the lowered X500 dynamics and
# Jaxterity's, in SI units: float64 round-off.
X500_DYNAMICS_ATOL = 1e-9


def _x500_lowered():
    import numpy as np

    from jaxility.api import zoo_dynamics
    from jaxility.zoo import load

    fn = zoo_dynamics(load("x500")).fn
    return lambda x, u: np.asarray(fn(x, u)).reshape(13)


def _x500_states(count: int):
    """Hover with hover thrusts, then ``count`` random states and thrusts."""
    import numpy as np
    from jaxterity.zoo import x500

    hover = np.zeros(13)
    hover[3] = 1.0
    yield hover, np.full(4, x500.hover_thrust() / 4.0)
    rng = np.random.default_rng(3)
    for _ in range(count):
        state = rng.normal(size=13)
        state[3:7] /= np.linalg.norm(state[3:7])
        yield state, rng.uniform(0.0, x500.K_F * x500.MAX_SPEED**2, size=4)


@_needs_x500
@pytest.mark.unit
def test_x500_constants_are_jaxterity_s() -> None:
    """The entry writes the nominal numbers out (the registry must load without
    an X500); they are Jaxterity's, and the solver's bounds follow from them."""
    from jaxterity.zoo import x500

    from jaxility.zoo import load
    from jaxility.zoo import x500 as entry

    assert entry._MASS == x500.MASS
    assert entry._K_F == x500.K_F
    assert entry._MAX_SPEED == x500.MAX_SPEED
    assert entry._GRAVITY == float(x500.load().gravity)
    options = load("x500").template_options
    assert options["input_bounds"] == ((0.0,) * 4, (x500.K_F * x500.MAX_SPEED**2,) * 4)
    assert options["input_reference"] == pytest.approx([x500.hover_thrust() / 4.0] * 4)


@_needs_x500
@pytest.mark.unit
def test_x500_lowered_dynamics_match_jaxterity() -> None:
    """At hover and ten random states the CasADi function agrees with
    ``thrust_dynamics`` driven by the wrench of the rotors at the speeds that
    give those thrusts, and with ``rotor_dynamics`` without drag."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxterity.actuators import rotor_wrench
    from jaxterity.zoo import x500

    jax.config.update("jax_enable_x64", True)
    lowered = _x500_lowered()
    by_wrench = x500.thrust_dynamics()
    by_speed = x500.rotor_dynamics(drag_coefficient=0.0)
    rotors = x500.rotors()
    for state, thrusts in _x500_states(10):
        speeds = jnp.sqrt(jnp.asarray(thrusts) / x500.K_F)
        force_moment = rotor_wrench(rotors, speeds)
        wrench = jnp.concatenate([force_moment[2:3], force_moment[3:]])
        got = lowered(state, thrusts)
        for reference in (
            by_wrench(jnp.asarray(state), wrench),
            by_speed(jnp.asarray(state), speeds),
        ):
            np.testing.assert_allclose(
                got, np.asarray(reference), rtol=0.0, atol=X500_DYNAMICS_ATOL
            )


@_needs_x500
@pytest.mark.unit
@pytest.mark.parametrize(
    "moment,raised",
    [
        ((0.0, 0.0, 0.0), ()),
        ((0.3, 0.0, 0.0), (1, 2)),  # roll: the left rotors
        ((0.0, 0.3, 0.0), (1, 3)),  # pitch nose down: the rear rotors
        ((0.0, 0.0, 0.1), (2, 3)),  # yaw: the clockwise rotors
    ],
    ids=["hover", "roll", "pitch", "yaw"],
)
def test_x500_mapping_is_jaxterity_s_allocation(moment, raised) -> None:
    """The thrusts of Jaxterity's allocation for a demand give that demand back
    through the lowered dynamics, and the expected rotors carry it."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxterity.flight.laws import allocate_yaw_last
    from jaxterity.zoo import x500

    jax.config.update("jax_enable_x64", True)
    allocation, kept = allocate_yaw_last(
        x500.rotors(), x500.hover_thrust(), jnp.asarray(moment)
    )
    assert float(kept) == 1.0 and not bool(allocation.saturated)
    thrusts = x500.K_F * np.asarray(allocation.speeds) ** 2

    hover = np.zeros(13)
    hover[3] = 1.0
    rate_dot = _x500_lowered()(hover, thrusts)[7:]
    np.testing.assert_allclose(rate_dot[:3], 0.0, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(
        rate_dot[3:] * np.asarray(x500.INERTIA), moment, rtol=0.0, atol=1e-9
    )
    even = x500.hover_thrust() / 4.0
    above = tuple(i for i in range(4) if thrusts[i] > even + 1e-9)
    assert above == raised


# ---------------------------------------------------------------------------

SO100_MANIPULATOR_RTOL = 1e-4


def _has_so100() -> bool:
    try:
        from jaxterity.zoo import load

        return hasattr(load("so100"), "functional_dynamics")
    except Exception:
        return False


_needs_so100 = pytest.mark.skipif(
    not _has_so100(), reason="installed jaxterity has no so100 functional_dynamics"
)


@_needs_so100
@pytest.mark.unit
def test_so100_closed_form_matches_mjx_reference() -> None:
    """The ABA reproduces the MJX reference to manipulator grade in a
    contact-free, non-singular regime — a faithful stand-in for the real
    dynamics of *this* arm, not merely a plausible manipulator."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    from jaxterity.zoo import load

    from jaxility.zoo.so100 import _dynamics_factory

    reference = load("so100").functional_dynamics()
    f, _, _ = _dynamics_factory()

    rng = np.random.default_rng(0)
    home = np.array([0.3, -0.8, 1.2, -0.6, 0.4, 0.2])  # bent, well-conditioned
    max_rel = 0.0
    for _ in range(64):
        q = home + rng.uniform(-0.15, 0.15, 6)
        qd = rng.uniform(-0.15, 0.15, 6)
        tau = rng.uniform(-0.02, 0.02, 6)
        state = jnp.asarray(np.concatenate([q, qd]))
        control = jnp.asarray(tau)
        ref = np.asarray(reference(state, control))[6:]
        mine = np.asarray(f(state, control))[6:]
        max_rel = max(max_rel, np.max(np.abs(ref - mine)) / np.max(np.abs(ref)))
    assert max_rel < SO100_MANIPULATOR_RTOL, f"ABA drifts from MJX by {max_rel:g}"


@_needs_so100
@pytest.mark.unit
def test_so100_calibration_propagates_into_deployed_dynamics() -> None:
    """Doubling a link mass moves both the attestation handle and the lowered
    ABA dynamics — one model, one truth (T-111, mirrors T-101)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from jaxterity.zoo import load

    from jaxility.zoo.so100._dynamics import manipulator_ode, spatial_tree

    base = load("so100")
    heavy = base.with_parameters(
        {"lower_arm_link.mass": base.parameters()["lower_arm_link.mass"] * 2.0}
    )
    assert base.attestation_handle != heavy.attestation_handle

    fb, n = manipulator_ode(spatial_tree(base), float(base.gravity))
    fh, _ = manipulator_ode(spatial_tree(heavy), float(heavy.gravity))
    state = jnp.asarray([0.3, -0.8, 1.2, -0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tau = jnp.zeros(n)
    dx_base = fb(state, tau)
    dx_heavy = fh(state, tau)
    assert float(jnp.max(jnp.abs(dx_heavy - dx_base))) > 1e-6


@_needs_so100
@pytest.mark.unit
def test_so100_closed_form_lowers_to_casadi() -> None:
    """The ABA is inside the smooth-op subset — it translates to a CasADi
    function (no CoverageError), so SO-100 is end-to-end lowerable."""
    from jaxility.lowering import CasadiFunction, translate
    from jaxility.zoo.so100 import _dynamics_factory

    dynamics, state_shape, control_shape = _dynamics_factory()
    casadi_fn = translate(
        dynamics,
        in_shapes=(state_shape, control_shape),
        dtype="float64",
        target_family="mock-cortex-a",
        name="so100",
    )
    assert isinstance(casadi_fn, CasadiFunction)
