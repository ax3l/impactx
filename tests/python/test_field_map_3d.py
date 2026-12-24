#!/usr/bin/env python3
#
# Copyright 2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the element FieldMap3D and the module field_maps. The reference is a
# numerical integration of the equations of motion with the Lorentz force and of the Thomas-BMT
# equation, in fields that are known everywhere. The tests of the symplecticity and reversibility of all elements include
# FieldMap3D as well.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from impactx import Config, ImpactX, elements, field_maps

is_single = Config.precision == "SINGLE"
double_only = pytest.mark.skipif(
    is_single, reason="compares small differences of trajectories"
)

c = 299792458.0  # m/s
mass_MeV = 938.27208816
q_mc = c / (mass_MeV * 1.0e6)  # proton, 1/(T m)
anomaly = 1.792847  # proton

COLS = [
    "position_x",
    "momentum_x",
    "position_y",
    "momentum_y",
    "position_t",
    "momentum_t",
]
J = np.kron(np.eye(3), np.array([[0.0, 1.0], [-1.0, 0.0]]))


# =============================================================================
# Fields
# =============================================================================

# straight element: fields that vanish at both ends
ds = 0.3  # m
half_width = 0.03  # m
freq = 352.21e6  # Hz
k = 2.0 * np.pi * freq / c
phase = 25.0  # deg


def envelope(z):
    return np.exp(-0.5 * ((z - 0.5 * ds) / 0.022) ** 2)


def static_a(x, y, z, deflect=1.0):
    """Vector potential of a quadrupole, a sextupole, a solenoid and a dipole in T m"""
    return [
        -0.5 * y * envelope(z),
        0.5 * x * envelope(z),
        (
            4.0 * (y**2 - x**2)
            + 3.0 * x * y
            - 40.0 * (x**3 - 3.0 * x * y**2)
            + 0.02 * deflect * y
        )
        * envelope(z + 0.01),
    ]


def rf_e(x, y, z, deflect=1.0):
    """Amplitude of an RF electric field times q/(m c^2) in 1/m

    @param deflect strength of the terms that deflect particles on the axis
    """
    return [
        2.0e-3 * np.sin(20.0 * x + 5.0 * y) * envelope(z - 0.02),
        1.0e-3 * np.sin(12.0 * x - 9.0 * y + deflect) * envelope(z + 0.02),
        5.0e-3 * np.cosh(15.0 * x) * np.cos(11.0 * y + 0.1 * deflect) * envelope(z),
    ]


def static_phi(x, y, z, deflect=1.0, skew=1.0):
    """Potential of a static electric field times q/(m c^2): deflectors, lenses and a sextupole

    @param skew strength of the terms that are not symmetric to the plane y = 0
    """
    f = x**2 + 0.4 * y**2 + 0.3 * skew * x * y + 15.0 * (x**3 - 3.0 * x * y**2)
    return [(f + 4.0e-3 * deflect * (x - 0.7 * skew * y)) * envelope(z - 0.01)]


def derivatives(field, x, y, z, **kwargs):
    """Derivatives of a real, analytic field, exact to rounding errors (complex step)"""
    h = 1.0e-30
    return [
        [np.imag(f) / h for f in field(*position, **kwargs)]
        for position in [
            (x + 1j * h, y, z),
            (x, y + 1j * h, z),
            (x, y, z + 1j * h),
        ]
    ]


def curl(field, x, y, z, **kwargs):
    """Curl of a vector field"""
    dx, dy, dz = derivatives(field, x, y, z, **kwargs)
    return [dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]]


def static_e(x, y, z, **kwargs):
    """Static electric field times q/(m c^2) in 1/m, with an acceleration on the axis"""
    e = [-f for (f,) in derivatives(static_phi, x, y, z, **kwargs)]
    return [e[0], e[1], e[2] + 0.03 * envelope(z)]


def straight_fields(magnet, rf, electric=0.0):
    """The fields E q/(m c^2) and B q/(m c) in 1/m as a function of x, y, z, t"""

    def fields(x, y, z, t):
        psi = k * t + np.radians(phase)
        b = np.array(curl(static_a, x, y, z)) * magnet * q_mc
        b = b - np.array(curl(rf_e, x, y, z)) * rf * np.sin(psi) / k
        e = np.array(rf_e(x, y, z)) * rf * np.cos(psi)
        return e + np.array(static_e(x, y, z)) * electric, b

    return fields


def straight_map(
    magnet, rf, electric=0.0, nx=25, nz=121, deflect=1.0, skew=1.0, rf_b=False, **kwargs
):
    """A field map with the samples of the fields

    @param magnet scaling factor of the static magnetic field
    @param rf scaling factor of the RF field
    @param electric scaling factor of the static electric field, instead of an RF field
    @param rf_b with samples of the magnetic field of the RF field?
    """
    x = np.linspace(-half_width, half_width, nx)
    X, Y, Z = np.meshgrid(x, x, np.linspace(0.0, ds, nz), indexing="ij")
    if magnet:
        bx, by, bz = curl(static_a, X, Y, Z, deflect=deflect)
        kwargs.update(bx=bx, by=by, bz=bz, bscale=magnet)
    if rf:
        ex, ey, ez = rf_e(X, Y, Z, deflect=deflect)
        kwargs.update(ex=ex, ey=ey, ez=ez, escale=rf, freq=freq, phase=phase)
        if rf_b:
            cb = [-b / k for b in curl(rf_e, X, Y, Z, deflect=deflect)]
            kwargs.update(zip(["cbx", "cby", "cbz"], cb))
    if electric:
        ex, ey, ez = static_e(X, Y, Z, deflect=deflect, skew=skew)
        kwargs.update(ex=ex, ey=ey, ez=ez, escale=electric)
    return elements.FieldMap3D(
        ds=ds,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        **kwargs,
    )


# RF gap with rotational symmetry
KZ = 40.0  # 1/m


def gap_field(r, z):
    """Amplitudes of an RF field with Ez = cos(KZ z) on the axis: Er, Ez, and c Bphi"""
    kr = np.sqrt(KZ**2 - k**2)

    def bessel_i(n, u):
        """modified Bessel functions I_0(u) and I_1(u)"""
        angle = (np.arange(32) + 0.5) * np.pi / 32
        return np.mean(
            np.exp(np.multiply.outer(u, np.cos(angle))) * np.cos(n * angle), axis=-1
        )

    return (
        KZ / kr * bessel_i(1, kr * r) * np.sin(KZ * z),
        bessel_i(0, kr * r) * np.cos(KZ * z),
        -k / kr * bessel_i(1, kr * r) * np.cos(KZ * z),
    )


# bending magnet with soft edges
bend_ds = 0.9  # m
bend = dict(x_in=0.02, phi_in=3.0)


def bend_b(y, z):
    """A dipole that is uniform in x: By + i Bz is an analytic function of z + i y"""
    u = z + 1j * y
    f = 0.5 * (np.tanh((u - 0.25) / 0.04) - np.tanh((u - 0.65) / 0.04))
    return f.real, f.imag


def bend_map(b0, ny=13, nz=241, **kwargs):
    y = np.linspace(-half_width, half_width, ny)
    _, Y, Z = np.meshgrid(np.arange(5), y, np.linspace(0.0, bend_ds, nz), indexing="ij")
    by, bz = bend_b(Y, Z)
    return elements.FieldMap3D(
        ds=bend_ds,
        xmin=-0.15,
        xmax=0.15,
        ymin=-half_width,
        ymax=half_width,
        by=by,
        bz=bz,
        bscale=b0,
        follow_orbit=True,
        **bend,
        **kwargs,
    )


# =============================================================================
# Tracking
# =============================================================================


def integrate(fields, particles, length, nsteps=3000):
    """Integrate the equations of motion in z with the classical Runge-Kutta method

    @param particles x, y, t [m], ux, uy [m c], gamma, and optionally the spin
    """

    def rhs(z, s):
        x, y, t, ux, uy, gamma = s[:6]
        uz = np.sqrt(gamma**2 - 1.0 - ux**2 - uy**2)
        e, b = fields(x, y, z, t)
        orbit = [
            ux / uz,
            uy / uz,
            gamma / uz,
            (e[0] * gamma + uy * b[2] - uz * b[1]) / uz,
            (e[1] * gamma + uz * b[0] - ux * b[2]) / uz,
            (e[0] * ux + e[1] * uy + e[2] * uz) / uz,
        ]
        if len(s) == 6:
            return np.array(orbit)
        # Thomas-BMT equation, e.g., J. D. Jackson, Classical Electrodynamics, Eq. (11.170)
        beta = np.array([ux, uy, uz]) / gamma
        e, b = [np.broadcast_to(f.T, beta.T.shape).T for f in (np.array(e), b)]
        omega = -(
            (anomaly + 1.0 / gamma) * b
            - anomaly * gamma / (gamma + 1.0) * np.sum(beta * b, axis=0) * beta
            - (anomaly + 1.0 / (gamma + 1.0)) * np.cross(beta, e, axis=0)
        )
        return np.array([*orbit, *(np.cross(omega, s[6:], axis=0) * gamma / uz)])

    s = np.array(particles, dtype=float).T
    h = length / nsteps
    for i in range(nsteps):
        z = i * h
        k1 = rhs(z, s)
        k2 = rhs(z + 0.5 * h, s + 0.5 * h * k1)
        k3 = rhs(z + 0.5 * h, s + 0.5 * h * k2)
        k4 = rhs(z + h, s + h * k3)
        s = s + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return s.T


@pytest.fixture(scope="function")
def sim(request):
    sim = ImpactX()
    sim.spin = getattr(request, "param", False)
    sim.space_charge = False
    sim.diagnostics = False
    sim.slice_step_diagnostics = False
    sim.init_grids()
    yield sim
    sim.finalize()


def push(sim, el, particles, kin_energy_MeV, spins=None):
    """Push particles, given as x, px, y, py, t, pt, through all slices of an element

    Lost particles are not a number in the returned array. With spins, it has the columns sx, sy
    and sz as well.
    """
    beam = sim.beam
    ref = beam.ref
    ref.reset()
    ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(kin_energy_MeV)
    ref.set_gyromagnetic_anomaly(anomaly)
    ref.sedge = ref.s

    x, px, y, py, t, pt = np.array(particles, dtype=float).T
    kwargs, cols = {}, COLS
    if spins is not None:
        kwargs = dict(zip(["sx", "sy", "sz"], np.array(spins, dtype=float).T))
        cols = [*COLS, "spin_x", "spin_y", "spin_z"]
    beam.clear_particles()
    beam.add_n_particles(x, y, t, px, py, pt, ref.qm_ratio_SI, 1.0e-15, **kwargs)
    for _ in range(el.nslice):
        el.push(beam)

    # lost particles stay in the container, flagged invalid
    df = beam.to_df(local=True).reset_index(drop=True)
    valid = (df["idcpu"].to_numpy(dtype=np.uint64) >> np.uint64(63)) == 1
    out = df[cols].to_numpy(dtype=np.float64)
    out[~valid] = np.nan
    # sort by the particle id, without the bit for valid particles
    order = np.argsort(df["idcpu"].to_numpy(dtype=np.uint64) & np.uint64(2**63 - 1))
    return out[order]


# x, px, y, py, t, pt
PARTICLES = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0e-3, -2.0e-3, 3.0e-3, 1.0e-3, 0.0, 0.0],
        [-5.0e-3, 3.0e-3, 2.0e-3, -4.0e-3, 4.0e-3, 2.0e-3],
        [2.0e-3, 1.0e-3, -8.0e-3, 5.0e-3, -6.0e-3, -3.0e-3],
    ]
)


SPINS = np.array([[0.0, 0.6, 0.8], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


@double_only
@pytest.mark.parametrize("sim", [True, False], indirect=True, ids=["spin", "nospin"])
@pytest.mark.parametrize(
    ("magnet", "rf", "rf_b", "electric", "steps"),
    [
        (1.0, 0.0, False, 0.0, 5),
        (0.0, 1.0, False, 0.0, 5),
        (1.0, 1.0, False, 0.0, 5),
        (0.0, 1.0, True, 0.0, 5),
        (1.0, 1.0, True, 0.0, 5),
        # terms of higher order in the step size are not small with 5 steps
        (0.0, 0.0, False, 1.0, 10),
        (1.0, 0.0, False, 1.0, 5),
    ],
    ids=[
        "static_b",
        "rf_e",
        "static_b_rf_e",
        "rf_eb",
        "static_b_rf_eb",
        "static_e",
        "static_b_e",
    ],
)
def test_vs_integration(sim, magnet, rf, rf_b, electric, steps):
    """Tracking converges to the motion under the Lorentz force, and the spin to its precession"""
    kin_energy_MeV = 20.0
    ref = sim.beam.ref

    gamma = 1.0 + kin_energy_MeV / mass_MeV
    bg = np.sqrt(gamma**2 - 1.0)
    x, px, y, py, t, pt = PARTICLES.T
    start = np.array([x, y, t, px * bg, py * bg, gamma - pt * bg]).T
    if sim.spin:
        start = np.hstack([start, SPINS])
    expected = integrate(straight_fields(magnet, rf, electric), start, ds)
    change = np.abs(expected[:, 3:6]).max()
    if sim.spin:
        assert np.abs(expected[:, 6:] - SPINS).max() > 1.0e-3

    errors = {}
    for int_order, mapsteps in [(2, 10), (2, 20), (4, steps), (4, 2 * steps)]:
        out = push(
            sim,
            straight_map(
                magnet,
                rf,
                electric=electric,
                rf_b=rf_b,
                int_order=int_order,
                mapsteps=mapsteps,
                nslice=2,
            ),
            PARTICLES,
            kin_energy_MeV,
            spins=SPINS if sim.spin else None,
        )
        out[:, [1, 3, 5]] *= ref.beta_gamma
        out[:, 4] += ref.t
        out[:, 5] = ref.gamma - out[:, 5]
        difference = np.abs(
            out[:, [0, 2, 4, 1, 3, 5, *range(6, out.shape[1])]] - expected
        )
        errors[int_order, mapsteps] = [difference[:, :6].max()]
        if sim.spin:
            errors[int_order, mapsteps].append(difference[:, 6:].max())

    print(errors, change)
    for coarse, fine in zip(errors[2, 10], errors[2, 20]):
        assert coarse / fine > 3.5
    for coarse, fine in zip(errors[4, steps], errors[4, 2 * steps]):
        assert coarse / fine > 10.0
    assert errors[4, 2 * steps][0] < 1.0e-7 * change
    if sim.spin:
        assert errors[4, 2 * steps][1] < 5.0e-7


@double_only
def test_bend_vs_integration(sim):
    """The reference particle follows its orbit, and the beam is relative to it"""
    kin_energy_MeV = 1000.0
    b0 = 1.1
    gamma = 1.0 + kin_energy_MeV / mass_MeV
    bg = np.sqrt(gamma**2 - 1.0)

    def fields(x, y, z, t):
        by, bz = bend_b(y, z)
        return np.zeros((3, *np.shape(x))), b0 * q_mc * np.array([0.0 * x, by, bz])

    # the particles start in the plane normal to the reference orbit, ...
    angle_in = np.radians(bend["phi_in"])
    x, px, y, py, t, pt = PARTICLES.T
    g = gamma - pt * bg
    ux, uy = px * bg, py * bg
    us = np.sqrt(g**2 - 1.0 - ux**2 - uy**2)
    ux, uz = [
        ux * np.cos(angle_in) + us * np.sin(angle_in),
        us * np.cos(angle_in) - ux * np.sin(angle_in),
    ]
    # ... drift to the first plane of the map, ...
    dz = x * np.sin(angle_in)
    start = [
        bend["x_in"] + x * np.cos(angle_in) + ux / uz * dz,
        y + uy / uz * dz,
        t + g / uz * dz,
        ux,
        uy,
        g,
    ]
    end = integrate(fields, np.array(start).T, bend_ds)
    # ... and drift from its last plane to the plane normal to the orbit of the first particle
    x, y, t, ux, uy, g = end.T
    x_out, t_out = x[0], t[0]
    angle_out = np.arcsin(ux[0] / bg)
    uz = np.sqrt(g**2 - 1.0 - ux**2 - uy**2)
    us = uz * np.cos(angle_out) + ux * np.sin(angle_out)
    tau = -(x - x_out) * np.sin(angle_out) / us
    expected = np.array(
        [
            (x - x_out + ux * tau) * np.cos(angle_out) - uz * tau * np.sin(angle_out),
            (ux * np.cos(angle_out) - uz * np.sin(angle_out)) / bg,
            y + uy * tau,
            uy / bg,
            t + g * tau - t_out,
            (gamma - g) / bg,
        ]
    ).T

    el = bend_map(b0, int_order=4, mapsteps=20, nslice=2)
    out = push(sim, el, PARTICLES, kin_energy_MeV)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(out[0], np.zeros(6), rtol=0, atol=1.0e-14)

    # the reference particle starts in the direction of the global z axis
    ref = sim.beam.ref
    angle = angle_out - angle_in
    assert abs(angle) > np.radians(4.0)
    delta_x = x_out - bend["x_in"]
    np.testing.assert_allclose(
        [ref.x, ref.y, ref.z, ref.px / bg, ref.py, ref.pz / bg, ref.t, ref.s],
        [
            delta_x * np.cos(angle_in) - bend_ds * np.sin(angle_in),
            0.0,
            bend_ds * np.cos(angle_in) + delta_x * np.sin(angle_in),
            np.sin(angle),
            0.0,
            np.cos(angle),
            t_out,
            bend_ds,
        ],
        rtol=0,
        atol=1.0e-7,
    )


@pytest.mark.parametrize("sim", [True], indirect=True, ids=["spin"])
def test_bend_spin(sim):
    """In the plane of a bend, the spin turns by G gamma times the bending angle"""
    kin_energy_MeV = 1000.0
    el = bend_map(1.1, int_order=4, mapsteps=20, nslice=2)
    out = push(sim, el, [np.zeros(6)] * 2, kin_energy_MeV, [[0, 0, 1], [0, 1, 0]])

    ref = sim.beam.ref
    bending_angle = np.arctan2(ref.px, ref.pz)
    assert abs(bending_angle) > np.radians(4.0)
    # relative to the direction of the motion
    angle = anomaly * ref.gamma * bending_angle
    atol = 1.0e-5 if is_single else 1.0e-8
    np.testing.assert_allclose(
        out[:, 6:], [[np.sin(angle), 0, np.cos(angle)], [0, 1, 0]], rtol=0, atol=atol
    )


@pytest.mark.parametrize("sim", [True], indirect=True, ids=["spin"])
def test_wien_filter(sim):
    """Crossed electric and magnetic fields turn the spin and do not deflect the particle"""
    kin_energy_MeV = 20.0
    length = 0.5
    by = 0.04  # T
    gamma = 1.0 + kin_energy_MeV / mass_MeV
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    uniform = np.ones((4, 4, 5))
    el = elements.FieldMap3D(
        ds=length,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        by=uniform,
        bscale=by,
        ex=uniform,
        escale=beta * by * q_mc,
        mapsteps=5,
        nslice=2,
    )
    out = push(sim, el, [np.zeros(6)], kin_energy_MeV, [[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        out[0, :6], np.zeros(6), rtol=0, atol=1.0e-7 if is_single else 1.0e-15
    )
    angle = -(1.0 + anomaly) * by * q_mc * length / (beta * gamma**2)
    assert abs(angle) > 0.05
    np.testing.assert_allclose(
        out[0, 6:],
        [np.sin(angle), 0.0, np.cos(angle)],
        rtol=0,
        atol=2.0e-5 if is_single else 1.0e-13,
    )


@double_only
@pytest.mark.parametrize("sim", [True], indirect=True, ids=["spin"])
@pytest.mark.parametrize("name", ["deflector", "bend"])
def test_reverse(sim, name):
    """The slices of a reversed element undo the ones of the element in reverse order"""
    if name == "bend":
        el = bend_map(1.1, nslice=3)
    else:
        el = straight_map(0.0, 0.0, electric=1.0, skew=0.0, nslice=3)
        el.follow_orbit = True
        el.x_in, el.phi_in = 0.004, 0.3
    push(sim, el, PARTICLES, 20.0 if name == "deflector" else 1000.0, SPINS)
    ref = sim.beam.ref
    assert np.hypot(ref.x, ref.y) > 1.0e-4
    el.reverse()
    ref.sedge = ref.s
    for _ in range(el.nslice):
        el.push(sim.beam)
    df = sim.beam.to_df(local=True)
    out = df[[*COLS, "spin_x", "spin_y", "spin_z"]].to_numpy()
    np.testing.assert_allclose(out, np.hstack([PARTICLES, SPINS]), rtol=0, atol=1.0e-13)
    np.testing.assert_allclose(
        [ref.x, ref.y, ref.z, ref.t, ref.s], np.zeros(5), rtol=0, atol=1.0e-13
    )


@double_only
def test_electrostatic_energy(sim):
    """A static field changes the energy by the difference of its potential, for any step size"""
    kin_energy_MeV = 2.0
    el = straight_map(0.3, 0.0, electric=0.1, mapsteps=2, nslice=3)
    ref = sim.beam.ref
    out = push(sim, el, PARTICLES, kin_energy_MeV)
    z = np.linspace(0.0, ds, 2001)  # the field vanishes at both ends
    gain = 0.003 * np.sum(envelope(z)) * (z[1] - z[0])
    gamma = 1.0 + kin_energy_MeV / mass_MeV
    assert ref.gamma - gamma == pytest.approx(gain, rel=1.0e-6)
    # there is no transverse field at both ends
    energy_in = -PARTICLES[:, 5] * np.sqrt(gamma**2 - 1.0)
    energy_out = -out[:, 5] * ref.beta_gamma
    np.testing.assert_allclose(energy_out, energy_in, rtol=0, atol=1.0e-13)


def test_decelerated_to_rest(sim):
    """Neither the reference particle nor the beam pass a potential above their energy"""
    kin_energy = 2.0 / mass_MeV
    z = np.linspace(-1.0, 1.0, 41)
    hill = np.exp(-0.5 * (z / 0.2) ** 2)
    ez = np.broadcast_to(z / 0.2**2 * hill, (5, 5, 41))

    def field_map(height):
        """An electrostatic mirror with a height relative to the kinetic energy"""
        return elements.FieldMap3D(
            ds=2.0,
            xmin=-half_width,
            xmax=half_width,
            ymin=-half_width,
            ymax=half_width,
            ez=ez,
            escale=height * kin_energy,
            mapsteps=100,
        )

    ref = sim.beam.ref
    ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(2.0)
    particles = np.zeros((3, 6))
    particles[1:, 5] = np.array([-0.2, 0.2]) * kin_energy / ref.beta_gamma
    out = push(sim, field_map(0.9), particles, 2.0)
    np.testing.assert_array_equal(np.isnan(out[:, 0]), [False, False, True])
    assert ref.kin_energy_MeV == pytest.approx(2.0, rel=1.0e-3)
    with pytest.raises(RuntimeError, match="decelerated to rest"):
        push(sim, field_map(1.1), particles, 2.0)


@double_only
@pytest.mark.parametrize("sim", [True], indirect=True, ids=["spin"])
@pytest.mark.parametrize(
    "name", ["straight", "straight_rf_b", "electric", "deflector", "bend"]
)
def test_slices_and_transfer_map(sim, name):
    """Slices do not change the result, and the linear map is the Jacobian of the tracking"""
    kin_energy_MeV = 1000.0 if name == "bend" else 20.0

    def field_map(mapsteps, nslice):
        kwargs = dict(mapsteps=mapsteps, nslice=nslice)
        if name == "bend":
            return bend_map(1.1, **kwargs)
        if name == "deflector":
            kwargs.update(follow_orbit=True, x_in=0.004, phi_in=0.3)
            return straight_map(0.0, 0.0, electric=1.0, skew=0.0, **kwargs)
        # without a deflection, so that the axis is an orbit
        if name == "electric":
            return straight_map(1.0, 0.0, electric=1.0, deflect=0.0, **kwargs)
        rf_b = name == "straight_rf_b"
        return straight_map(1.0, 1.0, deflect=0.0, rf_b=rf_b, **kwargs)

    one = push(sim, field_map(40, 1), PARTICLES, kin_energy_MeV, SPINS)
    ref_one = sim.beam.ref.copy()
    four = push(sim, field_map(10, 4), PARTICLES, kin_energy_MeV, SPINS)
    np.testing.assert_allclose(four, one, rtol=0, atol=1.0e-12)
    for coordinate in ["x", "y", "z", "t", "px", "py", "pz", "pt"]:
        assert getattr(sim.beam.ref, coordinate) == pytest.approx(
            getattr(ref_one, coordinate), rel=1.0e-12, abs=1.0e-12
        )

    step = 1.0e-5
    delta = step * np.eye(6)
    out = push(sim, field_map(10, 4), np.vstack([delta, -delta]), kin_energy_MeV)
    jacobian = ((out[:6] - out[6:]) / (2.0 * step)).T
    bg_out = sim.beam.ref.beta_gamma

    ref = sim.beam.ref
    ref.reset()
    ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(kin_energy_MeV)
    bg_in = ref.beta_gamma
    lattice = elements.KnownElementsList([field_map(10, 4)])
    M = np.array(lattice.transfer_map(ref).to_numpy())
    np.testing.assert_allclose(jacobian, M, rtol=0, atol=1.0e-6 * np.abs(M).max())
    np.testing.assert_allclose(M.T @ J @ M, bg_in / bg_out * J, rtol=0, atol=1.0e-11)


@double_only
@pytest.mark.parametrize("num_samples", [11, 41])
def test_rounded_samples(sim, num_samples):
    """With both fields of an RF cavity, the errors of the samples are not amplified

    Tables of field solvers are accurate to a few digits. If the magnetic field follows from the
    samples of the electric field, their errors are divided by the distance of the samples.
    """
    kin_energy_MeV = (
        16.0  # the particles see the accelerating phase over the whole length
    )
    r = np.linspace(0.0, 0.015, 21)
    z = np.linspace(-np.pi / KZ, np.pi / KZ, 81)
    samples = np.array(gap_field(*np.meshgrid(r, z, indexing="ij")))
    noise = np.random.default_rng(seed=1).uniform(-1.0e-3, 1.0e-3, samples.shape)
    noise[[0, 2], 0] = 0.0  # Er and Bphi vanish on the axis

    ref = sim.beam.ref
    maps = []
    for e_r, e_z, cb_phi in [samples, samples * (1.0 + noise)]:
        fields = field_maps.from_axisymmetric(
            r, z, e_r, e_z, num_samples=num_samples, azimuthal=cb_phi
        )
        ref.reset()
        ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(kin_energy_MeV)
        el = elements.FieldMap3D(
            escale=0.02, freq=freq, phase=-120.0, mapsteps=80, **fields
        )
        lattice = elements.KnownElementsList([el])
        maps.append(np.array(lattice.transfer_map(ref).to_numpy()))
    exact, rounded = maps
    print(exact[1, 0], rounded[1, 0], exact[5, 4], rounded[5, 4])
    assert abs(exact[1, 0]) > 0.05
    assert rounded[1, 0] == pytest.approx(exact[1, 0], rel=1.0e-2)
    assert rounded[3, 2] == pytest.approx(exact[3, 2], rel=1.0e-2)
    assert rounded[5, 4] == pytest.approx(exact[5, 4], rel=1.0e-3)


def test_uniform_gradient(sim):
    """Without fringe fields, the map of a quadrupole is the one of ExactQuad"""
    g = 8.0  # T/m
    x = np.linspace(-half_width, half_width, 5)
    X, Y, _ = np.meshgrid(x, x, np.arange(4), indexing="ij")
    kin_energy_MeV = 100.0
    field_map = elements.FieldMap3D(
        ds=0.2,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        bx=Y,
        by=X,
        bscale=g,
        int_order=4,
        mapsteps=10,
    )
    quad = elements.ExactQuad(ds=0.2, k=g, unit=1, int_order=6, mapsteps=20)
    out = push(sim, field_map, PARTICLES, kin_energy_MeV)
    expected = push(sim, quad, PARTICLES, kin_energy_MeV)
    atol = 2.0e-7 if is_single else 2.0e-9
    np.testing.assert_allclose(out, expected, rtol=0, atol=atol)


def test_lost_particles(sim):
    """Particles that leave the grid are lost, all others are not"""
    particles = np.zeros((5, 6))
    particles[1, 0] = 1.1 * half_width  # outside at the entrance
    particles[2, 3] = 0.12  # leaves the map in the vertical plane
    particles[3, 0] = 0.9 * half_width
    particles[4, 2] = -0.9 * half_width
    out = push(sim, straight_map(0.0, 1.0), particles, 20.0)
    np.testing.assert_array_equal(
        np.isnan(out[:, 0]), [False, True, True, False, False]
    )


def test_properties():
    """Settings can be changed, and copies share the samples"""
    el = straight_map(1.0, 1.0, nx=7, nz=9, name="map")
    assert el.bx.shape == (7, 7, 9)
    assert el.xmin == pytest.approx(-half_width)
    el.phase = -30.0
    el.int_order = 4
    copy = el.copy()
    assert copy == el
    assert hash(copy) == hash(el)
    copy.escale = 0.5
    assert copy != el
    assert not copy.isclose(el)
    assert copy.isclose(el, ignore_attributes="escale")
    assert "FieldMap3D" in repr(el)

    only_e = straight_map(0.0, 1.0, nx=7, nz=9)
    assert only_e.bx is None
    assert only_e != el


def test_invalid_parameters():
    b = np.ones((4, 5, 6))
    kwargs = dict(ds=1.0, xmin=-0.1, xmax=0.1, ymin=-0.1, ymax=0.1)

    with pytest.raises(ValueError, match="at least one"):
        elements.FieldMap3D(**kwargs)
    with pytest.raises(ValueError, match="same shape"):
        elements.FieldMap3D(bx=b, by=b[:, :4], **kwargs)
    with pytest.raises(ValueError, match="three dimensions"):
        elements.FieldMap3D(bx=b[0], **kwargs)
    with pytest.raises(ValueError, match="at least 4 samples"):
        elements.FieldMap3D(bx=b[:3], **kwargs)
    with pytest.raises(ValueError, match="not finite"):
        elements.FieldMap3D(bx=np.nan * b, **kwargs)
    with pytest.raises(ValueError, match="contain the axis"):
        elements.FieldMap3D(bx=b, **{**kwargs, "xmin": 0.05})
    with pytest.raises(ValueError, match="needs its electric field"):
        elements.FieldMap3D(cbx=b, freq=1.0e9, **kwargs)
    with pytest.raises(ValueError, match="requires a freq"):
        elements.FieldMap3D(ez=b, cbx=b, **kwargs)
    with pytest.raises(ValueError, match="phase requires a freq"):
        elements.FieldMap3D(ez=b, phase=30.0, **kwargs)
    with pytest.raises(ValueError, match="freq must be >= 0"):
        elements.FieldMap3D(ez=b, freq=-1.0, **kwargs)
    with pytest.raises(ValueError, match="int_order"):
        elements.FieldMap3D(bx=b, int_order=3, **kwargs)
    with pytest.raises(ValueError, match="mapsteps"):
        elements.FieldMap3D(bx=b, mapsteps=0, **kwargs)
    with pytest.raises(ValueError, match="follow_orbit"):
        elements.FieldMap3D(bx=b, x_in=0.01, **kwargs)


def test_reference_leaves_map(sim):
    """A reference particle that leaves the map is an error"""
    el = bend_map(1.1)
    el.phi_in = 20.0
    with pytest.raises(RuntimeError, match="leaves the field map"):
        push(sim, el, PARTICLES, 1000.0)


# =============================================================================
# Files and helpers
# =============================================================================


def random_map(shape=(5, 6, 7)):
    rng = np.random.default_rng(seed=1)
    return dict(
        ds=0.6,
        xmin=-0.1,
        xmax=0.3,
        ymin=-0.2,
        ymax=0.3,
        **{name: rng.normal(size=shape) for name in ["bx", "bz", "ey", "cbx"]},
    )


def assert_same_map(actual, expected, rtol=1.0e-6 if is_single else 1.0e-12):
    for name in {*actual, *expected}:
        if actual.get(name) is None or expected.get(name) is None:
            assert actual.get(name) is None and expected.get(name) is None, name
        else:
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=rtol, err_msg=name
            )


@pytest.mark.skipif(not Config.have_openpmd, reason="needs openPMD support")
def test_openpmd(tmp_path):
    """Field maps in openPMD files"""
    pytest.importorskip("openpmd_api")
    expected = random_map()
    path = tmp_path / "map.h5"
    field_maps.write_openpmd(path, **expected)
    assert_same_map(field_maps.read_openpmd(path), expected)


@pytest.mark.skipif(not Config.have_openpmd, reason="needs openPMD support")
@pytest.mark.parametrize("data_order", ["C", "F"])
def test_openpmd_axis_order(tmp_path, data_order):
    """The axes of the file can be in another order, and it can have other units"""
    io = pytest.importorskip("openpmd_api")
    expected = random_map()
    path = str(tmp_path / "map.h5")

    series = io.Series(path, io.Access.create)
    # like WarpX, which writes z, y, x or, from Fortran, x, y, z with inverse attributes
    order = [2, 1, 0] if data_order == "C" else [0, 1, 2]
    for name, prefix in [("B", "b"), ("E", "e"), ("B_rf", "cb")]:
        mesh = series.iterations[3].meshes[name]
        mesh.geometry = io.Geometry.cartesian
        mesh.data_order = data_order
        mesh.axis_labels = ["xyz"[d] for d in order]
        mesh.grid_spacing = [[10.0, 10.0, 10.0][d] for d in order]
        mesh.grid_global_offset = [[-10.0, -20.0, 5.0][d] for d in order]
        mesh.grid_unit_SI = 0.01
        for axis in "xyz":
            samples = expected.get(prefix + axis, np.zeros((5, 6, 7)))
            samples = np.ascontiguousarray(0.5 * samples.T)
            if name == "B_rf":
                samples = samples / c
            component = mesh[axis]
            component.position = [0.0, 0.0, 0.0]
            component.unit_SI = 2.0
            component.reset_dataset(io.Dataset(samples.dtype, samples.shape))
            component.store_chunk(samples)
            series.flush()
    series.close()

    # components that are zero everywhere are left out
    assert_same_map(field_maps.read_openpmd(path), expected)


@pytest.mark.skipif(not Config.have_openpmd, reason="needs openPMD support")
def test_inputs_file(tmp_path, sim):
    """The inputs file reads the map from an openPMD file"""
    pytest.importorskip("openpmd_api")
    fields = random_map()
    path = tmp_path / "map.h5"
    field_maps.write_openpmd(path, **fields)

    inputs = tmp_path / "input.in"
    inputs.write_text(
        f"""
lattice.elements = map1 map2
lattice.nslice = 3
map1.type = fieldmap_3d
map1.openpmd_path = {path}
map1.freq = 352.21e6
map2.type = fieldmap_3d
map2.openpmd_path = {path}
map2.ds = 0.7
map2.nslice = 2
map2.bscale = 0.1
map2.escale = 0.2
map2.freq = 402.5e6
map2.phase = -30.0
map2.follow_orbit = true
map2.x_in = 0.01
map2.phi_in = 1.0
map2.dx = 0.001
map2.dy = 0.002
map2.rotation = 0.1
map2.aperture_x = 0.03
map2.aperture_y = 0.02
map2.int_order = 4
map2.mapsteps = 7
"""
    )
    sim.load_inputs_file(str(inputs))
    sim.init_lattice_elements_from_inputs()
    rtol = 1.0e-6 if is_single else 1.0e-12
    assert sim.lattice[0].isclose(
        elements.FieldMap3D(name="map1", nslice=3, freq=352.21e6, **fields), rtol=rtol
    )
    assert sim.lattice[1].isclose(
        elements.FieldMap3D(
            name="map2",
            nslice=2,
            bscale=0.1,
            escale=0.2,
            freq=402.5e6,
            phase=-30.0,
            follow_orbit=True,
            x_in=0.01,
            phi_in=1.0,
            dx=0.001,
            dy=0.002,
            rotation=0.1,
            aperture_x=0.03,
            aperture_y=0.02,
            int_order=4,
            mapsteps=7,
            **{**fields, "ds": 0.7},
        ),
        rtol=rtol,
    )


def test_table(tmp_path):
    """Text files with one line per grid point"""
    expected = random_map()
    nx, ny, nz = expected["bx"].shape
    x = np.linspace(expected["xmin"], expected["xmax"], nx)
    y = np.linspace(expected["ymin"], expected["ymax"], ny)
    z = np.linspace(-0.2, 0.4, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    columns = ("z", "x", "y", "unused", "bx", "ey", "bz", "cbx")
    data = [Z, X, Y, 0.0 * X, *[expected[name] for name in columns[4:]]]
    table = np.array([100.0 * a.ravel() for a in data]).T
    np.random.default_rng(seed=2).shuffle(table)
    path = tmp_path / "map.txt"
    np.savetxt(path, table, header="positions in cm")

    fields = field_maps.read_table(
        path, columns=columns, length_unit=0.01, field_unit=0.01
    )
    assert_same_map(fields, expected, rtol=1.0e-12)

    np.savetxt(path, table[1:])
    with pytest.raises(ValueError, match="exactly one line"):
        field_maps.read_table(path, columns=columns)


def test_mirror():
    """One octant of a magnet is completed to the whole magnet"""

    def dipole(x, y, z):
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        # curl-free field, symmetric in x and z
        kx, kz = 9.0, 4.0
        ky = np.hypot(kx, kz)
        return dict(
            ds=z[-1] - z[0],
            xmin=x[0],
            xmax=x[-1],
            ymin=y[0],
            ymax=y[-1],
            bx=-kx / ky * np.sin(kx * X) * np.sinh(ky * Y) * np.cos(kz * Z),
            by=np.cos(kx * X) * np.cosh(ky * Y) * np.cos(kz * Z),
            bz=-kz / ky * np.cos(kx * X) * np.sinh(ky * Y) * np.sin(kz * Z),
        )

    x = np.linspace(-0.1, 0.1, 9)
    y = np.linspace(-0.05, 0.05, 11)
    z = np.linspace(-0.3, 0.3, 13)
    expected = dipole(x, y, z)

    fields = dipole(x[4:], y[:6], z[6:])
    fields = field_maps.mirror(fields, "x", "tangential")
    fields = field_maps.mirror(fields, "y", "normal")
    fields = field_maps.mirror(fields, "-z", "tangential")
    for name in expected:
        np.testing.assert_allclose(fields[name], expected[name], atol=1.0e-14)

    fields = field_maps.mirror(dipole(x, y, z[:7]), "z", "tangential")
    for name in expected:
        np.testing.assert_allclose(fields[name], expected[name], atol=1.0e-14)

    with pytest.raises(ValueError, match="start or end"):
        field_maps.mirror(dipole(x, y, z), "x", "normal")


def test_axisymmetric(tmp_path):
    """Fields with rotational symmetry, and tables of Superfish"""
    r = np.linspace(0.0, 0.015, 31)
    z = np.linspace(-0.05, 0.05, 41)
    R, Z = np.meshgrid(r, z, indexing="ij")
    e_r, e_z, cb_phi = gap_field(R, Z)
    fields = field_maps.from_axisymmetric(
        r, z, e_r, e_z, num_samples=25, azimuthal=cb_phi
    )

    x = np.linspace(-0.015, 0.015, 25)
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    R = np.hypot(X, Y)
    f_r, f_z, f_phi = gap_field(R, Z)
    cos = np.divide(X, R, out=np.zeros_like(X), where=R > 0.0)
    sin = np.divide(Y, R, out=np.zeros_like(Y), where=R > 0.0)
    for name, expected in [
        ("ex", f_r * cos),
        ("ey", f_r * sin),
        ("ez", f_z),
        ("cbx", -f_phi * sin),
        ("cby", f_phi * cos),
    ]:
        error = np.abs(fields[name] - expected)
        assert np.max(error[R <= 0.015]) < 1.0e-8
        # extrapolated
        assert np.max(error) < 1.0e-3
    assert fields["ds"] == pytest.approx(0.1)
    assert fields["xmax"] == pytest.approx(0.015)

    path = tmp_path / "gap.txt"
    with open(path, "w") as f:
        f.write(
            "Z and R increments:   40    30\n\n      Z    R    Ez    Er    |E|    H\n"
        )
        f.write("    (cm)   (cm)   (MV/m)   (MV/m)   (MV/m)   (A/m)\n")
        for j in range(len(r)):
            for i in range(len(z)):
                h = -cb_phi[j, i] * 1.0e6 / 376.730313  # from MV/m to A/m
                row = [100.0 * z[i], 100.0 * r[j], e_z[j, i], e_r[j, i], 0.0, h]
                f.write(" ".join(f"{value:.12e}" for value in row) + "\n")
        f.write("\nPower and stored energy integrals\n")
    from_file = field_maps.read_superfish(path, num_samples=25)
    for name in fields:
        np.testing.assert_allclose(from_file[name], fields[name], atol=1.0e-9)

    # one half of the gap is enough
    half = field_maps.from_axisymmetric(
        r,
        z[20:],
        e_r[:, 20:],
        e_z[:, 20:],
        num_samples=25,
        azimuthal=cb_phi[:, 20:],
    )
    half = field_maps.mirror(half, "-z", "normal")
    for name in fields:
        np.testing.assert_allclose(half[name], fields[name], atol=1.0e-12)

    small = field_maps.read_superfish(path, max_radius=0.01)
    assert small["xmax"] == pytest.approx(0.01)
    assert small["ez"].shape == (41, 41, 41)
