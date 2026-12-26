#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the elements for RF gaps and for overlapping on-axis fields,
# ShortRF and OnAxisFieldMap, with protons at the entrance of a drift tube linac. The reference
# is a numerical integration of the equations of motion in the same fields.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from impactx import Config, ImpactX, elements

pytestmark = pytest.mark.skipif(
    Config.precision == "SINGLE", reason="compares small differences of trajectories"
)

c = 299792458.0  # m/s
mass_MeV = 938.27208816
kin_energy_MeV = 2.5
freq = 402.5e6  # Hz
k = 2.0 * np.pi * freq / c
gamma0 = 1.0 + kin_energy_MeV / mass_MeV
bg0 = np.sqrt(gamma0**2 - 1.0)
beta0 = bg0 / gamma0

phase = -40.0  # deg, in the center of the gap
V = 0.075 / mass_MeV  # 75 kV
sigma = 0.006  # m, rms length of the Gaussian on-axis field
half_length = 0.05  # m


def hermite_gauss(n, z):
    """n-th derivative of the Gaussian on-axis field, with an integral of V"""
    u = z / sigma
    he = np.polynomial.hermite_e.hermeval(u, [0.0] * n + [1.0])
    return (
        V
        / (np.sqrt(2.0 * np.pi) * sigma)
        * np.exp(-0.5 * u**2)
        * he
        * (-1.0 / sigma) ** n
    )


def gradient(z):
    """quadrupole gradient in T/m"""
    return 25.0 * np.exp(-0.5 * ((z + 0.01) / 0.01) ** 2)


def solenoid(z):
    """on-axis solenoid field in T and its derivative"""
    bz = 0.4 * np.exp(-0.5 * (z / 0.01) ** 2)
    return bz, -z / 0.01**2 * bz


def derivatives(z, s, phi, rf, magnets):
    """Equations of motion in z of x, y, px, py [m c], t [m], gamma"""
    x, y, px, py, t, gamma = s
    w = x**2 + y**2
    q_mc = c / (mass_MeV * 1.0e6)  # 1/(T m)

    # RF field of the TM01 type, expanded in the radius
    e = [rf * hermite_gauss(n, z) for n in range(6)]
    De = e[2] + k**2 * e[0]
    dDe = e[3] + k**2 * e[1]
    DDe = e[4] + 2.0 * k**2 * e[2] + k**4 * e[0]
    cos_psi, sin_psi = np.cos(k * t + phi), np.sin(k * t + phi)
    Ez = (e[0] - w / 4.0 * De + w**2 / 64.0 * DDe) * cos_psi
    Er_r = (-e[1] / 2.0 + w / 16.0 * dDe) * cos_psi
    Bt_r = -k * (e[0] / 2.0 - w / 16.0 * De) * sin_psi

    # magnets
    g = magnets * q_mc * gradient(z)
    bz, dbz = [magnets * q_mc * b for b in solenoid(z)]
    Bx = -Bt_r * y + g * y - 0.5 * dbz * x
    By = Bt_r * x + g * x - 0.5 * dbz * y

    pz = np.sqrt(gamma**2 - 1.0 - px**2 - py**2)
    xp, yp, tp = px / pz, py / pz, gamma / pz
    return np.array(
        [
            xp,
            yp,
            Er_r * x * tp + yp * bz - By,
            Er_r * y * tp + Bx - xp * bz,
            tp,
            Ez + Er_r * (x * xp + y * yp),
        ]
    )


def integrate(particles, rf=1.0, magnets=0.0, nsteps=2000):
    """Integrate the equations of motion with the classical Runge-Kutta method"""
    s = np.array(particles, dtype=float).T
    h = 2.0 * half_length / nsteps
    args = (np.radians(phase), rf, magnets)
    for i in range(nsteps):
        z = -half_length + i * h
        k1 = derivatives(z, s, *args)
        k2 = derivatives(z + 0.5 * h, s + 0.5 * h * k1, *args)
        k3 = derivatives(z + 0.5 * h, s + 0.5 * h * k2, *args)
        k4 = derivatives(z + h, s + h * k3, *args)
        s = s + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return s.T


def drift(particles, length):
    """Exact drift"""
    x, y, px, py, t, gamma = np.array(particles, dtype=float).T
    pz = np.sqrt(gamma**2 - 1.0 - px**2 - py**2)
    return np.array(
        [
            x + length * px / pz,
            y + length * py / pz,
            px,
            py,
            t + length * gamma / pz,
            gamma,
        ]
    ).T


@pytest.fixture(scope="function")
def sim():
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.slice_step_diagnostics = False
    sim.init_grids()
    yield sim
    sim.finalize()


def push(sim, el, particles, t_ref):
    """Push particles, given as x, y, px, py [m c], t [m], gamma, through an element"""
    ref = sim.beam.ref
    ref.reset()
    ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(kin_energy_MeV)
    ref.t = t_ref

    x, y, px, py, t, gamma = np.array(particles, dtype=float).T
    beam = sim.beam
    beam.clear_particles()
    beam.add_n_particles(
        x,
        y,
        t - ref.t,
        px / bg0,
        py / bg0,
        -(gamma - gamma0) / bg0,
        ref.qm_ratio_SI,
        1.0e-15,
    )
    el.push(beam)

    bg = ref.beta_gamma
    df = beam.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
    return np.array(
        [
            df.position_x,
            df.position_y,
            df.momentum_x * bg,
            df.momentum_y * bg,
            df.position_t + ref.t,
            ref.gamma - df.momentum_t * bg,
        ]
    ).T


# x, y, px, py [m c], t [m], gamma
t_in = -half_length / beta0
dt = np.radians(20.0) / k
#: transit time factors that select one of the maps of ShortRF
TTF_T = {"ShortRF": [], "ShortRF_ttf": [1.0]}
PARTICLES = [
    [0.0, 0.0, 0.0, 0.0, t_in, gamma0],
    [3.0e-3, 1.0e-3, 0.0, 0.0, t_in, gamma0],
    [1.0e-3, 4.0e-3, 1.0e-3 * bg0, -1.0e-3 * bg0, t_in + dt, gamma0 + 1.0e-5],
    [-2.0e-3, 2.0e-3, 2.0e-3 * bg0, 0.0, t_in - dt, gamma0 - 1.0e-5],
]


def ttf_T(kappa_min, kappa_max):
    """Polynomial of the transit time factor T(kappa) of the Gaussian field"""
    kappa = np.linspace(kappa_min, kappa_max, 50)
    fit = np.polynomial.Polynomial.fit(kappa, np.exp(-0.5 * (kappa * sigma) ** 2), 5)
    return fit.convert().coef


def test_ShortRF_vs_integration(sim):
    """A thin gap with transit time factors represents the thick field of the gap"""
    kappa = k / beta0
    gap = elements.ShortRF(
        V=V, freq=freq, phase=phase, ttf_T=ttf_T(0.9 * kappa, 1.1 * kappa)
    )

    # the thin gap is in the center of the field
    center = drift(PARTICLES, half_length)
    out = drift(push(sim, gap, center, t_ref=0.0), half_length)

    expected = integrate(PARTICLES)
    change = np.abs(expected - drift(PARTICLES, 2.0 * half_length)).max(axis=0)
    error = np.abs(out - expected).max(axis=0)
    # energy gain and arrival time
    assert np.all(error[4:] < 3.0e-3 * change[4:])
    # radial kick: a thin gap neglects the change of the radial position within the gap,
    #   which is a few 0.1% of the position
    assert np.all(error[2:4] < 1.0e-2 * change[2:4])
    assert np.all(error[:2] < 4.0e-3 * np.abs(PARTICLES)[:, :2].max(axis=0))


def test_ShortRF_reference_energy_gain(sim):
    """The reference particle gains V (T cos(phi) - S sin(phi)), at its average energy"""
    T = [0.9, -1.0e-3, -1.0e-5]
    S = [0.05, 1.0e-3]
    gap = elements.ShortRF(V=V, freq=freq, phase=phase, ttf_T=T, ttf_S=S)

    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    gamma_in = ref.gamma
    gap.push(sim.beam)

    gamma_mid = 0.5 * (gamma_in + ref.gamma)
    bg_mid = np.sqrt(gamma_mid**2 - 1.0)
    kappa = k * gamma_mid / bg_mid
    phi = np.radians(phase)
    poly = np.polynomial.Polynomial
    gain = V * (poly(T)(kappa) * np.cos(phi) - poly(S)(kappa) * np.sin(phi))
    delay = (
        V
        / bg_mid**3
        * (poly(T).deriv()(kappa) * np.sin(phi) + poly(S).deriv()(kappa) * np.cos(phi))
    )
    np.testing.assert_allclose(ref.gamma - gamma_in, gain, rtol=1.0e-10)
    np.testing.assert_allclose(ref.t, delay, rtol=1.0e-10)


def test_ShortRF_maps_agree_on_axis(sim):
    """With a transit time factor of one, the energy gain on axis is the one without"""
    particles = [[0.0, 0.0, 0.0, 0.0, t, gamma0] for t in np.linspace(-dt, dt, 9)]
    kwargs = dict(V=V, freq=freq, phase=phase)
    gap = push(sim, elements.ShortRF(ttf_T=[1.0], **kwargs), particles, 0.0)
    kick = push(sim, elements.ShortRF(**kwargs), particles, 0.0)
    np.testing.assert_allclose(gap[:, 4:], kick[:, 4:], rtol=0, atol=1.0e-14)


def test_ShortRF_selects_map(sim):
    """The transit time factors select the map, also when they are changed later"""
    kwargs = dict(V=V, freq=freq, phase=phase)
    ttf = dict(ttf_T=[0.9, -1.0e-3], ttf_S=[0.05])
    kick = push(sim, elements.ShortRF(**kwargs), PARTICLES, 0.0)
    gap = push(sim, elements.ShortRF(**ttf, **kwargs), PARTICLES, 0.0)
    # only the full map has a radial kick, here of particles without transverse momentum
    momenta = np.array(PARTICLES)[:, 2:4]
    np.testing.assert_allclose(kick[:, 2:4], momenta, rtol=0, atol=1.0e-15)
    assert np.all(np.abs(gap[1, 2:4] - momenta[1]) > 1.0e-7)

    el = elements.ShortRF(name="cavity", **kwargs)
    assert el.ttf_T == [] and el.ttf_S == [] and not el.driven
    np.testing.assert_array_equal(push(sim, el, PARTICLES, 0.0), kick)
    el.ttf_T, el.ttf_S = ttf["ttf_T"], ttf["ttf_S"]
    np.testing.assert_array_equal(push(sim, el, PARTICLES, 0.0), gap)
    np.testing.assert_array_equal(push(sim, el.copy(), PARTICLES, 0.0), gap)
    el.ttf_T, el.ttf_S = [], []
    np.testing.assert_array_equal(push(sim, el, PARTICLES, 0.0), kick)

    # a transit time factor that is not given: T = 1 and S = 0
    for given, both in [
        (dict(ttf_S=[0.05]), dict(ttf_T=[1.0], ttf_S=[0.05])),
        (dict(ttf_T=[0.9]), dict(ttf_T=[0.9], ttf_S=[0.0])),
    ]:
        np.testing.assert_array_equal(
            push(sim, elements.ShortRF(**given, **kwargs), PARTICLES, 0.0),
            push(sim, elements.ShortRF(**both, **kwargs), PARTICLES, 0.0),
        )


def test_ShortRF_from_inputs(sim, tmp_path):
    """An inputs file selects the map with the same parameters as Python"""
    inputs = tmp_path / "input_rf.in"
    inputs.write_text(
        """
lattice.elements = kick clock gap
kick.type = shortrf
kick.V = 1.0e-4
kick.freq = 402.5e6
clock.type = shortrf
clock.V = 1.0e-4
clock.freq = 402.5e6
clock.phase = -40.0
clock.driven = true
gap.type = shortrf
gap.V = 1.0e-4
gap.freq = 402.5e6
gap.phase = -40.0
gap.ttf_T = 0.9 -1.0e-3
gap.ttf_S = 0.05
"""
    )
    sim.load_inputs_file(str(inputs))
    sim.init_lattice_elements_from_inputs()

    kwargs = dict(V=1.0e-4, freq=402.5e6)
    expected = [
        elements.ShortRF(name="kick", **kwargs),
        elements.ShortRF(name="clock", phase=-40.0, driven=True, **kwargs),
        elements.ShortRF(
            name="gap", phase=-40.0, ttf_T=[0.9, -1.0e-3], ttf_S=[0.05], **kwargs
        ),
    ]
    assert [e.to_dict() for e in sim.lattice] == [e.to_dict() for e in expected]
    for from_file, from_python in zip(sim.lattice, expected):
        np.testing.assert_array_equal(
            push(sim, from_file, PARTICLES, 1.0),
            push(sim, from_python, PARTICLES, 1.0),
        )


def test_ShortRF_spin(sim):
    """Spin tracking works for the plain kick, and is not ignored for the full map"""
    sim.spin = True
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    a, z = np.full(1, 1.0e-3), np.zeros(1)
    spin = dict(sx=z, sy=z, sz=np.ones(1))
    sim.beam.add_n_particles(a, a, z, a, a, z, ref.qm_ratio_SI, 1.0e-14, **spin)

    kwargs = dict(V=V, freq=freq, phase=phase)
    elements.ShortRF(driven=True, **kwargs).push(sim.beam)
    df = sim.beam.to_df(local=True)
    norm = np.sqrt(df.spin_x**2 + df.spin_y**2 + df.spin_z**2)
    np.testing.assert_allclose(norm, 1.0, rtol=1.0e-14)
    assert df.spin_z[0] < 1.0
    with pytest.raises(RuntimeError, match="spin.*transit time factors"):
        elements.ShortRF(ttf_T=[1.0], **kwargs).push(sim.beam)


@pytest.mark.parametrize("name", ["ShortRF", "ShortRF_ttf", "OnAxisFieldMap"])
@pytest.mark.parametrize("space_charge", [False, "Gauss3D"])
def test_decelerated_to_rest(sim, name, space_charge):
    """Particles that are decelerated to rest are lost, and do not change the others"""
    loss = 0.4 * (gamma0 - 1.0)  # of the kinetic energy
    if name.startswith("ShortRF"):
        el = elements.ShortRF(V=-loss, freq=freq, phase=0.0, ttf_T=TTF_T[name])
    else:
        # the frequency is low enough for the same phase in the whole field
        z = np.linspace(-1.0, 1.0, 41)
        ez = np.cos(0.5 * np.pi * z) ** 2
        el = elements.OnAxisFieldMap(
            ds=0.1, ez=ez, escale=-loss / 0.05, freq=1.0e3, mapsteps=20, nslice=2
        )
    sim.space_charge = space_charge
    sim.lattice.extend([el, elements.ExactDrift(ds=0.1)])

    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    x, y, t = np.random.default_rng(1).normal(scale=1.0e-3, size=(3, 100))
    zeros = np.zeros_like(x)
    pt = zeros.copy()
    pt[:3] = 0.7 * (gamma0 - 1.0) / bg0
    sim.beam.add_n_particles(x, y, t, zeros, zeros, pt, ref.qm_ratio_SI, 1.0e-14)
    sim.track_particles()

    assert ref.kin_energy_MeV == pytest.approx(0.6 * kin_energy_MeV, rel=1.0e-3)
    df = sim.beam.to_df(local=True)
    assert len(df) == 97
    assert np.all(np.isfinite(df.to_numpy(dtype=float)))


@pytest.mark.parametrize("name", list(TTF_T))
def test_reference_decelerated_to_rest(sim, name):
    """The reference particle cannot be lost"""
    el = elements.ShortRF(
        V=-1.1 * (gamma0 - 1.0), freq=freq, phase=0.0, ttf_T=TTF_T[name]
    )
    sim.lattice.append(el)
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    zero = np.zeros(1)
    sim.beam.add_n_particles(*(6 * [zero]), ref.qm_ratio_SI, 1.0e-14)
    with pytest.raises(RuntimeError, match="reference particle is decelerated to rest"):
        sim.track_particles()


@pytest.mark.parametrize("transit_time", [False, True], ids=["kick", "ttf"])
def test_ShortRF_driven(sim, transit_time):
    """The phase of a driven cavity follows the arrival time of the reference particle"""
    t_ref = 12.3456  # m
    kappa = k / beta0
    kwargs = dict(V=V, freq=freq)
    if transit_time:
        kwargs["ttf_T"] = ttf_T(0.9 * kappa, 1.1 * kappa)
    particles = np.array(PARTICLES)
    particles[:, 4] += t_ref - t_in

    sync = elements.ShortRF(phase=phase, **kwargs)
    expected = push(sim, sync, particles, t_ref)
    # the gap is crossed half-way between arrival and departure
    t_center = 0.5 * (t_ref + sim.beam.ref.t)

    driven = elements.ShortRF(
        phase=phase - np.degrees(k * t_center), driven=True, **kwargs
    )
    out = push(sim, driven, particles, t_ref)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1.0e-12)

    # Also for a reference particle that arrives late, the bunch has to see the same field: all
    # deviations are relative to the reference particle.
    late = push(sim, driven, particles, t_ref + 0.2 * dt)
    np.testing.assert_allclose(late[:, 5], expected[:, 5], rtol=0, atol=2.0e-8)


@pytest.mark.parametrize("magnets", [0.0, 1.0], ids=["rf", "rf+quad+solenoid"])
def test_OnAxisFieldMap_vs_integration(sim, magnets):
    """Tracking converges with second order to the motion in the overlapping fields"""
    expected = integrate(PARTICLES, magnets=magnets)
    change = np.abs(expected - drift(PARTICLES, 2.0 * half_length)).max(axis=0)

    z = np.linspace(-half_length, half_length, 401)
    errors = {}
    for mapsteps in [25, 50, 200]:
        el = elements.OnAxisFieldMap(
            ds=2.0 * half_length,
            ez=hermite_gauss(0, z),
            freq=freq,
            phase=phase,
            bz=magnets * solenoid(z)[0],
            gradient=magnets * gradient(z),
            mapsteps=mapsteps,
        )
        out = push(sim, el, PARTICLES, t_ref=t_in)
        errors[mapsteps] = np.abs(out - expected).max(axis=0) / change

    print(errors)
    assert np.all(errors[200] < 1.0e-3)
    # the reference particle is not subject to the expansion of the fields
    assert errors[25][5] / errors[50][5] > 3.0
    assert np.all(errors[25] < 4.0e-2)


def test_OnAxisFieldMap_slices_and_transfer_map(sim):
    """Slices do not change the result, and the linear map is the Jacobian on axis"""
    z = np.linspace(-half_length, half_length, 401)

    def field_map(mapsteps, nslice):
        return elements.OnAxisFieldMap(
            ds=2.0 * half_length,
            ez=hermite_gauss(0, z),
            freq=freq,
            phase=phase,
            bz=solenoid(z)[0],
            gradient=gradient(z),
            mapsteps=mapsteps,
            nslice=nslice,
        )

    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    ref.t = t_in
    lattice = elements.KnownElementsList([field_map(400, 1)])
    M1 = np.array(lattice.transfer_map(ref).to_numpy())
    lattice = elements.KnownElementsList([field_map(100, 4)])
    M4 = np.array(lattice.transfer_map(ref).to_numpy())
    np.testing.assert_allclose(M4, M1, rtol=0, atol=2.0e-3 * np.abs(M1).max())

    # Jacobian from particles close to the axis, x, px, y, py, t, pt in static units
    step = 1.0e-6
    order = [0, 2, 1, 3, 4, 5]  # x, y, px, py, t, gamma -> x, px, y, py, t, pt
    unit_in = np.array([1.0, bg0, 1.0, bg0, 1.0, -bg0])
    center = np.array([0.0, 0.0, 0.0, 0.0, t_in, gamma0])
    delta = np.zeros((6, 6))
    delta[np.arange(6), order] = step * unit_in
    el = field_map(400, 1)
    plus = push(sim, el, center + delta, t_in)
    minus = push(sim, el, center - delta, t_in)
    bg1 = sim.beam.ref.beta_gamma
    unit_out = np.array([1.0, bg1, 1.0, bg1, 1.0, -bg1])
    jacobian = ((plus - minus)[:, order] / unit_out / (2.0 * step)).T
    np.testing.assert_allclose(jacobian, M1, rtol=0, atol=1.0e-6 * np.abs(M1).max())


@pytest.mark.parametrize("transit_time", [False, True], ids=["kick", "ttf"])
@pytest.mark.parametrize("driven", [False, True], ids=["synchronous", "driven"])
def test_transfer_map_ShortRF(sim, transit_time, driven):
    """The linear map is the Jacobian on axis"""
    kappa = k / beta0
    gap = elements.ShortRF(V=V, freq=freq, phase=phase, driven=driven)
    if transit_time:
        gap.ttf_T = ttf_T(0.9 * kappa, 1.1 * kappa)
        gap.ttf_S = [0.05, 1.0e-3]
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    bg_in = ref.beta_gamma
    M = np.array(gap.transfer_map(ref).to_numpy())
    gap.push(sim.beam)
    bg_out = ref.beta_gamma

    step = 1.0e-6
    order = [0, 2, 1, 3, 4, 5]
    delta = np.zeros((6, 6))
    delta[np.arange(6), order] = step * np.array([1.0, bg0, 1.0, bg0, 1.0, -bg0])
    center = np.array([0.0, 0.0, 0.0, 0.0, 0.0, gamma0])
    plus = push(sim, gap, center + delta, 0.0)
    minus = push(sim, gap, center - delta, 0.0)
    bg1 = sim.beam.ref.beta_gamma
    unit_out = np.array([1.0, bg1, 1.0, bg1, 1.0, -bg1])
    jacobian = ((plus - minus)[:, order] / unit_out / (2.0 * step)).T
    np.testing.assert_allclose(jacobian, M, rtol=0, atol=1.0e-6 * np.abs(M).max())
    # symplectic, up to the change of the momentum normalization
    J = np.kron(np.eye(3), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    np.testing.assert_allclose(M.T @ J @ M, bg_in / bg_out * J, rtol=0, atol=1.0e-12)


def test_invalid_parameters():
    with pytest.raises(ValueError, match="freq"):
        elements.ShortRF(V=1.0, freq=0.0, ttf_T=[1.0])
    with pytest.raises(ValueError, match="ttf_T"):
        elements.ShortRF(V=1.0, freq=1.0e6, ttf_T=[1.0] * 9)
    with pytest.raises(ValueError, match="freq"):
        elements.OnAxisFieldMap(ds=1.0, ez=[0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="bz"):
        elements.OnAxisFieldMap(ds=1.0, bz=[1.0])
    with pytest.raises(ValueError, match="mapsteps"):
        elements.OnAxisFieldMap(ds=1.0, mapsteps=0)


def test_invalid_frequency(sim):
    """The RF frequency is also checked if it is changed later"""
    gap = elements.ShortRF(V=1.0, freq=1.0e6, ttf_T=[1.0])
    with pytest.raises(ValueError, match="freq"):
        gap.freq = 0.0
    assert gap.freq == 1.0e6
    # a constant field has no transit time factors
    gap.ttf_T = []
    gap.freq = 0.0
    with pytest.raises(ValueError, match="freq"):
        gap.ttf_S = [1.0]
    assert gap.ttf_S == []

    # ez and freq can be set in any order
    field = elements.OnAxisFieldMap(
        ds=2.0 * half_length, escale=1.0e-3, bz=[0.0, 1.0, 0.0]
    )
    push(sim, field, PARTICLES, 0.0)
    field.ez = [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="freq"):
        push(sim, field, PARTICLES, 0.0)
    field.freq = freq
    assert np.all(np.isfinite(push(sim, field, PARTICLES, 0.0)))


def test_LongitudinalAperture(sim):
    """Particles outside of the range in t or pt are lost"""
    t = np.linspace(-1.0e-2, 1.0e-2, 21)
    pt = np.linspace(-1.0e-3, 1.0e-3, 21)
    tt, pp = [a.flatten() for a in np.meshgrid(t, pt)]
    zero = np.zeros_like(tt)

    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)

    for kwargs, expected in [
        (dict(aperture_t=4.5e-3), np.abs(tt) < 4.5e-3),
        (dict(aperture_pt=4.5e-4), np.abs(pp) < 4.5e-4),
        (
            dict(aperture_t=3.5e-3, offset_t=2.0e-3, aperture_pt=2.5e-4),
            (np.abs(tt - 2.0e-3) < 3.5e-3) & (np.abs(pp) < 2.5e-4),
        ),
        (dict(), np.ones_like(tt, dtype=bool)),
    ]:
        beam = sim.beam
        beam.clear_particles()
        beam.add_n_particles(zero, zero, tt, zero, zero, pp, ref.qm_ratio_SI, 1.0e-15)
        elements.LongitudinalAperture(**kwargs).push(beam)
        n = beam.total_number_of_particles(only_valid=True, only_local=True)
        assert n == expected.sum(), kwargs
