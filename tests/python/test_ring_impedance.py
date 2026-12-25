#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the elements for the impedance of a ring, LongitudinalImpedance,
# LongitudinalResonator, TransverseImpedance, TransverseResonator, and DetuningImpedance, against the
# wakefields of all previous turns in the time domain and against the theory of space charge, of
# coasting beams, and of the synchrotron and head-tail oscillations of a bunch.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from impactx import Config, ImpactX, Map6x6, elements, impedance

c0 = 299792458.0
e_SI = 1.602176634e-19
eps0 = 8.8541878188e-12
mass_eV = 938.27208943e6

circumference = 248.0
rtol = 2.0e-3 if Config.precision == "SINGLE" else 5.0e-4


@pytest.fixture
def sim():
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    sim.beam.ref.set_species("proton").set_kin_energy_MeV(1000.0)
    yield sim
    sim.finalize()


def add_beam(sim, t, w, x=0.0, px=0.0, y=0.0, py=0.0):
    """Add particles with the weights w to the beam"""
    ones = np.ones_like(t)
    sim.beam.add_n_particles(
        x * ones,
        y * ones,
        t,
        px * ones,
        py * ones,
        0.0 * ones,
        sim.beam.ref.qm_ratio_SI,
        w=w,
    )


def get_beam(sim):
    """The particles of the beam in the order in which they were added"""
    df = sim.beam.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
    beam = {
        name: df[column].to_numpy(dtype=np.float64)
        for name, column in [
            ("x", "position_x"),
            ("y", "position_y"),
            ("t", "position_t"),
            ("px", "momentum_x"),
            ("py", "momentum_y"),
            ("pt", "momentum_t"),
        ]
    }
    assert all(np.all(np.isfinite(values)) for values in beam.values())
    return beam


def period(ref):
    """Revolution period times the speed of light in m"""
    return circumference / ref.beta


def smooth_bunch(ref, center=0.1, npart=4001, protons=1.0e14):
    """Particles at equidistant times with the weights of an asymmetric bunch

    @return coordinate t in m, weights, time in s, and electric current in A
    """
    T = period(ref)
    u = np.linspace(-0.35, 0.35, npart)
    density = np.exp(-0.5 * ((u + 0.05) / 0.05) ** 2)
    density += 0.6 * np.exp(-0.5 * ((u - 0.08) / 0.045) ** 2)
    w = protons * density / density.sum()
    t = (u + center) * T
    current = e_SI * w / ((u[1] - u[0]) * T / c0)
    return t, w, t / c0, current


def energy_change(ref, voltage):
    """Change of pt for a voltage in V"""
    return -voltage / (mass_eV * ref.beta_gamma)


@pytest.mark.parametrize("center", [0.0, 0.43, -2.2])
def test_longitudinal_space_charge(sim, center):
    """The space charge accelerates the head of a bunch and decelerates its tail"""
    ref = sim.beam.ref
    g = 2.7
    t, w, time, current = smooth_bunch(ref, center)
    add_beam(sim, t, w)

    el = elements.LongitudinalImpedance(circumference=circumference, geometry_factor=g)
    el.push(sim.beam)

    dIdt = np.gradient(current, time)
    voltage = (
        circumference
        * g
        / (4.0 * np.pi * eps0 * (ref.gamma * ref.beta * c0) ** 2)
        * dIdt
    )
    pt = get_beam(sim)["pt"]
    expected = energy_change(ref, voltage)
    np.testing.assert_allclose(pt, expected, rtol=0.0, atol=rtol * np.ptp(expected))
    # early particles gain energy (negative pt)
    assert pt[: len(pt) // 4].min() < 0.0 < pt[-len(pt) // 4 :].max()


def test_longitudinal_resistance(sim):
    """A constant resistance decelerates the beam with the current, without its average"""
    ref = sim.beam.ref
    t, w, _, current = smooth_bunch(ref)
    add_beam(sim, t, w)

    el = elements.LongitudinalImpedance(
        circumference=circumference, **impedance.table([0.0, 1.0e12], 100.0)
    )
    el.push(sim.beam)

    average = e_SI * w.sum() / (period(ref) / c0)
    expected = energy_change(ref, -100.0 * (current - average))
    pt = get_beam(sim)["pt"]
    np.testing.assert_allclose(pt, expected, rtol=0.0, atol=rtol * np.ptp(expected))


@pytest.mark.parametrize("Q", [1.0, 20.0])
def test_longitudinal_resonator(sim, Q):
    """The voltage is the sum over the wakefields of the current turn and all previous turns"""
    ref = sim.beam.ref
    t, w, time, _ = smooth_bunch(ref, npart=2001)
    add_beam(sim, t, w)

    T = period(ref) / c0
    R, f_r = 200.0, 6.3 / T
    f = np.linspace(0.0, 70.0 / T, 20001)
    el = elements.LongitudinalImpedance(
        circumference=circumference,
        **impedance.table(f, impedance.resonator(f, R, Q, f_r)),
    )
    el.push(sim.beam)

    # wake function 2 alpha R exp(-alpha tau) (cos(omega tau) - alpha / omega sin(omega tau)),
    # with half of its value at tau = 0, and the geometric series over the previous turns
    omega_r = 2.0 * np.pi * f_r
    alpha = omega_r / (2.0 * Q)
    omega = np.sqrt(omega_r**2 - alpha**2)
    s = -alpha + 1j * omega
    tau = time[:, None] - time[None, :]
    phasor = np.exp(s * tau) * (
        np.heaviside(tau, 0.5) + np.exp(s * T) / (1.0 - np.exp(s * T))
    )
    wake = 2.0 * alpha * R * (phasor.real - alpha / omega * phasor.imag)
    expected = energy_change(ref, -e_SI * wake @ w)

    pt = get_beam(sim)["pt"]
    np.testing.assert_allclose(
        pt, expected, rtol=0.0, atol=2.0 * rtol * np.ptp(expected)
    )


def wake_of_turns(tau, R, Q, f_r):
    """Wake function of a resonator in V/C, with half of its value at tau = 0"""
    alpha = np.pi * f_r / Q
    omega = np.sqrt((2.0 * np.pi * f_r) ** 2 - alpha**2)
    phasor = np.exp((-alpha + 1j * omega) * np.maximum(tau, 0.0))
    wake = 2.0 * alpha * R * (phasor.real - alpha / omega * phasor.imag)
    return np.heaviside(tau, 0.5) * wake


@pytest.mark.parametrize("fills_ring", [False, True], ids=["bunch", "ring"])
@pytest.mark.parametrize("Q, harmonic", [(1.0, 6.3), (40.0, 1.02), (500.0, 6.3)])
def test_resonator_turns(sim, Q, harmonic, fills_ring):
    """The voltage is the sum over the wakefields of a beam that changes from turn to turn"""
    ref = sim.beam.ref
    T = period(ref) / c0
    R, f_r = 200.0, harmonic / T
    el = elements.LongitudinalResonator(
        circumference=circumference,
        shunt_impedance=R,
        quality_factor=Q,
        resonance=f_r,
        # ring: the same number of particles in all cells of the grid
        num_harmonics=192 if fills_ring else 64,
    )
    assert el.voltage is None

    npart, turns = 1536, 6
    u = (np.arange(npart) + 0.5) / npart - 0.5
    if not fills_ring:
        u *= 0.8
    beams = []
    errors, scale = [], 0.0
    for turn in range(turns):
        # the bunch oscillates, and changes its length and its charge
        center, sigma = 0.1 * np.cos(0.9 * turn), 0.05 + 0.01 * np.sin(turn)
        if fills_ring:
            w = 1.0 + 0.5 * np.cos(9.0 * u + 1.3 * turn)
        else:
            w = np.exp(-0.5 * ((u - center) / sigma) ** 2)
        w *= 1.0e14 * (1.0 + 0.5 * np.sin(2.0 * turn)) / w.sum()
        beams.append(w)

        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        add_beam(sim, u * T * c0, w)
        el.push(sim.beam)

        voltage = np.zeros(npart)
        for previous, w_previous in enumerate(beams):
            tau = (turn - previous + u[:, None] - u[None, :]) * T
            voltage -= e_SI * wake_of_turns(tau, R, Q, f_r) @ w_previous
        expected = energy_change(ref, voltage)
        errors.append(np.abs(get_beam(sim)["pt"] - expected).max())
        scale = max(scale, np.ptp(expected))

        # the reference particle passes one revolution period later
        voltage = sum(
            -e_SI * wake_of_turns((turn + 1 - previous - u) * T, R, Q, f_r) @ w_previous
            for previous, w_previous in enumerate(beams)
        )
        assert el.voltage.real == pytest.approx(
            voltage, abs=rtol * scale * mass_eV * ref.beta_gamma
        )
    assert max(errors) < 2.0 * rtol * scale


def test_resonator_steady_state(sim):
    """After many turns with the same beam, the voltage is the one of the periodic current"""
    ref = sim.beam.ref
    t, w, _, _ = smooth_bunch(ref)
    T = period(ref) / c0
    resonator = dict(shunt_impedance=200.0, quality_factor=60.0, resonance=3.02 / T)

    def last_kick(el, turns):
        """Change of pt in the last turn"""
        for _ in range(turns):
            sim.beam.clear(keep_mass=True, keep_charge=True)
            ref.set_kin_energy_MeV(1000.0)
            add_beam(sim, t, w)
            el.push(sim.beam)
        return get_beam(sim)["pt"]

    f = np.linspace(0.0, 70.0 / T, 70001)
    periodic = last_kick(
        elements.LongitudinalImpedance(
            circumference=circumference,
            **impedance.table(f, impedance.resonator(f, **resonator)),
        ),
        turns=1,
    )
    atol = 2.0 * rtol * np.ptp(periodic)

    el = elements.LongitudinalResonator(circumference=circumference, **resonator)
    steady = el.copy(steady_state=True)
    first = last_kick(el, 1)
    assert np.abs(first - periodic).max() > 0.2 * np.ptp(periodic)
    np.testing.assert_allclose(last_kick(el, 80), periodic, rtol=0.0, atol=atol)

    np.testing.assert_allclose(last_kick(steady, 1), periodic, rtol=0.0, atol=atol)
    # voltage of the average current and its harmonics
    assert steady.voltage == pytest.approx(el.voltage, rel=2.0 * rtol)

    # start again
    el.voltage = None
    np.testing.assert_allclose(last_kick(el, 1), first, rtol=0.0, atol=1.0e-2 * atol)
    # without a beam, the voltage oscillates and decays
    s = np.pi * 3.02 / T / 60.0 * (-1.0 - 1j * np.sqrt(4.0 * 60.0**2 - 1.0))
    el.voltage = 3.0 + 4.0j
    sim.beam.clear(keep_mass=True, keep_charge=True)
    ref.set_kin_energy_MeV(1000.0)
    el.push(sim.beam)
    assert el.voltage == pytest.approx((3.0 + 4.0j) * np.exp(s * T), rel=2.0 * rtol)


@pytest.mark.parametrize("sideband", [-1, 1])
@pytest.mark.parametrize("transition", ["below", "above"])
def test_synchrotron_sidebands(sim, sideband, transition):
    """Growth rate and tune shift of a synchrotron oscillation (Robinson instability)"""
    ref = sim.beam.ref
    T = period(ref) / c0
    protons, turns = 2.0e11, 700
    tune, harmonic, sigma_t = 0.01, 4, 0.01 * T
    # the resonance is one synchrotron frequency below or above the revolution harmonic
    resonator = dict(
        shunt_impedance=1.0e4,
        quality_factor=harmonic / (2.0 * tune),
        resonance=(harmonic + sideband * tune) / T,
    )

    # Particles with a higher energy arrive earlier below the transition energy and later above
    # it: pt changes t with the opposite sign.
    phase = 2.0 * np.pi * tune
    beta_t = 2.0e4 * (1.0 if transition == "below" else -1.0)
    R = Map6x6.identity()
    R[5, 5] = R[6, 6] = np.cos(phase)
    R[5, 6], R[6, 5] = beta_t * np.sin(phase), -np.sin(phase) / beta_t

    def oscillation(el):
        """Growth rate and tune of the center of a matched Gaussian bunch"""
        rng = np.random.default_rng(3)
        a = rng.normal(size=(2, 1000)) * sigma_t * c0
        a = np.concatenate([a, -a], axis=1)
        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        npart = a.shape[1]
        sim.beam.add_n_particles(
            *np.zeros((2, npart)),
            a[0] + 0.5 * sigma_t * c0,
            *np.zeros((2, npart)),
            a[1] / beta_t,
            ref.qm_ratio_SI,
            w=np.full(npart, protons / npart),
        )
        centers = []

        def record(sim):
            moments = sim.beam.beam_moments()
            centers.append([moments["mean_t"], beta_t * moments["mean_pt"], 1.0])

        sim.lattice.clear()
        sim.lattice.extend([elements.LinearMap(R=R), el])
        sim.periods = turns
        sim.hook["after_period"] = record
        sim.track_particles()

        # Linear map from turn to turn around the closed orbit. In the first turns, the voltage
        # still depends on the assumption for the beam before the first turn.
        centers = np.array(centers[100:])
        M = np.linalg.lstsq(centers[:-1], centers[1:], rcond=None)[0].T[:2, :2]
        eigenvalue = np.linalg.eigvals(M)[0]
        return np.log(abs(eigenvalue)), abs(np.angle(eigenvalue)) / (2.0 * np.pi)

    def spectrum(omega):
        """Impedance times the frequency and the spectrum of a Gaussian bunch"""
        f = np.abs(omega) / (2.0 * np.pi)
        Z = impedance.resonator(f, **resonator)
        Z = np.where(omega < 0.0, np.conj(Z), Z)
        return omega * Z * np.exp(-((omega * sigma_t) ** 2))

    # complex shift of the phase advance per turn, from the wakefields of all previous turns
    omega = 2.0 * np.pi / T * np.arange(-60, 61)
    difference = np.sum(spectrum(omega) - spectrum(omega + phase / T))
    current = protons * e_SI / T
    shift = 0.5j * beta_t / c0 * current * difference / (mass_eV * ref.beta_gamma)
    growth, tune_shift = shift.imag, shift.real / (2.0 * np.pi)

    el = elements.LongitudinalResonator(
        circumference=circumference, steady_state=True, **resonator
    )
    simulated = oscillation(el)
    assert simulated[0] == pytest.approx(growth, rel=0.015)
    assert simulated[1] - tune == pytest.approx(tune_shift, rel=0.015)
    # below the transition energy, the beam is unstable for a resonance below the harmonic
    assert (simulated[0] > 0.0) == ((sideband < 0) == (transition == "below"))

    # without the memory of the previous turns, the amplitude is constant
    f = np.linspace(0.0, 70.0 / T, 70001)
    el = elements.LongitudinalImpedance(
        circumference=circumference,
        **impedance.table(f, impedance.resonator(f, **resonator)),
    )
    assert abs(oscillation(el)[0]) < 0.015 * abs(growth)


@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("tune", [6.23, 5.81])
@pytest.mark.parametrize("Q", [1.0, 20.0])
def test_transverse_resonator(sim, plane, tune, Q):
    """The deflection is the sum over the wakefields of an oscillating beam in all turns"""
    ref = sim.beam.ref
    t, w, time, _ = smooth_bunch(ref, npart=2001)
    beta, alpha_twiss = 9.0, 0.7
    # the oscillation of the slices changes along the bunch
    q = 1.0e-3 * np.cos(0.11 * t)
    p = 2.0e-4 * np.sin(0.07 * t + 0.4)
    add_beam(sim, t, w, **{plane: q, f"p{plane}": p})

    T = period(ref) / c0
    R, f_r = 3.0e4, 7.4 / T
    f = np.linspace(0.0, 70.0 / T, 20001)
    el = elements.TransverseImpedance(
        plane=plane,
        circumference=circumference,
        tune=tune,
        beta=beta,
        alpha=alpha_twiss,
        **impedance.table(f, impedance.transverse_resonator(f, R, Q, f_r)),
    )
    el.push(sim.beam)

    # wake function omega_r^2 R / (Q omega) exp(-alpha tau) sin(omega tau) and the positions
    # m turns ago, the real part of (q + i (beta p + alpha q)) exp(2 pi i tune m)
    omega_r = 2.0 * np.pi * f_r
    alpha = omega_r / (2.0 * Q)
    omega = np.sqrt(omega_r**2 - alpha**2)
    a = q + 1j * (beta * p + alpha_twiss * q)
    tau = time[:, None] - time[None, :]
    wake = np.zeros_like(time)
    for sign in (1.0, -1.0):
        s = -alpha + sign * 1j * omega
        turn = np.exp(s * T + 2j * np.pi * tune)
        wakes = np.exp(s * tau) * (np.heaviside(tau, 0.5) + turn / (1.0 - turn))
        wake += (wakes @ (w * a) * sign / 2j).real
    voltage = e_SI * omega_r**2 * R / (Q * omega) * wake
    expected = voltage / (mass_eV * ref.beta * ref.beta_gamma)

    beam = get_beam(sim)
    kick = beam[f"p{plane}"] - p.astype(beam["x"].dtype)
    atol = 2.0 * rtol * np.ptp(expected)
    np.testing.assert_allclose(kick, expected, rtol=0.0, atol=atol)
    other = "y" if plane == "x" else "x"
    assert np.all(beam[f"p{other}"] == 0.0)


def transverse_wake(tau, R, Q, f_r):
    """Transverse wake function of a resonator in V/(C m)"""
    alpha = np.pi * f_r / Q
    omega_r = 2.0 * np.pi * f_r
    omega = np.sqrt(omega_r**2 - alpha**2)
    tau = np.maximum(tau, 0.0)
    return omega_r**2 * R / (Q * omega) * np.exp(-alpha * tau) * np.sin(omega * tau)


@pytest.mark.parametrize(
    "plane, fills_ring", [("x", False), ("y", True)], ids=["x-bunch", "y-ring"]
)
@pytest.mark.parametrize("Q, harmonic", [(1.0, 6.3), (40.0, 1.02), (500.0, 6.3)])
def test_transverse_resonator_turns(sim, plane, fills_ring, Q, harmonic):
    """The deflection is the sum over the wakefields of positions that change in every turn"""
    ref = sim.beam.ref
    T = period(ref) / c0
    R, f_r = 3.0e4, harmonic / T
    el = elements.TransverseResonator(
        plane=plane,
        circumference=circumference,
        shunt_impedance=R,
        quality_factor=Q,
        resonance=f_r,
        num_harmonics=192 if fills_ring else 64,
    )
    assert el.voltage is None

    npart, turns = 1536, 6
    u = (np.arange(npart) + 0.5) / npart - 0.5
    if not fills_ring:
        u *= 0.8
    dipoles = []
    errors, scale = [], 0.0
    for turn in range(turns):
        # number of particles and positions with an average, e.g., for a closed orbit
        if fills_ring:
            w = np.ones(npart)
        else:
            w = np.exp(-0.5 * ((u - 0.1 * np.cos(0.9 * turn)) / 0.05) ** 2)
        w *= 1.0e14 * (1.0 + 0.5 * np.sin(2.0 * turn)) / w.sum()
        q = 1.0e-3 * (0.4 + np.cos(15.0 * u + 1.7 * turn))
        dipoles.append(w * q)

        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        add_beam(sim, u * T * c0, w, **{plane: q})
        el.push(sim.beam)

        voltage = np.zeros(npart)
        for previous, dipole in enumerate(dipoles):
            tau = (turn - previous + u[:, None] - u[None, :]) * T
            voltage += e_SI * transverse_wake(tau, R, Q, f_r) @ dipole
        expected = voltage / (mass_eV * ref.beta * ref.beta_gamma)
        beam = get_beam(sim)
        errors.append(np.abs(beam[f"p{plane}"] - expected).max())
        scale = max(scale, np.ptp(expected))
        assert np.all(beam["py" if plane == "x" else "px"] == 0.0)
        assert np.all(beam["pt"] == 0.0)

        # the reference particle passes one revolution period later
        voltage = sum(
            e_SI * transverse_wake((turn + 1 - previous - u) * T, R, Q, f_r) @ dipole
            for previous, dipole in enumerate(dipoles)
        )
        assert el.voltage.real == pytest.approx(
            voltage, abs=rtol * scale * mass_eV * ref.beta * ref.beta_gamma
        )
    assert max(errors) < 2.0 * rtol * scale


@pytest.mark.parametrize("tune", [0.0, 6.23])
@pytest.mark.parametrize("fills_ring", [False, True], ids=["bunch", "ring"])
def test_transverse_resonator_betatron(sim, tune, fills_ring):
    """After many turns of a betatron oscillation, the voltage is the one of its sidebands"""
    ref = sim.beam.ref
    t, w, _, _ = smooth_bunch(ref)
    T = period(ref) / c0
    beta = 9.0
    a = 1.0e-3 * np.exp(1j * (0.4 + 0.11 * t))
    if fills_ring:
        # an oscillation with 3 waves in the ring, which continues in the next turn
        npart = 4096
        u = (np.arange(npart) + 0.5) / npart - 0.5
        t, w = u * T * c0, np.full(npart, 1.0e14 / npart)
        a = 1.0e-3 * np.exp(-2j * np.pi * (tune - np.round(tune) - 3) * u)
    if tune == 0.0:
        a = a.real  # closed orbit
    resonator = dict(shunt_impedance=3.0e4, quality_factor=60.0, resonance=3.02 / T)

    def last_kick(el, turns):
        """Change of px in the last turn"""
        for turn in range(1 - turns, 1):
            oscillation = a * np.exp(-2j * np.pi * tune * turn)
            sim.beam.clear(keep_mass=True, keep_charge=True)
            ref.set_kin_energy_MeV(1000.0)
            add_beam(sim, t, w, x=oscillation.real, px=oscillation.imag / beta)
            el.push(sim.beam)
        px = (oscillation.imag / beta).astype(get_beam(sim)["px"].dtype)
        return get_beam(sim)["px"] - px

    f = np.linspace(0.0, 70.0 / T, 70001)
    impedance_kick = last_kick(
        elements.TransverseImpedance(
            plane="x",
            circumference=circumference,
            tune=tune,
            beta=beta,
            **impedance.table(f, impedance.transverse_resonator(f, **resonator)),
        ),
        turns=1,
    )
    el = elements.TransverseResonator(
        plane="x", circumference=circumference, **resonator
    )
    size = np.ptp(impedance_kick)
    first = last_kick(el, 1)
    assert np.abs(first - impedance_kick).max() > 0.2 * size
    np.testing.assert_allclose(
        last_kick(el, 80), impedance_kick, rtol=0.0, atol=2.0 * rtol * size
    )
    # start again
    el.voltage = None
    np.testing.assert_allclose(
        last_kick(el, 1), first, rtol=0.0, atol=1.0e-2 * rtol * size
    )


@pytest.mark.parametrize("plane, mode", [("x", 0), ("x", 1), ("y", -1)])
def test_head_tail_sidebands(sim, plane, mode):
    """Growth rate and tune shift of the head-tail modes of a bunch"""
    ref = sim.beam.ref
    T = period(ref) / c0
    protons, turns = 2.0e11, 600
    tune, synchrotron_tune, beta, beta_t = 6.23, 0.01, 12.9, 2.0e4
    n = -11  # slow wave

    # the resonance is at the synchrotron sideband of the slow wave, and as narrow as its distance
    harmonic = -(n + tune + mode * synchrotron_tune)
    resonator = dict(
        shunt_impedance=1.0e6,
        quality_factor=harmonic / (2.0 * synchrotron_tune),
        resonance=harmonic / T,
    )

    phase, phase_t = 2.0 * np.pi * tune, 2.0 * np.pi * synchrotron_tune
    R = Map6x6.identity()
    i = 1 if plane == "x" else 3
    for j, phi, b in ((i, phase, beta), (5, phase_t, beta_t)):
        R[j, j] = R[j + 1, j + 1] = np.cos(phi)
        R[j, j + 1], R[j + 1, j] = b * np.sin(phi), -np.sin(phi) / b

    # all particles have the same synchrotron amplitude (airbag model)
    npart = 2000
    amplitude_t = 0.05 * T * c0
    angle = 2.0 * np.pi * np.arange(npart) / npart
    a = 1.0e-3 * np.exp(1j * mode * angle)

    def growth(el):
        """Complex growth of the amplitude of the mode per turn"""
        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        positions = {"x": np.zeros(npart), "y": np.zeros(npart)}
        momenta = {"x": np.zeros(npart), "y": np.zeros(npart)}
        positions[plane], momenta[plane] = a.real, a.imag / beta
        sim.beam.add_n_particles(
            positions["x"],
            positions["y"],
            amplitude_t * np.cos(angle),
            momenta["x"],
            momenta["y"],
            -amplitude_t / beta_t * np.sin(angle),
            ref.qm_ratio_SI,
            w=np.full(npart, protons / npart),
        )
        sim.lattice.clear()
        sim.lattice.extend([elements.LinearMap(R=R), el])

        amplitude = []
        # in the first turns, there is not yet the voltage of all previous turns
        for periods in (100, turns):
            sim.periods = periods
            sim.track_particles()
            beam = get_beam(sim)
            z = beam[plane] + 1j * beta * beam[f"p{plane}"]
            synchrotron = beam["t"] - 1j * beta_t * beam["pt"]
            pattern = (synchrotron / np.abs(synchrotron)) ** mode
            amplitude.append(np.mean(z * np.conj(pattern)))
        rotation = np.exp(1j * (phase + mode * phase_t) * turns)
        return np.log(amplitude[1] / amplitude[0] * rotation) / turns

    # impedance at the sidebands times the spectrum of the mode
    current = protons * e_SI / T
    sidebands = np.arange(-60, 61) + tune + mode * synchrotron_tune
    Z = impedance.transverse_resonator(np.abs(sidebands) / T, **resonator)
    Z = np.where(sidebands < 0.0, -np.conj(Z), Z)
    x = 2.0 * np.pi * sidebands * amplitude_t / (T * c0)
    # Bessel function J_l(x) = 1 / (2 pi) int cos(l theta - x sin(theta)) d theta
    bessel = np.mean(np.cos(mode * angle - x[:, None] * np.sin(angle)), axis=1)
    rate = beta * current / (2.0 * ref.beta**2 * ref.gamma * mass_eV)
    expected = -rate * np.sum(Z * bessel**2)

    simulated = growth(
        elements.TransverseResonator(
            plane=plane, circumference=circumference, **resonator
        )
    )
    print(mode, simulated, expected)
    assert expected.real > 0.0
    assert simulated.real == pytest.approx(expected.real, rel=0.015)
    assert simulated.imag == pytest.approx(expected.imag, abs=0.015 * expected.real)

    # with the assumption of a constant amplitude at each time, the resonance is off by the
    # synchrotron tune
    f = np.linspace(0.0, 70.0 / T, 70001)
    simulated = growth(
        elements.TransverseImpedance(
            plane=plane,
            circumference=circumference,
            tune=tune,
            beta=beta,
            **impedance.table(f, impedance.transverse_resonator(f, **resonator)),
        )
    )
    print(mode, simulated, "TransverseImpedance")
    factor = 1.0 if mode == 0 else 0.5
    assert simulated.real == pytest.approx(factor * expected.real, rel=0.03)


@pytest.mark.parametrize("n", [-12, -4, 3])
def test_coasting_beam_growth(sim, n):
    """Slow waves of a coasting beam grow and fast waves decay with the known rate"""
    ref = sim.beam.ref
    tune, beta = 6.23, 12.9
    protons, resistance, reactance = 1.0e14, 4.0e4, -2.0e4
    turns = 100

    # one oscillation with the frequency (n + tune) times the revolution frequency
    npart = 4096
    T = period(ref)
    t = T * (np.arange(npart) / npart - 0.5)
    phase = -2.0 * np.pi * (n + tune) * t / T
    # the oscillation of the particles that pass at t, for one passage per particle and turn
    a = 1.0e-5 * np.exp(1j * phase)
    add_beam(sim, t, np.full(npart, protons / npart), x=a.real, px=a.imag / beta)

    cos, sin = np.cos(2.0 * np.pi * tune), np.sin(2.0 * np.pi * tune)
    R = Map6x6.identity()
    R[1, 1], R[1, 2], R[2, 1], R[2, 2] = cos, beta * sin, -sin / beta, cos
    impedance_element = elements.TransverseImpedance(
        plane="x",
        circumference=circumference,
        tune=tune,
        beta=beta,
        **impedance.table([0.0, 1.0e9], resistance + 1j * reactance),
        num_harmonics=16,
    )
    sim.lattice.extend([elements.LinearMap(R=R), impedance_element])
    sim.periods = turns
    sim.track_particles()

    beam = get_beam(sim)
    a_end = beam["x"] + 1j * beta * beam["px"]
    ratio = np.mean(a_end * np.conj(a)) / np.mean(np.abs(a) ** 2)

    current = protons * e_SI * c0 / T
    rate = beta * current / (2.0 * ref.beta**2 * ref.gamma * mass_eV)
    sign = np.sign(n + tune)
    growth = -sign * rate * resistance
    # the measured tune is shifted by the reactance
    shift = rate * reactance
    assert np.log(abs(ratio)) / turns == pytest.approx(growth, rel=2.0e-2)
    turn_phase = np.angle(ratio * np.exp(2j * np.pi * tune * turns)) / turns
    assert -turn_phase == pytest.approx(shift, rel=2.0e-2)


@pytest.mark.parametrize("plane", ["x", "y"])
@pytest.mark.parametrize("Q", [1.0, 20.0])
def test_detuning_resonator(sim, plane, Q):
    """The deflection is the sum over the wakefields of the current in all turns"""
    ref = sim.beam.ref
    t, w, time, _ = smooth_bunch(ref, npart=2001)
    q = 1.0e-3 * np.cos(0.11 * t)
    p = 2.0e-4 * np.sin(0.07 * t + 0.4)
    add_beam(sim, t, w, **{plane: q, f"p{plane}": p})

    T = period(ref) / c0
    R, f_r = 3.0e4, 7.4 / T
    f = np.linspace(0.0, 70.0 / T, 20001)
    el = elements.DetuningImpedance(
        plane=plane,
        circumference=circumference,
        **impedance.table(f, impedance.transverse_resonator(f, R, Q, f_r)),
    )
    el.push(sim.beam)

    # wake function omega_r^2 R / (Q omega) exp(-alpha tau) sin(omega tau)
    omega_r = 2.0 * np.pi * f_r
    alpha = omega_r / (2.0 * Q)
    omega = np.sqrt(omega_r**2 - alpha**2)
    s = -alpha + 1j * omega
    turn = np.exp(s * T)
    tau = time[:, None] - time[None, :]
    wake = np.exp(s * tau) * (np.heaviside(tau, 0.5) + turn / (1.0 - turn))
    gradient = e_SI * omega_r**2 * R / (Q * omega) * (wake.imag @ w)
    expected = q * gradient / (mass_eV * ref.beta * ref.beta_gamma)

    beam = get_beam(sim)
    kick = beam[f"p{plane}"] - p.astype(beam["x"].dtype)
    atol = 2.0 * rtol * np.ptp(expected)
    np.testing.assert_allclose(kick, expected, rtol=0.0, atol=atol)
    other = "y" if plane == "x" else "x"
    assert np.all(beam[f"p{other}"] == 0.0)

    # the reversed element restores the momenta
    el.reverse()
    el.push(sim.beam)
    eps = np.finfo(beam["x"].dtype if Config.precision == "DOUBLE" else np.float32).eps
    np.testing.assert_allclose(
        get_beam(sim)[f"p{plane}"], p, rtol=0.0, atol=8.0 * eps * np.abs(p).max()
    )


@pytest.mark.parametrize("plane", ["x", "y"])
def test_parallel_plates_tune_shifts(sim, plane):
    """Tune shifts of a coasting beam and of single particles between two plates"""
    ref = sim.beam.ref
    tune, beta, n = 6.23, 12.9, -4
    protons, reactance = 1.0e14, -2.0e5
    turns = 100

    npart = 4096
    T = period(ref)
    t = T * (np.arange(npart) / npart - 0.5)
    a = 1.0e-5 * np.exp(-2.0j * np.pi * (n + tune) * t / T)
    # pairs of particles with a negligible charge, on opposite sides of the beam
    rng = np.random.default_rng(seed=5)
    single = 1.0e-5 * np.exp(2.0j * np.pi * rng.uniform(size=npart))
    a = np.concatenate([a, single, -single])
    w = np.concatenate([np.full(npart, protons / npart), np.full(2 * npart, 1.0e-3)])
    add_beam(sim, np.tile(t, 3), w, **{plane: a.real, f"p{plane}": a.imag / beta})

    cos, sin = np.cos(2.0 * np.pi * tune), np.sin(2.0 * np.pi * tune)
    R = Map6x6.identity()
    i = 1 if plane == "x" else 3
    R[i, i], R[i, i + 1], R[i + 1, i], R[i + 1, i + 1] = (
        cos,
        beta * sin,
        -sin / beta,
        cos,
    )
    Z = impedance.parallel_plates(1j * reactance)
    settings = dict(plane=plane, circumference=circumference, num_harmonics=16)
    f = [0.0, 1.0e9]
    sim.lattice.extend(
        [
            elements.LinearMap(R=R),
            elements.TransverseImpedance(
                tune=tune,
                beta=beta,
                **settings,
                **impedance.table(f, Z[f"dipole_{plane}"]),
            ),
            elements.DetuningImpedance(
                **settings, **impedance.table(f, Z[f"detuning_{plane}"])
            ),
        ]
    )
    sim.periods = turns
    sim.track_particles()

    beam = get_beam(sim)
    a_end = beam[plane] + 1j * beta * beam[f"p{plane}"]
    ratio = a_end * np.conj(a) / np.abs(a) ** 2 * np.exp(2j * np.pi * tune * turns)
    # tune shifts in units of the one of a round pipe times pi^2 / 24
    current = protons * e_SI * c0 / T
    unit = beta * current * reactance / (4.0 * np.pi * ref.beta**2 * ref.gamma)
    unit *= np.pi**2 / 24.0 / mass_eV
    coherent, single = (
        -np.angle(np.mean(r)) / (2.0 * np.pi * turns) / unit
        for r in (ratio[:npart], ratio[npart:])
    )
    print(f"tune shifts in units of {unit}: {coherent} (coherent), {single} (single)")
    # the beam moves parallel to the plates in x, which does not change the fields
    expected = {"x": (0.0, -1.0), "y": (3.0, 1.0)}[plane]
    assert coherent == pytest.approx(expected[0], abs=0.03)
    # the deflection by the oscillation of the beam cancels in the average over the pairs
    assert single == pytest.approx(expected[1], abs=0.03)


def test_tables(sim):
    """An impedance is constant below its first frequency and zero above its last frequency"""
    ref = sim.beam.ref
    t, w, _, _ = smooth_bunch(ref)
    f0 = c0 / period(ref)

    def kick(frequency, Z):
        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        add_beam(sim, t, w)
        el = elements.LongitudinalImpedance(
            circumference=circumference, **impedance.table(frequency, Z)
        )
        el.push(sim.beam)
        return get_beam(sim)["pt"]

    atol = rtol * np.abs(kick([0.0, 3.5 * f0], [70.0, 70.0])).max()
    np.testing.assert_allclose(
        kick([1.5 * f0, 3.5 * f0], [70.0, 70.0]),
        kick([0.0, 3.5 * f0], [70.0, 70.0]),
        atol=atol,
    )
    # the harmonics 1 to 3 with 30, 40, 50 Ohm
    np.testing.assert_allclose(
        kick([0.0, 3.2 * f0], [20.0, 52.0]),
        kick([1.0 * f0, 2.0 * f0, 3.0 * f0], [30.0, 40.0, 50.0]),
        atol=atol,
    )


def test_no_impedance(sim):
    """An element without an impedance and an empty beam are allowed"""
    el = elements.LongitudinalImpedance(
        circumference=circumference, geometry_factor=2.0
    )
    el.push(sim.beam)

    t, w, _, _ = smooth_bunch(sim.beam.ref)
    add_beam(sim, t, w, x=1.0e-3)
    elements.LongitudinalImpedance(circumference=circumference).push(sim.beam)
    elements.TransverseImpedance(
        plane="x",
        circumference=circumference,
        tune=6.2,
        beta=1.0,
        frequency=[],
        real=[],
        imag=[],
    ).push(sim.beam)
    elements.DetuningImpedance(
        plane="x", circumference=circumference, frequency=[], real=[], imag=[]
    ).push(sim.beam)
    beam = get_beam(sim)
    assert np.all(beam["pt"] == 0.0)
    assert np.all(beam["px"] == 0.0)


def test_invalid_arguments():
    """Wrong arguments are rejected, and leave an existing element unchanged"""
    valid = dict(
        circumference=248.0, frequency=[1.0, 2.0], real=[3.0, 4.0], imag=[5.0, 6.0]
    )
    for change in (
        dict(circumference=0.0),
        dict(num_harmonics=0),
        dict(real=[1.0]),
        dict(imag=[]),
        dict(frequency=[2.0, 1.0]),
        dict(frequency=[1.0, 1.0]),
        dict(frequency=[-1.0, 1.0]),
    ):
        with pytest.raises(ValueError):
            elements.LongitudinalImpedance(**{**valid, **change})
        with pytest.raises(ValueError):
            elements.TransverseImpedance(
                plane="x", tune=6.2, beta=9.0, **{**valid, **change}
            )
        with pytest.raises(ValueError):
            elements.DetuningImpedance(plane="x", **{**valid, **change})
    with pytest.raises(ValueError):
        elements.TransverseImpedance(plane="x", tune=6.2, beta=0.0, **valid)
    with pytest.raises(RuntimeError):
        elements.TransverseImpedance(plane="z", tune=6.2, beta=9.0, **valid)
    with pytest.raises(RuntimeError):
        elements.DetuningImpedance(plane="z", **valid)
    with pytest.raises(RuntimeError):
        elements.TransverseImpedance(plane="x", tune=6.2, beta=9.0, **valid).reverse()

    el = elements.LongitudinalImpedance(**valid)
    with pytest.raises(ValueError):
        el.set_impedance(frequency=[1.0], real=[1.0, 2.0], imag=[1.0])
    assert el.frequency == [1.0, 2.0]
    el.set_impedance(frequency=[4.0], real=[5.0], imag=[6.0])
    assert (el.frequency, el.real, el.imag) == ([4.0], [5.0], [6.0])


def test_invalid_resonator(sim):
    """Wrong parameters of a resonator are rejected"""
    valid = dict(
        circumference=248.0, shunt_impedance=1.0e3, quality_factor=10.0, resonance=1.0e6
    )
    for change in (
        dict(circumference=0.0),
        dict(quality_factor=0.5),
        dict(resonance=0.0),
        dict(num_harmonics=0),
    ):
        with pytest.raises(ValueError):
            elements.TransverseResonator(plane="x", **{**valid, **change})
        with pytest.raises(ValueError):
            elements.LongitudinalResonator(**{**valid, **change})
        el = elements.LongitudinalResonator(**valid)
        with pytest.raises(ValueError):
            el.copy(**change)
    with pytest.raises(RuntimeError, match="reverse"):
        el.reverse()
    # the grid does not resolve the resonance
    with pytest.raises(RuntimeError, match="num_harmonics"):
        el.copy(resonance=1.0e8).push(sim.beam)
    # no memory of the previous turns
    with pytest.raises(RuntimeError, match="LongitudinalImpedance"):
        el.copy(resonance=1.0e9, quality_factor=1.0, num_harmonics=2000).push(sim.beam)

    with pytest.raises(RuntimeError):
        elements.TransverseResonator(plane="z", **valid)
    el = elements.TransverseResonator(plane="x", **valid)
    with pytest.raises(RuntimeError, match="reverse"):
        el.reverse()
    with pytest.raises(RuntimeError, match="num_harmonics"):
        el.copy(resonance=1.0e8).push(sim.beam)
    with pytest.raises(RuntimeError, match="TransverseImpedance"):
        el.copy(resonance=1.0e9, quality_factor=1.0, num_harmonics=2000).push(sim.beam)


def test_impedance_functions():
    """Resonators and the resistive wall"""
    f_r, R, Q = 2.0e8, 40.0, 3.0
    f = np.array([1.0e7, 2.0e8, 9.0e8])
    denominator = 1.0 + 1j * Q * (f_r / f - f / f_r)
    np.testing.assert_allclose(impedance.resonator(f, R, Q, f_r), R / denominator)
    np.testing.assert_allclose(
        impedance.transverse_resonator(f, R, Q, f_r), f_r / f * R / denominator
    )
    # low frequencies are inductive
    assert impedance.resonator(0.0, R, Q, f_r) == 0.0
    assert impedance.transverse_resonator(0.0, R, Q, f_r) == pytest.approx(-1j * R / Q)

    # copper pipe with a radius of 5 cm: skin depth of 6.6 micron at 100 MHz
    wall = dict(length=10.0, radius=0.05, conductivity=5.8e7)
    skin_depth = 6.6085e-6
    Z = impedance.resistive_wall(1.0e8, **wall)
    assert Z == pytest.approx(
        (1.0 - 1.0j) * 10.0 / (2.0 * np.pi * 0.05 * 5.8e7 * skin_depth), rel=1.0e-4
    )
    Zt = impedance.transverse_resistive_wall(1.0e8, **wall, beta=0.9)
    assert Zt == pytest.approx(
        0.9 * 2.0 * c0 / (2.0 * np.pi * 1.0e8 * 0.05**2) * Z, rel=1.0e-12
    )
    with pytest.raises(ValueError):
        impedance.transverse_resistive_wall(0.0, **wall)


def test_parallel_plates():
    """The factors follow from the image currents on the plates"""
    s = np.linspace(-20.0, 20.0, 20001)

    def image_current(x, y, sign):
        """Density on the plate y = +-1 for a line current at (x, y)"""
        denominator = np.cosh(0.5 * np.pi * (s - x)) - sign * np.sin(0.5 * np.pi * y)
        return 0.25 * np.cos(0.5 * np.pi * y) / denominator

    def losses(source, test):
        """Longitudinal impedance, relative to a round pipe with the radius 1"""
        products = sum(
            image_current(*source, sign) * image_current(*test, sign)
            for sign in (1.0, -1.0)
        )
        return 2.0 * np.pi * np.sum(products) * (s[1] - s[0])

    # transverse impedance: derivatives in the positions of the source and of the particle, or
    # only of the particle, divided by the mixed derivative of the round pipe, which is 2
    h = 1.0e-3
    expected = {}
    for plane, axis in (("x", np.array([h, 0.0])), ("y", np.array([0.0, h]))):
        mixed = losses(axis, axis) - losses(axis, -axis)
        second = losses(0.0 * axis, axis) - losses(0.0 * axis, 0.0 * axis)
        expected[f"dipole_{plane}"] = mixed / (2.0 * h**2) / 2.0
        expected[f"detuning_{plane}"] = 2.0 * second / h**2 / 2.0
    factors = impedance.parallel_plates(1.0)
    assert factors.keys() == expected.keys()
    for name, factor in factors.items():
        assert factor == pytest.approx(expected[name], rel=1.0e-4)

    Z = impedance.parallel_plates(np.array([1.0 - 1.0j, 2.0]))["detuning_x"]
    np.testing.assert_allclose(Z, -(np.pi**2) / 24.0 * np.array([1.0 - 1.0j, 2.0]))


def test_inputs_file(tmp_path):
    """Impedances and waveforms can be defined in an inputs file"""
    inputs = tmp_path / "input_ring"
    inputs.write_text(
        """
lattice.elements = long resonator trans dipole_mode detuning wave
long.type = longitudinal_impedance
long.circumference = 248.0
long.frequency = 0.0 1.0e6 2.0e6
long.real = 1.0 2.0 3.0
long.imag = -1.0 -2.0 -3.0
long.geometry_factor = 2.5
long.num_harmonics = 16
resonator.type = longitudinal_resonator
resonator.circumference = 248.0
resonator.shunt_impedance = 2.0e3
resonator.quality_factor = 40.0
resonator.resonance = 1.0e6
resonator.steady_state = true
resonator.num_harmonics = 16
trans.type = transverse_impedance
trans.plane = y
trans.circumference = 248.0
trans.tune = 6.25
trans.beta = 9.5
trans.alpha = 0.5
trans.frequency = 0.0 1.0e6
trans.real = 1.0e4 2.0e4
trans.imag = 0.0 -1.0e4
dipole_mode.type = transverse_resonator
dipole_mode.plane = y
dipole_mode.circumference = 248.0
dipole_mode.shunt_impedance = 6.0e3
dipole_mode.quality_factor = 170.0
dipole_mode.resonance = 17.0e6
dipole_mode.num_harmonics = 32
detuning.type = detuning_impedance
detuning.plane = x
detuning.circumference = 248.0
detuning.frequency = 0.0 1.0e6
detuning.real = 0.0 -2.0e4
detuning.imag = 1.0e4 2.0e4
detuning.num_harmonics = 32
wave.type = rfwaveform
wave.V = 0.5
wave.waveform = 0.0 -1.0 0.0 1.0
wave.circumference = 248.0
wave.aperture_x = 0.25
"""
    )
    sim = ImpactX()
    sim.load_inputs_file(str(inputs))
    sim.init_lattice_elements_from_inputs()
    long, resonator, trans, dipole_mode, detuning, wave = (
        el.to_dict() for el in sim.lattice
    )

    assert long["type"] == "LongitudinalImpedance"
    assert long["frequency"] == [0.0, 1.0e6, 2.0e6]
    assert (long["real"], long["imag"]) == ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0])
    assert (long["geometry_factor"], long["num_harmonics"]) == (2.5, 16)

    assert resonator["type"] == "LongitudinalResonator"
    assert (resonator["shunt_impedance"], resonator["quality_factor"]) == (2.0e3, 40.0)
    assert (resonator["circumference"], resonator["resonance"]) == (248.0, 1.0e6)
    assert (resonator["steady_state"], resonator["num_harmonics"]) == (True, 16)

    assert trans["type"] == "TransverseImpedance"
    assert (trans["plane"], trans["tune"]) == ("y", 6.25)
    assert (trans["beta"], trans["alpha"]) == (9.5, 0.5)
    assert (trans["real"], trans["imag"]) == ([1.0e4, 2.0e4], [0.0, -1.0e4])
    assert trans["num_harmonics"] == 64

    assert dipole_mode["type"] == "TransverseResonator"
    assert (dipole_mode["plane"], dipole_mode["num_harmonics"]) == ("y", 32)
    assert (dipole_mode["circumference"], dipole_mode["resonance"]) == (248.0, 1.7e7)
    assert dipole_mode["shunt_impedance"] == 6.0e3
    assert dipole_mode["quality_factor"] == 170.0

    assert detuning["type"] == "DetuningImpedance"
    assert (detuning["plane"], detuning["num_harmonics"]) == ("x", 32)
    assert (detuning["real"], detuning["imag"]) == ([0.0, -2.0e4], [1.0e4, 2.0e4])

    assert wave["type"] == "RFWaveform"
    assert (wave["V"], wave["aperture_x"]) == (0.5, 0.25)
    assert wave["waveform"] == [0.0, -1.0, 0.0, 1.0]
    sim.finalize()
