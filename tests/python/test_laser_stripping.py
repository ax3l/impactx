#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the element LaserStripping: the loss of the first electron in a
# magnet, the excitation of the atoms by laser pulses, and the loss of the second electron.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from impactx import Config, ImpactX, RefPart, elements

c = 299792458.0  # m/s
q_e = 1.602176634e-19  # C
m_e = 0.51099895069  # MeV
m_p = 938.27208943  # MeV
m_ion = m_p + 2.0 * m_e  # MeV
eps0 = 8.8541878188e-12  # As/(Vm)
alpha = 7.2973525643e-3
bohr_radius = 5.29177210544e-11  # m
atomic_field = 5.14220675112e11  # V/m
atomic_time = 2.4188843265864e-17  # s

kin_energy = 1000.0  # MeV
gamma = 1.0 + kin_energy / m_ion
beta_gamma = np.sqrt(gamma**2 - 1.0)
beta = beta_gamma / gamma

ds = 0.5  # m
half_width = 0.02  # m
laser_z = 0.25  # m


def profile(z, magnets):
    """Sum of magnets with soft edges: (field in T, start, end)"""
    f = 0.0 * z
    for b, start, end in magnets:
        f = f + 0.5 * b * (
            np.tanh((z - start) / edge_length) - np.tanh((z - end) / edge_length)
        )
    return f


edge_length = 0.01  # m
strong = [(1.6, 0.06, 0.12), (-1.6, 0.36, 0.44)]


def stripping(magnets=strong, laser_power=0.0, nz=501, **kwargs):
    """An element with magnets that deflect in the vertical direction

    The field does not depend on y: Bx + i Bz is an analytic function of z + i x.
    """
    x = np.linspace(-half_width, half_width, 13)
    X, _, Z = np.meshgrid(x, x[::3], np.linspace(0.0, ds, nz), indexing="ij")
    b = profile(Z + 1j * X, magnets)
    laser = dict(
        laser_z=laser_z,
        laser_wavelength=355e-9,
        laser_level=3,
        laser_sigma_x=0.3e-3,
        laser_sigma_y=5.0e-3,
    )
    return elements.LaserStripping(
        ds=ds,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        bx=b.real,
        bz=b.imag,
        laser_power=laser_power,
        **{**laser, **kwargs},
    )


class Beam:
    """Track negative ions through an element"""

    def __init__(self, element, npart, x=0.0, y=0.0, t=0.0, px=0.0, py=0.0, pt=0.0):
        sim = ImpactX()
        sim.space_charge = False
        sim.diagnostics = False
        sim.verbose = 0
        sim.init_grids()
        ref = sim.beam.ref
        ref.set_species("Hminus").set_kin_energy_MeV(kin_energy)
        ones = np.ones(npart)
        self.weight = 3.0
        sim.beam.add_n_particles(
            *[v * ones for v in (x, y, t, px, py, pt)],
            ref.qm_ratio_SI,
            w=self.weight * ones,
        )
        element.reset_counts()
        element.push(sim.beam)

        self.ref = {
            name: getattr(ref, name)
            for name in ["s", "t", "z", "gamma", "charge_qe", "mass_MeV"]
        }
        self.protons, self.lost = self.arrays(sim.beam)
        self.counts = {
            name: count / (self.weight * npart)
            for name, count in element.counts().items()
        }
        sim.finalize()

    @staticmethod
    def arrays(pc):
        df = pc.to_df(local=True)
        # AMReX marks a lost particle by clearing the sign bit of its idcpu
        valid = (df["idcpu"].to_numpy().astype(np.uint64) >> np.uint64(63)) == 1
        return [
            {
                name: df[column].to_numpy().astype(np.float64)[select]
                for name, column in [
                    ("x", "position_x"),
                    ("y", "position_y"),
                    ("t", "position_t"),
                    ("px", "momentum_x"),
                    ("py", "momentum_y"),
                    ("pt", "momentum_t"),
                    ("qm", "qm"),
                ]
            }
            for select in (valid, ~valid)
        ]


def expect_fraction(fraction, expected, npart, systematic=0.0):
    """Compare with an expected probability: 5 standard deviations"""
    tolerance = 5.0 * np.sqrt(expected * (1.0 - expected) / npart) + 2.0 / npart
    assert fraction == pytest.approx(expected, abs=tolerance + systematic)


def detachment_rate(b):
    """Rate of the loss of the first electron in a magnetic field in 1/m"""
    field = beta_gamma * c * np.abs(b) + 1.0
    return field / 3.073e-6 * np.exp(-4.414e9 / field) / (beta_gamma * c)


def cumulative(f, z):
    """Integral from the first to every other position"""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(z))])


def integral(f, z):
    return cumulative(f, z)[-1]


def schroedinger(rabi, phase, start, end, n=20000):
    """Excitation probability of a two-level system: Runge-Kutta method of fourth order

    @param rabi Rabi frequency as a function of the position in time
    @param phase phase of the light, relative to the one of the transition
    @param start,end range of the time
    """
    h = (end - start) / n
    s = start + 0.5 * h * np.arange(2 * n + 1)
    coupling = -0.5j * rabi(s) * np.exp(1j * phase(s))
    lower, upper = 1.0 + 0j, 0j
    for i in range(n):
        g0, g1, g2 = coupling[2 * i : 2 * i + 3]
        kl1, ku1 = -np.conj(g0) * upper, g0 * lower
        low, u = lower + 0.5 * h * kl1, upper + 0.5 * h * ku1
        kl2, ku2 = -np.conj(g1) * u, g1 * low
        low, u = lower + 0.5 * h * kl2, upper + 0.5 * h * ku2
        kl3, ku3 = -np.conj(g1) * u, g1 * low
        low, u = lower + h * kl3, upper + h * ku3
        kl4, ku4 = -np.conj(g2) * u, g2 * low
        lower += h / 6.0 * (kl1 + 2.0 * (kl2 + kl3) + kl4)
        upper += h / 6.0 * (ku1 + 2.0 * (ku2 + ku3) + ku4)
    return abs(upper) ** 2


def bloch(a, d, b):
    """Excitation for the Rabi frequency a exp(-s^2/4) and the detuning d + b s"""
    return schroedinger(
        lambda s: a * np.exp(-0.25 * s**2), lambda s: d * s + 0.5 * b * s**2, -8.0, 8.0
    )


def transition(lower, upper):
    """Wavelength of a transition in the rest frame of a hydrogen atom in m"""
    rydberg = alpha / (4.0 * np.pi * bohr_radius) / (1.0 + m_e / m_p)
    return 1.0 / (rydberg * (1.0 / lower**2 - 1.0 / upper**2))


def crossing(wavelength, level, power, sigma_x, sigma_y, lower=1):
    """Angle, peak Rabi frequency times duration, and duration of the crossing in m"""
    cos_angle = (wavelength / transition(lower, level) / gamma - 1.0) / beta
    angle = np.arccos(cos_angle)
    dipole = {
        (1, 2): 128.0 * np.sqrt(2.0) / 243.0,
        (1, 3): 27.0 * np.sqrt(2.0) / 128.0,
        # to a superposition of 3s and 3d
        (2, 3): np.hypot(110592.0 * np.sqrt(3.0) / 78125.0, 0.5417879392677549),
    }[lower, level]
    field = np.sqrt(power / (np.pi * c * eps0 * sigma_x * sigma_y))
    doppler = gamma * (1.0 + beta * cos_angle)
    duration = sigma_x / (beta * np.sin(angle))
    a = dipole * field * doppler / atomic_field / atomic_time / (gamma * c) * duration
    return angle, a, duration


def second_loss(level, lifetime, weights, mixed_lifetimes, magnets=strong):
    """Loss of the second electron of an excited atom in the second magnet

    @param level principal quantum number
    @param lifetime for the spontaneous decay without a field in s
    @param weights probabilities of the parabolic states, by their quantum number n2
    @param mixed_lifetimes lifetimes of the parabolic states in s
    @return positions z and the probability per length
    """
    z = np.linspace(laser_z, ds, 10001)
    field = beta_gamma * c * np.abs(profile(z, magnets))
    # the Stark effect is stronger than the fine structure
    mixed = field > alpha**2 / (6.0 * level**5) * atomic_field
    probability = 0.0 * z
    for n2, (weight, mixed_lifetime) in enumerate(zip(weights, mixed_lifetimes)):
        if weight == 0.0:
            continue
        rate = np.array(
            [
                elements.LaserStripping.ionization_rate(level - 1 - n2, n2, 0, f)
                for f in field
            ]
        )
        decay = np.where(mixed, 1.0 / mixed_lifetime, 1.0 / lifetime)
        remaining = np.exp(-cumulative(rate + decay, z) / (beta_gamma * c))
        probability += weight * rate / (beta_gamma * c) * remaining
    return z, probability


# after a transition from 1s to 3p: half of the atoms are in each of the two states
from_3p = (3, 5.2686e-9, [0.5, 0.0, 0.5], [9.277e-9, np.inf, 9.277e-9])


@pytest.mark.parametrize(
    "n1,n2,m,field,width",
    # widths of the resonances in atomic units, from a numerical solution of the Schroedinger
    # equation with complex coordinates; the first one is known from many publications
    [
        (0, 0, 0, 6.0e-2, 5.15077e-4),
        (1, 0, 0, 5.2e-3, 1.00094e-5),
        (0, 1, 0, 4.2e-3, 9.74980e-6),
        (0, 0, 1, 4.6e-3, 8.04305e-6),
        (2, 0, 0, 1.44e-3, 9.82497e-6),
        (1, 1, 0, 1.17e-3, 9.52669e-6),
        (0, 2, 0, 1.03e-3, 1.10211e-5),
        (1, 0, 1, 1.2e-3, 2.87507e-6),
        (0, 3, 0, 3.7e-4, 1.20876e-5),
    ],
)
def test_ionization_rate(n1, n2, m, field, width):
    """Loss of the electron of an atom in an electric field"""
    rate = elements.LaserStripping.ionization_rate(n1, n2, m, field * atomic_field)
    # the approximation is above the width, by an error that is a small change of the field
    assert 1.0 < rate * atomic_time / width < 1.4
    lower = elements.LaserStripping.ionization_rate(
        n1, n2, m, 0.96 * field * atomic_field
    )
    assert lower * atomic_time < width

    # no overflow in weak and strong fields
    assert elements.LaserStripping.ionization_rate(n1, n2, m, 0.0) == 0.0
    assert elements.LaserStripping.ionization_rate(n1, n2, m, 1.0) == 0.0
    fields = np.geomspace(1.0e-6, 10.0, 200) * atomic_field
    rates = [elements.LaserStripping.ionization_rate(n1, n2, m, f) for f in fields]
    assert np.all(np.isfinite(rates))


def test_detachment():
    """Loss of the first electron in a uniform field"""
    npart = 20_000
    b0 = 0.64  # T
    x = np.linspace(-half_width, half_width, 5)
    shape = (len(x), len(x), 5)
    strip = elements.LaserStripping(
        ds=ds,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        by=np.full(shape, b0),
        laser_z=[],
        laser_wavelength=[],
        laser_level=[],
        laser_power=[],
        laser_sigma_x=[],
        laser_sigma_y=[],
        mapsteps=100,
    )
    beam = Beam(strip, npart)
    ions = np.exp(-ds * detachment_rate(b0))
    assert 0.1 < ions < 0.9
    expect_fraction(beam.counts["Hminus"], ions, npart, systematic=1.0e-3)
    assert beam.counts["Hminus"] + beam.counts["H0"] == pytest.approx(1.0, rel=1.0e-6)
    assert beam.counts["proton"] == 0.0

    # all particles are lost, with their charge state
    assert len(beam.protons["x"]) == 0
    assert len(beam.lost["x"]) == npart
    ion = beam.lost["qm"] != 0.0
    assert np.mean(ion) == pytest.approx(beam.counts["Hminus"], rel=1.0e-6)

    # ions move on a circle to positive x, atoms on a tangent
    curvature = b0 * c * 1.0e-6 / (m_ion * beta_gamma)
    sagitta = 0.5 * curvature * ds**2
    np.testing.assert_allclose(np.abs(beam.lost["x"][ion]), sagitta, rtol=2.0e-3)
    x, px = np.abs(beam.lost["x"][~ion]), np.abs(beam.lost["px"][~ion])
    z = px / curvature  # position of the loss of the electron
    np.testing.assert_allclose(
        x, px * ds - 0.5 * curvature * z**2, atol=2.0e-3 * sagitta
    )
    # exponential distribution
    decayed = (1.0 - np.exp(-np.array([0.5, 1.0]) * ds * detachment_rate(b0))) / (
        1.0 - ions
    )
    expect_fraction(np.mean(z < 0.5 * ds), decayed[0], len(z), systematic=5.0e-3)


def test_deflection():
    """Kicks of the magnets on the particles: before the first and after the second loss"""
    npart = 20_000
    sigma_x = 0.3e-3
    _, a, _ = crossing(355e-9, 3, 1.0, sigma_x, 5.0e-3)
    # the first maximum of the excitation without a detuning
    power = (np.sqrt(np.pi) / 2.0 / a) ** 2
    strip = stripping(laser_power=power, laser_sigma_x=sigma_x)
    beam = Beam(strip, npart)

    # the reference particle is a proton
    assert beam.ref["s"] == pytest.approx(ds)
    assert beam.ref["z"] == pytest.approx(ds)
    assert beam.ref["t"] == pytest.approx(ds / beta)
    assert beam.ref["gamma"] == pytest.approx(gamma)
    assert beam.ref["charge_qe"] == pytest.approx(1.0)
    assert beam.ref["mass_MeV"] == pytest.approx(m_p)
    np.testing.assert_allclose(beam.protons["qm"], 1.0e-6 / m_p, rtol=1.0e-6)

    # all ions lose the first electron, and all excited atoms the second one
    assert beam.counts["Hminus"] == 0.0
    assert beam.counts["H0"] + beam.counts["proton"] == pytest.approx(1.0, rel=1.0e-6)
    assert len(beam.protons["x"]) == round(beam.counts["proton"] * npart)

    # vertical momentum: integrate the field and the probability for the loss of an electron
    z = np.linspace(0.0, ds, 20001)
    b = profile(z, strong)
    kick = cumulative(b, z) * c * 1.0e-6 / beta_gamma
    first = z < laser_z
    depth = cumulative(detachment_rate(b), z)
    p1 = detachment_rate(b) * np.exp(-depth) * first
    py1 = kick / m_ion  # sign of the charge: the opposite one of a proton
    mean1 = integral(p1 * py1, z)
    std1 = np.sqrt(integral(p1 * (py1 - mean1) ** 2, z))
    assert integral(p1, z) == pytest.approx(1.0, abs=1.0e-3)
    z2, p2 = second_loss(*from_3p)
    protons = integral(p2, z2)
    expect_fraction(beam.counts["proton"], protons, npart)
    py2 = (np.interp(z2, z, kick) - kick[-1]) / m_p
    mean2 = integral(p2 * py2, z2) / protons
    std2 = np.sqrt(integral(p2 * (py2 - mean2) ** 2, z2) / protons)

    n = len(beam.protons["py"])
    std = np.hypot(std1, std2)
    py = beam.protons["py"]
    # both kicks have the same sign: the fields and the charges have opposite signs
    assert mean1 * mean2 > 0.0
    assert abs(np.mean(py)) == pytest.approx(
        abs(mean1 + mean2), abs=5.0 * std / np.sqrt(n), rel=2.0e-3
    )
    assert np.std(py) == pytest.approx(std, rel=5.0 / np.sqrt(2.0 * n) + 0.01)
    assert np.max(np.abs(beam.protons["px"])) < 1.0e-6
    assert np.all(beam.protons["pt"] == 0.0)


@pytest.mark.parametrize(
    "pulse,offset,curvature",
    [(1.0, 0.0, 0.0), (0.7, 0.0, 0.0), (1.3, 0.6, 0.0), (2.2, 0.8, 2.0)],
)
def test_excitation(pulse, offset, curvature):
    """Excitation to the third level

    @param pulse duration of the pulse, relative to the one that excites all atoms
    @param offset detuning by a change of the angle, relative to the width of the resonance
    @param curvature of the wavefront in 1/m
    """
    npart = 20_000
    sigma_x = 0.3e-3
    wavelength = 355e-9
    angle, a, duration = crossing(wavelength, 3, 1.0, sigma_x, 5.0e-3)
    power = (pulse * np.sqrt(np.pi) / 2.0 / a) ** 2
    k = 2.0 * np.pi / wavelength
    # rotates the laser by a small angle
    change = offset / (k * beta * np.sin(angle) * duration)

    kwargs = dict(laser_power=power, laser_curvature_x=curvature)
    strip = stripping(**kwargs)
    strip.laser_angle = np.degrees(angle + change)
    beam = Beam(strip, npart)

    chirp = k * (beta * np.sin(angle)) ** 2 * curvature * duration**2
    expected = bloch(pulse * np.sqrt(np.pi) / 2.0, -offset, -chirp)
    if pulse == 1.0:
        assert expected == pytest.approx(1.0, abs=1.0e-6)
    if curvature == 0.0 and offset == 0.0:
        assert expected == pytest.approx(np.sin(0.5 * np.pi * pulse) ** 2, abs=1.0e-6)

    # some atoms decay before the second magnet
    z, p = second_loss(*from_3p)
    expected *= integral(p, z)
    expect_fraction(beam.counts["proton"], expected, npart)


@pytest.mark.parametrize(
    "position,momentum,curvature,sigma_t",
    [
        # position of the atom
        ((0.1e-3, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
        ((0.0, 2.0e-3, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
        ((0.0, 0.0, 3.0e-3), (0.0, 0.0, 0.0), 0.0, 4.0e-3),
        # momentum of the atom
        ((0.0, 0.0, 0.0), (0.1e-3, 0.0, 0.0), 0.0, 0.0),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.04e-3), 0.0, 5.0e-3),
        ((0.0, 0.0, 0.0), (0.0, 0.01, 0.0), 0.0, 0.0),
        # all together
        ((0.2e-3, 1.5e-3, -2.0e-3), (0.3e-3, 0.0, 0.08e-3), 3.0, 4.0e-3),
        ((-0.2e-3, 1.5e-3, 2.0e-3), (-0.3e-3, 0.0, -0.12e-3), -3.0, 4.0e-3),
    ],
)
def test_crossing(position, momentum, curvature, sigma_t):
    """Excitation of atoms that do not move like the reference particle

    The reference is the phase of the light at the position of the atom, minus the one of the
    transition in the time of the atom.
    """
    npart = 20_000
    sigma_x, sigma_y = 0.3e-3, 2.0e-3
    wavelength = 355e-9
    angle, a, _ = crossing(wavelength, 3, 1.0, sigma_x, sigma_y)
    power = (0.9 * np.sqrt(np.pi) / 2.0 / a) ** 2
    x, y, t = position
    px, py, pt = momentum

    # start of the particles in front of the element, so that they cross the laser as intended
    pz = np.sqrt(1.0 - 2.0 * pt / beta + pt**2 - px**2 - py**2)
    strip = stripping(
        laser_power=power,
        laser_sigma_x=sigma_x,
        laser_sigma_y=sigma_y,
        laser_sigma_t=sigma_t,
        laser_curvature_x=curvature,
        laser_curvature_y=0.5 * curvature,
    )
    beam = Beam(
        strip,
        npart,
        x=x - laser_z * px / pz,
        y=y - laser_z * py / pz,
        t=t - laser_z * ((1.0 / beta - pt) / pz - 1.0 / beta),
        px=px,
        py=py,
        pt=pt,
    )

    # deflection in the first magnet
    z = np.linspace(0.0, laser_z, 10001)
    b = profile(z, strong)
    kick = -cumulative(b, z) * c * 1.0e-6 / beta_gamma / m_ion
    p1 = detachment_rate(b) * np.exp(-cumulative(detachment_rate(b), z))
    mean_kick = integral(p1 * kick, z)
    offset = cumulative(kick, z)
    mean_offset = integral(p1 * (offset + kick * (laser_z - z)), z)
    y += mean_offset
    py += mean_kick
    pz = np.sqrt(1.0 - 2.0 * pt / beta + pt**2 - px**2 - py**2)

    atom_gamma = gamma - pt * beta_gamma
    velocity = beta_gamma / atom_gamma * np.array([px, py, pz])
    k = 2.0 * np.pi / wavelength
    k0 = 2.0 * np.pi / transition(1, 3)
    direction = np.array([-np.sin(angle), 0.0, -np.cos(angle)])
    doppler = atom_gamma * (1.0 - velocity @ direction)
    dipole = 27.0 * np.sqrt(2.0) / 128.0
    field = np.sqrt(power / (np.pi * c * eps0 * sigma_x * sigma_y)) * doppler
    peak = dipole * field / atomic_field / atomic_time / (c * atom_gamma)

    def in_laser_frame(ct):
        """across, vertical and along the laser, at the time ct after the reference particle"""
        rx, ry, rz = [r0 + v * (ct - t) for r0, v in zip((x, y, 0.0), velocity)]
        return (
            rx * np.cos(angle) - rz * np.sin(angle),
            ry,
            -rx * np.sin(angle) - rz * np.cos(angle),
        )

    def rabi(ct):
        rx, ry, rz = in_laser_frame(ct)
        u = (rx / sigma_x) ** 2 + (ry / sigma_y) ** 2
        if sigma_t:
            u = u + ((rz - ct) / sigma_t) ** 2
        return peak * np.exp(-0.25 * u)

    def phase(ct):
        rx, ry, rz = in_laser_frame(ct)
        light = k * (rz - ct + 0.5 * curvature * (rx**2 + 0.5 * ry**2))
        return light + k0 * ct / atom_gamma

    # the crossing with the center of the laser
    center = t + x * np.cos(angle) / np.sin(angle) / beta
    expected = schroedinger(rabi, phase, center - 5.0e-3, center + 5.0e-3)
    assert 0.05 < expected < 0.98
    z, p = second_loss(*from_3p)
    # the spread of the vertical position of the atoms is not in the reference
    expect_fraction(
        beam.counts["proton"], expected * integral(p, z), npart, systematic=3.0e-3
    )
    # no horizontal deflection, besides a weak focusing at the edges of the magnets
    assert np.mean(beam.protons["px"]) == pytest.approx(px, abs=3.0e-6)


def test_dispersion():
    """Momenta px that compensate the Doppler shift of particles with another energy"""
    npart = 20_000
    rng = np.random.default_rng(seed=1)
    delta = rng.normal(0.0, 5.0e-4, npart)
    angle, a, _ = crossing(355e-9, 3, 1.0, 0.3e-3, 5.0e-3)
    power = (np.sqrt(np.pi) / 2.0 / a) ** 2
    strip = stripping(laser_power=power)
    slope = -(beta + np.cos(angle)) / np.sin(angle)

    efficiency = {}
    for name, dispersion in [("without", 0.0), ("with", slope)]:
        px = dispersion * delta
        beam = Beam(strip, npart, px=px, x=-laser_z * px, pt=-beta * delta)
        efficiency[name] = beam.counts["proton"]
    z, p = second_loss(*from_3p)
    assert efficiency["with"] == pytest.approx(integral(p, z), abs=0.01)
    assert efficiency["without"] < 0.6 * efficiency["with"]


def test_two_steps():
    """Excitation to the second level, and from there to the third one"""
    npart = 20_000
    sigma_x, sigma_y = 0.3e-3, 5.0e-3
    wavelengths = [355e-9, 1064e-9]
    levels = [2, 3]
    pulses = [0.8, 0.7]  # relative to the pulses that excite all atoms
    zs = [laser_z - 0.03, laser_z]
    powers, angles = [], []
    for wavelength, level, pulse in zip(wavelengths, levels, pulses):
        angle, a, _ = crossing(wavelength, level, 1.0, sigma_x, sigma_y, level - 1)
        angles.append(np.degrees(angle))
        powers.append((pulse * np.sqrt(np.pi) / 2.0 / a) ** 2)
    strip = stripping(
        laser_z=zs,
        laser_wavelength=wavelengths,
        laser_level=levels,
        laser_power=powers,
        laser_sigma_x=sigma_x,
        laser_sigma_y=sigma_y,
    )
    ref = RefPart()
    ref.set_species("Hminus").set_kin_energy_MeV(kin_energy)
    np.testing.assert_allclose(strip.angles(ref), angles, rtol=1.0e-4)
    beam = Beam(strip, npart)

    p1, p2 = [np.sin(0.5 * np.pi * pulse) ** 2 for pulse in pulses]
    decay = np.exp(-(zs[1] - zs[0]) / (beta_gamma * c * 1.5953e-9))
    states = (3, 16.137e-9, [0.27374, 0.45251, 0.27374], [9.277e-9, 22.11e-9, 9.277e-9])
    z, p = second_loss(*states)
    # the field is too weak for atoms in the second level
    expect_fraction(beam.counts["proton"], p1 * decay * p2 * integral(p, z), npart)


def test_counts():
    """Number of particles by charge state, and particles that leave the field map"""
    strip = stripping(laser_power=1.0e6)
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_species("Hminus").set_kin_energy_MeV(kin_energy)
    x = np.zeros(1000)
    x[::4] = 1.1 * half_width
    zeros = np.zeros_like(x)
    sim.beam.add_n_particles(
        x, zeros, zeros, zeros, zeros, zeros, ref.qm_ratio_SI, w=2.0 + zeros
    )
    sim.lattice.append(strip)
    sim.track_particles()
    counts = strip.counts()
    assert counts == strip.counts(only_local=True)
    assert sum(counts.values()) == pytest.approx(2.0 * 750)
    assert counts["proton"] == 2.0 * sim.beam.total_number_of_particles()
    assert counts["proton"] > 0.0
    strip.reset_counts()
    assert sum(strip.counts().values()) == 0.0

    # protons cannot be stripped
    with pytest.raises(RuntimeError, match="must be a negative hydrogen ion"):
        sim.track_particles()


@pytest.mark.parametrize("strang_split", [True, False])
def test_space_charge(strang_split):
    """The element is not sliced, and receives the space charge kick of its length once"""
    npart = 5000
    charge = 1.0e-10

    def track(element, space_charge="Ellipsoid3D"):
        """Slope of the horizontal momentum in the position, and number of particles"""
        sim = ImpactX()
        sim.particle_shape = 2
        sim.space_charge = space_charge
        sim.strang_split = strang_split
        sim.diagnostics = False
        sim.verbose = 0
        sim.init_grids()
        ref = sim.beam.ref
        ref.set_species("Hminus").set_kin_energy_MeV(kin_energy)
        x, y, t = np.random.default_rng(1).normal(scale=1.0e-3, size=(3, npart))
        zeros = np.zeros(npart)
        sim.beam.add_n_particles(
            x, y, t, zeros, zeros, zeros, ref.qm_ratio_SI, bunch_charge=charge
        )
        sim.lattice.append(element)
        sim.track_particles()
        assert ref.s == pytest.approx(ds)
        df = sim.beam.to_df(local=True)
        slope = np.polyfit(df["position_x"], df["momentum_x"], 1)[0]
        sim.finalize()
        return slope, len(df)

    strip = stripping(laser_power=1.0e6)
    defocusing, num_protons = track(strip)
    # all particles passed the element once
    assert sum(strip.counts().values()) == pytest.approx(charge / q_e, rel=1.0e-5)
    assert 0.5 * npart < num_protons < 0.95 * npart
    # without the focusing in the fringe fields of the magnets
    defocusing -= track(stripping(laser_power=1.0e6), space_charge=False)[0]

    # half of the kick is behind the magnets, which increase the size of the beam
    drift, num_ions = track(elements.ExactDrift(ds=ds))
    assert num_ions == npart
    assert defocusing / drift == pytest.approx(1.0, rel=0.1)


def test_reference():
    """The reference particle and the linear map"""
    strip = stripping()
    ref = RefPart()
    ref.set_species("Hminus").set_kin_energy_MeV(kin_energy)
    drift = elements.Drift(ds=ds)
    np.testing.assert_allclose(
        strip.transfer_map(ref).to_numpy(), drift.transfer_map(ref).to_numpy()
    )
    assert strip.angles(ref) == [pytest.approx(39.38, abs=0.01)]
    ref.set_kin_energy_MeV(982.0)
    # the angle in the experiment at SNS was about 37.5 degrees
    assert strip.angles(ref) == [pytest.approx(37.5, abs=0.05)]
    strip.laser_angle = 37.0
    assert strip.angles(ref) == [pytest.approx(37.0)]
    strip.laser_angle = None
    assert strip.laser_angle is None

    # no angle for a wavelength that is too long
    strip.laser_wavelength = 1064e-9
    with pytest.raises(RuntimeError, match="there is no angle"):
        strip.angles(ref)


def test_invalid():
    """Options that the element rejects"""
    with pytest.raises(ValueError, match="laser_level"):
        stripping(laser_level=1)
    with pytest.raises(ValueError, match="laser_level"):
        stripping(laser_level=5)
    with pytest.raises(ValueError, match="laser_sigma_x"):
        stripping(laser_sigma_x=0.0)
    with pytest.raises(ValueError, match="laser_power"):
        stripping(laser_power=-1.0)
    with pytest.raises(ValueError, match="laser_z"):
        stripping(laser_z=0.6)
    with pytest.raises(ValueError, match="one value per laser pulse"):
        stripping(laser_z=[0.2, 0.3], laser_level=[2, 3, 4])
    with pytest.raises(ValueError, match="higher laser_level"):
        stripping(laser_z=[0.2, 0.3], laser_level=3)
    with pytest.raises(ValueError, match="ordered by laser_z"):
        stripping(laser_z=[0.3, 0.2], laser_level=[2, 3])
    with pytest.raises(ValueError, match="mapsteps"):
        stripping(mapsteps=0)

    strip = stripping()
    strip.ds = -0.5
    with pytest.raises(ValueError, match="ds must not be negative"):
        Beam(strip, 1)
    strip.ds = 0.0
    with pytest.raises(RuntimeError, match="ds must be > 0"):
        Beam(strip, 1)
    strip.ds = ds
    with pytest.raises(RuntimeError, match="reverse"):
        strip.reverse()
    strip.nslice = 2
    with pytest.raises(ValueError, match="nslice"):
        Beam(strip, 1)
    strip.nslice = 1
    # a head-on collision with a laser that is always on would never end
    strip.laser_angle = 0.0
    with pytest.raises(RuntimeError, match="head-on"):
        Beam(strip, 1)


@pytest.mark.skipif(not Config.have_openpmd, reason="needs openPMD support")
def test_inputs_file(tmp_path):
    """The inputs file reads the magnets from an openPMD file"""
    pytest.importorskip("openpmd_api")
    from impactx import field_maps

    strip = stripping(laser_power=1.0e6, laser_sigma_t=5.0e-3, name="strip1")
    properties = strip.to_dict()
    path = tmp_path / "magnets.h5"
    fields = {name: properties[name] for name in ["ds", "xmin", "xmax", "ymin", "ymax"]}
    field_maps.write_openpmd(str(path), **fields, bx=strip.bx, bz=strip.bz)
    inputs = tmp_path / "input.in"
    inputs.write_text(
        f"""
lattice.elements = strip1
strip1.type = laser_stripping
strip1.openpmd_path = {path}
strip1.laser_z = {laser_z}
strip1.laser_wavelength = 355e-9
strip1.laser_level = 3
strip1.laser_power = 1.0e6
strip1.laser_sigma_x = 0.3e-3
strip1.laser_sigma_y = 5.0e-3
strip1.laser_sigma_t = 5.0e-3
"""
    )
    sim = ImpactX()
    sim.load_inputs_file(str(inputs))
    sim.init_lattice_elements_from_inputs()
    (element,) = sim.lattice
    expected = properties
    for name, value in element.to_dict().items():
        if value is None or isinstance(value, str):
            continue
        np.testing.assert_allclose(value, expected[name], atol=1.0e-12, rtol=1.0e-6)
