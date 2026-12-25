#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the element ElectronCloud: the motion of the electrons in the field
# of the beam in a pipe with conducting walls, the deflection of the beam, and the build-up of the
# cloud with secondary electrons.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest
from scipy.integrate import trapezoid

from impactx import Config, ImpactX, elements

c0 = 299792458.0  # m/s
r_e = 2.8179403205e-15  # classical radius of the electron, m
m_e = 0.51099895069  # MeV

single_precision = Config.precision == "SINGLE"

history_keys = {
    "t",
    "beam_line_density",
    "beam_mean_x",
    "beam_mean_y",
    "line_density",
    "mean_x",
    "mean_y",
    "center_density",
    "wall_electrons",
    "wall_energy",
}
electron_keys = ("x", "y", "ux", "uy", "uz", "w")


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


def add_beam(sim, x, y, t, num_particles):
    """Add macro-particles with the same weight to the beam"""
    x, y, t = np.broadcast_arrays(x, y, t)
    zero = np.zeros(x.size)
    sim.beam.add_n_particles(
        x.copy(),
        y.copy(),
        t.copy(),
        zero,
        zero,
        zero,
        sim.beam.ref.qm_ratio_SI,
        w=np.full(x.size, num_particles / x.size),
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


def round_beam(radius, half_length, num_pairs):
    """Beam with a uniform density in a circle and in time

    The particles are pairs at (x, y) and (-x, -y), and have a low discrepancy.
    """
    g = 1.32471795724474602596
    i = np.arange(1, num_pairs + 1)
    r = radius * np.sqrt((0.5 + i / g) % 1.0)
    angle = 2.0 * np.pi * ((0.5 + i / g**2) % 1.0)
    x, y = r * np.cos(angle), r * np.sin(angle)
    t = half_length * (2.0 * (i - 0.5) / num_pairs - 1.0)
    return np.r_[x, -x], np.r_[y, -y], np.r_[t, t]


def kick_strength(ref, density, length):
    """Deflection by electrons with a uniform density without a wall, per m of offset"""
    r_beam = r_e * m_e / ref.mass_MeV  # for one elementary charge
    return (
        2.0
        * np.pi
        * r_beam
        * ref.charge_qe
        * density
        * length
        / (ref.gamma * ref.beta**2)
    )


@pytest.mark.parametrize("charge_qe, mass_MeV", [(1.0, 938.27208943), (-2.0, 3000.0)])
@pytest.mark.parametrize(
    "shape, a, b",
    [
        ("elliptical", 0.1, 0.1),
        ("elliptical", 0.1, 0.06),
        ("elliptical", 0.05, 0.1),
        ("rectangular", 0.1, 0.1),
        ("rectangular", 0.1, 0.06),
    ],
)
def test_static_cloud(sim, shape, a, b, charge_qe, mass_MeV):
    """Deflection by electrons that fill the pipe, before they move"""
    ref = sim.beam.ref
    ref.set_charge_qe(charge_qe).set_mass_MeV(mass_MeV).set_kin_energy_MeV(1000.0)

    # a beam without a length: the electrons have no time to move
    rng = np.random.default_rng(1)
    npart = 500
    x, y = rng.uniform(-0.65, 0.65, (2, npart)) * np.array([[a], [b]])
    add_beam(sim, x, y, 0.3, 1.0e13)

    density, length = 2.0e12, 10.0
    el = elements.ElectronCloud(
        length=length,
        density=density,
        pipe_aperture_x=a,
        pipe_aperture_y=b,
        pipe_shape=shape,
        num_cells=128,
        num_steps=2,
        num_electrons=200000,
    )
    el.push(sim.beam)
    beam = get_beam(sim)

    # solution of the Poisson equation for a uniform density
    strength = 2.0 * kick_strength(ref, density, length)
    if shape == "elliptical":
        px = -strength * b**2 / (a**2 + b**2) * x
        py = -strength * a**2 / (a**2 + b**2) * y
    else:
        px, py = np.zeros((2, npart))
        for n in range(1, 200, 2):
            k = 0.5 * np.pi * n / a
            amplitude = strength * 2.0 / (a * k**2) * (-1) ** ((n - 1) // 2)
            px -= amplitude * np.sin(k * x) * (1.0 - np.cosh(k * y) / np.cosh(k * b))
            py -= amplitude * np.cos(k * x) * np.sinh(k * y) / np.cosh(k * b)

    assert np.abs(px).max() > 1.0e-6
    np.testing.assert_allclose(beam["px"], px, rtol=0, atol=1.0e-2 * np.abs(px).max())
    np.testing.assert_allclose(beam["py"], py, rtol=0, atol=1.0e-2 * np.abs(py).max())

    # nothing else changes
    eps = 1.0e-6 if single_precision else 1.0e-14
    np.testing.assert_allclose(beam["x"], x, rtol=eps)
    np.testing.assert_allclose(beam["y"], y, rtol=eps)
    np.testing.assert_allclose(beam["t"], 0.3, rtol=eps)
    assert np.all(beam["pt"] == 0.0)
    assert ref.x == ref.px == ref.y == ref.py == 0.0

    area = a * b * (np.pi if shape == "elliptical" else 4.0)
    history = el.history
    assert set(history) == history_keys
    assert all(values.shape == (3,) for values in history.values())
    np.testing.assert_allclose(history["line_density"], density * area, rtol=1.0e-5)
    np.testing.assert_allclose(history["beam_line_density"], 0.0)


@pytest.mark.parametrize("plane", ["x", "y"])
def test_rigid_oscillation(sim, plane):
    """Electrons inside of a round beam with an offset that oscillates

    The electrons are a harmonic oscillator, which is driven by the center of the beam. Image
    charges in the pipe reduce the force from an offset.
    """
    ref = sim.beam.ref
    a, pipe, cloud = 0.028, 0.06, 0.3 * 0.028  # radius in m
    half_length = 12.0  # m
    protons = 2.0e13
    wall = 1.0 - (a / pipe) ** 2

    line_density = protons / (2.0 * half_length * ref.beta)  # 1/m
    k = np.sqrt(2.0 * r_e * line_density) / a  # 1/m
    assert 9.0 < k * half_length / np.pi < 11.0  # number of oscillations

    def offset(t):
        return 1.0e-4 * np.sin(k * t + 0.3)

    x, y, t = round_beam(a, half_length, 200000)
    if plane == "x":
        x = x + offset(t)
    else:
        y = y + offset(t)
    add_beam(sim, x, y, t, protons)

    # few electrons, so that they do not change their frequency
    neutralization = 1.0e-3
    density = neutralization * line_density / (np.pi * a**2)
    length = 1.0e5
    num_steps = 600
    el = elements.ElectronCloud(
        length=length,
        density=density,
        pipe_aperture_x=pipe,
        pipe_aperture_y=pipe,
        cloud_size_x=cloud,
        cloud_size_y=cloud,
        num_steps=num_steps,
    )
    el.push(sim.beam)
    history = el.history

    # line densities and center of the beam
    grid = np.linspace(-half_length, half_length, num_steps + 1)
    np.testing.assert_allclose(history["t"], grid, atol=1.0e-3)
    np.testing.assert_allclose(history["beam_line_density"], line_density, rtol=2.0e-2)
    np.testing.assert_allclose(
        history["line_density"], density * np.pi * cloud**2, rtol=1.0e-5
    )
    other = "y" if plane == "x" else "x"
    # without the ends, which have only particles on one side
    np.testing.assert_allclose(
        history[f"beam_mean_{plane}"][1:-1], offset(grid[1:-1]), atol=1.0e-6
    )
    np.testing.assert_allclose(history[f"beam_mean_{other}"], 0.0, atol=1.0e-7)
    np.testing.assert_allclose(history[f"mean_{other}"], 0.0, atol=1.0e-5)

    # Center of the cloud: x'' = -k^2 (x - wall * offset), starting at rest
    s = grid + half_length
    phase = 0.3 - k * half_length
    x_e = (
        -0.5e-4 * wall * (k * s * np.cos(k * s + phase) - np.sin(k * s) * np.cos(phase))
    )
    assert np.abs(x_e).max() > 1.0e-3
    np.testing.assert_allclose(
        history[f"mean_{plane}"], x_e, atol=4.0e-2 * np.abs(x_e).max()
    )

    # Deflection of the beam, averaged over pairs that have no dipole moment.
    beam = get_beam(sim)
    kick = 0.5 * np.sum(beam[f"p{plane}"].reshape(2, -1), axis=0)
    time = beam["t"].reshape(2, -1)[0]
    strength = kick_strength(ref, density, length) * (cloud / a) ** 2
    center = np.interp(time, grid, history[f"mean_{plane}"])
    expected = -strength * (offset(time) - wall * center)
    # mean over the particles in time bins
    kick = kick.reshape(200, -1).mean(axis=1)
    expected = expected.reshape(200, -1).mean(axis=1)
    # the noise is from the particles in the small cloud
    difference = np.std(kick - expected) / np.std(expected)
    print(f"deflection of the beam: relative rms difference {difference:.1e}")
    assert difference < 4.0e-2
    response = np.polyfit(expected, kick, 1)[0]
    print(f"ratio to the expected deflection: {response:.4f}")
    np.testing.assert_allclose(response, 1.0, rtol=1.0e-2)


def test_electrons_hit_wall(sim):
    """A beam with a negative charge expels the electrons to the wall"""
    ref = sim.beam.ref
    ref.set_charge_qe(-1.0)
    a, pipe = 0.02, 0.05  # radius in m
    half_length = 1.5  # m
    protons = 1.0e11
    line_density = protons / (2.0 * half_length * ref.beta)  # 1/m
    add_beam(sim, *round_beam(a, half_length, 50000), protons)

    density = 1.0e9
    num_steps = 200
    el = elements.ElectronCloud(
        length=1.0,
        density=density,
        pipe_aperture_x=pipe,
        pipe_aperture_y=pipe,
        num_cells=256,
        num_steps=num_steps,
    )
    el.push(sim.beam)
    history = el.history

    # independent integration of the radius of the electrons
    r = pipe * np.sqrt((np.arange(20000) + 0.5) / 20000)
    v = np.zeros_like(r)
    substeps = 10
    dt = 2.0 * half_length / (num_steps * substeps)
    inside = np.ones(r.size, dtype=bool)
    remaining = [1.0]
    for i in range(num_steps * substeps):
        v += (
            (0.5 if i == 0 else 1.0)
            * dt
            * 2.0
            * r_e
            * line_density
            * (r / np.maximum(r, a) ** 2)
        )
        r += v * dt
        inside &= r < pipe
        if (i + 1) % substeps == 0:
            remaining.append(inside.mean())

    initial = density * np.pi * pipe**2
    assert 0.02 < remaining[-1] < 0.5
    difference = np.abs(history["line_density"] / initial - remaining).max()
    print(f"remaining electrons {remaining[-1]:.3f}, max. difference {difference:.4f}")
    assert difference < 1.0e-2


@pytest.mark.parametrize("shape", ["elliptical", "rectangular"])
def test_new_cloud_and_reverse(sim, shape):
    """Each passage starts with the same cloud, and a negative length reverses the deflection"""
    # few oscillations of the electrons, which amplify rounding errors
    x, y, t = round_beam(0.02, 3.0, 5000)
    add_beam(sim, x + 1.0e-3 * np.sin(t), y, t, 2.0e12)

    el = elements.ElectronCloud(
        length=5.0,
        density=1.0e12,
        pipe_aperture_x=0.06,
        pipe_aperture_y=0.05,
        pipe_shape=shape,
        num_steps=200,
        num_electrons=5000,
    )
    assert all(values.size == 0 for values in el.history.values())
    el.push(sim.beam)
    first = el.history
    once = get_beam(sim)
    assert np.abs(once["px"]).max() > 1.0e-6

    el.push(sim.beam)
    twice = get_beam(sim)
    for key, values in el.history.items():
        scale = np.abs(values).max()
        np.testing.assert_allclose(
            values, first[key], atol=(1e-3 if single_precision else 1e-9) * scale
        )
    for p in ("px", "py"):
        scale = np.abs(once[p]).max()
        atol = (1e-3 if single_precision else 1e-9) * scale
        np.testing.assert_allclose(twice[p], 2.0 * once[p], atol=atol)

    el.reverse()
    assert el.length == -5.0
    el.push(sim.beam)
    el.push(sim.beam)
    for p in ("px", "py"):
        scale = np.abs(once[p]).max()
        atol = (1e-3 if single_precision else 1e-9) * scale
        np.testing.assert_allclose(get_beam(sim)[p], 0.0, atol=atol)


def test_particles_outside(sim):
    """Particles outside of the pipe are not deflected and do not act on the electrons"""
    x, y, t = round_beam(0.02, 10.0, 5000)
    x[7], y[8] = 0.07, -0.08
    add_beam(sim, x, y, t, 1.0e13)
    el = elements.ElectronCloud(
        length=5.0,
        density=1.0e12,
        pipe_aperture_x=0.06,
        pipe_aperture_y=0.05,
        num_steps=100,
        num_electrons=2000,
    )
    el.push(sim.beam)
    beam = get_beam(sim)
    assert np.all(beam["px"][7:9] == 0.0)
    assert np.all(beam["py"][7:9] == 0.0)
    assert np.count_nonzero(beam["px"]) == x.size - 2

    history = el.history
    step = history["t"][1] - history["t"][0]
    particles = trapezoid(history["beam_line_density"], dx=step * sim.beam.ref.beta)
    np.testing.assert_allclose(particles, 1.0e13 * (1.0 - 2.0 / x.size), rtol=1e-5)


def test_no_beam_and_no_electrons(sim):
    """A beam without particles, and a cloud without electrons"""
    el = elements.ElectronCloud(
        length=5.0,
        density=0.0,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        num_steps=10,
        num_electrons=100,
    )
    el.push(sim.beam)
    assert all(values.size == 0 for values in el.history.values())

    x, y, t = round_beam(0.02, 10.0, 100)
    add_beam(sim, x, y, t, 1.0e13)
    el.push(sim.beam)
    beam = get_beam(sim)
    assert np.all(beam["px"] == 0.0) and np.all(beam["py"] == 0.0)
    assert np.all(el.history["line_density"] == 0.0)
    assert el.history["beam_line_density"].min() > 0.0


# Parameters of M. A. Furman and M. T. F. Pivi, PRSTAB 5, 124404 (2002), Table I, for copper and
# stainless steel, and of M. T. F. Pivi and M. A. Furman, PRSTAB 6, 034201 (2003), Table II, for
# titanium nitride: backscattered, rediffused, and true secondary electrons
yield_parameters = {
    "copper": [(0.02, 0.496, 60.86, 1.0), (0.2, 0.041, 0.104), (1.8848, 276.8, 1.54)],
    "stainless_steel": [
        (0.07, 0.5, 100.0, 0.9),
        (0.74, 40.0, 1.0),
        (1.22, 310.0, 1.813),
    ],
    "titanium_nitride": [(0.02, 0.5, 60.0, 1.0), (0.19, 0.04, 0.1), (1.8, 246.0, 1.54)],
}


def expected_yields(wall, energy, angle=0.0):
    """Yields of backscattered, rediffused, and true secondary electrons for an energy in eV"""
    (low, peak, W, p), (rediffused, E_r, r), (true, E_ts, s) = yield_parameters[wall]
    cos = np.cos(angle)
    factor = 1.0 + 0.26 * (1.0 - cos**2)
    x = energy / (E_ts * (1.0 + 0.7 * (1.0 - cos)))
    return (
        factor * (low + (peak - low) * np.exp(-((energy / W) ** p) / p)),
        factor * rediffused * (1.0 - np.exp(-((energy / E_r) ** r))),
        true * (1.0 + 0.66 * (1.0 - cos**0.8)) * s * x / (s - 1.0 + x**s),
    )


@pytest.mark.parametrize("wall", yield_parameters)
def test_secondary_yield(wall):
    """The number of secondary electrons follows the published equations"""
    pipe = dict(length=1.0, density=0.0, pipe_aperture_x=0.05, pipe_aperture_y=0.05)
    el = elements.ElectronCloud(**pipe, wall=wall)
    energy = np.geomspace(0.1, 5000.0, 2000)
    rtol = 1.0e-5 if single_precision else 1.0e-12
    for angle in (0.0, 0.7, -1.4):
        expected = sum(expected_yields(wall, energy, angle))
        np.testing.assert_allclose(
            el.secondary_yield(energy, angle), expected, rtol=rtol
        )

    # the yield for normal incidence can be scaled to a measured one
    zero = el.secondary_yield(0.0)
    for peak_yield in (1.3, 2.5):
        el.peak_yield = peak_yield
        np.testing.assert_allclose(
            el.secondary_yield(energy).max(), peak_yield, rtol=1.0e-4
        )
        # the yield of electrons without energy is from backscattering
        np.testing.assert_allclose(el.secondary_yield(0.0), zero, rtol=rtol)

    el.peak_yield, el.wall = None, "absorbing"
    assert np.all(el.secondary_yield(energy) == 0.0)


def weak_beam(sim):
    """A beam that is too weak to move the electrons"""
    add_beam(sim, *round_beam(0.01, 0.1, 50), 1.0)


@pytest.mark.parametrize("wall", yield_parameters)
@pytest.mark.parametrize("shape", ["elliptical", "rectangular"])
def test_secondary_electrons(sim, wall, shape):
    """Number, energy, and direction of the electrons from a wall"""
    weak_beam(sim)
    a, b = 0.06, 0.04
    circumference = 1.0e-4  # m, a short time
    num = 200000
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=a,
        pipe_aperture_y=b,
        pipe_shape=shape,
        num_cells=16,
        num_steps=1,
        num_electrons=num,
        circumference=circumference,
        wall=wall,
    )

    # electrons next to the wall, which hit it with the same energy and angle
    energy, angle = 200.0, 0.8  # eV, rad
    rng = np.random.default_rng(1)
    phi = rng.uniform(0.0, 2.0 * np.pi, num)
    if shape == "elliptical":
        x, y = a * np.cos(phi), b * np.sin(phi)
        nx, ny = np.cos(phi) / a, np.sin(phi) / b
    else:
        x, y = np.full(num, a), 0.9 * b * np.cos(phi)
        nx, ny = np.ones(num), np.zeros(num)
    nx, ny = nx / np.hypot(nx, ny), ny / np.hypot(nx, ny)
    speed = np.sqrt(2.0 * energy / (1.0e6 * m_e))
    start = 1.0 - (1.0e-6 if single_precision else 1.0e-9)
    el.electrons = dict(
        x=start * x,
        y=start * y,
        ux=speed * np.cos(angle) * nx,
        uy=speed * np.cos(angle) * ny,
        uz=np.full(num, speed * np.sin(angle)),
        w=np.full(num, 1.0 / num),
    )
    el.push(sim.beam)

    electrons, history = el.electrons, el.history
    w = electrons["w"]
    # a sum of 100000 numbers per thread has rounding errors of 1e-3 in single precision
    rtol = 3.0e-3 if single_precision else 1.0e-4
    backscattered, rediffused, true = expected_yields(wall, energy, angle)
    np.testing.assert_allclose(w.sum(), backscattered + rediffused + true, rtol=rtol)
    np.testing.assert_allclose(history["wall_electrons"], [0.0, 1.0], atol=rtol)
    np.testing.assert_allclose(history["line_density"], [1.0, w.sum()], rtol=rtol)

    # the energy is either in the wall or in the new electrons
    u = np.array([electrons[key] for key in ("ux", "uy", "uz")])
    emitted = 0.5e6 * m_e * np.sum(u**2, axis=0)
    in_wall = history["wall_energy"].sum() / 1.602176634e-19
    np.testing.assert_allclose(in_wall + np.sum(w * emitted), energy, rtol=rtol)
    assert emitted.max() < energy * (1.0 + 1.0e-5)

    # Elastic peak with half of a normal distribution. Below it, there are the rediffused electrons
    # with an energy spectrum that is a power law, and few true secondary electrons.
    sigma, power = {"stainless_steel": (1.9, 0.4)}.get(wall, (2.0, 0.5))
    elastic = np.sum(w[emitted > energy - 5.0 * sigma])
    background = rediffused * (1.0 - (1.0 - 5.0 * sigma / energy) ** (power + 1.0))
    print(
        "elastic peak: ratio to the expected yield",
        elastic / (backscattered + background),
    )
    np.testing.assert_allclose(elastic, backscattered + background, rtol=3.0e-2)

    # cosine law
    if shape == "elliptical":
        nx, ny = electrons["x"] / a**2, electrons["y"] / b**2
        nx, ny = nx / np.hypot(nx, ny), ny / np.hypot(nx, ny)
    else:
        nx, ny = 1.0, 0.0
    cos = -(u[0] * nx + u[1] * ny) / np.sqrt(np.sum(u**2, axis=0))
    assert cos.min() > -1.0e-3
    np.testing.assert_allclose(cos.mean(), 2.0 / 3.0, atol=3.0e-3)
    np.testing.assert_allclose((cos**2).mean(), 0.5, atol=3.0e-3)
    along = np.sign(ny * u[0] - nx * u[1])
    np.testing.assert_allclose([along.mean(), np.sign(u[2]).mean()], 0.0, atol=1.5e-2)


@pytest.mark.parametrize("num_steps", [3, 40])
@pytest.mark.parametrize(
    "field", [(0.0, 0.0, 2.0e-3), (0.0, 0.5, 0.0), (3.0e-3, -2.0e-3, 4.0e-3)]
)
def test_magnetic_field(sim, field, num_steps):
    """Electrons move on a helix, for any number of gyrations in a time step"""
    weak_beam(sim)
    turns, circumference = 2, 1.0
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        num_cells=16,
        num_steps=num_steps,
        circumference=circumference,
        magnetic_field=field,
    )
    rng = np.random.default_rng(2)
    start = rng.uniform(-0.01, 0.01, (3, 20))
    u = rng.normal(size=(3, 20)) * 2.0e-3
    zero = np.zeros(20)
    el.electrons = dict(
        x=start[0], y=start[1], ux=u[0], uy=u[1], uz=u[2], w=zero + 1.0e-6
    )
    for _ in range(turns):
        el.push(sim.beam)

    # rotation around the field, which has the direction of the gyration of a negative charge
    strength = np.linalg.norm(field)
    axis = (np.array(field) / strength)[:, None]
    omega = strength * c0 / (1.0e6 * m_e)  # 1/m
    time = turns * circumference / sim.beam.ref.beta  # c t in m
    parallel = axis * np.sum(axis * u, axis=0)
    perpendicular = u - parallel
    across = np.cross(axis, u, axis=0)
    angle = omega * time
    final_u = parallel + perpendicular * np.cos(angle) + across * np.sin(angle)
    final = (
        start
        + parallel * time
        + (perpendicular * np.sin(angle) + across * (1.0 - np.cos(angle))) / omega
    )
    electrons = el.electrons
    atol = 2.0e-2 if single_precision else 1.0e-8
    for key, expected, scale in (
        ("x", final[0], 1.0e-2),
        ("y", final[1], 1.0e-2),
        ("ux", final_u[0], 2.0e-3),
        ("uy", final_u[1], 2.0e-3),
        ("uz", final_u[2], 2.0e-3),
    ):
        np.testing.assert_allclose(electrons[key], expected, atol=atol * scale)


@pytest.mark.parametrize("num_steps", [100, 1000])
def test_drift_in_solenoid(sim, num_steps):
    """The field of the beam and a solenoid: the electrons drift around the center of the beam"""
    circumference, beam_radius, pipe = 2.0, 0.03, 0.06
    ref = sim.beam.ref
    period = circumference / ref.beta
    protons = 2.0e12
    add_beam(sim, *round_beam(beam_radius, 0.5 * period, 50000), protons)
    B = 0.5  # T, 7 gyrations in 10 steps for 1000 steps
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=pipe,
        pipe_aperture_y=pipe,
        num_cells=64,
        num_steps=num_steps,
        circumference=circumference,
        magnetic_field=[0.0, 0.0, B],
    )
    r = np.array([0.01, 0.015, 0.02, 0.025])
    zero = np.zeros(r.size)
    el.electrons = dict(x=r, y=zero, ux=zero, uy=zero, uz=zero, w=zero + 1.0e-3)
    el.push(sim.beam)
    electrons = el.electrons

    # x'' = -k x with a gyration: the slow one of the two frequencies is the drift
    omega = B * c0 / (1.0e6 * m_e)
    k = 2.0 * r_e * protons / circumference / beam_radius**2
    slow = 0.5 * omega * (1.0 - np.sqrt(1.0 + 4.0 * k / omega**2))
    np.testing.assert_allclose(
        np.arctan2(electrons["y"], electrons["x"]), slow * period, rtol=1.5e-2
    )
    radius = np.hypot(electrons["x"], electrons["y"])
    np.testing.assert_allclose(radius, r, rtol=2.0e-3)


def test_electrons_stay(sim):
    """With a circumference, the electrons stay in the pipe from one passage to the next one"""
    x, y, t = round_beam(0.02, 3.0, 5000)
    add_beam(sim, x + 1.0e-3 * np.sin(t), y, t, 2.0e12)
    common = dict(
        length=5.0,
        density=1.0e12,
        pipe_aperture_x=0.06,
        pipe_aperture_y=0.05,
        num_electrons=2000,
    )
    el = elements.ElectronCloud(**common, circumference=10.0, num_steps=200)
    assert el.electrons is None
    el.push(sim.beam)
    first, electrons = el.history, el.electrons
    assert first["t"][0] == pytest.approx(-0.5 * 10.0 / sim.beam.ref.beta, rel=1.0e-5)
    assert first["t"][-1] == pytest.approx(0.5 * 10.0 / sim.beam.ref.beta, rel=1.0e-5)
    np.testing.assert_allclose(
        electrons["w"].sum(), first["line_density"][-1], rtol=1.0e-5
    )
    el.push(sim.beam)
    second = el.history
    for key in ("line_density", "mean_x", "mean_y", "center_density"):
        scale = np.abs(first[key]).max()
        np.testing.assert_allclose(second[key][0], first[key][-1], atol=1e-5 * scale)
    assert second["line_density"][-1] < first["line_density"][-1]

    # start with electrons from a file, or with a new cloud
    other = elements.ElectronCloud(**common, circumference=10.0, num_steps=200)
    for start, expected in ((electrons, second), (None, first)):
        other.electrons = start
        other.push(sim.beam)
        for key, values in other.history.items():
            # the offset of the beam is 1 mm in x and zero, up to rounding errors, in y
            scale = 1.0e-3 if "mean" in key else np.abs(expected[key]).max()
            atol = (1.0e-2 if single_precision else 1.0e-9) * scale
            np.testing.assert_allclose(values, expected[key], atol=atol)

    # particles in the next turn act at the same time in this one
    period = 10.0 / sim.beam.ref.beta
    sim.beam.clear_particles()
    add_beam(sim, x + 1.0e-3 * np.sin(t), y, t + 3.0 * period, 2.0e12)
    other.electrons = None
    other.push(sim.beam)
    for key in ("beam_line_density", "line_density"):
        scale = np.abs(first[key]).max()
        np.testing.assert_allclose(
            other.history[key],
            first[key],
            atol=(2e-2 if single_precision else 1e-6) * scale,
        )

    for key, value in [
        ("circumference", 10.0),
        ("wall", "copper"),
        ("wall_source", 1.0e-6),
        ("gas_source", 1.0e-6),
    ]:
        with pytest.raises(RuntimeError, match="cannot be reversed"):
            elements.ElectronCloud(**common, **{key: value}).reverse()


@pytest.mark.parametrize("shape", ["elliptical", "rectangular"])
def test_sources(sim, shape):
    """Electrons from lost beam particles at the wall, and from the residual gas in the beam"""
    a, b = 0.06, 0.04
    protons, beam_radius = 1.0e8, 0.01  # weak: the electrons do not move far
    x, y, t = round_beam(beam_radius, 0.02, 5000)
    add_beam(sim, x + 0.02, y, t, protons)
    common = dict(
        length=1.0,
        density=0.0,
        pipe_aperture_x=a,
        pipe_aperture_y=b,
        pipe_shape=shape,
        num_cells=64,
        num_steps=100,
        num_electrons=100000,
        circumference=0.05,
    )
    rtol = 1.0e-4 if single_precision else 1.0e-9

    el = elements.ElectronCloud(**common, gas_source=3.0e-5)
    el.push(sim.beam)
    electrons = el.electrons
    np.testing.assert_allclose(electrons["w"].sum(), 3.0e-5 * protons, rtol=rtol)
    # in the beam, up to the size of a cell
    r = np.hypot(electrons["x"] - 0.02, electrons["y"])
    assert r.max() < beam_radius + 3.0e-3
    np.testing.assert_allclose(electrons["x"].mean(), 0.02, atol=1.0e-4)
    np.testing.assert_allclose(np.sqrt((r**2).mean()), beam_radius / 2**0.5, rtol=2e-2)
    # these electrons are at rest, except for the weak field
    assert np.hypot(electrons["ux"], electrons["uy"]).max() < 1.0e-4

    el = elements.ElectronCloud(**common, wall_source=2.0e-5)
    el.push(sim.beam)
    electrons = el.electrons
    # close to the corners of a rectangle, some electrons hit the other side
    lost = el.history["wall_electrons"].sum()
    assert lost < (1.0e-9 if shape == "elliptical" else 1.0e-2) * 2.0e-5 * protons
    np.testing.assert_allclose(electrons["w"].sum() + lost, 2.0e-5 * protons, rtol=rtol)
    x, y = np.abs(electrons["x"]), np.abs(electrons["y"])
    if shape == "elliptical":
        assert np.hypot(x / a, y / b).min() > 0.98
        s = np.linspace(0.0, 0.5 * np.pi, 10001)
        length = np.hypot(a * np.sin(s), b * np.cos(s))
        expected = trapezoid(a * np.cos(s) * length, s) / trapezoid(length, s)
    else:
        assert np.maximum(x / a, y / b).min() > 0.98
        expected = (0.5 * a * a + a * b) / (a + b)
    # uniform density along the wall
    np.testing.assert_allclose(x.mean(), expected, rtol=5.0e-3)
    # energy spectrum of electrons from lost particles
    u = np.array([electrons[key] for key in ("ux", "uy", "uz")])
    energy = 0.5e6 * m_e * np.sum(u**2, axis=0)
    np.testing.assert_allclose(energy.mean(), 3.75, rtol=2.0e-2)


def test_beam_at_the_end_of_a_turn(sim):
    """The first and the last point in time are the same in a ring"""
    circumference, num_steps, protons = 1.0, 10, 1.0e8
    period = circumference / sim.beam.ref.beta
    x, y, _ = round_beam(0.005, 1.0, 5000)
    # only in the last time step
    add_beam(sim, x + 0.02, y, (0.5 - 0.2 / num_steps) * period, protons)
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        num_steps=num_steps,
        num_electrons=20000,
        circumference=circumference,
        gas_source=1.0e-5,
    )
    el.push(sim.beam)
    line_density = el.history["beam_line_density"]
    np.testing.assert_allclose(line_density[0], line_density[-1], rtol=1.0e-6)
    charge = trapezoid(line_density, dx=circumference / num_steps)
    np.testing.assert_allclose(charge, protons, rtol=1.0e-5)

    electrons = el.electrons
    np.testing.assert_allclose(electrons["w"].sum(), 1.0e-5 * protons, rtol=1.0e-4)
    np.testing.assert_allclose(electrons["x"].mean(), 0.02, atol=5.0e-4)
    np.testing.assert_allclose(electrons["y"].mean(), 0.0, atol=5.0e-4)


def test_number_of_macro_electrons(sim):
    """The number of macro-electrons is limited, without a change of the number of electrons"""
    protons, turns, num_electrons = 1.0e8, 10, 1000
    add_beam(sim, *round_beam(0.01, 0.02, 5000), protons)
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        num_steps=20,
        num_electrons=num_electrons,
        circumference=0.05,
        gas_source=3.0e-5,
    )
    for turn in range(turns):
        el.push(sim.beam)
        w = el.electrons["w"]
        # every turn has at least num_electrons new macro-electrons
        assert 0.5 * num_electrons < w.size <= 2 * num_electrons
        np.testing.assert_allclose(
            w.sum(),
            (turn + 1) * 3.0e-5 * protons,
            rtol=1.0e-4 if single_precision else 1.0e-9,
        )
    assert w.max() < 10.0 * w.mean()


def test_beam_smoothing(sim):
    """The electrons get the average of the beam over a time, with the same charge"""
    circumference, num_steps = 20.0, 400
    beta = sim.beam.ref.beta
    period = circumference / beta
    protons = 1.0e10
    rms = 0.5  # m

    # a short bunch in the center becomes an exponential function on both sides
    x, y, t = round_beam(0.02, 1.0e-3, 5000)
    add_beam(sim, x + 5.0e-3, y, t, protons)
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        num_steps=num_steps,
        circumference=circumference,
        beam_smoothing=rms,
    )
    el.push(sim.beam)
    history = el.history
    t, line_density = history["t"], history["beam_line_density"]
    charge = trapezoid(line_density, t) * beta
    np.testing.assert_allclose(charge, protons, rtol=1.0e-5)
    variance = trapezoid(line_density * t**2, t) * beta / protons
    np.testing.assert_allclose(np.sqrt(variance), rms, rtol=5.0e-3)
    tau = rms / 2**0.5
    expected = protons / beta * np.exp(-np.abs(t) / tau) / (2.0 * tau)
    np.testing.assert_allclose(line_density, expected, atol=2.0e-2 * expected.max())
    near = np.abs(t) < 5.0 * rms
    np.testing.assert_allclose(history["beam_mean_x"][near], 5.0e-3, rtol=1.0e-3)

    # a coasting beam stays the same, also at the start and at the end of a turn
    sim.beam.clear_particles()
    npart = 100 * num_steps
    t = period * ((np.arange(npart) + 0.5) / npart - 0.5)
    add_beam(sim, 0.0, 0.0, t, protons)
    el.push(sim.beam)
    np.testing.assert_allclose(
        el.history["beam_line_density"], protons / circumference, rtol=1.0e-4
    )


def test_build_up(sim):
    """Build-up of the electrons in a long bunch, which reaches a balance after a few turns

    The reference values are from an independent program without a mesh and without noise in the
    beam, for the same time steps. It calculates the radial electric field from the charge inside
    of the radius of each electron (Gauss's law).
    """
    # Parameters of M. T. F. Pivi and M. A. Furman, PRSTAB 6, 034201 (2003) for the Spallation
    # Neutron Source. They get about 100 nC/m for all electrons and more than 10 nC/m in the beam.
    ref = sim.beam.ref.set_kin_energy_MeV(1900.0 - 938.27208943)
    circumference, protons, beam_radius, pipe = 248.0, 20.5e13, 0.028, 0.1
    npart = 1000000
    rng = np.random.default_rng(3)
    r = beam_radius * np.sqrt(rng.random(npart))
    phi = 2.0 * np.pi * rng.random(npart)
    half_length = 0.5 * 700.0 / 945.0 * circumference / ref.beta
    u = np.linspace(-1.0, 1.0, 10001)  # parabolic line density
    t = half_length * np.interp(rng.random(npart), 0.25 * (2 + 3 * u - u**3), u)
    add_beam(sim, r * np.cos(phi), r * np.sin(phi), t, protons)

    num_electrons = 4000
    el = elements.ElectronCloud(
        length=1.0,
        density=0.0,
        pipe_aperture_x=pipe,
        pipe_aperture_y=pipe,
        num_steps=4000,
        num_electrons=num_electrons,
        circumference=circumference,
        wall="titanium_nitride",
        # 100 electrons for each lost proton
        wall_source=1.1e-6 * 100 / circumference,
        # without this, the noise of the beam doubles the number of electrons
        beam_smoothing=1.5,
    )
    to_nC = 1.602176634e-10
    for _ in range(3):
        el.push(sim.beam)
        assert 0 < el.electrons["w"].size <= 2 * num_electrons + 2
    history = el.history
    total = to_nC * history["line_density"]
    in_beam = to_nC * history["center_density"] * np.pi * beam_radius**2
    middle = np.abs(history["t"]) < 100.0e-9 * c0
    values = [total.max(), in_beam.max(), total[-1], in_beam[middle].mean()]
    print("maximum, in the beam, end, middle of the bunch (nC/m):", values)
    np.testing.assert_allclose(values[:3], [141.0, 13.5, 2.26], rtol=0.2)
    # the average over the time brings some electrons earlier into the head of the bunch
    np.testing.assert_allclose(values[3], 0.73, rtol=0.3)


def test_cloud_must_fit(sim):
    """The cloud cannot be larger than the pipe"""
    add_beam(sim, *round_beam(0.02, 10.0, 100), 1.0e13)
    el = elements.ElectronCloud(
        length=5.0,
        density=1.0e12,
        pipe_aperture_x=0.05,
        pipe_aperture_y=0.05,
        cloud_size_x=0.06,
    )
    with pytest.raises(RuntimeError, match="inside of the beam pipe"):
        el.push(sim.beam)
    el.cloud_size_x = None
    el.num_steps = 10
    el.push(sim.beam)


def test_invalid_arguments():
    """Constructor and properties reject values without a meaning"""
    valid = dict(length=1.0, density=1.0e12, pipe_aperture_x=0.05, pipe_aperture_y=0.04)
    el = elements.ElectronCloud(**valid)
    for key, value in [
        ("density", -1.0),
        ("density", float("nan")),
        ("pipe_aperture_x", 0.0),
        ("pipe_aperture_y", -0.1),
        ("pipe_shape", "none"),
        ("cloud_size_x", 0.0),
        ("cloud_size_y", -0.01),
        ("num_cells", 6),
        ("num_cells", 65),
        ("num_steps", 0),
        ("num_electrons", 0),
        ("num_electrons", 101),
        ("circumference", 0.0),
        ("circumference", -248.0),
        ("peak_yield", 0.1),
        ("wall_source", -1.0e-6),
        ("gas_source", float("nan")),
        ("magnetic_field", [0.0, float("inf"), 0.0]),
        ("beam_smoothing", -1.0),
    ]:
        if key == "peak_yield":  # smaller than the yield from the other processes
            valid["wall"] = el.wall = "copper"
        with pytest.raises(ValueError, match="ElectronCloud"):
            elements.ElectronCloud(**{**valid, key: value})
        with pytest.raises(ValueError, match="ElectronCloud"):
            setattr(el, key, value)
    for wall in ("none", "gold"):
        with pytest.raises(RuntimeError):
            elements.ElectronCloud(**{**valid, "wall": wall})
    expected = elements.ElectronCloud(**valid).to_dict()
    assert el.to_dict() == expected

    electrons = {key: [0.0, 0.0] for key in electron_keys}
    with pytest.raises(ValueError, match="same length"):
        el.electrons = {**electrons, "w": [1.0]}
    with pytest.raises(KeyError, match="need the keys"):
        el.electrons = {"x": [0.0]}
    assert el.electrons is None


def test_inputs_file(tmp_path):
    """An electron cloud can be defined in an inputs file"""
    inputs = tmp_path / "input_cloud"
    inputs.write_text(
        """
lattice.elements = cloud small
cloud.type = electron_cloud
cloud.length = 248.0
cloud.density = 1.0e12
cloud.pipe_aperture_x = 0.11
cloud.pipe_aperture_y = 0.10
small.type = electron_cloud
small.length = 1.0
small.density = 2.0e12
small.pipe_shape = rectangular
small.pipe_aperture_x = 0.06
small.pipe_aperture_y = 0.05
small.cloud_size_x = 0.04
small.cloud_size_y = 0.03
small.num_cells = 32
small.num_steps = 500
small.num_electrons = 4000
small.circumference = 248.0
small.wall = copper
small.peak_yield = 1.9
small.wall_source = 1.0e-6
small.gas_source = 2.0e-8
small.magnetic_field = 0.0 0.1 0.002
small.beam_smoothing = 3.0
"""
    )
    sim = ImpactX()
    sim.load_inputs_file(str(inputs))
    sim.init_lattice_elements_from_inputs()
    cloud, small = sim.lattice

    pipe = dict(pipe_aperture_x=0.11, pipe_aperture_y=0.10)
    expected = elements.ElectronCloud(name="cloud", length=248.0, density=1e12, **pipe)
    assert cloud.to_dict() == expected.to_dict()
    expected = elements.ElectronCloud(
        name="small",
        length=1.0,
        density=2.0e12,
        pipe_aperture_x=0.06,
        pipe_aperture_y=0.05,
        pipe_shape="rectangular",
        cloud_size_x=0.04,
        cloud_size_y=0.03,
        num_cells=32,
        num_steps=500,
        num_electrons=4000,
        circumference=248.0,
        wall="copper",
        peak_yield=1.9,
        wall_source=1.0e-6,
        gas_source=2.0e-8,
        magnetic_field=[0.0, 0.1, 0.002],
        beam_smoothing=3.0,
    )
    assert small.to_dict() == expected.to_dict()
    sim.finalize()
