#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the element ElectronCloud: the motion of the electrons in the field
# of the beam in a pipe with conducting walls, and the deflection of the beam.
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
}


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
    # mean over the particles in time bins, which are short compared to an oscillation
    kick = kick.reshape(200, -1).mean(axis=1)
    time = beam["t"].reshape(2, -1)[0].reshape(200, -1).mean(axis=1)
    strength = kick_strength(ref, density, length) * (cloud / a) ** 2
    center = np.interp(time, grid, history[f"mean_{plane}"])
    expected = -strength * (offset(time) - wall * center)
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
        num_cells=256,  # the field is not accurate in the last cells before the wall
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
    ]:
        with pytest.raises(ValueError, match="ElectronCloud"):
            elements.ElectronCloud(**{**valid, key: value})
        with pytest.raises(ValueError, match="ElectronCloud"):
            setattr(el, key, value)
    expected = elements.ElectronCloud(**valid).to_dict()
    assert el.to_dict() == expected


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
    )
    assert small.to_dict() == expected.to_dict()
    sim.finalize()
