#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from impactx import Config, ImpactX, distribution, elements

pytestmark = pytest.mark.skipif(not Config.have_fft, reason="needs FFT support")

c0 = 299792458.0
eps0 = 8.8541878128e-12
e_SI = 1.602176634e-19

protons = 2.0e13
length = 60.0  # full length of the beam in c*t, m
ds = 1.0e-9  # of the drift with the space charge kick, m

mesh = {"2D": (64, 64, 1), "2p5D": (64, 64, 1), "Sliced2D": (64, 64, 32)}


def round_beam(center, radius, npart=50_000):
    """Low-discrepancy points: uniform in a circle, with a line density 1 + cos(2 pi t / length)"""
    n = np.arange(npart) + 0.5
    u = [(n * 1.2207440846057596**-k) % 1.0 for k in range(1, 4)]
    z = center + radius * np.sqrt(u[0]) * np.exp(2j * np.pi * u[1])
    s = np.linspace(-1.0, 1.0, 1001)
    t = 0.5 * length * np.interp(u[2], 0.5 * (s + np.sin(np.pi * s) / np.pi + 1.0), s)
    return z.real, z.imag, t


def configure(space_charge, pipe=None, **options):
    """A simulation with a space charge model, before init_grids()

    @param pipe shape, horizontal and vertical half aperture of the beam pipe in m
    """
    n_cell = mesh.get(space_charge, (32, 32, 32))
    sim = ImpactX()
    sim.particle_shape = 2
    sim.space_charge = space_charge
    sim.poisson_solver = "fft"
    sim.n_cell = list(n_cell)
    sim.blocking_factor_x = [8]
    sim.blocking_factor_y = [8]
    sim.blocking_factor_z = [8 if n_cell[2] > 1 else 1]
    sim.prob_relative = [1.1]
    # options can persist for the next simulation of the same process
    sim.space_charge_pipe_shape = "none"
    if pipe is not None:
        sim.space_charge_pipe_shape = pipe[0]
        sim.space_charge_pipe_aperture_x = pipe[1]
        sim.space_charge_pipe_aperture_y = pipe[2]
    sim.diagnostics = False
    sim.slice_step_diagnostics = False
    sim.verbose = 0
    for key, value in options.items():
        setattr(sim, key, value)
    return sim


def kick(beam, space_charge, pipe=None, **options):
    """Space charge kick per length of protons

    @return complex positions x + iy, arrival times, and complex kicks px + i py, and pt.
            The kicks are relative to the force at a distance of 1 m to a line charge with the mean
            line density of the beam.
    """
    sim = configure(space_charge, pipe, **options)
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(800.0)
    x, y, t = beam
    zero = np.zeros_like(x)
    w = np.full(x.size, protons / x.size)
    sim.beam.add_n_particles(x, y, t, zero, zero, zero, ref.qm_ratio_SI, w=w)
    sim.lattice.append(elements.Drift(name="drift", ds=ds))
    sim.track_particles()

    # double precision for the finite differences of the expected potential
    df = sim.beam.to_df(local=True).astype(float)
    df = df.sort_values(["position_x", "position_y"])
    z = (df["position_x"] + 1j * df["position_y"]).to_numpy()
    p = (df["momentum_x"] + 1j * df["momentum_y"]).to_numpy() / ds
    pt = df["momentum_t"].to_numpy() / ds
    t = df["position_t"].to_numpy()

    p0c = ref.mass_MeV * 1.0e6 * ref.beta_gamma  # eV
    unit = protons * e_SI / (2.0 * np.pi * eps0)  # for 1 m
    unit /= p0c * (ref.beta * ref.gamma) ** 2
    if space_charge == "2D":
        unit /= c0  # the charge is the current of a coasting beam, in A
    else:
        unit /= length
    sim.finalize()
    return z, t, p / unit, pt / unit


def profile(space_charge, t):
    """Relative line density at t, and its derivative"""
    if space_charge == "2D":
        return np.ones_like(t), np.zeros_like(t)
    phase = 2.0 * np.pi * t / length
    return 1.0 + np.cos(phase), -np.sin(phase) * 2.0 * np.pi / length


def wall_potential_round(z, center, radius):
    """Potential of the image charge of a line charge in a round pipe, with the charge inside"""
    image = radius**2 / np.conj(center)
    return np.log(np.abs(z - image) * np.abs(center) / radius)


def wall_potential_rectangular(z, center, a, b):
    """Potential of the walls of a rectangular pipe for a line charge

    This uses the potential of a line charge between two plates at y = -b and y = b, and the images
    of this solution for the walls at x = -a and x = a.
    """
    k = 0.5 * np.pi / b

    def plates(dx, y):
        cosh = np.cosh(k * dx)
        num = cosh + np.cos(k * (y + center.imag))
        return 0.5 * np.log(num / (cosh - np.cos(k * (y - center.imag))))

    x, y = z.real, z.imag
    phi = np.log(np.abs(z - center))  # without the line charge
    for m in range(-5, 6):
        phi += plates(x - center.real - 4 * m * a, y)
        phi -= plates(x + center.real - (4 * m + 2) * a, y)
    return phi


@pytest.mark.parametrize("space_charge", ["2D", "2p5D", "Sliced2D"])
@pytest.mark.parametrize(
    "pipe, center",
    [
        (("elliptical", 0.05, 0.05), 0.02 + 0.01j),
        (("rectangular", 0.05, 0.05), 0.02 + 0.01j),
        (("rectangular", 0.08, 0.04), 0.03 - 0.01j),
    ],
)
def test_pipe_kick(space_charge, pipe, center):
    """The kick agrees with exact solutions for a round beam next to the wall"""
    radius = 0.02
    z, t, p, pt = kick(round_beam(center, radius), space_charge, pipe)

    def wall_potential(z):
        if pipe[0] == "elliptical":
            return wall_potential_round(z, center, pipe[1])
        return wall_potential_rectangular(z, center, *pipe[1:])

    h = 1.0e-6
    p_wall = -(wall_potential(z + h) - wall_potential(z - h)) / (2.0 * h)
    p_wall = p_wall - 1j * (
        (wall_potential(z + 1j * h) - wall_potential(z - 1j * h)) / (2.0 * h)
    )
    line_density, slope = profile(space_charge, t)
    p_wall *= line_density
    p_beam = (z - center) / radius**2 * line_density
    r2 = np.abs(z - center) ** 2
    phi = 0.5 * (1.0 - r2 / radius**2) - np.log(radius) + wall_potential(z)

    # all particles
    deviation = np.std(p - p_beam - p_wall) / np.std(p_beam + p_wall)
    print(f"transverse kick: rms deviation {deviation:.4f}")
    assert deviation < 0.02

    # The beam does not change its own total momentum: only the walls do
    mean = np.mean(p) / np.mean(p_wall)
    print(f"mean kick relative to expected: {mean:.4f}")
    assert np.isclose(mean, 1.0, rtol=0.01, atol=0.0)

    if space_charge != "2D":
        deviation = np.std(pt + slope * phi) / np.std(slope * phi)
        print(f"longitudinal kick: rms deviation {deviation:.4f}")
        assert deviation < 0.04


@pytest.mark.parametrize("vertical", [False, True])
def test_pipe_elliptical(vertical):
    """The kick in an elliptical pipe agrees with the image coefficients of Laslett

    Reference: L. J. Laslett, On Intensity Limitations Imposed by Transverse Space-Charge Effects
    in Circular Particle Accelerators, BNL-7534, p. 324 (1963)
    """
    w, h = 0.08, 0.04  # large and small half axis

    # elliptic integral K and modulus k' for the nome q
    q = (w - h) / (w + h)
    n = np.arange(1, 20)
    theta3 = 1.0 + 2.0 * np.sum(q ** (n**2))
    theta4 = 1.0 + 2.0 * np.sum((-1.0) ** n * q ** (n**2))
    K2 = theta3**4  # (2 K / pi)^2
    k2 = (theta4 / theta3) ** 4  # k'^2
    incoherent = h**2 / (12.0 * (w**2 - h**2)) * ((1.0 + k2) * K2 - 2.0)
    coherent = h**2 / (4.0 * (w**2 - h**2)) * (K2 - 1.0)

    # u is the direction of the small half axis
    direction = 1j if vertical else 1.0
    pipe = ("elliptical", w, h) if vertical else ("elliptical", h, w)
    offset = 0.001

    beam = round_beam(offset * direction, 0.01)
    z, _, p, _ = kick(beam, "2D", pipe)
    _, _, p_open, _ = kick(beam, "2D")
    u = (z / direction).real
    pu_wall = ((p - p_open) / direction).real

    # change over the beam, and for the center of the beam
    gradient, _ = np.polyfit(u, pu_wall, 1)
    center = np.mean(pu_wall) / np.mean(u)
    print(f"incoherent {gradient:.3f}, expected {2.0 * incoherent / h**2:.3f}")
    print(f"coherent {center:.3f}, expected {2.0 * coherent / h**2:.3f}")
    assert np.isclose(gradient, 2.0 * incoherent / h**2, rtol=0.01)
    assert np.isclose(center, 2.0 * coherent / h**2, rtol=0.01)


@pytest.mark.parametrize("space_charge", ["2p5D", "Sliced2D"])
def test_pipe_centered(space_charge):
    """For a round beam in the center of a round pipe, walls only change the longitudinal kick"""
    beam = round_beam(0.0, 0.02)
    radius = 0.05
    _, _, p, pt = kick(beam, space_charge, ("elliptical", radius, radius))
    _, _, p_open, pt_open = kick(
        beam, space_charge, space_charge_gauss_long_scale=radius
    )
    # with a finite number of particles, the beam is not perfectly round
    rtol = 1.0e-3
    np.testing.assert_allclose(p, p_open, rtol=0.0, atol=rtol * np.abs(p).max())
    np.testing.assert_allclose(pt, pt_open, rtol=0.0, atol=rtol * np.abs(pt).max())


@pytest.mark.parametrize("space_charge", ["2D", "Sliced2D"])
def test_pipe_boxes(space_charge):
    """The kick does not depend on the domain decomposition"""
    pipe = ("rectangular", 0.05, 0.04)
    beam = round_beam(0.02 + 0.01j, 0.02, 20_000)
    _, _, p, pt = kick(beam, space_charge, pipe)
    small_boxes = {f"max_grid_size_{u}": [16] for u in "xy"}
    _, _, p_boxes, pt_boxes = kick(beam, space_charge, pipe, **small_boxes)

    rtol = 1.0e-3 if Config.precision == "SINGLE" else 1.0e-10
    np.testing.assert_allclose(p_boxes, p, rtol=0.0, atol=rtol * np.abs(p).max())
    np.testing.assert_allclose(pt_boxes, pt, rtol=0.0, atol=rtol * np.abs(pt).max())


def test_pipe_none():
    """Walls can be turned off again"""
    beam = round_beam(0.02, 0.02, 10_000)
    pipe = ("elliptical", 0.05, 0.05)
    _, _, p, _ = kick(beam, "2D")
    _, _, p_none, _ = kick(beam, "2D", pipe, space_charge_pipe_shape="none")
    _, _, p_pipe, _ = kick(beam, "2D", pipe)
    np.testing.assert_array_equal(p, p_none)
    assert np.abs(np.mean(p_pipe)) > 100.0 * np.abs(np.mean(p))


def test_pipe_hook():
    """The pipe can change along the lattice"""
    radius = {"wide": 0.08, "narrow": 0.05}
    offset = 0.01
    beam = round_beam(offset, 0.02, 10_000)
    sim = configure("2D", ("elliptical", 0.1, 0.1))
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(800.0)
    zero = np.zeros_like(beam[0])
    w = np.full(zero.size, protons / zero.size)
    sim.beam.add_n_particles(*beam, zero, zero, zero, ref.qm_ratio_SI, w=w)
    sim.lattice.extend([elements.Drift(name=name, ds=ds) for name in radius])

    momentum = [0.0]

    def before_element(sim):
        sim.space_charge_pipe_aperture_x = radius[sim.tracking_element.name]
        sim.space_charge_pipe_aperture_y = radius[sim.tracking_element.name]

    def after_element(sim):
        momentum.append(sim.beam.beam_moments()["mean_px"])

    sim.hook["before_element"] = before_element
    sim.hook["after_element"] = after_element
    sim.track_particles()
    sim.finalize()

    # force of the image charge on the center of the beam
    force = {name: offset / (r**2 - offset**2) for name, r in radius.items()}
    ratio = (momentum[2] - momentum[1]) / (momentum[1] - momentum[0])
    print(f"ratio of the kicks: {ratio:.4f}")
    assert np.isclose(ratio, force["narrow"] / force["wide"], rtol=0.01)


@pytest.mark.parametrize(
    "space_charge, options, message",
    [
        ("3D", {}, "not supported for the space charge model 3D"),
        ("Gauss2p5D", {}, "not supported for the space charge model Gauss2p5D"),
        (
            "Sliced2D",
            dict(max_level=1, prob_relative=[3.0, 1.1]),
            "pipe_shape does not support mesh refinement",
        ),
    ],
)
def test_pipe_unsupported(space_charge, options, message):
    """Unsupported models raise an error"""
    with pytest.raises(RuntimeError, match=message):
        beam = round_beam(0.0, 0.02, 1000)
        kick(beam, space_charge, ("elliptical", 0.05, 0.05), **options)


def test_pipe_invalid():
    """Invalid pipes raise an error"""
    sim = ImpactX()
    with pytest.raises(RuntimeError, match="must be none, elliptical or rectangular"):
        sim.space_charge_pipe_shape = "round"
    with pytest.raises(RuntimeError, match="must be strictly positive"):
        sim.space_charge_pipe_aperture_x = 0.0
    with pytest.raises(RuntimeError, match="must be strictly positive"):
        sim.space_charge_pipe_aperture_y = -0.05

    sim.space_charge_pipe_shape = "rectangular"
    sim.space_charge_pipe_aperture_x = 0.05
    assert sim.space_charge_pipe_shape == "rectangular"
    assert np.isclose(sim.space_charge_pipe_aperture_x, 0.05)
    sim.finalize()

    # the vertical aperture is missing
    with pytest.raises(RuntimeError, match="must be set and strictly positive"):
        beam = round_beam(0.0, 0.02, 1000)
        kick(
            beam,
            "2D",
            space_charge_pipe_shape="rectangular",
            space_charge_pipe_aperture_x=0.05,
        )


def test_pipe_envelope():
    """The walls need particles"""
    sim = configure("2D", ("elliptical", 0.05, 0.05))
    sim.init_grids()
    ref = sim.beam.ref.set_species("proton").set_kin_energy_MeV(800.0)
    distr = distribution.KVdist(
        lambdaX=0.01,
        lambdaY=0.01,
        lambdaT=10.0,
        lambdaPx=1e-3,
        lambdaPy=1e-3,
        lambdaPt=1e-3,
    )
    sim.init_envelope(ref, distr, 1.0e-3)
    sim.lattice.append(elements.Drift(name="drift", ds=1.0))
    with pytest.raises(RuntimeError, match="only supported with particle tracking"):
        sim.track_envelope()
    sim.finalize()
