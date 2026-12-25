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
pipe_radius = 0.1  # m
ds = 1.0e-9  # of the drift with the space charge kick, m


def unit_points(npart):
    """Low-discrepancy points: x, y uniform in the unit circle, and u uniform in (0, 1)"""
    n = np.arange(npart) + 0.5
    u = [(n * 1.2207440846057596**-k) % 1.0 for k in range(1, 4)]
    r, phi = np.sqrt(u[0]), 2.0 * np.pi * u[1]
    return r * np.cos(phi), r * np.sin(phi), u[2]


def cos2_profile(u):
    """Arrival times with a line density of 1 + cos(2 pi t / length)"""
    s = np.linspace(-1.0, 1.0, 1001)
    return 0.5 * length * np.interp(u, 0.5 * (s + np.sin(np.pi * s) / np.pi + 1.0), s)


def configure(space_charge="Sliced2D", n_cell=(64, 64, 64), **options):
    """A simulation with a space charge model, before init_grids()"""
    sim = ImpactX()
    sim.particle_shape = 2
    sim.space_charge = space_charge
    sim.poisson_solver = "fft"
    sim.n_cell = list(n_cell)
    sim.blocking_factor_x = [8]
    sim.blocking_factor_y = [8]
    sim.blocking_factor_z = [8 if n_cell[2] > 1 else 1]
    sim.prob_relative = [1.1]
    sim.space_charge_gauss_long_scale = pipe_radius
    sim.diagnostics = False
    sim.slice_step_diagnostics = False
    sim.verbose = 0
    for key, value in options.items():
        setattr(sim, key, value)
    return sim


def kick(x, y, t, *args, period=None, charge_qe=1.0, **options):
    """Space charge kick per length of protons at rest

    @param period revolution period in c*t for a beam that fills a ring, in m
    @return positions and changes of px, py, pt per meter, sorted by the position of the
            particles, and the factor from a potential in V to these changes
    """
    sim = configure(*args, **options)
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_charge_qe(charge_qe).set_mass_MeV(938.27208816).set_kin_energy_MeV(800.0)
    if period is not None:
        sim.particle_bc = "periodic"
        sim.beam.set_bucket_length(period * ref.beta)

    zero = np.zeros_like(x)
    w = np.full(x.size, protons / x.size)
    sim.beam.add_n_particles(x, y, t, zero, zero, zero, ref.qm_ratio_SI, w=w)
    sim.lattice.append(elements.Drift(name="drift", ds=ds))
    sim.track_particles()

    df = sim.beam.to_df(local=True)
    out = {}
    for u in ("x", "y", "t"):
        out[u] = df[f"position_{u}"].to_numpy().astype(float)
        out[f"p{u}"] = df[f"momentum_{u}"].to_numpy().astype(float) / ds
    order = np.lexsort((out["y"], out["x"]))
    out = {key: value[order] for key, value in out.items()}

    p0c = ref.mass_MeV * 1.0e6 * ref.beta_gamma  # eV
    factor = 1.0 / (p0c * (ref.beta * ref.gamma) ** 2)
    sim.finalize()
    return out, factor


def varying_beam(npart):
    """A round, uniform beam that changes its radius, center and line density along t"""
    ux, uy, u = unit_points(npart)
    t = cos2_profile(u)
    radius = 0.02 * (1.0 + 0.8 * t / length)
    center = 0.01 * np.sin(4.0 * np.pi * t / length)
    return center + radius * ux, radius * uy, t


def test_sliced2D_kick():
    """The kick agrees with the potential of a long, round beam that varies along t

    phi = lambda / (4 pi eps0) * (1 - r^2 / a^2 + 2 log(b / a)) inside of the beam, with the
    charge per length lambda, distance to the center r, beam radius a, and pipe radius b.
    """
    k, factor = kick(*varying_beam(100_000))

    x, y, t = k["x"], k["y"], k["t"]
    a = 0.02 * (1.0 + 0.8 * t / length)
    da = 0.02 * 0.8 / length
    phase = 4.0 * np.pi * t / length
    dx = x - 0.01 * np.sin(phase)
    dcenter = 0.01 * np.cos(phase) * 4.0 * np.pi / length
    r2 = dx**2 + y**2
    unit = protons * e_SI / length / (4.0 * np.pi * eps0)
    phi = unit * (1.0 + np.cos(0.5 * phase))
    dphi = -unit * np.sin(0.5 * phase) * 2.0 * np.pi / length

    expected = {
        "px": factor * phi * 2.0 * dx / a**2,
        "py": factor * phi * 2.0 * y / a**2,
        "pt": -factor
        * (
            dphi * (1.0 - r2 / a**2 + 2.0 * np.log(pipe_radius / a))
            + phi * 2.0 * (r2 * da / a**3 - da / a + dx * dcenter / a**2)
        ),
    }
    for p, value in expected.items():
        slope = np.dot(k[p], value) / np.dot(value, value)
        deviation = np.std(k[p] - value) / np.std(value)
        print(f"{p}: slope {slope:.4f}, rms deviation {deviation:.4f}")
        assert np.isclose(slope, 1.0, rtol=0.02)
        assert deviation < 0.04


def test_sliced2D_vs_2p5D():
    """The kick of a beam with the same transverse shape everywhere agrees with 2p5D"""
    ux, uy, u = unit_points(100_000)
    beam = (0.02 * ux, 0.015 * uy, cos2_profile(u))
    k, _ = kick(*beam)
    expected, _ = kick(*beam, "2p5D", (64, 64, 1))
    for p, tolerance in (("px", 0.05), ("py", 0.05), ("pt", 0.1)):
        deviation = np.linalg.norm(k[p] - expected[p]) / np.linalg.norm(expected[p])
        print(f"{p}: deviation {deviation:.4f}")
        assert deviation < tolerance


def test_sliced2D_options():
    """Domain decomposition, sign of the charge, and the option for the longitudinal kick"""
    beam = varying_beam(20_000)
    k, _ = kick(*beam)
    rtol = 1.0e-3 if Config.precision == "SINGLE" else 1.0e-10

    # the net momentum of the beam does not change
    for p in ("px", "py", "pt"):
        assert np.std(k[p]) > 0.0
        assert abs(np.mean(k[p])) < 1.0e-3 * np.std(k[p])

    small_boxes = {f"max_grid_size_{u}": [32] for u in "xyz"}
    for options in (small_boxes, {"charge_qe": -1.0}):
        other, _ = kick(*beam, **options)
        for p in ("px", "py", "pt"):
            np.testing.assert_allclose(
                other[p], k[p], rtol=0.0, atol=rtol * np.abs(k[p]).max()
            )

    transverse, _ = kick(*beam, space_charge_apply_longitudinal_kick=False)
    for p in ("px", "py"):
        np.testing.assert_allclose(
            transverse[p], k[p], rtol=0.0, atol=rtol * np.abs(k[p]).max()
        )
    assert np.all(transverse["pt"] == 0.0)


def test_sliced2D_periodic():
    """A beam that fills a ring: the kick does not depend on the start of the period"""
    period = 300.0  # c*t, m
    ux, uy, u = unit_points(50_000)
    radius = 0.02 * (1.0 + 0.3 * np.cos(2.0 * np.pi * u))
    x, y = radius * ux, radius * uy

    results = []
    for shift in (0.0, 0.5):
        t = period * ((u + shift) % 1.0 - 0.5)
        k, factor = kick(x, y, t, period=period)
        results.append(k)

    # a shift by half a period is a shift by 32 slices
    rtol = 1.0e-2 if Config.precision == "SINGLE" else 1.0e-8
    for p in ("px", "py", "pt"):
        np.testing.assert_allclose(
            results[1][p],
            results[0][p],
            rtol=0.0,
            atol=rtol * np.abs(results[0][p]).max(),
        )

    # all particles, also the ones at the start and end of the period
    k = results[0]
    a = 0.02 * (1.0 + 0.3 * np.cos(2.0 * np.pi * (k["t"] / period + 0.5)))
    expected = factor * protons * e_SI / (period * 2.0 * np.pi * eps0) * k["x"] / a**2
    for part in (np.abs(k["t"]) > 0.48 * period, np.abs(k["t"]) < 0.48 * period):
        slope = np.dot(k["px"][part], expected[part]) / np.dot(
            expected[part], expected[part]
        )
        print(f"px: slope {slope:.4f}")
        assert np.isclose(slope, 1.0, rtol=0.03)


def test_sliced2D_next_to_3D():
    """2D slices and 3D space charge on the same mesh in one process do not change each other"""
    # another simulation keeps AMReX initialized
    other = ImpactX()
    other.space_charge = False
    other.diagnostics = False
    other.verbose = 0
    other.init_grids()

    rng = np.random.default_rng(1)
    beam = [rng.normal(0.0, sigma, 20_000) for sigma in (0.01, 0.01, 5.0)]
    rms = {"3D": [], "Sliced2D": []}
    for model in ("Sliced2D", "3D", "Sliced2D", "3D"):
        k, _ = kick(*beam, model)
        rms[model].append(np.std(k["px"]))
    other.finalize()
    print(rms)

    for values in rms.values():
        assert np.isclose(values[0], values[1], rtol=1.0e-5)
    # the beam is much longer than wide: both models have nearly the same transverse kick
    assert np.isclose(rms["Sliced2D"][0], rms["3D"][0], rtol=0.05)


def test_sliced2D_periodic_before_3D():
    """Another model can follow in the same simulation: only 2D slices are periodic in time"""
    rng = np.random.default_rng(1)
    beam = [rng.normal(0.0, 1.0e-3, 2_000) for _ in range(3)]
    zero = np.zeros(2_000)

    def track_3D(slices_first):
        sim = configure(n_cell=(32, 32, 32))
        sim.init_grids()
        ref = sim.beam.ref.set_species("proton").set_kin_energy_MeV(100.0)
        start = ref.copy()

        def track():
            sim.beam.clear_particles()
            sim.beam.set_ref_particle(start)
            sim.beam.add_n_particles(
                *beam, zero, zero, zero, start.qm_ratio_SI, bunch_charge=1.0e-9
            )
            sim.track_particles()

        sim.lattice.append(elements.Drift(name="drift", ds=1.0e-3))
        if slices_first:
            sim.particle_bc = "periodic"
            sim.beam.set_bucket_length(0.05)
            track()
            sim.particle_bc = "open"
        sim.space_charge = "3D"
        sim.poisson_solver = "multigrid"
        track()
        sigma = sim.beam.beam_moments()["sigma_px"]
        sim.finalize()
        return sigma

    assert np.isclose(track_3D(True), track_3D(False), rtol=1.0e-3)


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(poisson_solver="multigrid"), "fft"),
        (dict(max_level=1, prob_relative=[3.0, 1.1]), "mesh refinement"),
        (dict(particle_bc="periodic"), "Bucket length"),
    ],
)
def test_sliced2D_errors(options, message):
    """Unsupported options raise an error"""
    sim = configure(**options)
    sim.init_grids()
    ref = sim.beam.ref.set_species("proton").set_kin_energy_MeV(800.0)
    x, y, t = varying_beam(1000)
    zero = np.zeros_like(x)
    with pytest.raises(RuntimeError, match=message):
        sim.beam.add_n_particles(
            x, y, t, zero, zero, zero, ref.qm_ratio_SI, protons * e_SI
        )
        sim.lattice.append(elements.Drift(name="drift", ds=1.0))
        sim.track_particles()
    sim.finalize()


def test_sliced2D_envelope():
    """The model needs particles"""
    sim = configure()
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
