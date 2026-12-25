#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the injection of particles into a ring, impactx.injection.
#
# -*- coding: utf-8 -*-

import math

import numpy as np
import pytest

from impactx import Config, ImpactX, elements, injection
from impactx.injection import (
    Injector,
    Joho,
    OrbitBump,
    ParticleBeam,
    UniformBunch,
    root_waveform,
    stripping_fractions,
)

e_SI = 1.602176634e-19
ug_cm2 = 1.0e-5  # kg/m^2


@pytest.fixture
def sim():
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    sim.beam.ref.set_species("proton").set_kin_energy_MeV(800.0)
    yield sim
    sim.finalize()


def make_ring(skew=0.0):
    """A small ring that starts at the injection point, with 8 kickers and focusing in between"""

    def kicker(name):
        return elements.Kicker(xkick=0.0, ykick=0.0, name=name)

    def cell(first, second):
        return [
            elements.Drift(ds=0.7),
            *first,
            elements.Quad(ds=0.3, k=0.9, rotation=skew, nslice=3),
            elements.Drift(ds=1.1),
            *second,
            elements.Quad(ds=0.3, k=-0.9),
            elements.Drift(ds=0.4),
        ]

    return [
        *cell([kicker("h1")], [kicker("v1")]),
        *cell([kicker("h2")], [kicker("v2")]),
        elements.Marker("arc"),
        *cell([], []),
        *cell([], []),
        *cell([kicker("h3")], [kicker("v3")]),
        *cell([kicker("h4")], [kicker("v4")]),
    ]


def test_stripping_fractions():
    # W. Chou, M. Kostin, Z. Tang, arXiv:physics/0611157: 200 ug/cm^2 at 800 MeV
    assert stripping_fractions(200.0 * ug_cm2, 800.0).h_zero == pytest.approx(
        0.112, rel=0.02
    )
    # ... and the cross sections in 1e-18 cm^2, scaled to other energies in Table 1
    for kin_energy_MeV, minus_zero, zero_plus, minus_plus in [
        (200.0, 1.49, 0.584, 0.026),
        (400.0, 0.942, 0.368, 0.0167),
        (8000.0, 0.484, 0.189, 0.0086),
    ]:
        for thickness in [50.0, 200.0, 600.0]:
            n = 1.0e-24 * 6.02214076e23 * thickness / 12.0107  # per 1e-18 cm^2
            minus = minus_zero + minus_plus
            h_minus = math.exp(-minus * n)
            h_zero = (math.exp(-zero_plus * n) - h_minus) * (
                minus_zero / (minus - zero_plus)
            )
            fractions = stripping_fractions(thickness * ug_cm2, kin_energy_MeV)
            # three digits of the cross sections
            rel = 0.01 * (1.0 + minus * n)
            assert fractions.h_minus == pytest.approx(h_minus, rel=rel)
            assert fractions.h_zero == pytest.approx(h_zero, rel=rel)

    # from a vacuum to a thick foil
    assert stripping_fractions(0.0, 800.0) == (1.0, 0.0, 0.0)
    last = 0.0
    for thickness in np.linspace(1.0, 2000.0, 50) * ug_cm2:
        fractions = stripping_fractions(thickness, 800.0)
        assert sum(fractions) == pytest.approx(1.0, abs=1.0e-14)
        assert min(fractions) >= 0.0
        assert fractions.proton > last
        last = fractions.proton
    assert last > 0.9999

    with pytest.raises(ValueError, match="must be positive"):
        stripping_fractions(-1.0, 800.0)


@pytest.mark.parametrize("order", [0.0, 1.0, 3.0, 30.0])
def test_joho(order):
    emitt, beta, alpha = 2.0e-6, 10.0, -1.5
    distr = Joho(
        order, emitt, beta, alpha, center=lambda turn: 0.01 * turn, center_p=-0.002
    )
    n = 200_000
    q, p = distr(n, 3, np.random.default_rng(1))
    assert np.mean(q) == pytest.approx(0.03, abs=5.0 * math.sqrt(emitt * beta / n))
    q -= 0.03
    p += 0.002

    covariance = np.cov(q, p)
    expected = emitt * np.array([[beta, -alpha], [-alpha, (1.0 + alpha**2) / beta]])
    assert np.allclose(covariance, expected, rtol=0.02, atol=0.0)

    # maximum and distribution of the action
    action = (q**2 + (alpha * q + beta * p) ** 2) / beta
    limit = 2.0 * (order + 1.0) * emitt
    assert np.max(action) <= limit * (1.0 + 1.0e-6)
    if order > 0.0:
        inside = np.mean(action < 0.3 * limit)
        assert inside == pytest.approx(1.0 - 0.7**order, abs=5.0 / math.sqrt(n))
    else:
        assert np.min(action) == pytest.approx(limit, rel=1.0e-6)


def test_uniform_bunch():
    distr = UniformBunch(
        t_min=lambda turn: -10.0 - turn, t_max=20.0, pt=1.0e-3, sigma_pt=1.0e-4
    )
    n = 100_000
    t, pt = distr(n, 5, np.random.default_rng(1))
    assert -15.0 <= np.min(t) < -14.9 and 19.9 < np.max(t) <= 20.0
    assert np.mean(t) == pytest.approx(2.5, abs=0.2)
    assert np.mean(pt) == pytest.approx(1.0e-3, abs=2.0e-6)
    assert np.std(pt) == pytest.approx(1.0e-4, rel=0.02)


def test_root_waveform():
    waveform = root_waveform(100, start=1.0, end=0.2)
    assert waveform(0) == 1.0
    assert waveform(25) == pytest.approx(0.6)
    assert waveform(100) == pytest.approx(0.2)
    assert waveform(1000) == pytest.approx(0.2)


# the ring is stable for these rotations of the quadrupoles
@pytest.mark.parametrize("skew", [0.0, 2.0], ids=["uncoupled", "coupled"])
def test_orbit_bump(sim, skew):
    """The bump is closed and has the position and angle at the start of the ring"""
    sim.lattice.extend(make_ring(skew))
    ref = sim.beam.ref
    bump = OrbitBump(
        sim.lattice,
        ref,
        xkickers=["h1", "h2", "h3", "h4"],
        ykickers=["v1", "v2", "v3", "v4"],
    )
    orbit = np.array([0.03, -1.0e-3, -0.02, 2.0e-3])
    bump.set(*orbit)

    arc = []

    def read(sim):
        df = sim.beam.to_df(local=True)
        return df[["position_x", "momentum_x", "position_y", "momentum_y"]].to_numpy()

    def after_element(sim):
        if sim.tracking_element.name == "arc":
            arc.append(read(sim)[0])

    sim.hook["after_element"] = after_element
    x, px, y, py = ([value] for value in orbit)
    sim.beam.add_n_particles(x, y, [0.0], px, py, [0.0], ref.qm_ratio_SI, w=[1.0])
    sim.periods = 3
    sim.track_particles()

    atol = 1.0e-12 if Config.precision == "DOUBLE" else 1.0e-6
    assert np.allclose(read(sim)[0], orbit, rtol=0.0, atol=atol)
    assert len(arc) == 3
    assert np.allclose(arc, 0.0, rtol=0.0, atol=atol)

    # reset
    bump.set()
    assert all(
        e.xkick == 0.0 and e.ykick == 0.0
        for e in sim.lattice
        if isinstance(e, elements.Kicker)
    )


def test_orbit_bump_errors(sim):
    sim.lattice.extend(make_ring())
    ref = sim.beam.ref
    with pytest.raises(ValueError, match="no Kicker with the name h5"):
        OrbitBump(sim.lattice, ref, xkickers=["h1", "h2", "h3", "h5"])
    with pytest.raises(ValueError, match="two independent kickers"):
        OrbitBump(sim.lattice, ref, xkickers=["h1", "h2", "h3"])
    with pytest.raises(ValueError, match="no kickers"):
        OrbitBump(sim.lattice, ref)
    bump = OrbitBump(sim.lattice, ref, xkickers=["h1", "h2", "h3", "h4"])
    assert len(bump.kicks(x=0.01)) == 4
    with pytest.raises(ValueError, match="no kickers in this plane"):
        bump.set(y=0.01)


def test_injector(sim):
    """Number and weights of the particles, with a foil that is too small"""
    turns = 4
    npart = 5_000
    charge_C = 2.0e10 * e_SI
    foil = elements.Foil(
        areal_density=200.0 * ug_cm2, half_size_x=2.0e-3, dx=0.031, name="foil"
    )
    injector = Injector(
        Joho(1.0, 1.0e-7, beta=10.0, center=0.03),
        Joho(1.0, 1.0e-7, beta=10.0),
        UniformBunch(-50.0, 50.0),
        npart=npart,
        charge_C=charge_C,
        turns=turns,
        foil=foil,
    )
    # the particles stay on the foil
    sim.lattice.extend([foil, elements.Drift(ds=1.0e-3)])
    sim.hook["before_period"] = injector

    counts = []

    def after_period(sim):
        counts.append(sim.beam.total_number_of_particles())

    sim.hook["after_period"] = after_period
    sim.periods = turns + 2
    sim.track_particles()

    # particles are added in the first turns only, and the foil absorbs one in 400,000
    assert np.all(np.diff(counts[:turns]) > 0.7 * npart)
    assert 0 <= counts[turns - 1] - counts[-1] <= 5

    # everything that arrives is counted
    injected, missed = injector.injected(), injector.missed()
    not_stripped = injector.not_stripped()
    total = injected + missed + not_stripped
    assert total == pytest.approx(turns * charge_C / e_SI, rel=1.0e-6)
    fractions = stripping_fractions(foil.areal_density, 800.0)
    assert not_stripped / (not_stripped + injected) == pytest.approx(
        1.0 - fractions.proton, rel=1.0e-6
    )

    # the ellipse has a radius of 2 mm, the edge of the foil is 1 mm from its center
    expected = (math.acos(0.5) - 0.5 * math.sqrt(0.75)) / math.pi
    n = turns * npart
    assert missed / total == pytest.approx(expected, abs=5.0 * math.sqrt(expected / n))

    # charge of the beam
    charge = sim.beam.beam_moments()["charge_C"]
    assert charge == pytest.approx(injected * e_SI, rel=1.0e-3)
    # the particles pass the foil in every turn
    assert foil.hits() == pytest.approx(
        injected / turns * sum(turns + 2 - i for i in range(turns)), rel=0.02
    )

    copper = elements.Foil(areal_density=1.0, material="copper")
    with pytest.raises(ValueError, match="only known for carbon"):
        Injector(npart=1, charge_C=1.0, turns=1, foil=copper)


def test_particle_beam_of_ranks(monkeypatch):
    """MPI ranks can have different parts of the beam, or no particles"""
    positions = [np.array([1.0, 2.0]), np.zeros(0), -np.ones(6)]
    weights = [None, None, np.full(6, 2.0)]
    # this process is one of the ranks, and the arrays of the others are given
    all_particles = np.tile(np.concatenate(positions), (6, 1))
    all_weights = np.concatenate([np.ones(2), weights[2]])
    monkeypatch.setattr(
        injection,
        "_all_ranks",
        lambda array: all_particles if array.ndim == 2 else all_weights,
    )
    n = 100_000
    for x, w in zip(positions, weights):
        beam = ParticleBeam(*np.tile(x, (6, 1)), w=w)
        particles = beam(n, 0, np.random.default_rng(1))
        assert particles.shape == (6, n)
        # sums of the weights: 2 in the first part and 12 in the last one
        for value, weight in [(1.0, 1.0), (2.0, 1.0), (-1.0, 12.0)]:
            fraction = np.mean(particles == value)
            assert fraction == pytest.approx(weight / 14.0, abs=0.006)


def test_particle_beam(sim):
    """Injection of particles from another beam, with correlations between the planes"""
    npart = 10_000
    rng = np.random.default_rng(seed=3)
    x, y, pt = rng.normal(0.0, 1.0e-3, (3, 500))
    given = np.array([x, 0.1 * x, y, 0.2 * x, 0.0 * x, pt])
    w = np.where(x > 0.0, 3.0, 0.0)

    beam = ParticleBeam(*given, w=w)
    sim.lattice.append(elements.Marker(name="start"))
    sim.hook["before_period"] = Injector(
        beam=beam, npart=npart, charge_C=1.0e-9, turns=1
    )
    sim.track_particles()
    df = sim.beam.to_df(local=True)
    assert len(df) == npart
    columns = ["position_x", "momentum_x", "position_y", "momentum_y"]
    columns += ["position_t", "momentum_t"]
    particles = df[columns].to_numpy().T

    # only particles of the other beam with a weight, and each of them about equally often
    selected = given[:, w > 0.0]
    index = np.argmin(np.abs(particles[0][:, None] - selected[0]), axis=1)
    np.testing.assert_allclose(particles, selected[:, index], rtol=1.0e-5, atol=1.0e-9)
    n = selected.shape[1]
    times = np.bincount(index, minlength=n)
    chi2 = np.sum((times - npart / n) ** 2) / (npart / n)
    assert abs(chi2 - n) < 6.0 * math.sqrt(2.0 * n)

    with pytest.raises(ValueError, match="weight"):
        ParticleBeam(*given, w=-w)
    with pytest.raises(ValueError, match="weight"):
        ParticleBeam(*given, w=w[1:])
    with pytest.raises(ValueError, match="arrays"):
        ParticleBeam(*np.zeros((6, 0)))
    plane = Joho(1.0, 1.0e-7, beta=10.0)
    with pytest.raises(ValueError, match="either"):
        Injector(x=plane, y=plane, npart=1, charge_C=1.0, turns=1)
    with pytest.raises(ValueError, match="either"):
        Injector(x=plane, beam=beam, npart=1, charge_C=1.0, turns=1)
