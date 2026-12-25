#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the space charge model of a uniformly charged ellipsoid,
# space_charge = "Ellipsoid3D", which calculates the fields of the rms-equivalent ellipsoid.
#
# -*- coding: utf-8 -*-

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import elliprd

from impactx import Config, ImpactX, elements

c = 299792458.0  # m/s
eps0 = 8.8541878188e-12  # F/m
mass_MeV = 938.27208816
kin_energy_MeV = 200.0
bunch_charge_C = 1.0e-10
ds = 1.0e-2  # m

# semi-axes in the lab frame, in m
SEMI_AXES = np.array([2.0e-3, 3.0e-3, 4.0e-3])

# positions of particles with negligible charge, relative to the semi-axes
PROBES = np.array(
    [
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.4, -0.5, 0.6],
        [1.5, 0.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 3.0],
        [1.1, 0.9, -0.8],
        [-20.0, 30.0, 10.0],
    ]
)


def ellipsoid(n, seed=42):
    """Uniformly filled ellipsoid, symmetric and with exact rms sizes"""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n // 2, 3))
    r = u / np.linalg.norm(u, axis=1)[:, None] * rng.random((n // 2, 1)) ** (1.0 / 3.0)
    r = np.vstack([r, -r])
    return r / np.sqrt(5.0 * np.mean(r**2, axis=0))


def kick(model, positions, weights):
    """Changes of px, py, pz relative to the reference momentum, by one kick"""
    sim = ImpactX()
    sim.particle_shape = 2
    sim.space_charge = model
    sim.diagnostics = False
    sim.slice_step_diagnostics = False
    if model == "3D":
        sim.poisson_solver = "fft"
        sim.n_cell = [48, 48, 48]
        sim.blocking_factor_x = [16]
        sim.blocking_factor_y = [16]
        sim.blocking_factor_z = [16]
        sim.prob_relative = [1.1]
    try:
        sim.init_grids()
        ref = sim.beam.ref
        ref.set_charge_qe(1.0).set_mass_MeV(mass_MeV).set_kin_energy_MeV(kin_energy_MeV)

        # Particles at rest in the frame of the reference particle: positions at a fixed time are
        # z = -beta t. One slice is a single kick between two drift halves that keep the momenta.
        x, y, z = positions.T
        zero = np.zeros_like(x)
        sim.beam.add_n_particles(
            x, y, -z / ref.beta, zero, zero, zero, ref.qm_ratio_SI, w=weights
        )
        sim.lattice.append(elements.Drift(name="drift", ds=ds, nslice=1))
        sim.track_particles()
        df = sim.beam.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
        # pt = -(gamma - gamma_ref)/(beta gamma)_ref, thus dpz/p_ref = -pt/beta for small kicks
        return np.array(
            [df.momentum_x, df.momentum_y, -df.momentum_t / ref.beta]
        ).T, ref.gamma
    finally:
        sim.finalize()


def analytic_kick(positions, gamma):
    """Kick by the field of a uniformly charged ellipsoid"""
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    p_ref_eV = mass_MeV * 1.0e6 * beta * gamma  # p c
    a2 = (SEMI_AXES * [1.0, 1.0, gamma]) ** 2
    r = positions * [1.0, 1.0, gamma]

    out = []
    for x in r:
        lam = 0.0
        if np.sum(x**2 / a2) > 1.0:
            lam = brentq(
                lambda s: np.sum(x**2 / (a2 + s)) - 1.0,
                0.0,
                np.sum(x**2),
                xtol=1.0e-20,
                rtol=1.0e-14,
            )
        A, B, C = a2 + lam
        field = np.array([elliprd(B, C, A), elliprd(C, A, B), elliprd(A, B, C)])
        E = bunch_charge_C / (4.0 * np.pi * eps0) * x * field  # V/m, in the rest frame
        # force in the lab frame: E/gamma transverse, E longitudinal
        out.append(E * [1.0 / gamma, 1.0 / gamma, 1.0] * ds / beta / p_ref_eV)
    return np.array(out)


def test_ellipsoid_vs_analytic():
    """The kicks inside and outside of the ellipsoid are the ones of the analytic field"""
    beam = ellipsoid(10_000) * SEMI_AXES
    probes = PROBES * SEMI_AXES
    positions = np.vstack([probes, beam])
    num_real = bunch_charge_C / 1.602176634e-19
    weights = np.full(len(positions), num_real / len(beam))
    weights[: len(probes)] = 1.0e-12  # negligible

    out, gamma = kick("Ellipsoid3D", positions, weights)
    expected = analytic_kick(positions, gamma)

    # relative to the kick at the surface
    scale = np.abs(expected).max(axis=0)
    rtol = 2.0e-3 if Config.precision == "SINGLE" else 5.0e-6
    np.testing.assert_allclose(out / scale, expected / scale, rtol=0, atol=rtol)


@pytest.mark.skipif(not Config.have_fft, reason="needs the FFT-based Poisson solver")
def test_ellipsoid_vs_3D():
    """The kicks of a uniformly charged ellipsoid agree with the particle-in-cell model"""
    positions = ellipsoid(400_000) * SEMI_AXES
    weights = np.full(len(positions), bunch_charge_C / 1.602176634e-19 / len(positions))
    out, _ = kick("Ellipsoid3D", positions, weights)
    pic, _ = kick("3D", positions, weights)

    # the linear part of the kick
    slope = np.sum(out * positions, axis=0) / np.sum(positions**2, axis=0)
    slope_pic = np.sum(pic * positions, axis=0) / np.sum(positions**2, axis=0)
    print(f"slope {slope}, 3D {slope_pic}")
    np.testing.assert_allclose(slope, slope_pic, rtol=2.0e-2)


def test_ellipsoid_needs_a_size():
    """A beam without extent in a plane has no equivalent ellipsoid"""
    positions = ellipsoid(100) * [1.0e-3, 0.0, 1.0e-3]
    with pytest.raises(RuntimeError, match="finite rms size"):
        kick("Ellipsoid3D", positions, np.ones(len(positions)))


@pytest.mark.parametrize("model", ["Ellipsoid3D", "Gauss3D", "Gauss2p5D"])
def test_beam_without_charge(model):
    """Test particles without charge have no space charge fields"""
    positions = ellipsoid(100) * SEMI_AXES
    out, _ = kick(model, positions, np.zeros(len(positions)))
    assert np.all(out == 0.0)
