#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import numpy as np

from impactx import ImpactX, elements


def test_solenoid_without_field():
    """An ideal solenoid that is switched off is a drift"""
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_charge_qe(1.0).set_mass_MeV(938.27208816).set_kin_energy_MeV(800.0)

    off = elements.Sol(ds=0.7, ks=0.0, nslice=2)
    drift = elements.Drift(ds=0.7, nslice=2)
    R = off.transfer_map(ref).to_numpy()
    assert np.all(np.isfinite(R))
    assert np.allclose(R, drift.transfer_map(ref).to_numpy(), rtol=1.0e-6)

    # particles, for one slice of the element
    x, px, y, py, t, pt = 1.0e-3 * np.array(
        [[1, 2, -3], [4, -5, 6], [-7, 8, 9], [1, -3, 5], [2, 4, -6], [-1, 2, 3]]
    )
    sim.beam.add_n_particles(x, y, t, px, py, pt, ref.qm_ratio_SI, bunch_charge=1.0e-12)
    off.push(sim.beam)
    df = sim.beam.to_df(local=True)
    assert np.allclose(df["position_x"], x + 0.35 * px, rtol=1.0e-5)
    assert np.allclose(df["position_y"], y + 0.35 * py, rtol=1.0e-5)
    assert np.allclose(df["momentum_x"], px, rtol=1.0e-6)
    assert np.allclose(df["momentum_y"], py, rtol=1.0e-6)

    sim.finalize()
