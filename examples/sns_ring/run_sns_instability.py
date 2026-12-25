#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import numpy as np

from impactx import Config, ImpactX, elements, impedance

if Config.have_mpi:
    from mpi4py import MPI  # noqa: F401  # before ImpactX(), for several simulations in one script

# parameters: coasting beam of the experiment by J. Holmes et al., PAC09, FR5PFP041
kin_energy_MeV = 860.0
protons = 7.7e13
harmonic = (
    -12
)  # slow wave: the oscillation has the frequency |-12 + tune| * revolution frequency
kicker_impedance = 25.0e3 - 40.0e3j  # Ohm/m
turns = 600
npart = 20000


def track(sigma_E_MeV):
    """Track a coasting beam with an energy spread

    @return the vertical amplitude of the unstable wave in every turn, and the ring parameters
    """
    sim = ImpactX()

    # set numerical parameters and IO control
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0

    # domain decomposition & space charge mesh
    sim.init_grids()

    # reference particle
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)

    # One-turn map of the accumulator ring, which starts at an extraction kicker
    sim.lattice.load_file("sns_ring.madx", nslice=1)
    ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
    start = [e.name if e.has_name else None for e in ring].index("ekick11")
    ring = elements.KnownElementsList(ring[start:] + ring[:start])
    circumference = sum(e.ds for e in ring)
    one_turn_map = ring.transfer_map(ref, fallback_identity_map=True)
    R = one_turn_map.to_numpy().astype(float)

    # vertical tune and Twiss functions at the kicker
    cos_mu = 0.5 * (R[2, 2] + R[3, 3])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[2, 3])
    tune = 6.0 + math.atan2(sin_mu, cos_mu) / (2.0 * math.pi)
    beta = R[2, 3] / sin_mu
    alpha = 0.5 * (R[2, 2] - R[3, 3]) / sin_mu

    # the impedance of all extraction kickers, constant around the frequency of the instability
    kickers = elements.TransverseImpedance(
        name="kickers",
        plane="y",
        circumference=circumference,
        tune=tune,
        beta=beta,
        alpha=alpha,
        num_harmonics=24,
        **impedance.table([0.0, 30.0e6], kicker_impedance),
    )
    sim.lattice.clear()
    sim.lattice.extend(
        [kickers, elements.LinearMap(name="ring", ds=circumference, R=one_turn_map)]
    )

    # A beam that fills the ring, with positions from a regular grid in time and a low-discrepancy
    # sequence in energy (Gaussian), which have less noise than random numbers. The transverse
    # beam size does not matter for this instability.
    period = circumference / ref.beta  # c*t, m
    fraction = (np.arange(npart) + 0.5) / npart
    t = period * (fraction - 0.5)
    sequence = (np.arange(npart) * 0.5 * (math.sqrt(5.0) - 1.0)) % 1.0
    quantiles = np.sort(np.random.default_rng(1).normal(size=2_000_000))
    gaussian = np.interp(sequence, np.linspace(0.0, 1.0, quantiles.size), quantiles)
    pt = gaussian * sigma_E_MeV / (ref.mass_MeV * ref.beta_gamma)

    # initial oscillation y + i (beta py + alpha y) of the unstable wave, 0.1 mm
    phase = 2.0 * np.pi * (harmonic + tune) * t / period
    a = 1.0e-4 * np.exp(-1j * phase)
    zero = np.zeros(npart)
    sim.beam.add_n_particles(
        zero,
        a.real,
        t,
        zero,
        (a.imag - alpha * a.real) / beta,
        pt,
        ref.qm_ratio_SI,
        w=np.full(npart, protons / npart),
    )

    amplitude = []

    def record(sim):
        """Amplitude of the unstable wave at the kicker"""
        df = sim.beam.to_df(local=True)
        y, py, t = (df[c] for c in ("position_y", "momentum_y", "position_t"))
        phase = 2.0 * np.pi * (harmonic + tune) * t.to_numpy() / period
        a = y.to_numpy() + 1j * (beta * py.to_numpy() + alpha * y.to_numpy())
        amplitude.append(complex(np.mean(a * np.exp(1j * phase))))

    sim.hook["before_period"] = record

    # run simulation
    sim.periods = turns
    sim.track_particles()

    parameters = {
        "circumference": circumference,
        "tune": tune,
        "beta_y": beta,
        "gamma": ref.gamma,
        "mass_MeV": ref.mass_MeV,
        # change of the arrival time per turn in units of the revolution period and of pt
        "slip": R[4, 5] / period,
        "sigma_pt": float(np.std(pt)),
    }
    sim.finalize()
    return amplitude, parameters


results = {
    "protons": protons,
    "harmonic": harmonic,
    "impedance": [kicker_impedance.real, kicker_impedance.imag],
    "beams": [],
}
for sigma_E_MeV in (0.0, 0.5):
    amplitude, parameters = track(sigma_E_MeV)
    results["beams"].append(
        {
            "sigma_E_MeV": sigma_E_MeV,
            "real": [a.real for a in amplitude],
            "imag": [a.imag for a in amplitude],
            **parameters,
        }
    )

with open("results.json", "w") as f:
    json.dump(results, f)
