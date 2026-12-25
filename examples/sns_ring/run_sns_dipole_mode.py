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

from impactx import Config, ImpactX, Map6x6, elements

if Config.have_mpi:
    from mpi4py import MPI  # noqa: F401  # before ImpactX(), for several simulations in one script

# parameters
kin_energy_MeV = 1000.0
protons = 1.5e14
harmonic = -23  # slow wave: the frequency is |-23 + tune| * revolution frequency
turns = 800
npart = 5000

# horizontal dipole mode of the three cavities for the first harmonic, read from Fig. 3 of
# H. Hahn et al., PAC 2003, RPPB010, without and with rods that damp the mode
cavities = 3
modes = {
    "normal": dict(shunt_impedance=6.0e3, quality_factor=150.0, resonance=17.65e6),
    "damped": dict(shunt_impedance=3.2e3, quality_factor=70.0, resonance=17.82e6),
}


def track(mode, tune=None):
    """Track a coasting beam

    @param mode parameters of the dipole mode of one cavity
    @param tune horizontal tune, by default the one of the lattice
    @return the horizontal amplitude of the wave in every turn, and the ring parameters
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

    # one-turn map of the accumulator ring, which starts at the second RF cavity
    sim.lattice.load_file("sns_ring.madx", nslice=1)
    ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
    start = [e.name if e.has_name else None for e in ring].index("cav_02")
    ring = elements.KnownElementsList(ring[start:] + ring[:start])
    circumference = sum(e.ds for e in ring)
    R = ring.transfer_map(ref, fallback_identity_map=True).to_numpy().astype(float)

    # horizontal tune and Twiss functions at the cavities
    cos_mu = 0.5 * (R[0, 0] + R[1, 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[0, 1])
    beta = R[0, 1] / sin_mu
    alpha = 0.5 * (R[0, 0] - R[1, 1]) / sin_mu
    if tune is None:
        tune = 6.0 + math.atan2(sin_mu, cos_mu) / (2.0 * math.pi)

    # The horizontal motion in the ring, with the same Twiss functions for all tunes. All
    # particles have the same energy and thus the same revolution period.
    cos_mu = math.cos(2.0 * math.pi * tune)
    sin_mu = math.sin(2.0 * math.pi * tune)
    one_turn_map = Map6x6.identity()
    one_turn_map[1, 1] = cos_mu + alpha * sin_mu
    one_turn_map[1, 2] = beta * sin_mu
    one_turn_map[2, 1] = -(1.0 + alpha**2) / beta * sin_mu
    one_turn_map[2, 2] = cos_mu - alpha * sin_mu

    # The cavities are close to each other: their impedances add up. The resonator is driven by
    # the positions of the beam in each turn, and does not need the tune.
    total = {**mode, "shunt_impedance": cavities * mode["shunt_impedance"]}
    dipole_mode = elements.TransverseResonator(
        name="dipole_mode", plane="x", circumference=circumference, **total
    )
    sim.lattice.clear()
    sim.lattice.extend(
        [
            dipole_mode,
            elements.LinearMap(name="ring", ds=circumference, R=one_turn_map),
        ]
    )

    # a beam that fills the ring, on a regular grid in time
    period = circumference / ref.beta  # c*t, m
    t = period * ((np.arange(npart) + 0.5) / npart - 0.5)
    phase = 2.0 * np.pi * (harmonic + tune) * t / period

    # initial oscillation x + i (beta px + alpha x) of the wave, 0.1 mm
    a = 1.0e-4 * np.exp(-1j * phase)
    zero = np.zeros(npart)
    sim.beam.add_n_particles(
        a.real,
        zero,
        t,
        (a.imag - alpha * a.real) / beta,
        zero,
        zero,
        ref.qm_ratio_SI,
        w=np.full(npart, protons / npart),
    )

    amplitude = []

    def record(sim):
        """Amplitude of the wave at the cavities"""
        df = sim.beam.to_df(local=True)
        x, px, t = (df[c] for c in ("position_x", "momentum_x", "position_t"))
        phase = 2.0 * np.pi * (harmonic + tune) * t.to_numpy() / period
        a = x.to_numpy() + 1j * (beta * px.to_numpy() + alpha * x.to_numpy())
        amplitude.append(complex(np.mean(a * np.exp(1j * phase))))

    sim.hook["before_period"] = record

    # run simulation
    sim.periods = turns
    sim.track_particles()

    # the lattice is cleared with the simulation
    voltage = next(e for e in sim.lattice if e.name == "dipole_mode").voltage
    result = {
        "circumference": circumference,
        "tune": tune,
        "beta_x": beta,
        "alpha_x": alpha,
        "gamma": ref.gamma,
        "mass_MeV": ref.mass_MeV,
        "voltage": [voltage.real, voltage.imag],
        "real": [a.real for a in amplitude],
        "imag": [a.imag for a in amplitude],
        **total,
    }
    sim.finalize()
    return result


results = {
    "protons": protons,
    "harmonic": harmonic,
    "npart": npart,
    "beams": {
        # tune of the lattice, and a tune with the wave at the resonance of the normal cavities
        f"{name}, {label}": track(mode, tune)
        for label, tune in (("lattice tune", None), ("tune 6.315", 6.315))
        for name, mode in modes.items()
    },
}

with open("results.json", "w") as f:
    json.dump(results, f)
