#!/usr/bin/env python3
#
# Copyright 2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import numpy as np

import amrex.space3d as amr
from impactx import ImpactX, elements, impedance

# bunch at the end of the accumulation
kin_energy_MeV = 1000.0
protons = 1.5e14
bunch_length_ns = 700.0  # full length
npart = 10000
turns = 128

# model of the extraction kickers: broadband resonator with -40 kOhm/m at low frequencies, for a
# beam that oscillates vertically
kickers = {"shunt_impedance": 40.0e3, "quality_factor": 1.0, "resonance": 25.0e6}
# detuning impedance relative to this impedance, as for two parallel plates
detuning = {"x": -0.5, "y": 0.5}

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

# one-turn map of the accumulator ring, which starts at an extraction kicker
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
start = [e.name if e.has_name else None for e in ring].index("ekick11")
ring = elements.KnownElementsList(ring[start:] + ring[:start])
circumference = sum(e.ds for e in ring)
one_turn_map = ring.transfer_map(ref, fallback_identity_map=True)
R = one_turn_map.to_numpy().astype(float)

# tunes and Twiss functions at the kicker
optics = {}
for plane, i in (("x", 0), ("y", 2)):
    cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
    optics[plane] = {
        "tune": 6.0 + math.atan2(sin_mu, cos_mu) / (2.0 * math.pi),
        "beta": R[i, i + 1] / sin_mu,
        "alpha": 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu,
    }

# detuning impedance of all kickers
frequency = np.linspace(0.0, 150.0e6, 3001)
Z = impedance.transverse_resonator(frequency, **kickers)
monitor = elements.BeamMonitor("monitor", backend="h5")
sim.lattice.clear()
sim.lattice.append(monitor)
for plane, factor in detuning.items():
    sim.lattice.append(
        elements.DetuningImpedance(
            name=f"kickers_{plane}",
            plane=plane,
            circumference=circumference,
            num_harmonics=128,
            **impedance.table(frequency, factor * Z),
        )
    )
sim.lattice.append(elements.LinearMap(name="ring", ds=circumference, R=one_turn_map))

# Bunch with a parabolic line density, without an energy spread. The particles are in the order of
# their arrival, and their betatron oscillations have an rms emittance of 24 mm mrad (normalized:
# 43 mm mrad).
fraction = (np.arange(npart) + 0.5) / npart
u = np.linspace(-1.0, 1.0, 20001)
t = np.interp(fraction, 0.25 * (2.0 + 3.0 * u - u**3), u)
t *= 0.5 * bunch_length_ns * 1.0e-9 * 299792458.0  # c*t, m
rng = np.random.default_rng(seed=3)
coordinates = []
for plane, twiss in optics.items():
    amplitude = np.sqrt(4.0 * 24.0e-6 * twiss["beta"] * rng.uniform(0.05, 1.0, npart))
    a = amplitude * np.exp(2j * np.pi * rng.uniform(size=npart))
    coordinates.append((a.real, (a.imag - twiss["alpha"] * a.real) / twiss["beta"]))
(x, px), (y, py) = coordinates

# all particles are added by one MPI rank
if amr.ParallelDescriptor.IOProcessor():
    select = slice(None)
    with open("detuning.json", "w") as f:
        json.dump(
            {
                "protons": protons,
                "npart": npart,
                "turns": turns,
                "circumference": circumference,
                "gamma": ref.gamma,
                "mass_MeV": ref.mass_MeV,
                "kickers": kickers,
                "detuning": detuning,
                "optics": optics,
            },
            f,
        )
else:
    select = slice(0, 0)
n = len(x[select])
sim.beam.add_n_particles(
    x[select],
    y[select],
    t[select],
    px[select],
    py[select],
    np.zeros(n),
    ref.qm_ratio_SI,
    w=np.full(n, protons / npart),
)

# run simulation
sim.periods = turns
sim.track_particles()

# clean shutdown
sim.finalize()
