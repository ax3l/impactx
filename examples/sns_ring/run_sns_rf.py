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

from impactx import ImpactX, elements, impedance
from impactx.injection import Injector, Joho, UniformBunch
from impactx.programs import RFProgram, table

# parameters
turns = 1000  # turns with injection
npart_per_turn = 20
protons = 1.4e14
beam_on = (
    0.68  # fraction of the revolution period, the rest is the gap for the extraction
)
sigma_pt = 3.0e-4
beam_radius, pipe_radius = 0.04, 0.10  # m

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False
sim.diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_species("proton").set_kin_energy_MeV(1000.0)

# The accumulator ring: the parts between the RF cavities are replaced by their linear maps, with
# all four cavities at the position of the first one.
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
sim.lattice.clear()
cavity = next(i for i, e in enumerate(ring) if e.has_name and e.name == "cav_01")
maps = []
for part in (ring[:cavity], ring[cavity:]):
    part = elements.KnownElementsList(
        [e for e in part if not isinstance(e, elements.ShortRF)]
    )
    R = part.transfer_map(ref, fallback_identity_map=True)
    maps.append(elements.LinearMap(ds=sum(e.ds for e in part), R=R))
circumference = maps[0].ds + maps[1].ds

# Longitudinal space charge and a broadband resonator for the extraction kickers
f = np.linspace(0.0, 200.0e6, 2001)
resonator = dict(shunt_impedance=430.0, quality_factor=0.6, resonance=34.0e6)
geometry_factor = 1.0 + 2.0 * math.log(pipe_radius / beam_radius)
wakes = elements.LongitudinalImpedance(
    name="impedance",
    circumference=circumference,
    geometry_factor=geometry_factor,
    num_harmonics=64,
    **impedance.table(f, impedance.resonator(f, **resonator)),
)

# Two RF systems, whose frequency and voltage are set in every turn
sim.lattice.extend(
    [
        maps[0],
        *[elements.ShortRF(name="rf_h1", V=0.0, freq=0.0) for _ in range(3)],
        elements.ShortRF(name="rf_h2", V=0.0, freq=0.0),
        wakes,
        maps[1],
    ]
)
ramp = [0.0, 0.5e-3]  # s
voltage_h1 = [20.0e3, 40.0e3]  # V
voltage_h2 = [10.0e3, 20.0e3]  # V
rf_h1 = RFProgram(sim.lattice, "rf_h1", harmonic=1, voltage=table(ramp, voltage_h1))
# the second harmonic makes the potential flat, and the bunch longer
rf_h2 = RFProgram(
    sim.lattice, "rf_h2", harmonic=2, voltage=table(ramp, voltage_h2), phase=90.0
)

# Injection over many turns. The coordinates of the injected particles are stored for the
# analysis.
period = circumference / ref.beta  # c*t, m
bunch = UniformBunch(-0.5 * beam_on * period, 0.5 * beam_on * period, sigma_pt=sigma_pt)
injected = []


def longitudinal(npart, turn, rng):
    t, pt = bunch(npart, turn, rng)
    injected.append((t.tolist(), pt.tolist()))
    return t, pt


injector = Injector(
    x=Joho(3, 10.0e-6, beta=12.6),
    y=Joho(3, 10.0e-6, beta=11.5),
    t=longitudinal,
    npart=npart_per_turn,
    charge_C=protons / turns * 1.602176634e-19,
    turns=turns,
)


def before_turn(sim):
    for program in (injector, rf_h1, rf_h2):
        program(sim)


sim.hook["before_period"] = before_turn

# the beam at the end of the accumulation
monitor = elements.BeamMonitor("accumulated", backend="h5", period_sample_intervals=1)
sim.periods = turns
sim.track_particles()
monitor.push(sim.beam)

results = {
    "turns": turns,
    "protons_per_particle": protons / (turns * npart_per_turn),
    "circumference": circumference,
    "gamma": ref.gamma,
    "mass_MeV": ref.mass_MeV,
    "R56": [m.R.to_numpy()[4, 5].item() for m in maps],
    "ramp": ramp,
    "voltage_h1": voltage_h1,
    "voltage_h2": voltage_h2,
    "geometry_factor": geometry_factor,
    "resonator": resonator,
    "injected": injected,
}
with open("results.json", "w") as f:
    json.dump(results, f)

# clean shutdown
monitor.finalize()
sim.finalize()
