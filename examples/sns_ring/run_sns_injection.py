#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import amrex.space3d as amr
from impactx import ImpactX, elements
from impactx.injection import (
    Injector,
    Joho,
    OrbitBump,
    UniformBunch,
    root_waveform,
)

# parameters
turns = 200  # turns with injection, about 1000 in the accelerator
npart_per_turn = 100
protons_per_turn = 1.4e14 / 1000

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.27231).set_kin_energy_MeV(800.0)

# The lattice of the accumulator ring starts at the injection foil. Coordinates are relative
# to the closed orbit without a bump. The output in the beam position monitors is removed.
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
sim.lattice.clear()

# a round beam pipe in the magnets: 10 cm radius. A few protons scatter in nuclei of the foil by
# large angles and are lost here.
for element in ring:
    if isinstance(element, (elements.Quad, elements.Sbend)):
        element.aperture_x = 0.1
        element.aperture_y = 0.1

# stripping foil of 400 ug/cm^2 around the injection point
x_injection, y_injection = 0.0468, 0.0492  # m
foil = elements.Foil(
    name="foil",
    areal_density=400.0e-5,
    material="carbon",
    half_size_x=0.006,
    half_size_y=0.010,
    dx=x_injection + 0.002,
    dy=y_injection + 0.004,
)
# output in front of the foil in the first turn and after the last turn with injection
monitor = elements.BeamMonitor("painted", backend="h5", period_sample_intervals=turns)
sim.lattice.extend([monitor, foil, *ring])

# linear optics of the ring at the foil
R = sim.lattice.transfer_map(ref, fallback_identity_map=True).to_numpy().astype(float)
optics = {}
for plane, i in (("x", 0), ("y", 2)):
    cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
    optics[plane] = {
        "beta": R[i, i + 1] / sin_mu,
        "alpha": 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu,
        "tune": math.atan2(sin_mu, cos_mu) / (2.0 * math.pi) % 1.0,
    }

# Correlated painting with eight kickers: the closed orbit starts at the injection point and
# moves away from it with the square root of the time, in both planes.
bump = OrbitBump(
    sim.lattice,
    ref,
    xkickers=["ikickh_a10", "ikickh_a11", "ikickh_a12", "ikickh_a13"],
    ykickers=["ikickv_a10", "ikickv_a11", "ikickv_a12", "ikickv_a13"],
)
x_orbit = root_waveform(turns, start=x_injection, end=x_injection - 0.024)
y_orbit = root_waveform(turns, start=y_injection, end=y_injection - 0.028)

# beam of the linac: matched to the ring, long bunches with a gap for the extraction kickers
circumference = sum(e.ds for e in ring)
emitt = 0.25e-6  # rms, m rad
half_length = 0.5 * circumference * 0.65 / ref.beta  # c*t, m
injector = Injector(
    x=Joho(3, emitt, optics["x"]["beta"], optics["x"]["alpha"], center=x_injection),
    y=Joho(3, emitt, optics["y"]["beta"], optics["y"]["alpha"], center=y_injection),
    t=UniformBunch(-half_length, half_length, sigma_pt=2.0e-4),
    npart=npart_per_turn,
    charge_C=protons_per_turn * 1.602176634e-19,
    turns=turns,
    foil=foil,
)


def before_turn(sim):
    """Move the closed orbit, then inject new particles"""
    turn = sim.tracking_period
    bump.set(x=x_orbit(turn), y=y_orbit(turn))
    injector(sim)


sim.hook["before_period"] = before_turn

# one more turn without injection for the output
sim.periods = turns + 1
sim.track_particles()

# results for the analysis
results = {
    "turns": turns,
    "npart_per_turn": npart_per_turn,
    "protons_per_turn": protons_per_turn,
    "x_injection": x_injection,
    "y_injection": y_injection,
    "x_orbit": [x_orbit(turn) for turn in range(turns + 1)],
    "y_orbit": [y_orbit(turn) for turn in range(turns + 1)],
    "emitt": emitt,
    "half_length": half_length,
    "optics": optics,
    "R": R.tolist(),
    "foil": {
        key: getattr(foil, key)
        for key in ("areal_density", "half_size_x", "half_size_y", "dx", "dy")
    },
    "injected": injector.injected(),
    "missed": injector.missed(),
    "not_stripped": injector.not_stripped(),
    "foil_hits": foil.hits(),
}
if amr.ParallelDescriptor.IOProcessor():
    with open("injection.json", "w") as f:
        json.dump(results, f)

# clean shutdown
sim.finalize()
