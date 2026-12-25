#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json

import numpy as np

from impactx import ImpactX, elements

c0 = 299792458.0  # m/s

# parameters of M. T. F. Pivi and M. A. Furman, PRSTAB 6, 034201 (2003)
total_energy_MeV = 1900.0
protons = 20.5e13
circumference = 248.0  # m
beam_radius = 0.028  # m, uniform density
pipe_radius = 0.1  # m
bunch_length = 700.0e-9 / 945.0e-9  # full length as a part of the circumference
lost_protons = 1.1e-6  # per proton and turn
electrons_per_lost_proton = 100.0

# assumption of this example: a bunch with a parabolic line density
npart = 1000000
turns = 3

# beam pipe with a coating of titanium nitride: magnetic field in T and maximum yield
cases = {
    "field-free": {"peak_yield": 2.0},
    "smaller yield": {"peak_yield": 1.5},
    "solenoid": {"peak_yield": 2.0, "magnetic_field": [0.0, 0.0, 3.0e-3]},
    "dipole": {"peak_yield": 2.0, "magnetic_field": [0.0, 0.76, 0.0]},
}

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.diagnostics = False
sim.verbose = 0

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_species("proton")
ref.set_kin_energy_MeV(total_energy_MeV - ref.mass_MeV)

# particle bunch: a uniform density in a circle, and a parabolic line density
rng = np.random.default_rng(1)
r = beam_radius * np.sqrt(rng.random(npart))
phi = 2.0 * np.pi * rng.random(npart)
u = np.linspace(-1.0, 1.0, 10001)
t = np.interp(rng.random(npart), 0.25 * (2.0 + 3.0 * u - u**3), u)
t *= 0.5 * bunch_length * circumference / ref.beta
zero = np.zeros(npart)
sim.beam.add_n_particles(
    r * np.cos(phi),
    r * np.sin(phi),
    t,
    zero,
    zero,
    zero,
    ref.qm_ratio_SI,
    w=np.full(npart, protons / npart),
)

results = {"beam_radius": beam_radius, "circumference": circumference, "cases": {}}
for name, parameters in cases.items():
    # A short part of the ring. The electrons stay in the pipe from one turn to the next one.
    cloud = elements.ElectronCloud(
        name=name,
        length=1.0,
        density=0.0,
        pipe_aperture_x=pipe_radius,
        pipe_aperture_y=pipe_radius,
        circumference=circumference,
        wall="titanium_nitride",
        wall_source=lost_protons * electrons_per_lost_proton / circumference,
        # less noise from the macro-particles of the beam, which would accelerate electrons
        beam_smoothing=1.5,
        num_steps=4000,
        num_electrons=4000,
        **parameters,
    )

    # The bunch does not change in these turns: only the electrons are simulated.
    results["cases"][name] = []
    for _ in range(turns):
        cloud.push(sim.beam)
        history = {key: values.tolist() for key, values in cloud.history.items()}
        results["cases"][name].append(history)

with open("results.json", "w") as f:
    json.dump(results, f)

# clean shutdown
sim.finalize()
