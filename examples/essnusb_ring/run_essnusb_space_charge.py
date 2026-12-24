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

# parameters of the accumulator ring: ESSnuSB conceptual design report, Table 4.2
circumference = 384.0  # m
kin_energy_MeV = 2500.0
tune = {"x": 8.24, "y": 8.31}
protons = 2.2e14
# 100% of the painted beam is within this emittance, Section 4.2, m
emittance = 70.0e-6
pipe_radius = 0.1  # overall aperture of 200 mm, Section 4.2, m
offset = 0.005  # of the beam from the closed orbit, m
gap = 100.0e-9  # free of beam for the extraction, s
edge = 100.0e-9  # length of the ends of the beam, with an increasing line density, s

turns = 4
segments = 36  # parts of the ring with one space charge kick each
npart = 40000

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = "Sliced2D"
sim.poisson_solver = "fft"
sim.n_cell = [32, 32, 64]
sim.prob_relative = [1.1]
sim.particle_shape = 2
sim.space_charge_apply_longitudinal_kick = False
sim.space_charge_pipe_shape = "elliptical"
sim.space_charge_pipe_aperture_x = pipe_radius
sim.space_charge_pipe_aperture_y = pipe_radius
sim.diagnostics = False
sim.verbose = 0

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)

# ring with constant focusing, and without longitudinal focusing
k = {u: 2.0 * np.pi * tune[u] / circumference for u in ("x", "y")}
sim.lattice.append(
    elements.ConstF(
        name="ring", ds=circumference, kx=k["x"], ky=k["y"], kt=0.0, nslice=segments
    )
)

# Beam from a low-discrepancy sequence, which has less noise than random numbers:
# a line density with a flat center and ends with the shape of a cosine
c0 = 299792458.0
period = circumference / ref.beta  # c*t, m
half_length = 0.5 * (period - gap * c0)
t = np.linspace(-half_length, half_length, 10001)
line_density = np.clip((half_length - np.abs(t)) / (edge * c0), 0.0, 1.0)
line_density = 0.5 * (1.0 - np.cos(np.pi * line_density))
charge = np.cumsum(line_density)

n = np.arange(npart) + 0.5
u = [(n * 1.2207440846057596**-i) % 1.0 for i in range(1, 4)]
t = np.interp((n / npart) * charge[-1], charge, t)

# K-V distribution with a uniform density in x, y
action = {"x": u[0], "y": 1.0 - u[0]}
angle = {"x": 2.0 * np.pi * u[1], "y": 2.0 * np.pi * u[2]}
beam = {}
for v in ("x", "y"):
    r = np.sqrt(emittance * action[v] / k[v])
    beam[v] = offset + r * np.cos(angle[v])
    beam[f"p{v}"] = -r * k[v] * np.sin(angle[v])
sim.beam.add_n_particles(
    beam["x"],
    beam["y"],
    t,
    beam["px"],
    beam["py"],
    np.zeros(npart),
    ref.qm_ratio_SI,
    w=np.full(npart, protons / npart),
)


def oscillation(sim):
    """Betatron oscillation x - i px / k of all particles, sorted by their arrival time"""
    df = sim.beam.to_df(local=True).astype(float).sort_values("position_t")
    out = {
        v: (df[f"position_{v}"] - 1j * df[f"momentum_{v}"] / k[v]).to_numpy()
        for v in ("x", "y")
    }
    return out, df["position_t"].to_numpy()


# run simulation
initial, t = oscillation(sim)
sim.periods = turns
sim.track_particles()
final, _ = oscillation(sim)

results = {
    "protons": protons,
    "emittance": emittance,
    "pipe_radius": pipe_radius,
    "tune": tune,
    "circumference": circumference,
    "gamma": ref.gamma,
}


def tune_shift(initial, final, tune):
    """Tune from the phase advance, relative to the one without space charge"""
    phase = np.angle(final / initial * np.exp(-2j * np.pi * tune * turns))
    return phase / (2.0 * np.pi * turns)


# groups of neighbors along the beam
groups = np.array_split(np.arange(npart), 40)
results["length"] = [ref.beta * (t[g[-1]] - t[g[0]]) for g in groups]
for v in ("x", "y"):
    coherent = []
    incoherent = []
    for g in groups:
        # oscillation of the center, and of the particles around the center
        start, end = initial[v][g].mean(), final[v][g].mean()
        coherent.append(tune_shift(start, end, tune[v]))
        incoherent.append(tune_shift(initial[v][g] - start, final[v][g] - end, tune[v]))
    results[f"coherent_{v}"] = np.array(coherent).tolist()
    results[f"incoherent_{v}"] = np.array(incoherent).tolist()

with open("results.json", "w") as f:
    json.dump(results, f)

# clean shutdown
sim.finalize()
