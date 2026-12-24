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

from impactx import ImpactX, amr, distribution, elements, twiss

pipe_radius = 0.1  # m
offset = {"x": 0.005, "y": 0.005}  # of the beam from the closed orbit, m
protons = 1.0e14
bunch_length = 150.0  # full length in c*t, m
emittance = 30.0e-6  # rms, m

sim = ImpactX()

# set numerical parameters and IO control
sim.n_cell = [32, 32, 1]
sim.blocking_factor_x = [16]
sim.blocking_factor_y = [16]
sim.blocking_factor_z = [1]
sim.particle_shape = 2  # B-spline order
sim.space_charge = "2p5D"
sim.poisson_solver = "fft"
sim.prob_relative = [1.1]
sim.space_charge_num_longitudinal_bins = 3
sim.space_charge_apply_longitudinal_kick = False
sim.space_charge_pipe_shape = "elliptical"
sim.space_charge_pipe_aperture_x = pipe_radius
sim.space_charge_pipe_aperture_y = pipe_radius
sim.diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.27231).set_kin_energy_MeV(800.0)

# lattice of the accumulator ring, without output in the beam position monitors
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
sim.lattice.clear()
sim.lattice.extend(ring)

# linear maps of (x, px, y, py) for all elements, without space charge
maps = np.array(
    [
        elements.KnownElementsList(element)
        .transfer_map(ref, fallback_identity_map=True)
        .to_numpy()[:4, :4]
        for element in ring
    ]
)

# Twiss functions at the start of the ring
R = np.eye(4)
for element_map in maps:
    R = element_map @ R
optics = {}
for u, i in (("x", 0), ("y", 2)):
    cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
    optics[f"beta_{u}"] = R[i, i + 1] / sin_mu
    optics[f"alpha_{u}"] = 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu

# protons: matched transversely, uniform in the longitudinal position, and with an offset
emitt_t = 1.0e-9  # nearly no energy spread
distr = distribution.KVdist(
    **twiss(
        emitt_x=emittance,
        emitt_y=emittance,
        emitt_t=emitt_t,
        beta_t=bunch_length**2 / 12.0 / emitt_t,
        alpha_t=0.0,
        mean_x=offset["x"],
        mean_y=offset["y"],
        **optics,
    )
)
sim.add_particles(protons * 1.602176634e-19, distr, 10000)


def center(sim):
    """Center of the beam in x, px, y, py"""
    beam = sim.beam.beam_moments()
    return [beam[f"mean_{u}"] for u in ("x", "px", "y", "py")]


# one turn
initial = center(sim)
sim.track_particles()
final = center(sim)

if sim.beam.total_number_of_particles() != 10000:
    raise RuntimeError("Particles are lost")

if amr.ParallelDescriptor.IOProcessor():
    results = {
        "protons": protons,
        "bunch_length": bunch_length,
        "pipe_radius": pipe_radius,
        "gamma": ref.gamma,
        "initial": initial,
        "final": final,
        "length": [element.ds for element in ring],
        "maps": maps.tolist(),
    }
    with open("results.json", "w") as f:
        json.dump(results, f)

# clean shutdown
sim.finalize()
