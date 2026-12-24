#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import math

import numpy as np

from impactx import ImpactX, distribution, elements, twiss

sim = ImpactX()

# set numerical parameters and IO control
sim.max_level = 0
sim.n_cell = [32, 32, 1]
sim.blocking_factor_x = [16]
sim.blocking_factor_y = [16]
sim.blocking_factor_z = [1]
sim.particle_shape = 2  # B-spline order
sim.space_charge = "2p5D"
sim.poisson_solver = "fft"
sim.dynamic_size = True
sim.prob_relative = [1.1]
sim.space_charge_num_longitudinal_bins = 3
sim.space_charge_apply_longitudinal_kick = False
sim.slice_step_diagnostics = True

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

# linear optics without space charge
R = sim.lattice.transfer_map(ref, fallback_identity_map=True).to_numpy()
np.savetxt("transfer_map.txt", R)
optics = {}
for plane, i in (("x", 0), ("y", 2)):
    cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
    optics[f"beta_{plane}"] = R[i, i + 1] / sin_mu
    optics[f"alpha_{plane}"] = 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu

# protons: matched transversely, uniform in the longitudinal position
bunch_charge_C = 2.0e13 * 1.602176634e-19
bunch_length = 150.0  # full length in c*t, m
emitt_t = 1.0e-9  # nearly no energy spread
distr = distribution.KVdist(
    **twiss(
        emitt_x=24.0e-6,
        emitt_y=24.0e-6,
        emitt_t=emitt_t,
        beta_t=bunch_length**2 / 12.0 / emitt_t,
        alpha_t=0.0,
        **optics,
    )
)
sim.add_particles(bunch_charge_C, distr, 10000)

# one turn, with output of the beam at the start and end
monitor = elements.BeamMonitor("monitor", backend="h5")
sim.lattice.clear()
sim.lattice.extend([monitor, *ring, monitor])
sim.track_particles()

# clean shutdown
sim.finalize()
