#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

from impactx import ImpactX, distribution, elements, twiss

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# H- beam behind the third drift tube linac tank
ref = sim.beam.ref
ref.set_charge_qe(-1.0).set_mass_MeV(939.294).set_kin_energy_MeV(39.8)
bunch_charge_C = 38.0e-3 / 402.5e6
npart = 50000  # number of macro particles

bg = ref.beta_gamma
distr = distribution.Gaussian(
    **twiss(
        alpha_x=0.0,
        beta_x=2.0,
        emitt_x=0.3e-6 / bg,
        alpha_y=0.0,
        beta_y=2.0,
        emitt_y=0.3e-6 / bg,
        alpha_t=0.0,
        beta_t=5.0,
        emitt_t=0.4e-6 / bg,
    )
)
sim.add_particles(bunch_charge_C, distr, npart)

# A vacuum window of 5 mm carbon stops half of the energy of the beam. The reference particle
# keeps its energy, thus the drift behind the window is exact in the energy deviation.
sim.lattice.extend(
    [
        elements.BeamMonitor("before", backend="h5"),
        elements.Collimator(
            name="window", ds=0.005, material="carbon", action="absorb"
        ),
        elements.BeamMonitor("behind", backend="h5"),
        elements.ExactDrift(ds=0.1),
        elements.BeamMonitor("downstream", backend="h5"),
    ]
)

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
