#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

from impactx import ImpactX, distribution, twiss
from impactx.linac import LinacLattice

sim = ImpactX()

# set numerical parameters and IO control
sim.max_level = 0
sim.n_cell = [16, 16, 16]
sim.particle_shape = 2  # B-spline order
sim.space_charge = "3D"
sim.poisson_solver = "fft"
sim.dynamic_size = True
sim.prob_relative = [1.1]
sim.slice_step_diagnostics = True

# domain decomposition & space charge mesh
sim.init_grids()

# proton beam from the RFQ: 62.5 mA in every bucket of 352.21 MHz
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.272).set_kin_energy_MeV(3.62)
bunch_charge_C = 62.5e-3 / 352.21e6
npart = 20000  # number of macro particles

# rms emittances in m, and Twiss parameters of the planes (x, x'), (y, y') and (z, z')
#   (z, z') is related to (c*t, pt) by beta and gamma of the reference particle
distr = distribution.Gaussian(
    **twiss(
        alpha_x=-0.051805615,
        beta_x=0.20954703,
        emitt_x=2.875304356e-6,
        alpha_y=-0.30984478,
        beta_y=0.37074849,
        emitt_y=2.861819261e-6,
        alpha_t=-0.48130325,
        beta_t=0.92564505 / ref.beta_gamma**2,
        emitt_t=4.079614269e-6 * ref.gamma**2,
    )
)
sim.add_particles(bunch_charge_C, distr, npart)

# lattice: medium energy beam transport and four tanks of the drift tube linac
linac = LinacLattice.from_xml("ess_mebt_dtl.xml")

# The RF cavities are timed to the reference particle. Space charge kicks are at most 2 cm apart.
sim.lattice.extend(linac.build(ref, gap_model="constant", ds_max=0.02, apertures=False))

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
