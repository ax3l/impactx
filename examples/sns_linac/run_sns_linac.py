#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

from impactx import ImpactX, distribution, elements, twiss
from impactx.linac import LinacLattice

sim = ImpactX()

# set numerical parameters and IO control
sim.particle_shape = 2  # B-spline order
sim.space_charge = "Ellipsoid3D"
sim.slice_step_diagnostics = True

# domain decomposition & space charge mesh
sim.init_grids()

# H- beam from the RFQ: 38 mA in every bucket of 402.5 MHz
ref = sim.beam.ref
ref.set_charge_qe(-1.0).set_mass_MeV(939.294).set_kin_energy_MeV(2.5)
bunch_charge_C = 38.0e-3 / 402.5e6
npart = 10000  # number of macro particles

# normalized rms emittances in m, and Twiss parameters of the planes (x, x'), (y, y') and (z, z')
#   dz/z' is related to c*dt/pt by beta and gamma of the reference particle
bg, beta, gamma = ref.beta_gamma, ref.beta, ref.gamma
distr = distribution.Waterbag(
    **twiss(
        alpha_x=-1.9620,
        beta_x=0.1831,
        emitt_x=0.21e-6 / bg,
        alpha_y=1.7681,
        beta_y=0.1620,
        emitt_y=0.21e-6 / bg,
        alpha_t=-0.0196,
        beta_t=0.5844 / bg**2,
        emitt_t=0.24153e-6 / bg,
    )
)
sim.add_particles(bunch_charge_C, distr, npart)

# lattice: medium energy beam transport and first drift tube linac tank
linac = LinacLattice.from_xml("sns_mebt_dtl1.xml")

# apertures of the chopper plates, full size 60 mm x 18 mm
chopper = elements.Aperture(
    aperture_x=30.0e-3, aperture_y=9.0e-3, shape="rectangular", name="chopper"
)

# The RF cavities are timed to the reference particle. Space charge kicks are at most 1 cm apart.
sim.lattice.extend(
    linac.build(
        ref,
        ds_max=0.01,
        insert={"MEBT:ChpPlt:Entr": chopper, "MEBT:ChpPlt:Exit": chopper},
    )
)

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
