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
from impactx import ImpactX, distribution, elements, twiss

wien_filter = {
    "length": 0.5,  # m, of the field map
    "half_width": 0.008,  # m, of the field map
    "plate_length": 0.3,  # m
    "fringe_sigma": 0.015,  # m, rms length of the fringe fields
    "spin_angle": 90.0,  # degrees
}


def filter_field(num_xy=17, num_z=201):
    """Crossed electric field in x and magnetic field in y, with the same profile on the axis

    Each longitudinal Fourier component is continued to the whole bore with hyperbolic functions,
    which fulfill Maxwell's equations. Without fringe fields at the sides, the electric field does
    not depend on y, and the magnetic field does not depend on x.

    @return field map for elements.FieldMap3D, with a maximum of one on the axis
    """
    length = wien_filter["length"]
    half_width = wien_filter["half_width"]
    x = np.linspace(-half_width, half_width, num_xy)
    z = np.linspace(-0.5 * length, 0.5 * length, num_z)
    period = 2.0 * length

    transverse = np.full((num_xy, num_z), wien_filter["plate_length"] / period)
    axial = np.zeros((num_xy, num_z))
    for n in range(1, 70):
        k = 2.0 * math.pi * n / period
        amplitude = 4.0 / (k * period) * math.sin(0.5 * k * wien_filter["plate_length"])
        amplitude *= math.exp(-0.5 * (k * wien_filter["fringe_sigma"]) ** 2)
        transverse += amplitude * np.outer(np.cosh(k * x), np.cos(k * z))
        axial -= amplitude * np.outer(np.sinh(k * x), np.sin(k * z))

    shape = (num_xy, num_xy, num_z)
    return dict(
        ds=length,
        xmin=-half_width,
        xmax=half_width,
        ymin=-half_width,
        ymax=half_width,
        ex=np.broadcast_to(transverse[:, np.newaxis, :], shape),
        ez=np.broadcast_to(axial[:, np.newaxis, :], shape),
        by=np.broadcast_to(transverse[np.newaxis, :, :], shape),
        bz=np.broadcast_to(axial[np.newaxis, :, :], shape),
    )


sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.spin = True

# domain decomposition & space charge mesh
sim.init_grids()

# electrons from a photocathode gun
ref = sim.beam.ref
ref.set_species("electron").set_kin_energy_MeV(0.130)
anomaly = ref.gyromagnetic_anomaly
bunch_charge_C = 0.4e-12
npart = 10000  # number of macro particles

emitt = 0.3e-6 / ref.beta_gamma  # normalized rms emittance: 0.3 mm mrad
distr = distribution.Gaussian(
    **twiss(
        beta_x=1.0,
        beta_y=1.0,
        beta_t=1.0,
        emitt_x=emitt,
        emitt_y=emitt,
        emitt_t=1.0e-6,
        alpha_x=0.0,
        alpha_y=0.0,
        alpha_t=0.0,
    )
)
# the spins point along the beam
spin = distribution.SpinvMF(0.0, 0.0, 0.9)
sim.add_particles(bunch_charge_C, distr, npart, spin)

# magnetic field for the spin angle; the forces of both fields cancel for v = E / B
c = 299792458.0  # m/s
gamma, beta = ref.gamma, ref.beta
rigidity = ref.beta_gamma * c / ref.qm_ratio_SI  # T m
b_length = -math.radians(wien_filter["spin_angle"]) * rigidity * gamma / (1.0 + anomaly)
b_field = b_length / wien_filter["plate_length"]  # T
wien = elements.FieldMap3D(
    name="wien",
    **filter_field(),
    bscale=b_field,
    escale=beta * b_field * ref.qm_ratio_SI / c,  # E q / (m c^2) in 1/m
    aperture_x=wien_filter["half_width"],
    aperture_y=wien_filter["half_width"],
    int_order=4,
    mapsteps=10,
    nslice=10,
)

if amr.ParallelDescriptor.IOProcessor():
    print(f"fields: {b_field * 1e3:.3f} mT, {beta * c * b_field * 1e-6:.3f} MV/m")
    with open("wien_filter.json", "w") as f:
        json.dump(
            {
                **wien_filter,
                "anomaly": anomaly,
                "gamma": gamma,
                "b_field": b_field,
                "qm_ratio_SI": ref.qm_ratio_SI,
            },
            f,
        )

monitor = elements.BeamMonitor("monitor", backend="h5")
sim.lattice.extend([monitor, wien, monitor])

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
