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
from scipy.special import iv

import amrex.space3d as amr
from impactx import ImpactX, distribution, elements, twiss

# two electrostatic lenses between grounded electrodes
lebt = {
    "length": 0.12,  # m
    "half_width": 0.009,  # m, of the field map
    "lens_center": [0.036, 0.084],  # m
    "lens_sigma": 0.009,  # m, rms length of the potential on the axis
    "lens_kV": [-38.0, -40.0],  # potential on the axis
    "steering_kV_m": [
        60.0,
        -40.0,
    ],  # field on the axis from the split second lens in x and y
}


def lens_field(steering_kV_m, num_xy=41, num_z=121):
    """Electrostatic field of the lenses in MV/m

    Each longitudinal Fourier component of the potential on the axis is continued to the whole
    bore with modified Bessel functions, which fulfill Laplace's equation. The potential is zero
    at both ends.

    @param steering_kV_m steering field of the second lens on the axis in x and y
    @return field map for elements.FieldMap3D
    """
    length = lebt["length"]
    sigma = lebt["lens_sigma"]
    x = np.linspace(-lebt["half_width"], lebt["half_width"], num_xy)
    z = np.linspace(0.0, length, num_z)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.maximum(np.hypot(X, Y), 1.0e-9)

    e = np.zeros((3, num_xy, num_xy, num_z))
    for n in range(1, 25):
        k = math.pi * n / length
        gauss = 2.0 / length * math.sqrt(2.0 * math.pi) * sigma
        gauss *= math.exp(-0.5 * (k * sigma) ** 2)
        lens = [gauss * math.sin(k * center) for center in lebt["lens_center"]]
        # V = v0 I0(k r) - (ex x + ey y) 2 I1(k r) / (k r), times sin(k z)
        v0 = 1.0e-3 * np.dot(lebt["lens_kV"], lens)
        ex, ey = [1.0e-3 * lens[1] * steering for steering in steering_kV_m]
        g0 = v0 * k * iv(1, k * r) / r
        f1 = 2.0 * iv(1, k * r) / (k * r)
        g1 = 2.0 * iv(2, k * r) / r**2
        d = ex * X + ey * Y
        sine, cosine = np.sin(k * z), np.cos(k * z)
        e[0] += (-X * g0 + ex * f1 + X * d * g1)[..., np.newaxis] * sine
        e[1] += (-Y * g0 + ey * f1 + Y * d * g1)[..., np.newaxis] * sine
        e[2] += (-k * (v0 * iv(0, k * r) - d * f1))[..., np.newaxis] * cosine

    return dict(
        ds=length,
        xmin=-lebt["half_width"],
        xmax=lebt["half_width"],
        ymin=-lebt["half_width"],
        ymax=lebt["half_width"],
        ex=e[0],
        ey=e[1],
        ez=e[2],
    )


sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False

# domain decomposition & space charge mesh
sim.init_grids()

# H- ions from the ion source
ref = sim.beam.ref
ref.set_species("Hminus").set_kin_energy_MeV(65.0e-3)
bunch_charge_C = 38.0e-3 / 402.5e6  # charge per RF period of the linac
npart = 10000  # number of macro particles

emitt = 0.2e-6 / ref.beta_gamma  # normalized rms emittance: 0.2 mm mrad
distr = distribution.Waterbag(
    **twiss(
        beta_x=0.06,
        beta_y=0.06,
        beta_t=1.0,
        emitt_x=emitt,
        emitt_y=emitt,
        emitt_t=1.0e-9,
        alpha_x=-1.0,
        alpha_y=-1.0,
        alpha_t=0.0,
    )
)
sim.add_particles(bunch_charge_C, distr, npart)

# without a frequency, the electric field is static
settings = dict(
    name="lenses",
    escale=ref.charge_qe / ref.mass_MeV,  # from MV/m to 1/m
    aperture_x=lebt["half_width"],
    aperture_y=lebt["half_width"],
    int_order=4,
    # Slices are only needed for space charge. In single precision, the energy of the reference
    # particle is rounded to 0.1 keV after each of them.
    mapsteps=72,
    nslice=1,
)
lenses = elements.FieldMap3D(**lens_field(lebt["steering_kV_m"]), **settings)

# linear map of the lenses without steering
focusing = elements.FieldMap3D(**lens_field([0.0, 0.0]), **settings)
R = elements.KnownElementsList([focusing]).transfer_map(ref).to_numpy().astype(float)

if amr.ParallelDescriptor.IOProcessor():
    with open("lebt.json", "w") as f:
        json.dump(
            {
                **lebt,
                "mass_MeV": ref.mass_MeV,
                "charge_qe": ref.charge_qe,
                "kin_energy_MeV": ref.kin_energy_MeV,
                "R": R.tolist(),
            },
            f,
        )

monitor = elements.BeamMonitor("monitor", backend="h5")
sim.lattice.extend([monitor, lenses, monitor])

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
