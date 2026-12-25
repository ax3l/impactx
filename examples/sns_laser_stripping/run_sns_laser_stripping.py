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

import amrex.space3d as amr
from impactx import Config, ImpactX, elements

c = 299792458.0  # m/s

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle: a negative hydrogen ion
kin_energy_MeV = 982.0
ref = sim.beam.ref
ref.set_species("Hminus").set_kin_energy_MeV(kin_energy_MeV)
beta = ref.beta

# Four permanent dipole magnets: a corrector and a stripper magnet in front of the interaction
# point, and a stripper magnet and a corrector behind it. The correctors cancel the mean deflection
# of the ions and of the protons. The field is horizontal, so that the particles are deflected in
# the vertical direction. It does not depend on y: then, Bx + i Bz is an analytic function of
# z + i x.
ds = 0.8  # m
edge = 15.6e-3  # m
magnets = [  # field in T, center and length in m
    (-0.46, 0.170, 0.036),
    (1.52, 0.245, 0.066),
    (-1.52, 0.555, 0.066),
    (1.39, 0.633, 0.060),
]
half_width = 0.012  # m
x = np.linspace(-half_width, half_width, 13)
y = np.linspace(-half_width, half_width, 5)
X, Y, Z = np.meshgrid(x, y, np.linspace(0.0, ds, 401), indexing="ij")
u = Z + 1j * X
field = sum(
    0.5
    * b
    * (
        np.tanh((u - center + 0.5 * length) / edge)
        - np.tanh((u - center - 0.5 * length) / edge)
    )
    for b, center, length in magnets
)

# UV laser pulses that excite the atoms to the third level
laser_size = 1.1e-3 / 4.0  # rms size in m
laser_divergence = 2.4e-3 / 4.0  # rms divergence in rad
stripping = elements.LaserStripping(
    name="stripping",
    ds=ds,
    xmin=-half_width,
    xmax=half_width,
    ymin=-half_width,
    ymax=half_width,
    bx=field.real,
    bz=field.imag,
    laser_z=0.5 * ds,
    laser_wavelength=355.0e-9,
    laser_level=3,
    laser_power=1.0e6,
    laser_sigma_x=laser_size,
    laser_sigma_y=laser_size,
    laser_sigma_t=50.0e-12 * c / 2.355,  # 50 ps full width at half maximum
    laser_curvature_x=laser_divergence / laser_size,
    laser_curvature_y=laser_divergence / laser_size,
)
sim.lattice.append(stripping)

# ion beam at the interaction point
npart = 10_000
emittance = 0.3e-6 / ref.beta_gamma  # m, geometric
beta_x = 20.0  # m
sigma_y = 0.1e-3  # m
offset_y = -0.115e-3  # m, against the displacement in the first two magnets
sigma_t = 10.0e-12 * c  # m
delta = 2.0e-4  # relative momentum spread


def track(dispersion_prime, power, angle=None):
    """Strip a beam

    Parameters
    ----------
    dispersion_prime : float
        derivative of the dispersion function at the interaction point
    power : float
        peak power of the laser in W
    angle : float, optional
        angle of the laser in degrees, for the reference particle by default

    Returns
    -------
    dict
        the fraction of the particles in each charge state, and moments of the proton beam
    """
    stripping.laser_power = power
    stripping.laser_angle = angle
    stripping.reset_counts()

    sim.beam.clear(keep_mass=True, keep_charge=True)
    ref = sim.beam.ref
    ref.set_species("Hminus").set_kin_energy_MeV(kin_energy_MeV)

    # each MPI rank creates its part of the beam
    rank, nranks = 0, 1
    if Config.have_mpi:
        rank = amr.ParallelDescriptor.MyProc()
        nranks = amr.ParallelDescriptor.NProcs()
    n = npart // nranks + (1 if rank < npart % nranks else 0)
    rng = np.random.default_rng([1, rank])
    x, y, t, px, py, dp = rng.normal(size=(6, n))
    x *= math.sqrt(emittance * beta_x)
    px *= math.sqrt(emittance / beta_x)
    y = offset_y + sigma_y * y
    py *= emittance / sigma_y
    t *= sigma_t
    dp *= delta
    px += dispersion_prime * dp
    pt = 1.0 / beta - np.sqrt(1.0 / beta**2 + 2.0 * dp + dp**2)

    # back to the start of the element
    pz = np.sqrt((1.0 + dp) ** 2 - px**2 - py**2)
    x -= 0.5 * ds * px / pz
    y -= 0.5 * ds * py / pz
    t -= 0.5 * ds * ((1.0 / beta - pt) / pz - 1.0 / beta)
    sim.beam.add_n_particles(
        x, y, t, px, py, pt, ref.qm_ratio_SI, w=np.full(n, 1.0e8 / npart)
    )
    before = sim.beam.beam_moments()

    sim.track_particles()

    after = sim.beam.beam_moments()
    counts = stripping.counts()
    result = {name: count / 1.0e8 for name, count in counts.items()}
    for name in ["mean_y", "mean_py", "sigma_py", "emittance_x", "emittance_y"]:
        result[name] = [before[name], after[name]]
    return result


dispersion_prime = -(beta + math.cos(math.radians(stripping.angles(ref)[0]))) / (
    math.sin(math.radians(stripping.angles(ref)[0]))
)
powers = [0.1e6, 0.3e6, 1.0e6, 2.0e6]  # W
results = {
    "resonance_angle": stripping.angles(ref)[0],
    "dispersion_prime": dispersion_prime,
    "powers": powers,
    "tailored": [track(dispersion_prime, power) for power in powers],
    "without": [track(0.0, power) for power in powers],
    "angles": [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2],
}
results["angle_scan"] = [
    track(dispersion_prime, 1.0e6, results["resonance_angle"] + angle)
    for angle in results["angles"]
]

if not Config.have_mpi or amr.ParallelDescriptor.IOProcessor():
    with open("laser_stripping.json", "w") as f:
        json.dump(results, f, indent=2)

# clean shutdown
sim.finalize()
