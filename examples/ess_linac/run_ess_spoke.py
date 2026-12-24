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
from impactx import ImpactX, distribution, elements, push, twiss

c = 299792458.0  # m/s
freq = 352.21e6  # Hz
wavelength = c / freq
bore_radius = 0.028  # m

# double-spoke cavity: three gaps with alternating fields on the axis
cavity = {
    "length": 1.0,  # m
    "gap_distance": 0.25 * wavelength,  # m, for a velocity of 0.5 c
    "gap_sigma": 0.045,  # m, rms length of the field in a gap
    "gaps": [-0.8, 1.0, -0.8],
    "asymmetry": 0.35,  # the spokes break the rotational symmetry
}


def spoke_field(num_xy=29, num_z=101):
    """Electric and magnetic field of a double-spoke cavity without rotational symmetry

    Each longitudinal Fourier component of the field on the axis is continued to the whole bore
    with modified Bessel functions, which fulfill Maxwell's equations.

    @return field map for elements.FieldMap3D, normalized to the field in the central gap
    """
    x = np.linspace(-bore_radius, bore_radius, num_xy)
    z = np.linspace(-0.5 * cavity["length"], 0.5 * cavity["length"], num_z)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.maximum(np.hypot(X, Y), 1.0e-9)
    k = 2.0 * np.pi / wavelength
    sigma = cavity["gap_sigma"]
    period = 1.5 * cavity["length"]

    e = np.zeros((3, num_xy, num_xy, num_z))
    cb = np.zeros((2, num_xy, num_xy, num_z))
    for n in range(50):
        kz = 2.0 * np.pi * n / period
        gaps = sum(
            v * math.cos(kz * i * cavity["gap_distance"])
            for i, v in zip([-1, 0, 1], cavity["gaps"])
        )
        amplitude = (2.0 if n > 0 else 1.0) * math.sqrt(2.0 * math.pi) * sigma / period
        amplitude *= gaps * math.exp(-0.5 * (kz * sigma) ** 2)

        # F = I0(kr r) + q I2(kr r) cos(2 theta) and its derivatives in x and y
        kr = np.sqrt(complex(kz**2 - k**2))
        q = cavity["asymmetry"]
        d2 = X**2 - Y**2
        g0 = kr * iv(1, kr * r) / r
        g2 = q * iv(2, kr * r) / r**2
        g3 = q * kr * iv(3, kr * r) / r**3 * d2
        f = iv(0, kr * r) + g2 * d2
        df_dx = X * (g0 + 2.0 * g2 + g3)
        df_dy = Y * (g0 - 2.0 * g2 + g3)

        axial = amplitude * np.cos(kz * z)
        radial = amplitude * kz / kr**2 * np.sin(kz * z)
        e[0] += (df_dx[..., np.newaxis] * radial).real
        e[1] += (df_dy[..., np.newaxis] * radial).real
        e[2] += (f[..., np.newaxis] * axial).real
        cb[0] += (k / kr**2 * df_dy[..., np.newaxis] * axial).real
        cb[1] -= (k / kr**2 * df_dx[..., np.newaxis] * axial).real

    return dict(
        ds=cavity["length"],
        xmin=-bore_radius,
        xmax=bore_radius,
        ymin=-bore_radius,
        ymax=bore_radius,
        ex=e[0],
        ey=e[1],
        ez=e[2],
        cbx=cb[0],
        cby=cb[1],
    )


sim = ImpactX()

# set numerical parameters and IO control
sim.particle_shape = 2  # B-spline order
sim.space_charge = "Ellipsoid3D"
sim.slice_step_diagnostics = True

# domain decomposition & space charge mesh
sim.init_grids()

# proton beam: 62.5 mA in every bucket of 352.21 MHz
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.272).set_kin_energy_MeV(89.8)
bunch_charge_C = 62.5e-3 / freq
npart = 10000  # number of macro particles

fields = spoke_field()
peak_field = 18.0  # MV/m, in the central gap
phase_sync = -20.0  # deg, relative to the maximum energy gain


def advance(probe, el):
    """Track a copy of a reference particle through an element"""
    probe = probe.copy()
    probe.sedge = probe.s  # entrance of the element
    for _ in range(el.nslice):
        push(probe, el)
    return probe


def add_cavity(lattice, probe, name):
    """Add a cavity with the synchronous phase for the reference particle

    @param probe reference particle at the entrance
    @return reference particle at the exit, and maximum energy gain in MeV
    """
    el = elements.FieldMap3D(
        name=name,
        **fields,
        escale=peak_field / ref.mass_MeV,
        freq=freq,
        aperture_x=bore_radius,
        aperture_y=bore_radius,
        int_order=4,
        mapsteps=2,
        nslice=10,
    )

    def energy_gain(phase):
        el.phase = phase
        return advance(probe, el).kin_energy_MeV - probe.kin_energy_MeV

    # the energy gain is nearly proportional to the cosine of the phase
    crest = 0.0
    for _ in range(4):
        gains = [energy_gain(crest + d) for d in (-60.0, 0.0, 60.0)]
        crest += math.degrees(
            math.atan2(
                (gains[2] - gains[0]) * math.sin(math.radians(60.0)),
                2.0 * gains[1] - gains[0] - gains[2],
            )
        )
    max_gain = energy_gain(crest)
    el.phase = crest + phase_sync
    lattice.append(el)
    return advance(probe, el), max_gain


# two cryomodules with two cavities each, and quadrupole doublets in between
probe = ref.copy()
line, cavities = [], []
for module in range(2):
    for name, k in [("qf", 3.0), ("qd", -3.0)]:
        line.append(elements.ExactDrift(name=f"d_{name}_{module}", ds=0.2, nslice=2))
        line.append(elements.Quad(name=f"{name}_{module}", ds=0.25, k=k, nslice=3))
        probe = advance(advance(probe, line[-2]), line[-1])
    for i in range(2):
        line.append(elements.ExactDrift(name=f"d_{module}_{i}", ds=0.2, nslice=2))
        entrance = advance(probe, line[-1])
        probe, max_gain = add_cavity(line, entrance, f"spoke_{module}_{i}")
        R = elements.KnownElementsList(line[-1:]).transfer_map(entrance).to_numpy()
        cavities.append(
            {
                "phase": line[-1].phase,
                "t": entrance.t,
                "energy_in": entrance.kin_energy_MeV,
                "energy_out": probe.kin_energy_MeV,
                "max_gain": max_gain,
                "R": R.astype(float).tolist(),
            }
        )
sim.lattice.extend(line)

# beam: matched to the first cryomodule, without space charge
period = elements.KnownElementsList(line[: len(line) // 2])
R = period.transfer_map(ref).to_numpy().astype(float)
optics = {}
for plane, i in (("x", 0), ("y", 2), ("t", 4)):
    M = R[i : i + 2, i : i + 2]
    M /= math.sqrt(np.linalg.det(M))  # the beam is accelerated
    cos_mu = 0.5 * np.trace(M)
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), M[0, 1])
    optics[f"beta_{plane}"] = M[0, 1] / sin_mu
    optics[f"alpha_{plane}"] = 0.5 * (M[0, 0] - M[1, 1]) / sin_mu
emitt_n = 0.25e-6  # normalized rms emittance in x and y, m
distr = distribution.Waterbag(
    **twiss(
        **optics,
        emitt_x=emitt_n / ref.beta_gamma,
        emitt_y=emitt_n / ref.beta_gamma,
        emitt_t=0.36e-6 / ref.beta_gamma,
    )
)
sim.add_particles(bunch_charge_C, distr, npart)

if amr.ParallelDescriptor.IOProcessor():
    with open("spoke.json", "w") as f:
        json.dump(
            {
                "cavity": cavity,
                "peak_field": peak_field,
                "phase_sync": phase_sync,
                "freq": freq,
                "mass_MeV": ref.mass_MeV,
                "npart": npart,
                "cavities": cavities,
            },
            f,
        )

# run simulation
sim.track_particles()

# clean shutdown
sim.finalize()
