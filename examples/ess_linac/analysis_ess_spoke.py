#!/usr/bin/env python3
#
# Copyright 2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import glob
import json
import math

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from impactx import Config

with open("spoke.json") as f:
    run = json.load(f)

cavity = run["cavity"]
c = 299792458.0  # m/s
k = 2.0 * math.pi * run["freq"] / c
mass = run["mass_MeV"]
sigma = cavity["gap_sigma"]
field = run["peak_field"] / mass * np.array(cavity["gaps"])  # 1/m
center = cavity["gap_distance"] * np.array([-1.0, 0.0, 1.0])
# relative strength of the transverse RF fields in x and y
asymmetry = 0.25 * cavity["asymmetry"] * np.array([1.0, -1.0])
strength = 0.5 + asymmetry


def equation_of_motion(z, u, phase):
    """Reference particle, and linear motion around it, in the analytical field

    On the axis, Ez is the sum of three Gaussian gaps. Close to it, Maxwell's equations give
    Ex = -a x dEz/dz cos(psi) and c By = -a x k Ez sin(psi), with a = 1/2 + q/4 in x and
    1/2 - q/4 in y, for the RF phase psi and the asymmetry q.
    """
    ct, gamma = u[:2]
    x, p = u[2:].reshape(2, 4)
    beta_gamma = math.sqrt(gamma**2 - 1.0)
    beta = beta_gamma / gamma
    psi = k * ct + phase
    gaps = field * np.exp(-0.5 * ((z - center) / sigma) ** 2)
    ez, dez = gaps.sum(), (-(z - center) / sigma**2 * gaps).sum()
    a = np.repeat(strength, 2)
    force = a * x * (-dez * math.cos(psi) + beta * k * ez * math.sin(psi))
    return [1.0 / beta, ez * math.cos(psi), *(p / beta_gamma), *(force / beta)]


# the energy is stored as gamma: rounding errors of the difference of two energies
eps = np.finfo(np.float64 if Config.precision == "DOUBLE" else np.float32).eps
energy_atol = 2.0 * float(eps) * mass

print("cavity: energy gain in MeV, and focusing in x and y in 1/m")
for i, cav in enumerate(run["cavities"]):
    gamma = 1.0 + cav["energy_in"] / mass
    beta_gamma = math.sqrt(gamma**2 - 1.0)
    start = [cav["t"], gamma, 1.0, 0.0, 1.0, 0.0, 0.0, beta_gamma, 0.0, beta_gamma]
    half = 0.5 * cavity["length"]
    solution = solve_ivp(
        equation_of_motion,
        (-half, half),
        start,
        args=(math.radians(cav["phase"]),),
        method="DOP853",
        rtol=1.0e-11,
        atol=1.0e-12,
        max_step=0.01,
    ).y[:, -1]
    gain = (solution[1] - gamma) * mass
    # momenta are relative to the one of the reference particle, before and after the cavity
    x, p = solution[2:].reshape(2, 4)
    p /= math.sqrt(solution[1] ** 2 - 1.0)
    expected = np.zeros((4, 4))
    expected[0, :2], expected[1, :2] = x[:2], p[:2]
    expected[2, 2:], expected[3, 2:] = x[2:], p[2:]

    R = np.array(cav["R"])
    print(
        f"{i}: {cav['energy_out'] - cav['energy_in']:.5f} (expected: {gain:.5f}), "
        f"{R[1, 0]:.5f} {R[3, 2]:.5f} "
        f"(expected: {expected[1, 0]:.5f} {expected[3, 2]:.5f})"
    )
    assert math.isclose(
        cav["energy_out"] - cav["energy_in"],
        gain,
        rel_tol=2.0e-5,
        abs_tol=energy_atol,
    )
    np.testing.assert_allclose(R[:4, :4], expected, rtol=0.0, atol=3.0e-5)

    # the synchronous phase is relative to the phase of the maximum energy gain
    assert math.isclose(
        gain,
        cav["max_gain"] * math.cos(math.radians(run["phase_sync"])),
        rel_tol=0.02,
    )
    # stronger in x than in y, in the ratio of the field strengths
    assert math.isclose(R[1, 0] / R[3, 2], strength[0] / strength[1], rel_tol=1.0e-2)

# beam: no particles are lost, and its mean energy follows the reference particle
beam = pd.concat(
    pd.read_csv(f, sep=r"\s+")
    for f in glob.glob("diags/reduced_beam_characteristics.*")
).sort_values("s")
ref = pd.concat(
    pd.read_csv(f, sep=r"\s+") for f in glob.glob("diags/ref_particle.*")
).sort_values("s")
first, last = beam.iloc[0], beam.iloc[-1]
energy = (ref.iloc[-1]["gamma"] - 1.0) * mass
print(f"energy after {last['s']:.2f} m: {energy:.4f} MeV")
# with space charge, the slices of the elements are tracked in two halves with smaller steps
# in single precision, gamma is rounded in each of them
rtol = 1.0e-6 if Config.precision == "DOUBLE" else 1.0e-5
assert math.isclose(energy, run["cavities"][-1]["energy_out"], rel_tol=rtol)
assert math.isclose(last["charge_C"], first["charge_C"], rel_tol=1.0e-12)
assert abs(last["mean_pt"]) < 2.0e-5

for plane in "xyt":
    growth = last[f"emittance_{plane}n"] / first[f"emittance_{plane}n"] - 1.0
    print(
        f"emittance growth in {plane}: {growth:.1%}, "
        f"rms size: {last[f'sigma_{plane}'] * 1e3:.2f} mm"
    )
    assert -0.005 < growth < 0.15
