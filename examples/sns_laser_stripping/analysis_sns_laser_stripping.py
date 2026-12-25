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

with open("laser_stripping.json") as f:
    results = json.load(f)

npart = 10_000


def efficiency(runs):
    return np.array([run["proton"] for run in runs])


# kinematics
kin_energy = 982.0  # MeV
gamma = 1.0 + kin_energy / 939.29408852
beta = math.sqrt(1.0 - gamma**-2)

print("Angle of the laser and dispersion for zero frequency spread")
# excitation from level 1 to 3: 102.57 nm in the rest frame of the atom
angle = math.acos((355.0 / (102.573 * gamma) - 1.0) / beta)
print(f"  angle={results['resonance_angle']:.3f} degrees")
print(f"  D'={results['dispersion_prime']:.3f}")
assert np.isclose(results["resonance_angle"], math.degrees(angle), atol=2.0e-3)
# angle in the experiment
assert np.isclose(results["resonance_angle"], 37.5, atol=0.05)

print("Charge states")
for run in results["tailored"] + results["without"] + results["angle_scan"]:
    assert run["Hminus"] == 0.0  # the first magnet is strong enough
    assert np.isclose(run["H0"] + run["proton"], 1.0, rtol=1.0e-5)

print("Efficiency as a function of the laser power")
tailored = efficiency(results["tailored"])
without = efficiency(results["without"])
for power, e1, e0 in zip(results["powers"], tailored, without):
    print(f"  {power * 1.0e-6:.1f} MW: {e1:.3f}, with D'=0: {e0:.3f}")
# simulations for the experiment at 1 MW and 2 MW, S. Cousineau et al., Phys. Rev. Accel. Beams 20,
# 120402 (2017), Fig. 10
assert np.allclose(tailored[2:], [0.905, 0.955], rtol=0.0, atol=0.1)
assert np.allclose(without[2:], [0.745, 0.835], rtol=0.0, atol=0.1)


def expect(measured, expected):
    """Compare with results for 100,000 particles: 5 standard deviations"""
    expected = np.array(expected)
    sigma = np.sqrt(expected * (1.0 - expected) * (1.0 / npart + 1.0e-5))
    assert np.all(np.abs(measured - expected) < 5.0 * sigma + 1.0e-3)


expect(tailored, [0.2152, 0.5011, 0.8391, 0.9147])
expect(without, [0.1621, 0.3887, 0.7081, 0.8193])

print("Efficiency as a function of the angle of the laser")
scan = efficiency(results["angle_scan"])
for change, e in zip(results["angles"], scan):
    print(f"  {change:+.2f} degrees: {e:.3f}")
# the resonance has a width of 0.1 degrees
assert np.argmax(scan) == 3
expect(scan, [0.000, 0.040, 0.490, 0.840, 0.483, 0.039, 0.000])

print("Protons at 1 MW")
run = results["tailored"][2]
py = run["mean_py"][1]
kick = math.sqrt(run["sigma_py"][1] ** 2 - run["sigma_py"][0] ** 2)
print(
    f"  mean angle: {py * 1.0e3:.3f} mrad, from stripping: {kick * 1.0e3:.3f} mrad rms"
)
for plane in ["x", "y"]:
    emittance = [e * beta * gamma * 1.0e6 for e in run[f"emittance_{plane}"]]
    print(
        f"  normalized emittance in {plane}: {emittance[0]:.2f} to {emittance[1]:.2f} um"
    )
# no mean deflection, and an angular spread of about 1 mrad from the random positions at which
# the particles lose their electrons
assert abs(py) < 0.1e-3
assert np.isclose(kick, 1.19e-3, rtol=0.05)
