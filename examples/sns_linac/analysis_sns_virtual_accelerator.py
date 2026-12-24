#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import json

import numpy as np

from impactx import Config

with open("virtual_accelerator.json") as f:
    r = json.load(f)

c0 = 299792458.0  # m/s
mc2 = 939.294  # MeV
bunch_frequency = 402.5e6  # Hz
n = len(r["bpms"])
positions = np.array(r["bpm_positions"])

# the beam arrives with the design energy and without losses
print(f"energy: {r['energy']} MeV, current: {r['current']} A")
# In single precision, the reference energy (gamma) is rounded by up to 0.1 keV in every gap.
rtol = 1.0e-6 if Config.precision == "DOUBLE" else 3.0e-4
assert np.isclose(r["energy"], 7.521073, rtol=rtol)
assert np.isclose(r["current"], 38.0e-3, rtol=5.0e-3)

# a corrector does not change the orbit in front of it
response = np.array(r["response"])
for i, s in enumerate(r["corrector_positions"]):
    upstream = np.tile(positions <= s, 2)
    assert np.all(response[upstream, i] == 0.0)

# the orbit is corrected in all monitors behind the first corrector
before, after = np.array(r["orbit_before"]), np.array(r["orbit_after"])
corrected = np.tile(np.arange(n) > 0, 2)
rms_before = np.sqrt(np.mean(before[corrected] ** 2))
rms_after = np.sqrt(np.mean(after[corrected] ** 2))
print(f"rms orbit: before {rms_before * 1e3} mm, after {rms_after * 1e3} mm")
assert rms_before > 1.0e-3
assert rms_after < 0.05e-3

# Phase scan of the buncher: time of flight to the first monitor behind it
i = int(np.argmax(positions > r["cavity_position"]))
phases = np.array(r["scan_phases"])
arrival = np.unwrap(np.array(r["arrival"])[:, i])
fit = np.linalg.lstsq(
    np.column_stack([np.ones_like(phases), np.cos(phases), np.sin(phases)]),
    arrival,
    rcond=None,
)[0]
amplitude = np.hypot(fit[1], fit[2])

gamma = 1.0 + 2.5 / mc2
beta = np.sqrt(1.0 - 1.0 / gamma**2)
k = 2.0 * np.pi * r["bpm_frequency"] / (beta * c0)
distance = positions[i] - r["cavity_position"]
voltage = amplitude / (k * distance) * beta**2 * gamma**3 * mc2

# The average over the length of the bunch lowers the voltage. The signal amplitude of the monitor
# is lowered by the same effect, at the frequency of the monitor.
harmonic = r["bpm_frequency"] / bunch_frequency
voltage /= (r["bpm_amplitudes"][i] / r["current"]) ** (1.0 / harmonic**2)
print(f"buncher voltage from the phase scan: {voltage * 1e3} kV, lattice file: 75 kV")
assert np.isclose(voltage, 75.0e-3, rtol=0.05)

# rms size and profile of the wire scanner
x, profile = np.array(r["wire_x_histogram"]).T
mean = np.average(x, weights=profile)
sigma = np.sqrt(np.average((x - mean) ** 2, weights=profile))
print(f"wire scanner: rms size {r['wire_x_sigma']} m, from the profile {sigma} m")
assert np.isclose(sigma, r["wire_x_sigma"], rtol=0.02)
assert np.isclose(np.sum(profile) * bunch_frequency, 38.0e-3, rtol=5.0e-3)
