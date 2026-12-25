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

c0 = 299792458.0
e_SI = 1.602176634e-19

with open("results.json") as f:
    results = json.load(f)

npart = results["npart"]
growth = {}
for name, beam in results["beams"].items():
    turns = len(beam["real"])
    gamma, tune, beta_x = beam["gamma"], beam["tune"], beam["beta_x"]
    beta = math.sqrt(1.0 - gamma**-2)
    energy_eV = 1.0e6 * gamma * beam["mass_MeV"]
    f0 = beta * c0 / beam["circumference"]
    R, Q, f_r = beam["shunt_impedance"], beam["quality_factor"], beam["resonance"]

    # Independent tracking, which sums the wakefields of all particles without a grid.
    # The wake function of a unit charge with a unit offset is the imaginary part of
    # w0 exp(-rate * tau).
    omega_r = 2.0 * math.pi * f_r
    damping = omega_r / (2.0 * Q)
    omega = math.sqrt(omega_r**2 - damping**2)
    w0 = omega_r**2 * R / (Q * omega)
    rate = damping - 1j * omega
    charge = results["protons"] * e_SI / npart

    # normalized coordinates a = x + i (beta px + alpha x), ordered in time
    u = (np.arange(npart) + 0.5) / npart - 0.5  # passage time in turns
    wave = np.exp(2j * np.pi * (results["harmonic"] + tune) * u)
    a = 1.0e-4 / wave
    decay = np.exp(-rate * u / f0)
    rotation = np.exp(-2j * np.pi * tune)
    v = 0.0  # voltage from the previous turns, at the passage of the reference particle
    amplitude = np.zeros(turns, dtype=complex)
    for turn in range(turns):
        amplitude[turn] = np.mean(a * wave)
        induced = w0 * charge * np.cumsum(a.real / decay)
        # the wake function is zero for a particle on itself
        voltage = (decay * (v + induced)).imag
        v = (v + induced[-1]) * np.exp(-rate / f0)
        a = (a + 1j * beta_x * voltage / (beta**2 * energy_eV)) * rotation

    simulated = np.array(beam["real"]) + 1j * np.array(beam["imag"])
    difference = np.abs(simulated - amplitude).max() / np.abs(amplitude).max()
    # The deflecting voltage is the imaginary part of v here, and the real part in the element.
    difference_voltage = abs(complex(*beam["voltage"]) - 1j * np.conj(v)) / abs(v)

    # theory: impedance at the frequency of the slow wave
    frequency = -(results["harmonic"] + tune) * f0
    Z = f_r / frequency * R / (1.0 + 1j * Q * (f_r / frequency - frequency / f_r))
    current = results["protons"] * e_SI * f0
    expected = beta_x * current * Z.real / (2.0 * beta**2 * energy_eV)

    # growth rate per turn, after the voltage has built up
    start = 50
    fit = np.polyfit(np.arange(start, turns), np.log(np.abs(simulated[start:])), 1)
    growth[name] = fit[0]
    print(
        f"{name} (tune {tune:.4f}, beta_x {beta_x:.2f} m): wave at {1e-6 * frequency:.3f} MHz, "
        f"Re Z = {1e-3 * Z.real:.2f} kOhm/m\n"
        f"  growth time {1.0 / fit[0]:.1f} turns, expected {1.0 / expected:.1f}\n"
        f"  difference to an independent tracking: {difference:.1e}, voltage "
        f"{difference_voltage:.1e}"
    )
    assert math.isclose(fit[0], expected, rel_tol=1.5e-2)
    assert difference < 1.0e-4
    assert difference_voltage < 1.0e-3

# The rods in the cavities damp the mode, but also make it wider and shift it. They only help if
# the wave is at the resonance of the normal cavities.
assert growth["damped, tune 6.315"] < 0.4 * growth["normal, tune 6.315"]
assert growth["damped, lattice tune"] > growth["normal, lattice tune"]
