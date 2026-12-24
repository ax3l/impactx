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

turns = results["turns"]
beta, gamma = results["beta"], results["gamma"]
circumference = results["circumference"]
T = circumference / (beta * c0)  # s
omega0 = 2.0 * math.pi / T
energy = gamma * results["mass_eV"]  # eV
R, Q = results["shunt_impedance"], results["quality_factor"]
tune, sigma = results["synchrotron_tune"], results["sigma"]


def track(case):
    """Independent tracking of the arrival time in s and the energy in eV

    The voltage of the cavities is the sum over the wakefields of all particles in front, without
    a grid, and of all previous turns.
    """
    t = np.array(results["initial_t"]) / c0 + case["phase"] / omega0
    E = -np.array(results["initial_pt"]) * beta * gamma * results["mass_eV"]
    slip = results["slip"] * T / (beta**2 * energy)

    alpha = math.pi * case["resonance"] / Q
    omega = math.sqrt((2.0 * math.pi * case["resonance"]) ** 2 - alpha**2)
    s = -alpha - 1j * omega
    charge = results["protons"] * e_SI / len(t)
    wake = -2.0 * alpha * R * (1.0 - 1j * alpha / omega) * charge
    one_turn = np.exp(s * T)

    voltage = None  # of the previous turns, when the reference particle passes
    centers = np.zeros(turns)
    for turn in range(turns):
        t = t + slip * E
        E = E + case["generator"] * np.sin(omega0 * t)

        order = np.argsort(t)
        phasor = np.exp(s * t[order])
        passed = np.cumsum(wake / phasor)
        if voltage is None:
            # the same beam in all turns before the first one
            voltage = passed[-1] * one_turn / (1.0 - one_turn)
        E[order] += ((voltage + passed) * phasor - 0.5 * wake).real
        voltage = (voltage + passed[-1]) * one_turn
        centers[turn] = np.mean(t)
    return centers, voltage


def oscillation(centers):
    """Growth rate per turn and tune of the oscillation, and the amplitude at its start"""
    x = np.arange(len(centers))
    # center of the oscillation from turn to turn, for an equation of second order
    step = 50
    basis = np.array(
        [centers[step:-step], np.ones(len(centers) - 2 * step), centers[: -2 * step]]
    )
    a, _, b = np.linalg.lstsq(basis.T, centers[2 * step :], rcond=None)[0]
    root = np.roots([1.0, -a, -b])[0]
    rate = np.log(root) / step
    basis = np.array([np.ones_like(x), np.exp(rate * x).real, np.exp(rate * x).imag])
    fit = np.linalg.lstsq(basis.T, centers, rcond=None)[0]
    return rate.real, abs(rate.imag) / (2.0 * math.pi), math.hypot(fit[1], fit[2])


def growth_rate(case):
    """Growth rate per turn from the resistance at the synchrotron sidebands"""
    f_r = case["resonance"]
    rate = 0.0
    for n in np.arange(-50, 51):
        omega = (n + tune) * omega0
        f = abs(omega) / (2.0 * math.pi)
        resistance = (R / (1.0 + 1j * Q * (f_r / f - f / f_r))).real
        rate += omega * resistance * math.exp(-((omega * sigma) ** 2))
    current = results["protons"] * e_SI / T
    return (
        results["slip"]
        * circumference
        * current
        / (4.0 * math.pi * beta**3 * c0 * energy * tune)
        * rate
    )


rates = {}
for name, case in results["cases"].items():
    centers = np.array(case["moments"])[:, 0] / c0
    rates[name], simulated_tune, amplitude = oscillation(centers)
    print(
        f"{name}: growth rate {rates[name]:.3e} per turn, tune {simulated_tune:.3e}, "
        f"amplitude {1.0e9 * amplitude:.2f} ns at the start"
    )
    if not case["memory"]:
        continue

    expected, voltage = track(case)
    error = np.abs(centers - expected).max()
    print(f"    largest difference to the independent tracking: {1.0e9 * error:.2e} ns")
    print(f"    growth rate from the sidebands: {growth_rate(case):.3e} per turn")
    print(f"    voltage: {complex(*case['voltage']):.1f} V, expected: {voltage:.1f} V")

    assert error < 2.0e-3 * amplitude
    assert abs(complex(*case["voltage"]) - voltage) < 5.0e-3 * abs(voltage)
    assert np.isclose(rates[name], growth_rate(case), rtol=0.1)

# The oscillation is unstable for cavities that are tuned below the RF frequency, and damped for
# cavities that are tuned above it. The energy is below the transition energy.
assert rates["tuned below"] > 0.0 > rates["tuned above"]
# without the memory of the cavities, the amplitude does not change
for name in ("tuned below", "tuned above"):
    assert abs(rates[f"{name}, periodic current"]) < 0.1 * abs(rates[name])
