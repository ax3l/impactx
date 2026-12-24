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
import openpmd_api as io

c0 = 299792458.0
e_SI = 1.602176634e-19
eps0 = 8.8541878188e-12

with open("results.json") as f:
    results = json.load(f)

gamma = results["gamma"]
beta = math.sqrt(1.0 - gamma**-2)
mc2 = results["mass_MeV"] * 1.0e6  # eV
circumference = results["circumference"]
T = circumference / (beta * c0)  # s


def track(second_harmonic=True, collective=True):
    """Independent tracking of the longitudinal coordinates: arrival time in s and energy in eV

    The space charge is the derivative of the current, and the resonator is solved in the time
    domain for the periodic current.
    """
    nbins = 1024
    dt = T / nbins
    time_grid = dt * np.arange(nbins)
    g = results["geometry_factor"]
    space_charge = circumference * g / (4.0 * math.pi * eps0 * (gamma * beta * c0) ** 2)

    # wake function of the resonator, summed over all previous turns
    R, Q, f_r = (
        results["resonator"][k]
        for k in ("shunt_impedance", "quality_factor", "resonance")
    )
    damping = math.pi * f_r / Q
    s = -damping + 1j * np.sqrt((2.0 * math.pi * f_r) ** 2 - damping**2)
    phasor = np.exp(s * time_grid) / (1.0 - np.exp(s * T))
    wake = 2.0 * damping * R * (phasor.real - damping / s.imag * phasor.imag)
    wake[0] -= damping * R  # half of the value without delay
    wake_spectrum = np.fft.rfft(wake)
    # the harmonics of the simulation
    harmonics = np.arange(nbins // 2 + 1)
    cut = harmonics <= 64
    omega = 2.0 * math.pi * harmonics / T

    t, E = np.zeros(0), np.zeros(0)
    for turn in range(results["turns"]):
        t_new, pt_new = results["injected"][turn]
        t = np.append(t, np.array(t_new) / c0)
        E = np.append(E, -np.array(pt_new) * beta * gamma * mc2)

        slip = [-r / (beta * gamma * mc2) / c0 for r in results["R56"]]
        t = t + slip[0] * E

        V1, V2 = (
            np.interp(turn * T, results["ramp"], results[k])
            for k in ("voltage_h1", "voltage_h2")
        )
        E = E + V1 * np.sin(2.0 * math.pi * t / T)
        if second_harmonic:
            E = E - V2 * np.sin(4.0 * math.pi * t / T)

        if collective:
            position = (t / dt) % nbins
            k = position.astype(int) % nbins
            w = position - np.floor(position)
            number = np.bincount(k, 1.0 - w, nbins)
            number += np.bincount((k + 1) % nbins, w, nbins)
            current = number * results["protons_per_particle"] * e_SI / dt
            spectrum = np.fft.rfft(current) * cut
            spectrum[0] = 0.0
            voltage = np.fft.irfft(
                1j * omega * space_charge * spectrum - wake_spectrum * dt * spectrum,
                nbins,
            )
            E = E + (1.0 - w) * voltage[k] + w * voltage[(k + 1) % nbins]

        t = t + slip[1] * E
    return t, E


def properties(t, E):
    """rms length and energy spread, peak current, and fraction of the beam in the gap"""
    phase = (t / T + 0.5) % 1.0 - 0.5
    density = np.histogram(phase, bins=40, range=(-0.5, 0.5))[0]
    peak = results["protons_per_particle"] * e_SI * density.max() / (T / 40)
    in_gap = np.mean(np.abs(phase) > 0.5 * (1.0 - 250.0e-9 / T))
    return np.std(phase) * T * 1.0e9, np.std(E) * 1.0e-6, peak, in_gap


# beam at the end of the accumulation
series = io.Series("diags/openPMD/accumulated.h5", io.Access.read_only)
beam = series.iterations[list(series.iterations)[-1]].particles["beam"].to_df()
t = beam["position_t"].to_numpy().astype(float) / c0
E = -beam["momentum_t"].to_numpy().astype(float) * beta * gamma * mc2
assert len(t) == sum(len(t_new) for t_new, _ in results["injected"])

names = ("rms length [ns]", "energy spread [MeV]", "peak current [A]", "in gap")
cases = {
    "ImpactX": properties(t, E),
    "independent tracking": properties(*track()),
    "without impedance and space charge": properties(*track(collective=False)),
    "without second harmonic": properties(*track(second_harmonic=False)),
}
for case, values in cases.items():
    print(f"{case}: ", ", ".join(f"{n}: {v:.4f}" for n, v in zip(names, values)))

simulated = cases["ImpactX"]
reference = cases["independent tracking"]
assert np.allclose(simulated[:2], reference[:2], rtol=1.0e-2)
assert np.isclose(simulated[2], reference[2], rtol=3.0e-2)
# the collective effects are visible: the current distribution is flatter with them
assert simulated[2] < 0.9 * cases["without impedance and space charge"][2]
# the gap is free of particles for the extraction
assert simulated[3] == 0.0
