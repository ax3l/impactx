#!/usr/bin/env python3
#
# Copyright 2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json

import numpy as np
import openpmd_api as io

c0 = 299792458.0
e_SI = 1.602176634e-19

with open("detuning.json") as f:
    run = json.load(f)

beta = np.sqrt(1.0 - run["gamma"] ** -2)
energy = run["gamma"] * run["mass_MeV"] * 1.0e6  # eV
period = run["circumference"] / (beta * c0)  # s

# beam in front of the kickers in the first and in the last turn
series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
assert len(steps) == run["turns"]
beams = []
for step in (steps[0], steps[-1]):
    beam = series.iterations[step].particles["beam"].to_df().set_index("id")
    beams.append(beam.sort_index())
first, last = beams
assert len(first) == len(last) == run["npart"]
turns = len(steps) - 1

# Gradient of the deflecting voltage of the kickers in V/m along the bunch: the sum over the
# wakefields of the protons in front of a particle and in all previous turns.
# The wake function of a resonator is
#   omega_r^2 R / (Q omega) exp(-omega_r tau / (2 Q)) sin(omega tau) .
R, Q = run["kickers"]["shunt_impedance"], run["kickers"]["quality_factor"]
omega_r = 2.0 * np.pi * run["kickers"]["resonance"]
omega = omega_r * np.sqrt(1.0 - 0.25 / Q**2)
s = -0.5 * omega_r / Q + 1j * omega
time = first["position_t"].to_numpy(dtype=float) / c0
bins = np.linspace(time.min(), time.max(), 401)
tau = bins[:, np.newaxis] - time[np.newaxis, :]
turn = np.exp(s * period)
wakes = np.where(tau > 0.0, 1.0, 0.0) + turn / (1.0 - turn)
wakes = (np.exp(np.where(tau > -period, s * tau, 0.0)) * wakes).imag
charge = e_SI * run["protons"] / run["npart"]
gradient = charge * omega_r**2 * R / (Q * omega) * wakes.sum(axis=1)
gradient = np.interp(time, bins, gradient)

# tune shift for an impedance without frequency dependence and the peak of the current
peak_current = 1.5 * e_SI * run["protons"] / (time.max() - time.min())

for plane, factor in run["detuning"].items():
    optics = run["optics"][plane]
    amplitudes = []
    for beam in beams:
        q = beam[f"position_{plane}"].to_numpy(dtype=float)
        p = beam[f"momentum_{plane}"].to_numpy(dtype=float)
        amplitudes.append(q + 1j * (optics["beta"] * p + optics["alpha"] * q))
    # phase advance without the one of the ring
    advance = np.angle(
        amplitudes[1]
        * np.conj(amplitudes[0])
        * np.exp(2j * np.pi * optics["tune"] * turns)
    )
    shift = -advance / (2.0 * np.pi * turns)

    # tune of the ring with a thin defocusing quadrupole
    strength = factor * gradient / (beta**2 * energy)  # 1/m
    mu = 2.0 * np.pi * optics["tune"]
    cos_mu = np.cos(mu) + 0.5 * optics["beta"] * strength * np.sin(mu)
    fractional = np.arccos(cos_mu) / (2.0 * np.pi)
    if np.sin(mu) < 0.0:
        fractional = 1.0 - fractional
    expected = fractional - optics["tune"] % 1.0

    # average over the particles that arrive at the same time
    mean = shift.reshape(-1, 100).mean(axis=1)
    mean_expected = expected.reshape(-1, 100).mean(axis=1)
    error = np.abs(mean - mean_expected).max()
    low_frequency = -factor * optics["beta"] * R / Q * peak_current
    low_frequency /= 4.0 * np.pi * beta**2 * energy
    print(
        f"tune shift in {plane}: {mean[0]:.2e} at the head, {mean[-1]:.2e} at the tail, "
        f"largest shift {mean[np.abs(mean).argmax()]:.2e} "
        f"(peak current: {low_frequency:.2e}), largest error {error:.1e}"
    )
    assert error < 5.0e-3 * np.abs(expected).max()

    # The wavelength of the resonance is short compared to the bunch: the tune shift follows the
    # current, and particles between the head and the tail have a spread of tunes.
    peak = mean[np.abs(mean).argmax()]
    assert np.isclose(peak, low_frequency, rtol=0.05)
    assert np.sign(peak) == -np.sign(factor)
    assert max(abs(mean[0]), abs(mean[-1])) < 0.5 * abs(peak)
