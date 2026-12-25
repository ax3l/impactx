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

c0 = 299792458.0  # m/s
r_e = 2.8179403205e-15  # classical radius of the electron, m

with open("results.json") as f:
    results = json.load(f)

growth = {}
frequencies = {}
for beam in results["beams"]:
    amplitude = []  # rms amplitude of the oscillation in a band for every turn
    last_turns = 0.0
    for turn in beam["turns"]:
        t = np.array(turn["t"]) / c0  # s
        density = np.array(turn["beam_line_density"])  # 1/m
        frequency = np.fft.rfftfreq(t.size, t[1] - t[0])

        # spectrum of the dipole moment of the bunch
        spectrum = np.zeros(frequency.size)
        for plane in ("x", "y"):
            center = np.array(turn[f"beam_mean_{plane}"]) * density / density.max()
            spectrum += np.abs(2.0 / t.size * np.fft.rfft(center)) ** 2
        band = (frequency > 90.0e6) & (frequency < 150.0e6)
        amplitude.append(math.sqrt(0.5 * np.sum(spectrum[band])))
        if len(amplitude) > len(beam["turns"]) - 5:
            last_turns = last_turns + spectrum

    # averages over 5 turns, which reduce the effect of the phase of the betatron oscillation
    first, last = (
        math.sqrt(np.mean(np.square(a))) for a in (amplitude[:5], amplitude[-5:])
    )
    above = frequency > 20.0e6
    mean_frequency = np.average(frequency[above], weights=last_turns[above])

    sigma_E = beam["sigma_E_MeV"]
    growth[sigma_E] = last / first
    frequencies[sigma_E] = mean_frequency
    print(
        f"rms energy spread {sigma_E} MeV: amplitude at 90 to 150 MHz in every turn in um\n  "
        + " ".join(f"{1e6 * a:.0f}" for a in amplitude)
        + f"\n  grows by a factor of {last / first:.1f}, mean frequency in the last turns "
        f"{1e-6 * mean_frequency:.0f} MHz"
    )

# frequency of the electrons in the bunch, where its density is largest
electron_frequency = (
    c0 * math.sqrt(2.0 * r_e * density.max()) / (2.0 * math.pi * results["beam_radius"])
)
print(f"Frequency of the electrons in the bunch: {1e-6 * electron_frequency:.0f} MHz")

# without an energy spread: unstable, below the largest frequency of the electrons
assert growth[0.0] > 10.0
assert 100.0e6 < frequencies[0.0] < electron_frequency

# the energy spread for 30% of the nominal RF voltage: slower
assert 2.0 < growth[2.1] < 0.6 * growth[0.0]

# the energy spread for the nominal RF voltage: stable
assert growth[3.8] < 2.0
