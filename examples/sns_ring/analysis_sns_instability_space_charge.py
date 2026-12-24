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
r_p = 1.5346982671888944e-18  # classical proton radius, m

with open("results.json") as f:
    results = json.load(f)


def theory(beam):
    """Amplitude of the wave in every turn from the linearized Vlasov equation

    The space charge force in a K-V beam is linear in the distance to the local center of the
    beam. It changes the tune of the particles, but not the motion of the center.
    """
    beta = math.sqrt(1.0 - beam["gamma"] ** -2)
    current = results["protons"] * e_SI * beta * c0 / beam["circumference"]
    E = beam["gamma"] * beam["mass_MeV"] * 1.0e6
    rate = beam["beta_y"] * current / (2.0 * beta**2 * E)  # per turn and Ohm/m
    frequency = results["harmonic"] + beam["tune"]
    assert frequency < 0.0
    Z = -complex(*results["impedance"]).conjugate()  # at a negative frequency
    # turns to grow by a factor of e without energy spread
    growth_time = 1.0 / (-rate * Z.real)

    tune_shift = 0.0
    if beam["space_charge"]:
        tune_shift = -r_p * results["protons"] / (2.0 * np.pi * results["emittance"])
        tune_shift /= beta**2 * beam["gamma"] ** 3
    rotation = np.exp(-2j * np.pi * tune_shift)  # per turn

    # Evolution of the wave without a change by the impedance and by the motion of the center:
    # it decays from the spread of the phase, and it rotates with the tune shift.
    turns = np.arange(len(beam["real"]))
    phase_spread = 2.0 * np.pi * frequency * beam["slip"] * beam["sigma_pt"]
    decay = np.exp(-0.5 * (phase_spread * turns) ** 2) * rotation**turns

    amplitude = decay.astype(complex)
    change = (1.0 - rate * Z) / rotation - 1.0
    for k in turns[1:]:
        amplitude[k] += change * np.sum(amplitude[:k] * decay[k:0:-1])
    return amplitude, growth_time, tune_shift


final = {}
for beam in results["beams"]:
    amplitude = np.abs(np.array(beam["real"]) + 1j * np.array(beam["imag"]))
    amplitude /= amplitude[0]
    expected, growth_time, tune_shift = theory(beam)
    expected = np.abs(expected)

    difference = np.abs(amplitude / expected - 1.0).max()
    print(
        f"space charge: {beam['space_charge']}, tune shift {tune_shift:.4f}, "
        f"final amplitude {amplitude[-1]:.4f}, expected {expected[-1]:.4f}, "
        f"largest relative difference {difference:.1e}"
    )
    final[beam["space_charge"]] = amplitude[-1]

    if beam["space_charge"]:
        # The growth is nearly as fast as without energy spread. The finite number of slices
        # reduces it.
        fit = np.polyfit(np.arange(amplitude.size), np.log(amplitude), 1)
        print(
            f"  growth time {1.0 / fit[0]:.1f} turns, expected without energy spread "
            f"{growth_time:.1f} turns"
        )
        assert math.isclose(1.0 / fit[0], growth_time, rel_tol=0.1)
        assert difference < 0.06
    else:
        assert difference < 0.03

# space charge removes the Landau damping
assert final[False] < 1.0
assert final[True] > 2.0
