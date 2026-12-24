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


def theory(beam):
    """Amplitude of the wave in every turn from the linearized Vlasov equation

    The change of the wave in the impedance decays after the turn, because particles with a
    different energy have a different revolution period.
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

    # decay of the wave from the spread of the phase after a number of turns
    turns = np.arange(len(beam["real"]))
    phase_spread = 2.0 * np.pi * frequency * beam["slip"] * beam["sigma_pt"]
    decay = np.exp(-0.5 * (phase_spread * turns) ** 2)

    amplitude = decay.astype(complex)
    for k in turns[1:]:
        amplitude[k] += -rate * Z * np.sum(amplitude[:k] * decay[k:0:-1])
    return amplitude, growth_time


ratios = []
for beam in results["beams"]:
    amplitude = np.array(beam["real"]) + 1j * np.array(beam["imag"])
    turns = np.arange(len(amplitude))
    # without the betatron oscillation from turn to turn
    amplitude *= np.exp(2j * np.pi * beam["tune"] * turns) / amplitude[0]
    expected, growth_time = theory(beam)

    difference = np.abs(amplitude - expected).max()
    ratios.append(abs(amplitude[-1]))
    print(
        f"energy spread {beam['sigma_E_MeV']} MeV: beta_y = {beam['beta_y']:.2f} m, "
        f"growth time without energy spread {growth_time:.1f} turns, final amplitude "
        f"{abs(amplitude[-1]):.4f}, expected {abs(expected[-1]):.4f}, "
        f"largest difference {difference:.1e}"
    )
    assert difference < 2.0e-2

    # Reference: Holmes et al., PAC09, FR5PFP041: 640 turns, for beta_y = 12.9 m
    assert math.isclose(growth_time, 640.0, rel_tol=1.0e-2)
    if beam["sigma_E_MeV"] == 0.0:
        fit = np.polyfit(turns, np.log(np.abs(amplitude)), 1)
        print(f"  growth time in the simulation: {1.0 / fit[0]:.1f} turns")
        assert math.isclose(1.0 / fit[0], growth_time, rel_tol=1.0e-2)

# the beam without energy spread is unstable, and the energy spread stabilizes it
assert ratios[0] > 2.0
assert ratios[1] < 1.0
