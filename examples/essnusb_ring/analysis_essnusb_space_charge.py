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

r_p = 1.5346982671888944e-18  # classical proton radius, m

with open("results.json") as f:
    results = json.load(f)

gamma = results["gamma"]
beta = math.sqrt(1.0 - 1.0 / gamma**2)
circumference = results["circumference"]

# groups of neighbors along the beam: line density in 1/m
length = np.array(results["length"])
line_density = results["protons"] / length.size / length

for v in ("x", "y"):
    # Tune shift of the particles in a round K-V beam that fills the ring with the local line
    # density. For small oscillations of the beam, the walls of a round pipe do not change it.
    expected = -r_p * line_density * circumference
    expected /= 2.0 * math.pi * results["emittance"] * beta**2 * gamma**3

    shift = np.array(results[f"incoherent_{v}"])
    mean = shift.mean(axis=1)
    largest = -np.percentile(shift, 0.1)
    print(
        f"tune shift in {v}: center {mean[20]:.4f}, expected {expected[20]:.4f}, "
        f"ends {mean[0]:.4f} and {mean[-1]:.4f}, largest {-largest:.4f}"
    )

    # the line density changes too much within the first and last group
    assert np.allclose(mean[2:-2], expected[2:-2], rtol=0.02, atol=0.0)
    assert np.allclose(mean[[1, -2]], expected[[1, -2]], rtol=0.05, atol=0.0)

    # lower line density at the ends of the beam
    assert np.all(mean[[0, -1]] > 0.7 * mean[20])

    # Reference: ESSnuSB conceptual design report, Figure 4.10: tune spread less than 0.05
    assert largest < 0.05

    # Tune shift for the oscillation of the center of the beam. A beam does not push its own
    # center, and only the image charges on the walls of the pipe contribute:
    #   E = lambda / (2 pi eps0) * offset / pipe_radius^2 for small offsets
    expected = -r_p * line_density * (circumference / (2.0 * math.pi)) ** 2
    expected /= results["tune"][v] * beta**2 * gamma**3 * results["pipe_radius"] ** 2

    # mean of the groups with a constant line density
    coherent = np.mean(results[f"coherent_{v}"][2:-2])
    expected = np.mean(expected[2:-2])
    print(f"coherent tune shift in {v}: {coherent:.6f}, expected {expected:.6f}")
    assert np.isclose(coherent, expected, rtol=0.03, atol=0.0)
