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
t = np.array(results["t"])

# groups of neighbors along the beam, and their line density in 1/m
groups = np.array_split(np.arange(t.size), 40)
center = np.array([t[g].mean() for g in groups])
length = np.array([beta * (t[g[-1]] - t[g[0]]) for g in groups])
line_density = results["protons"] / len(groups) / length

for v in ("x", "y"):
    # Tune shift of a round K-V beam that fills the ring with the local line density
    expected = -r_p * line_density * results["circumference"]
    expected /= 2.0 * math.pi * results["emittance"] * beta**2 * gamma**3

    shift = np.array(results[f"tune_shift_{v}"])
    mean = np.array([shift[g].mean() for g in groups])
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
