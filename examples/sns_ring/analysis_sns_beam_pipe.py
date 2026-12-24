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

with open("results.json") as f:
    results = json.load(f)

# A beam does not push its own center, only its image charges on the walls do. For small offsets,
#   x'' = ... + K / b^2 * x,
# with the generalized perveance K and the radius b of the pipe.
gamma = results["gamma"]
beta_ref = math.sqrt(1.0 - 1.0 / gamma**2)
r_p = 1.5346982671888944e-18  # classical proton radius, m
line_density = results["protons"] / (beta_ref * results["bunch_length"])  # 1/m
K = 2.0 * line_density * r_p / (beta_ref**2 * gamma**3)
defocusing = K / results["pipe_radius"] ** 2

# one-turn maps for the center of the beam, without and with the walls
R = np.eye(4)
R_walls = np.eye(4)
for ds, element_map in zip(results["length"], results["maps"]):
    half_kick = np.eye(4)
    half_kick[1, 0] = half_kick[3, 2] = 0.5 * ds * defocusing
    R = np.array(element_map) @ R
    R_walls = half_kick @ np.array(element_map) @ half_kick @ R_walls

initial = np.array(results["initial"])
final = np.array(results["final"])
without = R @ initial
expected = R_walls @ initial

for u, i in (("x", 0), ("y", 2)):
    # shift of the coherent tune
    Q, Q_walls = (
        math.acos(0.5 * (M[i, i] + M[i + 1, i + 1])) / (2.0 * math.pi)
        for M in (R, R_walls)
    )
    print(f"coherent tune shift in {u}: {Q_walls - Q:.4f}")
    assert Q_walls - Q < -0.009

    # change of the center of the beam and its momentum after one turn
    plane = slice(i, i + 2)
    change = (final - without)[plane]
    expected_change = (expected - without)[plane]
    print(f"change of {u}, p{u} by the walls: {change}, expected {expected_change}")
    assert np.allclose(change, expected_change, rtol=0.05, atol=0.0)
