#!/usr/bin/env python3
#
# Copyright 2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import numpy as np
import openpmd_api as io
from scipy.integrate import trapezoid
from scipy.special import erf

from impactx import Config

with open("chicane.json") as f:
    results = json.load(f)

# reference orbit: the bump has the height of the one in magnets with hard edges, and is closed
x, z = np.array(results["orbit"]).T
print(
    f"orbit bump: {x.max() * 1e3:.3f} mm (hard edges: {results['bump_height'] * 1e3:.3f})"
)
print(f"at the exit: {x[-1] * 1e6:.1f} um, {results['angle_out'] * 1e6:.1f} urad")
assert math.isclose(x.max(), results["bump_height"], abs_tol=5.0e-5)
assert abs(x[-1]) < 1.5e-4
assert abs(results["angle_out"]) < 3.0e-5

hard_edge, field_map = results["hard_edge"], results["field_map"]
R0, R1 = np.array(hard_edge["R"]), np.array(field_map["R"])
print("linear map of the chicane, field map minus hard edges")
print(np.array2string(R1 - R0, precision=5, suppress_small=True))

# the linear map from the field map is symplectic
J = np.kron(np.eye(3), np.array([[0.0, 1.0], [-1.0, 0.0]]))
atol = 1.0e-10 if Config.precision == "DOUBLE" else 1.0e-6  # rounding errors
np.testing.assert_allclose(R1.T @ J @ R1, J, rtol=0.0, atol=atol)

# The orbit bump is close to the edge of the poles: the gradient dBy/dx on the orbit is a
# quadrupole error, which magnets with hard edges do not have.
z_fine = np.linspace(z[0], z[-1], 4001)
x_fine = np.interp(z_fine, z, x)


def edge(u):
    return 0.5 * (1.0 + erf(u / (math.sqrt(2.0) * results["fringe"])))


def edge_slope(u):
    fringe = results["fringe"]
    return np.exp(-0.5 * (u / fringe) ** 2) / (math.sqrt(2.0 * math.pi) * fringe)


w = results["half_width"]
profile_slope = edge_slope(x_fine + w) - edge_slope(x_fine - w)
gradient = np.zeros_like(z_fine)
for start, end, curvature in results["edges"]:
    zz = z_fine - results["margin"]
    gradient += curvature * profile_slope * (edge(zz - start) - edge(zz - end))
k1l = trapezoid(gradient, z_fine)
print(f"integrated quadrupole error: {k1l:.4e} 1/m")
assert k1l < -1.0e-3
assert math.isclose(R1[1, 0] - R0[1, 0], -k1l, rel_tol=0.05)
assert math.isclose(R1[3, 2] - R0[3, 2], k1l, rel_tol=0.05)

# it shifts the tunes of the ring by 1/(4 pi) times the integral of beta * k1
R_up = np.array(results["R_upstream"])
for plane, i, sign in [("x", 0, 1.0), ("y", 2, -1.0)]:
    beta, alpha = hard_edge[f"beta_{plane}"], hard_edge[f"alpha_{plane}"]
    sigma = np.array([[beta, -alpha], [-alpha, (1.0 + alpha**2) / beta]])
    M = R_up[i : i + 2, i : i + 2]
    sigma = M @ sigma @ M.T
    # the chicane is nearly a drift
    beta = sigma[0, 0] + 2.0 * sigma[0, 1] * z_fine + sigma[1, 1] * z_fine**2
    expected = sign * trapezoid(beta * gradient, z_fine) / (4.0 * math.pi)
    shift = field_map[f"tune_{plane}"] - hard_edge[f"tune_{plane}"]
    print(
        f"tune {plane}: {field_map[f'tune_{plane}']:.5f}, "
        f"shift {shift:.5f} (first order: {expected:.5f})"
    )
    assert abs(expected) > 1.0e-3
    assert math.isclose(shift, expected, rel_tol=0.1)


def emittances(iteration):
    beam = iteration.particles["beam"].to_df()
    ret = []
    for plane in "xy":
        cov = np.cov(beam[f"position_{plane}"], beam[f"momentum_{plane}"])
        ret.append(math.sqrt(np.linalg.det(cov)))
    return len(beam), np.array(ret)


# tracking is stable and conserves the emittances, although the magnets are nonlinear
series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
num_first, first = emittances(series.iterations[steps[0]])
num_last, last = emittances(series.iterations[steps[-1]])
print(f"emittances after {results['turns']} turns: {first} -> {last}")
assert num_first == num_last == 1000
np.testing.assert_allclose(last, first, rtol=1.0e-2)
