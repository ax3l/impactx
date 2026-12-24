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
from scipy.integrate import solve_ivp

from impactx import Config

with open("wien_filter.json") as f:
    run = json.load(f)

is_double = Config.precision == "DOUBLE"
c = 299792458.0  # m/s
length = run["length"]
plate_length = run["plate_length"]
G = run["anomaly"]
gamma0 = run["gamma"]
beta_gamma0 = math.sqrt(gamma0**2 - 1.0)
beta0 = beta_gamma0 / gamma0
b0 = run["b_field"] * run["qm_ratio_SI"] / c  # B q / (m c) in 1/m

# Fourier components of the profile on the axis
period = 2.0 * length
k = 2.0 * math.pi / period * np.arange(1, 70)
amplitude = 4.0 / (k * period) * np.sin(0.5 * k * plate_length)
amplitude *= np.exp(-0.5 * (k * run["fringe_sigma"]) ** 2)


def profile(u, z):
    """Transverse and axial component of a field at the transverse position u"""
    ku = np.outer(k, u)
    return (
        plate_length / period + (amplitude * np.cos(k * z)) @ np.cosh(ku),
        -(amplitude * np.sin(k * z)) @ np.sinh(ku),
    )


def equation_of_motion(z, w):
    """Orbits x, y, c t with the momenta in m c, gamma, and spins (Thomas-BMT equation)"""
    x, y, _, *u, gamma = w[:-3]
    u = np.array([u[0], u[1], np.sqrt(gamma**2 - 1.0 - u[0] ** 2 - u[1] ** 2)])
    s = w[-3:]
    e, b = np.zeros((2, 3, len(x)))
    e[0], e[2] = beta0 * b0 * np.array(profile(x, z))
    b[1], b[2] = b0 * np.array(profile(y, z))

    v = u / gamma
    force = e + np.cross(v, b, axis=0)
    omega = -(
        (G + 1.0 / gamma) * b
        - G * gamma / (gamma + 1.0) * (v * b).sum(axis=0) * v
        - (G + 1.0 / (gamma + 1.0)) * np.cross(v, e, axis=0)
    )
    dt = 1.0 / v[2]
    return np.array(
        [
            v[0] * dt,
            v[1] * dt,
            dt,
            force[0] * dt,
            force[1] * dt,
            (v * e).sum(axis=0) * dt,
            *(np.cross(omega, s, axis=0) * dt),
        ]
    )


# beam at the entrance and exit
series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
columns = [f"{record}_{d}" for d in "xyt" for record in ["position", "momentum"]]
columns += ["spin_x", "spin_y", "spin_z"]
beams = []
for step in (steps[0], steps[-1]):
    beam = series.iterations[step].particles["beam"].to_df().set_index("id")
    beams.append(beam.sort_index()[columns].to_numpy(dtype=np.float64).T)
first, last = beams
assert first.shape == last.shape, "particles are lost"

# the polarization is turned from the direction of the beam into x
angle = math.degrees(math.atan2(last[6].mean(), last[8].mean()))
start = math.degrees(math.atan2(first[6].mean(), first[8].mean()))
polarization = [math.hypot(*beam[6:].mean(axis=1)) for beam in beams]
print(f"spin rotation: {angle - start:.3f} degrees (expected: {run['spin_angle']})")
print(f"polarization: from {polarization[0]:.6f} to {polarization[1]:.6f}")
assert math.isclose(angle - start, run["spin_angle"], abs_tol=0.1)
assert math.isclose(polarization[1], polarization[0], rel_tol=1.0e-3)

# the beam is not deflected
sigma_px = first[1].std()
assert abs(last[1].mean() - first[1].mean()) < 0.1 * sigma_px

# orbits and spins of single particles in the analytical fields
# the first one is on the axis: it is not deflected, and its spin is turned by the design angle
sample = first[:, :: first.shape[1] // 100]
x, px, y, py, t, pt = sample[:6]
w = np.array(
    [
        x,
        y,
        t,
        px * beta_gamma0,
        py * beta_gamma0,
        gamma0 - pt * beta_gamma0,
        *sample[6:],
    ]
)
on_axis = [0.0, 0.0, 0.0, 0.0, 0.0, gamma0, 0.0, 0.0, 1.0]
w = np.column_stack([on_axis, w])
shape = w.shape
w = (
    solve_ivp(
        lambda z, w: equation_of_motion(z, w.reshape(shape)).ravel(),
        (-0.5 * length, 0.5 * length),
        w.ravel(),
        method="DOP853",
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    .y[:, -1]
    .reshape(shape)
)
np.testing.assert_allclose(w[[0, 1, 3, 4], 0], 0.0, atol=1.0e-11)
# the energy and the field in the file are rounded in single precision
np.testing.assert_allclose(
    w[6:, 0], [1.0, 0.0, 0.0], rtol=0.0, atol=1.0e-9 if is_double else 1.0e-6
)

expected = np.array(
    [w[0], w[3] / beta_gamma0, w[1], w[4] / beta_gamma0, w[2] - w[2, 0]]
    + [(gamma0 - w[5]) / beta_gamma0, *w[6:]]
)[:, 1:]
error = np.abs(last[:, :: first.shape[1] // 100] - expected).max(axis=1)
size = np.abs(expected).max(axis=1)
print("largest error of single particles, and largest value:")
for name, *values in zip(
    ["x", "px", "y", "py", "t", "pt", "sx", "sy", "sz"], error, size
):
    print(f"{name:3s} {values[0]:.2e} {values[1]:.2e}")
rtol = 1.0e-6 if is_double else 1.0e-3
assert np.all(error < rtol * size)
