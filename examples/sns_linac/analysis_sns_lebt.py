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
from scipy.special import iv

from impactx import Config

with open("lebt.json") as f:
    lebt = json.load(f)

is_double = Config.precision == "DOUBLE"
length = lebt["length"]
sigma = lebt["lens_sigma"]
charge_mass = lebt["charge_qe"] / lebt["mass_MeV"]
gamma0 = 1.0 + lebt["kin_energy_MeV"] / lebt["mass_MeV"]
beta_gamma0 = math.sqrt(gamma0**2 - 1.0)

# Fourier components of the lenses, and of the steering field of the second one
k = math.pi / length * np.arange(1, 25)
gauss = (
    2.0 / length * math.sqrt(2.0 * math.pi) * sigma * np.exp(-0.5 * (k * sigma) ** 2)
)
lens = [gauss * np.sin(k * center) for center in lebt["lens_center"]]
v0 = 1.0e-3 * charge_mass * np.dot(lebt["lens_kV"], lens)
steering = 1.0e-3 * charge_mass * np.outer(lebt["steering_kV_m"], lens[1])


def electric_field(x, y, z):
    """Electric field times q/(m c^2) in 1/m, for arrays of particles"""
    r = np.maximum(np.hypot(x, y), 1.0e-9)
    kr = np.outer(k, r)
    f1 = 2.0 * iv(1, kr) / kr
    d = np.outer(steering[0], x) + np.outer(steering[1], y)
    radial = d * 2.0 * iv(2, kr) / r**2 - (v0 * k)[:, None] * iv(1, kr) / r
    sine, cosine = np.sin(k * z), np.cos(k * z)
    ex, ey = [
        sine @ (steering[i][:, None] * f1 + radial * u) for i, u in [(0, x), (1, y)]
    ]
    ez = -(k * cosine) @ (v0[:, None] * iv(0, kr) - d * f1)
    return ex, ey, ez


def equation_of_motion(z, u):
    """Motion of particles in x, y, c t and the momenta in m c, and gamma"""
    x, y, ct, ux, uy, gamma = u.reshape(6, -1)
    uz = np.sqrt(gamma**2 - 1.0 - ux**2 - uy**2)
    ex, ey, ez = electric_field(x, y, z)
    energy = (ex * ux + ey * uy) / uz + ez
    return np.concatenate(
        [ux / uz, uy / uz, gamma / uz, ex * gamma / uz, ey * gamma / uz, energy]
    )


def integrate(particles):
    return (
        solve_ivp(
            equation_of_motion,
            (0.0, length),
            particles.ravel(),
            method="DOP853",
            rtol=1.0e-10,
            atol=1.0e-11,
        )
        .y[:, -1]
        .reshape(6, -1)
    )


# beam at the entrance and exit
series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
columns = [f"{record}_{d}" for d in "xyt" for record in ["position", "momentum"]]
beams = []
for step in (steps[0], steps[-1]):
    beam = (
        series.iterations[step].particles["beam"].to_df().set_index("id").sort_index()
    )
    beams.append(beam[columns].to_numpy(dtype=np.float64).T)
first, last = beams
assert first.shape == last.shape, "particles are lost"

# the lenses do not change the energy of any particle
rtol, atol = (1.0e-8, 0.0) if is_double else (0.0, 1.0e-6)
np.testing.assert_allclose(last[5], first[5], rtol=rtol, atol=atol)

# orbits in the analytical field, relative to a particle that stays on the axis
sample = slice(None, None, first.shape[1] // 100)
x, px, y, py, t, pt = first[:, sample]
start = np.array(
    [x, y, t, px * beta_gamma0, py * beta_gamma0, gamma0 - pt * beta_gamma0]
)
x, y, ct, ux, uy, _ = integrate(start)
on_axis = solve_ivp(
    lambda z, u: [
        1.0 / math.sqrt(1.0 - (gamma0 - v0 @ np.sin(k * z)) ** -2),
    ],
    (0.0, length),
    [0.0],
    method="DOP853",
    rtol=1.0e-11,
    atol=1.0e-12,
).y[0, -1]
expected = np.array([x, ux / beta_gamma0, y, uy / beta_gamma0, ct - on_axis])
error = np.abs(last[:5, sample] - expected).max(axis=1)
size = np.abs(expected).max(axis=1)
print("orbits: largest error in x, px, y, py, t and largest value")
print(error)
print(size)
rtol = 1.0e-4 if is_double else 1.0e-3
assert np.all(error < rtol * size)

# the linear map, from orbits close to the axis without the steering field
steering[:] = 0.0
step = 1.0e-5
start = np.zeros((6, 5))
start[5] = gamma0
start[0, 1] = start[1, 2] = step
start[3, 3] = start[4, 4] = step * beta_gamma0
end = integrate(start)
expected = (end - end[:, :1])[[0, 3, 1, 4]][:, [1, 3, 2, 4]] / step
expected[[1, 3]] /= beta_gamma0
R = np.array(lebt["R"])[:4, :4]
print("linear map:")
print(R)
# relative error of the second derivative of cubic splines: about (h / sigma)^2 / 12 = 2e-4, for
# the distance h = 0.45 mm of the grid points and the length sigma of the lenses
np.testing.assert_allclose(R, expected, rtol=0.0, atol=3.0e-4 * np.abs(expected).max())

# the beam is focused, and the steering field deflects it
angle = [last[i].mean() for i in (1, 3)]
rms = [beam[i].std() for i in (0, 2) for beam in beams]
print(f"deflection: {angle[0] * 1e3:.2f} mrad in x, {angle[1] * 1e3:.2f} mrad in y")
print(f"rms size in x: from {rms[0] * 1e3:.2f} mm to {rms[1] * 1e3:.2f} mm")
assert angle[0] < -5.0e-3
assert angle[1] > 5.0e-3
