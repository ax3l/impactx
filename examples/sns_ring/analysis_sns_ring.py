#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import glob
import math
import re

import numpy as np
import openpmd_api as io
import pandas as pd
from scipy.integrate import trapezoid


def read_time_series(file_pattern):
    """Read in all CSV files from each MPI rank (and potentially OpenMP
    thread). Concatenate into one Pandas dataframe."""

    def read_file(file_pattern):
        for filename in glob.glob(file_pattern):
            df = pd.read_csv(filename, delimiter=r"\s+")
            if "step" not in df.columns:
                step = int(re.findall(r"[0-9]+", filename)[0])
                df["step"] = step
            yield df

    return pd.concat(read_file(file_pattern), axis=0, ignore_index=True)


def tunes(R):
    """Fractional tunes from a one-turn map of (x, px, y, py)"""
    out = []
    for i in (0, 2):
        mu = math.acos(0.5 * (R[i, i] + R[i + 1, i + 1]))
        mu = mu if R[i, i + 1] > 0.0 else 2.0 * math.pi - mu
        out.append(mu / (2.0 * math.pi))
    return np.array(out)


# Linear optics without space charge.
# Reference: PyORBIT3, commit 61031b9a, TEAPOT_MATRIX_Lattice.getRingParametersDict()
R = np.loadtxt("transfer_map.txt")
Q0 = tunes(R)
sin_mu = np.sin(2.0 * np.pi * Q0)
beta = np.array([R[0, 1], R[2, 3]]) / sin_mu
alpha = 0.5 * np.array([R[0, 0] - R[1, 1], R[2, 2] - R[3, 3]]) / sin_mu
print(f"fractional tunes: {Q0}, beta: {beta} m, alpha: {alpha}")
assert np.allclose(Q0, [0.1754673015, 0.1756069849], rtol=0.0, atol=1.0e-5)
assert np.allclose(beta, [12.6202282, 11.4700566], rtol=1.0e-4)
assert np.allclose(alpha, [0.0379374958, 0.0417046857], rtol=0.0, atol=1.0e-4)

# one-turn map with space charge, from the particles: the force in a KV beam is linear
series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
initial = series.iterations[steps[0]].particles["beam"].to_df()
final = series.iterations[steps[-1]].particles["beam"].to_df()
initial = initial.set_index("id").sort_index()
final = final.set_index("id").sort_index()
assert len(initial) == 10000
assert initial.index.equals(final.index)  # no particle is lost

columns = ["position_x", "momentum_x", "position_y", "momentum_y"]
fit = np.linalg.lstsq(
    initial[columns].to_numpy(), final[columns].to_numpy(), rcond=None
)
Q = tunes(fit[0].T)

# Expected shift of the incoherent tunes, to first order in the charge
#   dQ_x = - 1 / (4 pi) * integral of beta_x * 2 K / (a (a + b)) ds,
# with the generalized perveance K, and the edge a = 2 sigma_x and b = 2 sigma_y of the KV beam
beam = read_time_series("diags/reduced_beam_characteristics.*")
ref = read_time_series("diags/ref_particle.*")
gamma = ref["gamma"].iloc[0]
beta_ref = math.sqrt(1.0 - 1.0 / gamma**2)
r_p = 1.5346982671888944e-18  # classical proton radius, m
line_density = 2.0e13 / (beta_ref * 150.0)  # 1/m
K = 2.0 * line_density * r_p / (beta_ref**2 * gamma**3)

expected = []
for u, v in (("x", "y"), ("y", "x")):
    a, b = 2.0 * beam[f"sigma_{u}"], 2.0 * beam[f"sigma_{v}"]
    beta_u = beam[f"sigma_{u}"] ** 2 / beam[f"emittance_{u}"]
    integrand = beta_u * 2.0 * K / (a * (a + b))
    expected.append(-trapezoid(integrand, beam["s"]) / (4.0 * math.pi))

print(f"tune shift from space charge: {Q - Q0}, expected: {expected}")
assert np.allclose(Q - Q0, expected, rtol=0.03, atol=0.0)

# linear space charge forces keep the emittances
for u in ("x", "y"):
    growth = beam[f"emittance_{u}"].iloc[-1] / beam[f"emittance_{u}"].iloc[0]
    print(f"emittance growth in {u}: {growth}")
    assert np.isclose(growth, 1.0, atol=1.0e-3)
