#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import numpy as np
import openpmd_api as io
from scipy.special import k1

npart = 50000
mass = 939.294  # MeV
kin_energy = 39.8  # MeV
gamma = 1.0 + kin_energy / mass
bg = np.sqrt(gamma**2 - 1.0)

# physical constants
m_e = 0.51099895069  # MeV
alpha = 1.0 / 137.035999177
hbar_c = 197.3269804e-13  # MeV cm
a_Bohr = 0.529177210544e-8  # cm
N_A = 6.02214076e23  # 1/mol
barn = 1.0e-24  # cm^2

# carbon window (graphite)
Z, A = 6.0, 12.0107
thickness = 0.5 * 2.21  # g/cm^2
mean_excitation_energy = 78.0e-6  # MeV


def read(name):
    """Read the beam and calculate the kinetic energy and the angles"""
    series = io.Series(f"diags/openPMD/{name}.h5", io.Access.read_only)
    beam = series.iterations[list(series.iterations)[0]].particles["beam"].to_df()
    energy = gamma - bg * beam["momentum_t"]
    px, py = bg * beam["momentum_x"], bg * beam["momentum_y"]
    pz = np.sqrt(energy**2 - 1.0 - px**2 - py**2)
    beam["kin_energy"] = (energy - 1.0) * mass
    beam["angle_x"], beam["angle_y"] = px / pz, py / pz
    beam["energy2_pz2"] = (energy / pz) ** 2
    return beam.set_index("id").sort_index()


def stopping_power(T):
    """Bethe equation in MeV cm^2/g (at this energy, the density effect is negligible)"""
    g = 1.0 + T / mass
    bg2 = g**2 - 1.0
    beta2 = bg2 / g**2
    r = m_e / mass
    T_max = 2.0 * m_e * bg2 / (1.0 + 2.0 * g * r + r**2)
    log = 0.5 * np.log(2.0 * m_e * bg2 * T_max / mean_excitation_energy**2)
    return 0.307075 * Z / A / beta2 * (log - beta2)


# Reference: a pencil beam that loses energy continuously. The distribution of the projected angle
# after many collisions is the Fourier transform of exp(-exponent) (Moliere theory, not expanded).
#   Coulomb scattering: Rutherford cross section with the screening angle of Moliere
#   nuclei: elastic cross section of 0.9 barn, which is almost constant between 20 and 40 MeV
k = np.logspace(-2, 5, 8000)
exponent = np.zeros_like(k)
steps = 200
dx = thickness / steps
T = kin_energy
for _ in range(steps):
    T_mid = T - 0.5 * dx * stopping_power(T)
    p2 = T_mid * (T_mid + 2.0 * mass)
    beta2 = p2 / (T_mid + mass) ** 2
    chi_c2 = 4.0 * np.pi * (alpha * hbar_c) ** 2 * N_A / A * Z * (Z + 1.0) * dx
    chi_c2 /= p2 * beta2
    chi_a2 = (hbar_c / (0.885 * a_Bohr)) ** 2 * Z ** (2.0 / 3.0) / p2
    chi_a2 *= 1.13 + 3.76 * (alpha * Z) ** 2 / beta2
    y = k * np.sqrt(chi_a2)
    exponent += chi_c2 / chi_a2 * (1.0 - y * k1(y))
    slope = 14.5e-6 * A ** (2.0 / 3.0)  # MeV^-2
    elastic = 0.9 * barn * N_A / A * dx
    exponent += elastic * (1.0 - np.exp(-(k**2) / (4.0 * slope * p2)))
    T -= dx * stopping_power(T_mid)


def probability(angle):
    """Probability of an absolute value of the projected angle below a limit"""
    f = np.sin(k * angle) * np.exp(-exponent)
    return 2.0 / np.pi * np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(k)))


before, behind, downstream = read("before"), read("behind"), read("downstream")
assert len(before) == npart

# losses by inelastic interactions with nuclei: 0.43 barn between 20 and 40 MeV
absorbed = 1.0 - len(behind) / npart
expected = 1.0 - np.exp(-0.43 * barn * N_A / A * thickness)
print(f"absorbed: {absorbed:.2%}, expected: {expected:.2%}")
assert np.isclose(
    absorbed, expected, rtol=0.0, atol=5.0 * np.sqrt(expected * (1 - expected) / npart)
)

# energy: half of it is lost, also relative to the energy before the window
loss = np.median(before["kin_energy"].loc[behind.index] - behind["kin_energy"])
print(f"energy loss: {loss:.2f} MeV, Bethe equation: {kin_energy - T:.2f} MeV")
assert np.isclose(loss, kin_energy - T, rtol=0.01)

# angles: change in the window
for plane in ("x", "y"):
    name = f"angle_{plane}"
    angle = np.abs(behind[name] - before[name].loc[behind.index])
    for limit in (0.01, 0.02, 0.04, 0.08):
        p = np.mean(angle < limit)
        reference = probability(limit)
        print(f"{plane}: {p:.4f} below {limit * 1e3:.0f} mrad, theory: {reference:.4f}")
        assert np.isclose(p, reference, rtol=0.0, atol=0.015)

# the protons drift by 0.1 m along straight lines behind the window
assert len(downstream) == len(behind)
for plane in ("x", "y"):
    q = behind[f"position_{plane}"] + 0.1 * behind[f"angle_{plane}"]
    # round-off: pz^2 is calculated from the energy, which amplifies it for slow protons
    x = downstream[f"position_{plane}"]
    drift = 0.1 * np.abs(behind[f"angle_{plane}"]) * behind["energy2_pz2"]
    round_off = np.finfo(x.dtype).eps * (np.abs(x) + drift)
    assert np.all(np.abs(x - q) <= 10.0 * round_off)
