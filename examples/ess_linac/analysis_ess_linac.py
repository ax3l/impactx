#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import glob
import re

import numpy as np
import pandas as pd

from impactx import Config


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


mc2 = 938.272  # MeV

beam = read_time_series("diags/reduced_beam_characteristics.*")
ref = read_time_series("diags/ref_particle.*")

# Reference: output of PyORBIT3, commit 61031b9a, for the same beam and space charge model,
# examples/ESS_Linac/rf_quad_overlapping_fields/pyorbit_twiss_sizes_and_ekin.dat
#   s [m], sigma_x [mm], sigma_y [mm], sigma_t [deg of 352.21 MHz], kinetic energy [MeV]
reference = np.array(
    [
        (2.18400, 3.544, 2.802, 22.748, 3.620000),
        (5.02298, 0.916, 1.680, 4.629, 5.638665),
        (7.87431, 1.374, 1.287, 5.075, 12.117219),
        (10.73829, 1.151, 1.800, 4.156, 19.222546),
        (13.64409, 1.262, 1.756, 3.647, 26.011821),
        (16.60083, 1.920, 1.309, 3.281, 33.433720),
        (19.50078, 1.700, 1.388, 3.041, 39.638865),
        (22.48035, 1.902, 1.452, 2.967, 46.752181),
        (25.39098, 1.662, 1.526, 2.833, 53.627268),
        (28.30076, 1.661, 1.920, 2.806, 59.266021),
        (31.23080, 1.751, 1.559, 2.654, 65.815573),
        (34.18515, 1.759, 1.745, 2.624, 72.542200),
        (37.12890, 4.472, 1.138, 3.251, 73.819119),
    ]
)
s, sigma_x, sigma_y, sigma_t, energy = reference.T

deg = 360.0 * 352.21e6 / 299792458.0  # from c*t in m to degrees
measured = {
    "sigma_x": np.interp(s, beam["s"], beam["sigma_x"]) * 1.0e3,
    "sigma_y": np.interp(s, beam["s"], beam["sigma_y"]) * 1.0e3,
    "sigma_t": np.interp(s, beam["s"], beam["sigma_t"]) * deg,
}

# energy of the reference particle: it only changes in the thin gaps
last = np.searchsorted(ref["s"], s, side="right") - 1
Ekin = (ref["gamma"].to_numpy()[last] - 1.0) * mc2
print("kinetic energy [MeV]:", Ekin)
# In single precision, the reference energy (gamma) is rounded by up to 0.1 keV in each of the 153 gaps.
rtol = 1.0e-6 if Config.precision == "DOUBLE" else 3.0e-4
assert np.allclose(Ekin, energy, rtol=rtol, atol=0.0)

# rms sizes along the linac
for name, expected in (
    ("sigma_x", sigma_x),
    ("sigma_y", sigma_y),
    ("sigma_t", sigma_t),
):
    print(f"{name}: {measured[name]}, reference: {expected}")
    difference = measured[name] / expected - 1.0
    print(f"  relative difference: rms {np.sqrt(np.mean(difference**2)):.3f}")
    assert np.sqrt(np.mean(difference**2)) < 0.05
    assert np.max(np.abs(difference)) < 0.10

# all particles arrive
assert np.isclose(beam["charge_C"].iloc[-1], beam["charge_C"].iloc[0])
