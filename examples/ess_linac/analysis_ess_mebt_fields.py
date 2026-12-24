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

# Reference: simulation with PyORBIT3, commit 61031b9a, with the same beam and space charge model,
# and the same overlapping fields of the quadrupoles and RF gaps, in steps of 2 mm
#   s [m], sigma_x [mm], sigma_y [mm], sigma_t [deg of 352.21 MHz]
reference = np.array(
    [
        (0.42776, 3.418, 1.266, 15.560),
        (0.85774, 1.847, 3.327, 17.211),
        (1.31253, 3.353, 1.809, 16.629),
        (1.76570, 3.859, 1.640, 18.614),
        (2.19419, 3.788, 2.751, 20.211),
        (2.64383, 3.715, 2.922, 19.166),
        (3.09581, 2.328, 2.585, 19.840),
        (3.52600, 2.906, 1.030, 11.907),
        (3.97800, 1.075, 1.505, 5.471),
    ]
)
s = reference[:, 0]
deg = 360.0 * 352.21e6 / 299792458.0  # from c*t in m to degrees

for i, (name, unit) in enumerate(
    (("sigma_x", 1.0e3), ("sigma_y", 1.0e3), ("sigma_t", deg))
):
    measured = np.interp(s, beam["s"], beam[name]) * unit
    expected = reference[:, i + 1]
    print(f"{name}: {measured}, reference: {expected}")
    assert np.allclose(measured, expected, rtol=0.05, atol=0.0)

# the bunchers do not change the energy of the reference particle, but see its oscillation in time
Ekin = (ref["gamma"] - 1.0) * mc2
print(f"kinetic energy: {Ekin.iloc[-1]} MeV, minimum in a buncher: {Ekin.min()} MeV")
# In single precision, the reference energy (gamma) is rounded by up to 0.1 keV in every slice.
rtol = 1.0e-4 if Config.precision == "DOUBLE" else 1.0e-3
assert np.isclose(Ekin.iloc[-1], 3.62, rtol=rtol, atol=0.0)

# all particles arrive
assert np.isclose(beam["charge_C"].iloc[-1], beam["charge_C"].iloc[0])
