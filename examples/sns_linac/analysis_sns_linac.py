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


mc2 = 939.294  # MeV

beam = read_time_series("diags/reduced_beam_characteristics.*")
ref = read_time_series("diags/ref_particle.*")

# Reference: output of PyORBIT3, commit 61031b9a, for the same beam, space charge model and
# apertures, examples/SNS_Linac/pyorbit3_linac_model/pyorbit_twiss_sizes_ekin.dat
#   s [m], sigma_x [mm], sigma_y [mm], sigma_t [deg of 402.5 MHz], kinetic energy [MeV]
reference = np.array(
    [
        (0.83867, 1.168, 1.227, 19.974, 2.500000),
        (1.68175, 3.644, 2.219, 22.311, 2.500000),
        (2.63718, 0.988, 1.393, 16.207, 2.500000),
        (3.47817, 1.461, 1.301, 10.290, 2.500000),
        (4.29956, 1.205, 0.965, 7.484, 2.868910),
        (5.24879, 0.973, 1.123, 6.940, 3.606551),
        (6.08110, 0.957, 2.018, 5.875, 4.549700),
        (6.94141, 0.883, 2.506, 6.072, 5.842986),
        (7.87766, 1.372, 0.704, 5.086, 7.521156),
    ]
)
s, sigma_x, sigma_y, sigma_t, energy = reference.T

deg = 360.0 * 402.5e6 / 299792458.0  # from c*t in m to degrees
measured = {
    "sigma_x": np.interp(s, beam["s"], beam["sigma_x"]) * 1.0e3,
    "sigma_y": np.interp(s, beam["s"], beam["sigma_y"]) * 1.0e3,
    "sigma_t": np.interp(s, beam["s"], beam["sigma_t"]) * deg,
}

# energy of the reference particle: it only changes in the thin gaps
last = np.searchsorted(ref["s"], s, side="right") - 1
Ekin = (ref["gamma"].to_numpy()[last] - 1.0) * mc2
print("kinetic energy [MeV]:", Ekin)
# In single precision, the reference energy (gamma) is rounded by up to 0.1 keV in every gap.
rtol = 1.0e-4 if Config.precision == "DOUBLE" else 3.0e-4
assert np.allclose(Ekin, energy, rtol=rtol, atol=0.0)

# rms sizes along the linac
for name, expected in (("sigma_x", sigma_x), ("sigma_y", sigma_y)):
    print(f"{name} [mm]: {measured[name]}, reference: {expected}")
    difference = measured[name] / expected - 1.0
    print(f"  relative difference: rms {np.sqrt(np.mean(difference**2)):.3f}")
    assert np.sqrt(np.mean(difference**2)) < 0.07
    assert np.max(np.abs(difference)) < 0.15

# In the MEBT, also the bunch length. The longitudinal maps of the gaps differ between the codes,
# which is only relevant for the many gaps of the DTL.
mebt = s < 3.633
print(f"sigma_t [deg]: {measured['sigma_t']}, reference: {sigma_t}")
assert np.allclose(measured["sigma_t"][mebt], sigma_t[mebt], rtol=0.05, atol=0.0)

# all particles arrive, without much growth of the normalized emittances
first, final = beam.iloc[0], beam.iloc[-1]
assert np.isclose(final["charge_C"], first["charge_C"], rtol=2.0e-3)
growth = [final[f"emittance_{u}n"] / first[f"emittance_{u}n"] for u in ("x", "y", "t")]
print("growth of the normalized emittances:", growth)
assert np.all(np.array(growth) > 0.97)
assert np.all(np.array(growth) < 1.35)
