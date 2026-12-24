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

c0 = 299792458.0

with open("results.json") as f:
    results = json.load(f)

gamma = 1.0 + results["kin_energy_MeV"] / 938.27208943
beta = math.sqrt(1.0 - gamma**-2)
period = results["circumference"] / (beta * c0)
slip_factor = results["gamma_transition"] ** -2 - gamma**-2

# Reference: ESSnuSB conceptual design report, Table 4.2
assert math.isclose(gamma, 3.664, abs_tol=1.0e-3)
assert math.isclose(period, 1.331e-6, abs_tol=1.0e-9)
assert math.isclose(slip_factor, -0.0450, abs_tol=1.0e-4)

in_gap = {}
rms_energy = {}
for beam in results["beams"]:
    case = (beam["sigma_E_MeV"], beam["voltage"])
    t = np.array(beam["t"])
    assert len(t) == results["npart"]

    # fraction of the beam in the gap of 100 ns that is needed for the extraction
    distance = np.abs((t / period) % 1.0 - 0.5) * period
    in_gap[case] = np.mean(distance < 50.0e-9)
    rms_energy[case] = np.std(beam["E_MeV"])
    print(
        f"energy spread {case[0]} MeV, barrier voltage {1e-3 * case[1]} kV: "
        f"{1.0e4 * in_gap[case]:.2f}e-4 of the beam in the gap, "
        f"energy spread after accumulation {rms_energy[case]:.3f} MeV"
    )

# Without a barrier, the injected gap closes. 10 kV preserve it for the small energy spread.
assert in_gap[0.6, 0.0] > 3.0e-4
assert in_gap[0.6, 10.0e3] < 1.0e-4

# The large energy spread needs a higher voltage.
assert in_gap[2.3, 0.0] > 2.0e-3
assert in_gap[2.3, 0.0] > 1.4 * in_gap[2.3, 10.0e3] > 1.8 * in_gap[2.3, 20.0e3]

# The barrier acts only on the ends of the bunch: the energy spread changes only a little.
for (sigma_E, _), rms in rms_energy.items():
    assert sigma_E * 0.98 < rms < sigma_E * 1.15
