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

c0 = 299792458.0  # m/s
to_nC = 1.602176634e-10  # nC for each electron

with open("results.json") as f:
    results = json.load(f)

area = math.pi * results["beam_radius"] ** 2
maximum = {}
in_beam = {}
for name, turns in results["cases"].items():
    print(name)
    for turn in turns:
        t = np.array(turn["t"]) / c0  # s
        beam = to_nC * np.array(turn["beam_line_density"])  # nC/m
        total = to_nC * np.array(turn["line_density"])
        inside = to_nC * np.array(turn["center_density"]) * area
        heat = np.sum(turn["wall_energy"]) / (t[-1] - t[0])  # W/m
        maximum[name] = total.max()
        in_beam[name] = inside.max()
        middle = np.abs(t) < 100.0e-9
        neutralization = np.mean(inside[middle]) / np.mean(beam[middle])
        print(
            f"  electrons: max. {total.max():.3g} nC/m at {1e9 * t[total.argmax()]:.0f} ns, "
            f"in the beam {inside.max():.3g} nC/m, at the end {total[-1]:.3g} nC/m; "
            f"neutralization in the middle {100 * neutralization:.2g}%; "
            f"{heat:.3g} W/m into the wall"
        )

    if name == "field-free":
        # most electrons are created while the density of the bunch decreases
        assert t[total.argmax()] > 200.0e-9
        # the publication has about 1% in the bunch, for another line density of the bunch
        assert 1.0e-3 < neutralization < 1.0e-2
        # the next turns have the same number of electrons
        previous = to_nC * np.max(turns[-2]["line_density"])
        np.testing.assert_allclose(total.max(), previous, rtol=0.15)

# An independent program without a mesh (Gauss's law for the sorted electrons) has 141 nC/m for all
# electrons and 13.5 nC/m in the beam with these time steps, and 107 nC/m and 10.4 nC/m with 20000.
# The publication has about 100 nC/m and more than 10 nC/m.
np.testing.assert_allclose(maximum["field-free"], 141.0, rtol=0.2)
np.testing.assert_allclose(in_beam["field-free"], 13.5, rtol=0.2)

# a smaller yield, or a magnetic field, reduce the number of electrons
assert maximum["smaller yield"] < 0.1 * maximum["field-free"]
assert maximum["dipole"] < 0.5 * maximum["field-free"]
assert maximum["solenoid"] < 0.01 * maximum["field-free"]
assert in_beam["solenoid"] < 1.0e-3 * in_beam["field-free"]
