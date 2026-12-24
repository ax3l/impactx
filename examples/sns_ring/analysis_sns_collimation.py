#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import json

import numpy as np
import openpmd_api as io

with open("collimation.json") as f:
    run = json.load(f)
optics = run["optics"]

series = io.Series("diags/openPMD/monitor.h5", io.Access.read_only)
steps = list(series.iterations)
initial = series.iterations[steps[0]].particles["beam"].to_df().set_index("id")
final = series.iterations[steps[-1]].particles["beam"].to_df().set_index("id")

series_lost = io.Series("diags/openPMD/particles_lost.h5", io.Access.read_only)
lost = series_lost.iterations[0].particles["beam"].to_df().set_index("id")
# the last output is before the last turn
lost = lost[lost["s_lost"] < run["turns"] * run["circumference"]]
assert len(initial) == run["npart"]
assert len(final) + len(lost) == len(initial)


def actions(beam, plane):
    """Twice the action of the betatron oscillation"""
    q, p = beam[f"position_{plane}"], beam[f"momentum_{plane}"]
    beta, alpha = optics[f"beta_{plane}"], optics[f"alpha_{plane}"]
    return (q**2 + (alpha * q + beta * p) ** 2) / beta


# Protons that never reach the edge of the scraper: the exact kinematics in the multipoles of the
# ring change the linear actions by up to 0.6% at this amplitude (proportional to its square).
Jx, Jy = actions(initial, "x"), actions(initial, "y")
core = initial.index[(Jx < 0.99 * run["acceptance"]) & (Jy < 0.99 * run["acceptance"])]
halo = initial.index[(Jx > run["acceptance"]) | (Jy > run["acceptance"])]
print(f"protons in the core: {len(core)}, in the halo: {len(halo)}")
# the actions are uniformly distributed up to 180 mm mrad
expected = 1.0 - (140.0 / 180.0) ** 2
assert np.isclose(
    len(halo) / len(initial),
    expected,
    rtol=0.0,
    atol=5.0 * np.sqrt(expected * (1.0 - expected) / len(initial)),
)

# the core is not touched
assert core.isin(final.index).all()
assert np.allclose(final.loc[core, "momentum_t"], initial.loc[core, "momentum_t"])

# the halo is removed
remaining = halo.isin(final.index).mean()
print(f"halo after {run['turns']} turns: {remaining:.2%}")
assert remaining < 0.01

# loss map: the protons that the scraper scatters are mostly lost in the collimators behind it
#   reference: average of four runs with 100,000 protons each and other random numbers
s = lost["s_lost"] % run["circumference"]
in_section = np.mean(s < run["section"])
in_scraper = np.mean(s < 0.0051)
print(
    f"losses in the collimation section: {in_section:.1%}, in the scraper: {in_scraper:.1%}"
)
for value, reference in ((in_section, 0.8745), (in_scraper, 0.0485)):
    error = np.sqrt(reference * (1.0 - reference) / len(lost))
    assert np.isclose(value, reference, rtol=0.0, atol=5.0 * error)
