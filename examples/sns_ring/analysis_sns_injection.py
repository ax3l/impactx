#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#

import json

import numpy as np
import openpmd_api as io

with open("injection.json") as f:
    run = json.load(f)
turns = run["turns"]
optics = run["optics"]
foil = run["foil"]


def joho(npart, plane, center, rng):
    """Binomial distribution of order 3, matched to the ring"""
    beta, alpha = optics[plane]["beta"], optics[plane]["alpha"]
    r = np.sqrt(8.0 * run["emitt"] * (1.0 - rng.random(npart) ** (1.0 / 3.0)))
    phi = 2.0 * np.pi * rng.random(npart)
    u, v = r * np.cos(phi), r * np.sin(phi)
    return center + np.sqrt(beta) * u, (v - alpha * u) / np.sqrt(beta)


def on_foil(z):
    return (np.abs(z[:, 0] - foil["dx"]) <= foil["half_size_x"]) & (
        np.abs(z[:, 2] - foil["dy"]) <= foil["half_size_y"]
    )


# Reference: turn-by-turn tracking with the one-turn map of the ring around the closed orbit of
# each turn, without scattering in the foil
rng = np.random.default_rng(1)
npart = 1000  # per turn
R = np.array(run["R"])[:4, :4]
orbit = np.zeros((turns + 1, 4))
orbit[:, 0] = run["x_orbit"]
orbit[:, 2] = run["y_orbit"]
z = np.zeros((0, 4))
injected = 0
hits = 0
for turn in range(turns + 1):
    if turn < turns:
        new = np.column_stack(
            [
                *joho(npart, "x", run["x_injection"], rng),
                *joho(npart, "y", run["y_injection"], rng),
            ]
        )
        new = new[on_foil(new)]
        injected += len(new)
        z = np.vstack([z, new])
    else:
        expected = z.copy()
    hits += np.count_nonzero(on_foil(z))
    z = (z - orbit[turn]) @ R.T + orbit[turn]


def actions(q, p, plane):
    """Twice the action of the betatron oscillation around the closed orbit after painting"""
    beta, alpha = optics[plane]["beta"], optics[plane]["alpha"]
    q = q - run[f"{plane}_orbit"][-1]
    return (q**2 + (alpha * q + beta * p) ** 2) / beta


# painted beam
series = io.Series("diags/openPMD/painted.h5", io.Access.read_only)
steps = list(series.iterations)
beam = series.iterations[steps[-1]].particles["beam"].to_df()
n = len(beam)
print(f"{n} simulation particles")

# foil: protons that miss it, that are not stripped (0.8% in 400 ug/cm^2 of carbon at 800 MeV),
# and that are injected
total = run["injected"] + run["missed"] + run["not_stripped"]
missed = run["missed"] / total
not_stripped = run["not_stripped"] / (total - run["missed"])
print(f"missed the foil: {missed:.2%}, not stripped: {not_stripped:.2%}")
assert np.isclose(total, turns * run["protons_per_turn"], rtol=1.0e-5)
missed_model = 1.0 - injected / (turns * npart)
assert np.isclose(
    missed,
    missed_model,
    rtol=0.0,
    atol=5.0 * np.sqrt(missed_model / (turns * run["npart_per_turn"])),
)
assert np.isclose(not_stripped, 0.0080, rtol=0.0, atol=1.0e-4)

# losses are rare: about 1 proton in 2e5 per hit of the foil has a nuclear reaction or scatters by a
# large angle
charge = np.sum(beam["weighting"])
assert np.isclose(charge, run["injected"], rtol=1.0e-3)

# number of hits of the foil per proton
hits_per_proton = run["foil_hits"] / run["injected"]
print(f"foil hits per proton: {hits_per_proton:.2f}, model: {hits / injected:.2f}")
assert np.isclose(hits_per_proton, hits / injected, rtol=0.04)

for plane, i in (("x", 0), ("y", 2)):
    # Painting with the square root of the time: the actions are uniformly distributed, up to the
    # largest distance of the closed orbit from the injection point. The rms emittance is a
    # quarter of this largest action, plus the emittance of the beam from the linac.
    action = actions(beam[f"position_{plane}"], beam[f"momentum_{plane}"], plane)
    beta, alpha = optics[plane]["beta"], optics[plane]["alpha"]
    distance = run[f"{plane}_injection"] - run[f"{plane}_orbit"][-1]
    largest = distance**2 * (1.0 + alpha**2) / beta
    emittance = 0.5 * np.mean(action)
    theory = 0.25 * largest + run["emitt"]
    action_model = actions(expected[:, i], expected[:, i + 1], plane)
    model = 0.5 * np.mean(action_model)
    print(
        f"emittance {plane}: {emittance * 1e6:.2f} mm mrad, model: {model * 1e6:.2f} mm mrad, "
        f"theory: {theory * 1e6:.2f} mm mrad"
    )
    assert np.isclose(emittance, theory, rtol=0.03)
    assert np.isclose(emittance, model, rtol=0.03)

    quantiles = np.quantile(action, [0.25, 0.5, 0.75]) / largest
    print(f"quartiles of the action: {quantiles}")
    assert np.allclose(quantiles, [0.25, 0.5, 0.75], rtol=0.0, atol=0.05)

# longitudinal: uniform, the protons with the largest energy deviation slip by a few meters
t = np.sort(beam["position_t"])
assert np.isclose(np.std(t), run["half_length"] / np.sqrt(3.0), rtol=0.02)
