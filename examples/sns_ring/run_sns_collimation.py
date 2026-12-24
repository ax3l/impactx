#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import amrex.space3d as amr
from impactx import ImpactX, elements
from impactx.injection import Injector, Joho, UniformBunch

# parameters
turns = 100
npart = 5000
acceptance_scraper = 140.0e-6  # m rad
acceptance_collimators = 300.0e-6
emittance_halo = 180.0e-6  # of the largest amplitude in the beam

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False
sim.particle_lost_diagnostics_backend = "h5"

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.27231).set_kin_energy_MeV(1000.0)

# lattice of the accumulator ring, without output in the beam position monitors
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
sim.lattice.clear()

# a round beam pipe in the magnets: 10 cm radius
for element in ring:
    if isinstance(element, (elements.Quad, elements.Sbend)):
        element.aperture_x = 0.1
        element.aperture_y = 0.1

# The longest drift in the first straight section behind the arc is for collimation. Start the
# ring there.
section = next(
    i for i, e in enumerate(ring) if isinstance(e, elements.Drift) and e.ds > 12.0
)
length = ring[section].ds
rest_of_ring = ring[section + 1 :] + ring[:section]


def optics_after(ds):
    """Twiss parameters at a distance from the start of the collimation section"""
    turn = [
        elements.Drift(ds=length - ds),
        *rest_of_ring,
        elements.Drift(ds=ds),
    ]
    R = elements.KnownElementsList(turn).transfer_map(ref, fallback_identity_map=True)
    twiss = {}
    for plane, i in (("x", 1), ("y", 3)):
        cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
        sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
        twiss[f"beta_{plane}"] = R[i, i + 1] / sin_mu
        twiss[f"alpha_{plane}"] = 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu
    return twiss


# two-stage collimation: a thin scraper of tantalum scatters protons of the beam halo into long
# collimators of copper, which have a larger opening
s_scraper = 0.5
optics = optics_after(s_scraper)
scraper = elements.Collimator(
    name="scraper",
    ds=0.005,
    material="tantalum",
    aperture_x=math.sqrt(acceptance_scraper * optics["beta_x"]),
    aperture_y=math.sqrt(acceptance_scraper * optics["beta_y"]),
    shape="rectangular",
)
collimation = [scraper]
s = s_scraper + scraper.ds
for name, start in (("collimator1", 2.5), ("collimator2", 6.0), ("collimator3", 9.5)):
    collimation.append(elements.Drift(ds=start - s))
    # the smallest beta function limits the opening
    entrance, exit = optics_after(start), optics_after(start + 1.5)
    beta_x = min(entrance["beta_x"], exit["beta_x"])
    beta_y = min(entrance["beta_y"], exit["beta_y"])
    collimator = elements.Collimator(
        name=name,
        ds=1.5,
        material="copper",
        aperture_x=math.sqrt(acceptance_collimators * beta_x),
        aperture_y=math.sqrt(acceptance_collimators * beta_y),
        shape="rectangular",
    )
    collimation.append(collimator)
    s = start + collimator.ds
collimation.append(elements.Drift(ds=length - s))

# the turn starts at the scraper
monitor = elements.BeamMonitor("monitor", backend="h5", period_sample_intervals=turns)
sim.lattice.extend([monitor, *collimation, *rest_of_ring, elements.Drift(ds=s_scraper)])

# a beam that is larger than the opening of the scraper, uniform in the actions of both planes
rms = emittance_halo / 4.0
beam = Injector(
    x=Joho(1, rms, optics["beta_x"], optics["alpha_x"]),
    y=Joho(1, rms, optics["beta_y"], optics["alpha_y"]),
    t=UniformBunch(-80.0, 80.0),
    npart=npart,
    charge_C=1.0e-9,
    turns=1,
)
sim.hook["before_period"] = beam

sim.periods = turns + 1
sim.track_particles()

# parameters for the analysis
if amr.ParallelDescriptor.IOProcessor():
    with open("collimation.json", "w") as f:
        json.dump(
            {
                "npart": npart,
                "turns": turns,
                "circumference": sum(e.ds for e in sim.lattice),
                "section": length - s_scraper,
                "aperture_x": scraper.aperture_x,
                "aperture_y": scraper.aperture_y,
                "acceptance": acceptance_scraper,
                "optics": optics,
            },
            f,
        )

# clean shutdown
sim.finalize()
