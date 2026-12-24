#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json

import numpy as np

from impactx import Config, ImpactX, distribution, twiss
from impactx.linac import (
    BeamPositionMonitor,
    CurrentMonitor,
    LinacLattice,
    LinacModel,
    WireScanner,
)

sim = ImpactX()

# set numerical parameters and IO control
sim.particle_shape = 2  # B-spline order
sim.space_charge = "Ellipsoid3D"
sim.diagnostics = False
sim.verbose = 0

# domain decomposition & space charge mesh
sim.init_grids()

# H- beam from the RFQ: 38 mA in every bucket of 402.5 MHz, with an error of the initial orbit
ref = sim.beam.ref
ref.set_charge_qe(-1.0).set_mass_MeV(939.294).set_kin_energy_MeV(2.5)
bunch_frequency = 402.5e6
bg = ref.beta_gamma
distr = distribution.Waterbag(
    **twiss(
        alpha_x=-1.9620,
        beta_x=0.1831,
        emitt_x=0.21e-6 / bg,
        alpha_y=1.7681,
        beta_y=0.1620,
        emitt_y=0.21e-6 / bg,
        alpha_t=-0.0196,
        beta_t=0.5844 / bg**2,
        emitt_t=0.24153e-6 / bg,
        mean_x=0.8e-3,
        mean_y=-0.5e-3,
    )
)
sim.add_particles(38.0e-3 / bunch_frequency, distr, 2000)

# lattice and instruments: medium energy beam transport and first drift tube linac tank
linac = LinacLattice.from_xml("sns_mebt_dtl1.xml")
markers = linac.select("marker")
instruments = [
    BeamPositionMonitor(e.name, linac.bpm_frequencies[e.sequence])
    for e in markers
    if "Diag:BPM" in e.name
]
instruments += [WireScanner(e.name) for e in markers if e.name == "MEBT_Diag:WS14"]
linac.add_marker("DTL1:BCM", linac.length)
instruments.append(CurrentMonitor("DTL1:BCM"))

# online model: it times the RF cavities to the reference particle, and tracks the beam
model = LinacModel(
    sim,
    linac,
    bunch_frequency,
    instruments,
    checkpoint_distance=1.0,
    margin=0.0,
    options={"ds_max": 0.02},
)
bpms = [i.name for i in instruments if isinstance(i, BeamPositionMonitor)]


def orbit():
    """Track the beam, and return its position in all beam position monitors"""
    model.track()
    measured = model.get_measurements(bpms)
    return np.array([measured[n][axis] for axis in ("x_avg", "y_avg") for n in bpms])


# 1. Orbit correction with the measured response of the beam to the correctors
correctors = [
    e.name
    for e in linac.elements
    if e.kind in ("hcorrector", "vcorrector") and e.sequence == "MEBT"
]
orbit_before = orbit()
delta = 1.0e-3  # T
response = []
for name in correctors:
    model.update_optics({name: {"B": delta}})
    response.append((orbit() - orbit_before) / delta)
    model.update_optics({name: {"B": 0.0}})
response = np.array(response).T

fields = np.zeros(len(correctors))
orbit_after = orbit_before
for _ in range(2):
    fields -= np.linalg.lstsq(response, orbit_after, rcond=1.0e-2)[0]
    model.update_optics({name: {"B": B} for name, B in zip(correctors, fields)})
    orbit_after = orbit()

# 2. Phase scan of the first buncher: the arrival phase in the monitors behind it shows its voltage
cavity = "MEBT1"
design_phase = model.get_settings([cavity])[cavity]["phase"]
scan_phases = np.radians(np.arange(0.0, 360.0, 30.0))
arrival = []
for phase in scan_phases:
    model.update_optics({cavity: {"phase": phase}})
    model.track()
    measured = model.get_measurements(bpms)
    arrival.append([measured[n]["phi_avg"] for n in bpms])
model.update_optics({cavity: {"phase": design_phase}})

# 3. Status of the machine at the design settings, with the corrected orbit
model.track()
status = model.get_measurements()

results = {
    "bpms": bpms,
    "bpm_positions": [linac[n].s for n in bpms],
    "bpm_frequency": linac.bpm_frequencies["MEBT"],
    "bpm_amplitudes": [status[n]["amp_avg"] for n in bpms],
    "cavity_position": linac.select("gap")[0].s,
    "corrector_positions": [linac[n].s for n in correctors],
    "response": response.tolist(),
    "orbit_before": orbit_before.tolist(),
    "orbit_after": orbit_after.tolist(),
    "scan_phases": scan_phases.tolist(),
    "arrival": arrival,
    "current": status["DTL1:BCM"]["current"],
    "wire_x_sigma": status["MEBT_Diag:WS14"]["x_sigma"],
    "wire_x_histogram": status["MEBT_Diag:WS14"]["x_histogram"].tolist(),
    "energy": ref.kin_energy_MeV,
}
rank = 0
if Config.have_mpi:
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.rank
if rank == 0:
    with open("virtual_accelerator.json", "w") as f:
        json.dump(results, f)

# clean shutdown
sim.finalize()
