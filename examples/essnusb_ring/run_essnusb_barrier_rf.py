#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

from impactx import Config, ImpactX, Map6x6, elements
from impactx.injection import Injector, Joho, UniformBunch
from impactx.programs import barrier_waveform

if Config.have_mpi:
    from mpi4py import MPI  # noqa: F401  # before ImpactX(), for several simulations in one script

# parameters of the accumulator ring: ESSnuSB conceptual design report, Table 4.2
circumference = 384.0  # m
gamma_transition = 5.825
kin_energy_MeV = 2500.0
turns = 600
protons = 2.2e14
gap = 133.0e-9  # gap in the injected beam, s
# ratio of the pipe radius and the beam radius for the longitudinal space charge
geometry_factor = 1.0 + 2.0 * math.log(2.0)

npart_per_turn = 100


def accumulate(sigma_E_MeV, voltage):
    """Accumulate the beam with a barrier RF cavity

    @param sigma_E_MeV rms energy spread of the injected beam
    @param voltage peak voltage of the barrier cavity in V
    @return arrival times in s and energy deviations in MeV
    """
    sim = ImpactX()

    # set numerical parameters and IO control
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0

    # domain decomposition & space charge mesh
    sim.init_grids()

    # reference particle
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)
    c0 = 299792458.0
    period = circumference / ref.beta  # c*t, m

    # Longitudinal motion in the ring: a change of the arrival time by the momentum compaction,
    # in addition to the change by the velocity in a drift.
    R = Map6x6.identity()
    R[5, 6] = -circumference / (gamma_transition * ref.beta) ** 2

    # a single sine pulse with 9 times the revolution frequency in the center of the gap
    width = 1.0 / 18.0  # half wave, in units of the revolution period
    barrier = elements.RFWaveform(
        name="barrier",
        V=1.0e-6 * voltage / ref.mass_MeV,
        waveform=barrier_waveform(-0.5 + 0.5 * width, 0.5 - 0.5 * width, width),
        circumference=circumference,
    )
    space_charge = elements.LongitudinalImpedance(
        name="space_charge",
        circumference=circumference,
        geometry_factor=geometry_factor,
        num_harmonics=64,
    )
    sim.lattice.extend(
        [
            elements.Drift(ds=circumference),
            elements.LinearMap(R=R),
            barrier,
            space_charge,
        ]
    )

    # injection over many turns
    half_length = 0.5 * (period - gap * c0)
    sim.hook["before_period"] = Injector(
        x=Joho(1, 1.0e-6, beta=10.8),
        y=Joho(1, 1.0e-6, beta=11.4),
        t=UniformBunch(
            -half_length,
            half_length,
            sigma_pt=sigma_E_MeV / (ref.mass_MeV * ref.beta_gamma),
        ),
        npart=npart_per_turn,
        charge_C=protons / turns * 1.602176634e-19,
        turns=turns,
    )

    # run simulation
    sim.periods = turns
    sim.track_particles()

    df = sim.beam.to_df(local=True)
    t = df["position_t"].to_numpy().astype(float) / c0
    E = -df["momentum_t"].to_numpy().astype(float) * ref.beta_gamma * ref.mass_MeV
    sim.finalize()
    return t.tolist(), E.tolist()


results = {
    "circumference": circumference,
    "gamma_transition": gamma_transition,
    "kin_energy_MeV": kin_energy_MeV,
    "npart": turns * npart_per_turn,
    "gap": gap,
    "beams": [],
}
# Energy spread with and without RF cavities in the transfer line from the linac
for sigma_E_MeV, voltage in (
    (0.6, 0.0),
    (0.6, 10.0e3),
    (2.3, 0.0),
    (2.3, 10.0e3),
    (2.3, 20.0e3),
):
    t, E = accumulate(sigma_E_MeV, voltage)
    results["beams"].append(
        {"sigma_E_MeV": sigma_E_MeV, "voltage": voltage, "t": t, "E_MeV": E}
    )

with open("results.json", "w") as f:
    json.dump(results, f)
