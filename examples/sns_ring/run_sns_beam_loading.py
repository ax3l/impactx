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

import amrex.space3d as amr
from impactx import ImpactX, Map6x6, elements, impedance

c0 = 299792458.0
e_SI = 1.602176634e-19

# parameters
turns = 5000
npart = 2000
protons = 1.0e13
sigma = 30.0e-9  # rms bunch length in s
offset = 6.0e-9  # initial offset of the bunch in s
circumference = 248.0  # m
gamma_transition = 5.25
total_voltage = 40.0e3  # V

# three cavities with two gaps for the first harmonic
gaps = 6
shunt_impedance = gaps * 2.0e3  # Ohm
quality_factor = 2.0e3 / 50.0  # shunt impedance over R/Q of a gap
detuning = 0.5 / math.sqrt(3.0) / quality_factor  # largest slope of the resistance

sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False
sim.diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_species("proton").set_kin_energy_MeV(1000.0)
beta, gamma = ref.beta, ref.gamma
f0 = beta * c0 / circumference
omega0 = 2.0 * math.pi * f0
energy_eV = 1.0e6 * ref.mass_MeV

# the ring without the RF cavities: only the slip of the arrival time with the energy
slip = 1.0 / gamma_transition**2 - 1.0 / gamma**2
R = Map6x6.identity()
R[5, 6] = -slip * circumference / beta**2
ring = elements.LinearMap(ds=circumference, R=R)

# matched energy spread in the total voltage
synchrotron_tune = math.sqrt(
    -slip * total_voltage / (2.0 * math.pi * beta**2 * gamma * energy_eV)
)
beta_t = R[5, 6] / (2.0 * math.pi * synchrotron_tune)
rng = np.random.default_rng(1)
t = c0 * (sigma * rng.normal(size=npart) + offset)
pt = c0 * sigma / beta_t * rng.normal(size=npart)

# first harmonic of the current for a Gaussian bunch, times two
current = 2.0 * protons * e_SI * f0 * math.exp(-0.5 * (omega0 * sigma) ** 2)

results = {
    "turns": turns,
    "protons": protons,
    "circumference": circumference,
    "beta": beta,
    "gamma": gamma,
    "mass_eV": energy_eV,
    "slip": slip,
    "sigma": sigma,
    "synchrotron_tune": synchrotron_tune,
    "total_voltage": total_voltage,
    "shunt_impedance": shunt_impedance,
    "quality_factor": quality_factor,
    "cases": {},
}
for name, resonance in (
    ("tuned below", f0 * (1.0 - detuning)),
    ("tuned above", f0 * (1.0 + detuning)),
):
    resonator = dict(
        shunt_impedance=shunt_impedance,
        quality_factor=quality_factor,
        resonance=resonance,
    )
    # The generator supplies the total voltage and compensates the voltage of a bunch that does
    # not oscillate, like a feedforward that knows only the average beam.
    Z = complex(impedance.resonator(f0, **resonator))
    in_phase = total_voltage + current * Z.imag
    quadrature = current * Z.real
    generator = math.hypot(in_phase, quadrature)
    # The reference particle passes the generator without an acceleration. The bunch passes
    # later, and the generator restores the energy that it loses in the cavities.
    phase = math.atan2(quadrature, in_phase)
    rf = elements.ShortRF(
        name="generator", V=generator / energy_eV, freq=f0, phase=-90.0
    )

    for memory in (True, False):
        if memory:
            cavities = elements.LongitudinalResonator(
                name="beam_loading",
                circumference=circumference,
                steady_state=True,
                **resonator,
            )
        else:
            # the same impedance for a current that was the same in all previous turns
            f = f0 * np.arange(65)
            cavities = elements.LongitudinalImpedance(
                name="beam_loading",
                circumference=circumference,
                **impedance.table(f, impedance.resonator(f, **resonator)),
            )

        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.set_kin_energy_MeV(1000.0)
        # all particles are added by one MPI rank
        n = npart if amr.ParallelDescriptor.IOProcessor() else 0
        zero = np.zeros(n)
        sim.beam.add_n_particles(
            zero,
            zero,
            t[:n] + c0 * phase / omega0,
            zero,
            zero,
            pt[:n],
            ref.qm_ratio_SI,
            w=np.full(n, protons / npart),
        )

        # center and length of the bunch in every turn
        moments = []

        def record(sim):
            m = sim.beam.beam_moments()
            moments.append([m["mean_t"], m["mean_pt"], m["sigma_t"]])

        sim.hook["after_period"] = record
        sim.lattice.clear()
        sim.lattice.extend([ring, rf, cavities])
        sim.periods = turns
        sim.track_particles()

        case = {
            "memory": memory,
            "resonance": resonance,
            "generator": generator,
            "phase": phase,
            "moments": moments,
        }
        if memory:
            case["voltage"] = [cavities.voltage.real, cavities.voltage.imag]
        results["cases"][name + ("" if memory else ", periodic current")] = case

results["initial_t"] = t.tolist()
results["initial_pt"] = pt.tolist()
if amr.ParallelDescriptor.IOProcessor():
    with open("results.json", "w") as f:
        json.dump(results, f)

# clean shutdown
sim.finalize()
