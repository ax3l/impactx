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

from impactx import Config, ImpactX, Map6x6, elements

if Config.have_mpi:
    from mpi4py import MPI  # noqa: F401  # before ImpactX(), for several simulations in one script

e_SI = 1.602176634e-19  # C
c0 = 299792458.0  # m/s

# parameters of A. Shishlo et al., EPAC 2006, THPCH025
kin_energy_MeV = 1000.0
protons = 1.5e14
pipe_radius = 0.11  # m
electron_line_charge = 5.0e-9  # C/m

# assumptions of this example
bunch_length = 700.0e-9  # s, full length of a bunch with a parabolic line density
beam_radius = 0.03  # m, uniform density
beta_x, beta_y = 10.0, 9.0  # m, averages of the lattice

turns = 20
npart = 100000


def low_discrepancy(num, dim):
    """Sequence with less noise than random numbers (R sequence), shape (dim, num)"""
    g = 2.0
    for _ in range(50):
        g = (1.0 + g) ** (1.0 / (dim + 1.0))
    i = np.arange(1, num + 1)
    return np.array([(0.5 + i / g ** (d + 1)) % 1.0 for d in range(dim)])


def track(sigma_E_MeV):
    """Track a bunch with an energy spread

    @param sigma_E_MeV rms energy spread
    @return dictionary with the center of the bunch as a function of time in every turn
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

    # tunes and slip factor of the accumulator ring
    sim.lattice.load_file("sns_ring.madx", nslice=1)
    ring = elements.KnownElementsList(
        [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
    )
    circumference = sum(e.ds for e in ring)
    R = ring.transfer_map(ref, fallback_identity_map=True).to_numpy().astype(float)

    # One turn with the average beta functions. The arrival time depends on the energy.
    one_turn_map = Map6x6.identity()
    for i, beta in ((0, beta_x), (2, beta_y)):
        cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
        sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
        one_turn_map[i + 1, i + 1] = cos_mu
        one_turn_map[i + 1, i + 2] = beta * sin_mu
        one_turn_map[i + 2, i + 1] = -sin_mu / beta
        one_turn_map[i + 2, i + 2] = cos_mu
    one_turn_map[5, 6] = R[4, 5]

    # One electron cloud acts for the whole ring. It is new in every turn.
    cloud = elements.ElectronCloud(
        name="cloud",
        length=circumference,
        density=electron_line_charge / e_SI / (math.pi * pipe_radius**2),
        pipe_aperture_x=pipe_radius,
        pipe_aperture_y=pipe_radius,
        num_cells=64,
        num_steps=1000,
        num_electrons=10000,
    )
    sim.lattice.clear()
    sim.lattice.extend(
        [cloud, elements.LinearMap(name="ring", ds=circumference, R=one_turn_map)]
    )

    # Bunch with a parabolic line density and a uniform density in a circle. For each particle,
    # there is one on the opposite side, so that the bunch has no dipole moment.
    fraction = (np.arange(npart // 2) + 0.5) / (npart // 2)
    u = np.linspace(-1.0, 1.0, 100001)
    t = 0.5 * c0 * bunch_length * np.interp(fraction, 0.25 * (2 + 3 * u - u**3), u)
    split, phase_x, phase_y, quantile = low_discrepancy(npart // 2, 4)
    amplitude_x = beam_radius * np.sqrt(split)
    amplitude_y = beam_radius * np.sqrt(1.0 - split)
    normal = np.sort(np.random.default_rng(1).normal(size=2_000_000))
    pt = np.interp(quantile, np.linspace(0.0, 1.0, normal.size), normal)
    pt *= sigma_E_MeV / (ref.mass_MeV * ref.beta_gamma)

    def pairs(values):
        return np.concatenate([values, -values])

    # initial oscillation of the bunch at all frequencies: noise with an rms amplitude of 0.1 mm
    grid = np.linspace(t[0], t[-1], 2001)
    noise = np.random.default_rng(2).normal(size=(2, grid.size))
    t = np.concatenate([t, t])
    offset_x, offset_y = (1.0e-4 * np.interp(t, grid, n) for n in noise)
    sim.beam.add_n_particles(
        pairs(amplitude_x * np.cos(2.0 * np.pi * phase_x)) + offset_x,
        pairs(amplitude_y * np.cos(2.0 * np.pi * phase_y)) + offset_y,
        t,
        pairs(amplitude_x * np.sin(2.0 * np.pi * phase_x)) / beta_x,
        pairs(amplitude_y * np.sin(2.0 * np.pi * phase_y)) / beta_y,
        np.concatenate([pt, pt]),
        ref.qm_ratio_SI,
        w=np.full(npart, protons / npart),
    )

    history = []

    def record(sim):
        """Save the center of the bunch as a function of time in the last turn"""
        values = next(e for e in sim.lattice if e.name == "cloud").history
        keys = ("t", "beam_line_density", "beam_mean_x", "beam_mean_y")
        history.append({key: list(values[key]) for key in keys})

    sim.hook["after_period"] = record

    # run simulation
    sim.periods = turns
    sim.track_particles()
    sim.finalize()

    return {"sigma_E_MeV": sigma_E_MeV, "turns": history}


# Without a spread, the particles keep their position in the bunch. The spread of 2.1 MeV is the
# one for 30% of the nominal RF voltage, and the larger one is for the nominal voltage. The RF
# voltage itself is not part of this simulation.
beams = [track(sigma_E_MeV) for sigma_E_MeV in (0.0, 2.1, 3.8)]

with open("results.json", "w") as f:
    json.dump({"beam_radius": beam_radius, "beams": beams}, f)
