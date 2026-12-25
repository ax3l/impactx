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

from impactx import Config, ImpactX, elements, impedance

if Config.have_mpi:
    from mpi4py import MPI  # noqa: F401  # before ImpactX(), for several simulations in one script

# parameters: coasting beam of the experiment by J. Holmes et al., PAC09, FR5PFP041
kin_energy_MeV = 860.0
sigma_E_MeV = 0.5
protons = 7.7e13
harmonic = (
    -12
)  # slow wave: the oscillation has the frequency |-12 + tune| * revolution frequency
kicker_impedance = 25.0e3 - 40.0e3j  # Ohm/m
turns = 500

emittance = 100.0e-6  # of the edge of the beam, in x and y, m
wave = 1.0e-3  # initial amplitude of the unstable wave, m
segments = 4  # parts of the ring with one space charge kick each
npart = 25000


def twiss(R, i):
    """Phase advance in units of 2 pi, beta and alpha from a one-turn map"""
    cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
    sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
    return (
        math.atan2(sin_mu, cos_mu) / (2.0 * math.pi),
        R[i, i + 1] / sin_mu,
        0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu,
    )


def track(space_charge):
    """Track a coasting beam, with or without space charge

    @return the vertical amplitude of the unstable wave in every turn, and the ring parameters
    """
    sim = ImpactX()

    # set numerical parameters and IO control
    if space_charge:
        # The space charge force depends on the local center of the beam: use 2D slices. The
        # wave has |-12 + tune| = 5.8 periods along the beam, with 30 slices per period.
        sim.space_charge = "Sliced2D"
        sim.poisson_solver = "fft"
        sim.n_cell = [24, 24, 192]
        sim.prob_relative = [1.1]
        sim.particle_shape = 1
        sim.space_charge_apply_longitudinal_kick = False
        # one kick before each part of the ring
        sim.strang_split = False
    else:
        sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0

    # domain decomposition & space charge mesh
    sim.init_grids()

    # reference particle
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(kin_energy_MeV)

    # accumulator ring, starting at an extraction kicker
    sim.lattice.load_file("sns_ring.madx", nslice=1)
    ring = [e for e in sim.lattice if not isinstance(e, elements.BeamMonitor)]
    start = [e.name if e.has_name else None for e in ring].index("ekick11")
    ring = ring[start:] + ring[:start]
    circumference = sum(e.ds for e in ring)
    sim.lattice.clear()

    # Twiss functions at the kicker
    R = elements.KnownElementsList(ring).transfer_map(ref, fallback_identity_map=True)
    R = R.to_numpy().astype(float)
    _, beta_x, alpha_x = twiss(R, 0)
    tune, beta, alpha = twiss(R, 2)
    tune += 6.0

    # the impedance of all extraction kickers, constant around the frequency of the instability
    sim.lattice.append(
        elements.TransverseImpedance(
            name="kickers",
            plane="y",
            circumference=circumference,
            tune=tune,
            beta=beta,
            alpha=alpha,
            num_harmonics=24,
            **impedance.table([0.0, 30.0e6], kicker_impedance),
        )
    )

    # linear maps of the parts of the ring
    s = np.cumsum([e.ds for e in ring])
    part = np.minimum(s / circumference * segments, segments - 1).astype(int)
    for i in range(segments):
        elements_i = [e for e, p in zip(ring, part) if p == i]
        sim.lattice.append(
            elements.LinearMap(
                name=f"ring{i}",
                ds=sum(e.ds for e in elements_i),
                R=elements.KnownElementsList(elements_i).transfer_map(
                    ref, fallback_identity_map=True
                ),
            )
        )

    # A beam that fills the ring, from a low-discrepancy sequence, which has less noise than
    # random numbers: regular in time, K-V distribution in x and y, and Gaussian in energy.
    period = circumference / ref.beta  # c*t, m
    n = np.arange(npart) + 0.5
    t = period * (n / npart - 0.5)
    u = [(n * 1.1673039782614187**-k) % 1.0 for k in range(1, 5)]
    quantiles = np.sort(np.random.default_rng(1).normal(size=2_000_000))
    gaussian = np.interp(u[3], np.linspace(0.0, 1.0, quantiles.size), quantiles)
    pt = gaussian * sigma_E_MeV / (ref.mass_MeV * ref.beta_gamma)
    zx = np.sqrt(emittance * u[0]) * np.exp(2j * np.pi * u[1])
    zy = np.sqrt(emittance * (1.0 - u[0])) * np.exp(2j * np.pi * u[2])

    # initial oscillation y + i (beta py + alpha y) of the unstable wave
    phase = 2.0 * np.pi * (harmonic + tune) * t / period
    zy += wave * np.exp(-1j * phase) / math.sqrt(beta)

    sim.beam.add_n_particles(
        zx.real * math.sqrt(beta_x),
        zy.real * math.sqrt(beta),
        t,
        (zx.imag - alpha_x * zx.real) / math.sqrt(beta_x),
        (zy.imag - alpha * zy.real) / math.sqrt(beta),
        pt,
        ref.qm_ratio_SI,
        w=np.full(npart, protons / npart),
    )

    amplitude = []

    def record(sim):
        """Amplitude of the unstable wave at the kicker"""
        df = sim.beam.to_df(local=True)
        y, py, t = (df[c] for c in ("position_y", "momentum_y", "position_t"))
        phase = 2.0 * np.pi * (harmonic + tune) * t.to_numpy() / period
        a = y.to_numpy() + 1j * (beta * py.to_numpy() + alpha * y.to_numpy())
        amplitude.append(complex(np.mean(a * np.exp(1j * phase))))

    sim.hook["before_period"] = record

    # run simulation
    sim.periods = turns
    sim.track_particles()

    parameters = {
        "circumference": circumference,
        "tune": tune,
        "beta_y": beta,
        "gamma": ref.gamma,
        "mass_MeV": ref.mass_MeV,
        # change of the arrival time per turn in units of the revolution period and of pt
        "slip": R[4, 5] / period,
        "sigma_pt": float(np.std(pt)),
    }
    sim.finalize()
    return amplitude, parameters


results = {
    "protons": protons,
    "emittance": emittance,
    "harmonic": harmonic,
    "impedance": [kicker_impedance.real, kicker_impedance.imag],
    "beams": [],
}
for space_charge in (False, True):
    amplitude, parameters = track(space_charge)
    results["beams"].append(
        {
            "space_charge": space_charge,
            "real": [a.real for a in amplitude],
            "imag": [a.imag for a in amplitude],
            **parameters,
        }
    )

with open("results.json", "w") as f:
    json.dump(results, f)
