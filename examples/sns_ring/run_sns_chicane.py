#!/usr/bin/env python3
#
# Copyright 2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import json
import math

import numpy as np

import amrex.space3d as amr
from impactx import ImpactX, distribution, elements, push, twiss

# field map of the four magnets of the injection chicane
fringe = 0.06  # m, rms width of the edges of the field
half_width = 0.30  # m, of the poles
margin = 0.36  # m, from the hard edges of the outer magnets to the end of the map


def survey(magnets, drifts):
    """Position of the magnets on the axis of the ring, and height of the closed orbit

    @param magnets the four magnets with hard edges
    @param drifts lengths along the orbit between the magnets
    @return start, end (from the entrance of the first magnet), curvature; orbit height
    """
    edges, z, x, angle, heights = [], 0.0, 0.0, 0.0, []
    for magnet, drift in zip(magnets, [*drifts, 0.0]):
        rc = magnet.rc(ref)
        out = angle - magnet.ds / rc
        length = rc * (math.sin(angle) - math.sin(out))
        edges.append((z, z + length, 1.0 / rc))
        x += rc * (math.cos(out) - math.cos(angle))
        heights.append(x)
        z += length + drift * math.cos(out)
        x += drift * math.sin(out)
        angle = out
    return edges, max(heights)


def chicane_field(edges, rigidity):
    """Magnetic field of all magnets with overlapping fringe fields, in T

    In the midplane, the edges of the poles are error functions. Off the midplane, the field
    fulfills Maxwell's equations: each Fourier component of By grows with cosh(k y).

    @param edges start, end and curvature of the magnets
    @param rigidity magnetic rigidity of the beam in T m
    @return field map for elements.FieldMap3D
    """
    z_first, z_last = edges[0][0] - margin, edges[-1][1] + margin
    y = np.linspace(-0.06, 0.06, 13)
    # periodic grid that is wider than the poles
    num_x, num_z = 144, 400
    x = 0.01 * (np.arange(num_x) - num_x // 2)
    z = np.linspace(z_first, z_last, num_z + 1)[:-1]
    kx = 2.0 * np.pi * np.fft.fftfreq(num_x, 0.01)[:, np.newaxis]
    kz = 2.0 * np.pi * np.fft.fftfreq(num_z, z[1] - z[0])[np.newaxis, :]
    k = np.hypot(kx, kz)

    # Fourier transform of the field in the midplane, with the analytic integral of each pole
    def box(k, first, last):
        integral = (last - first) * np.sinc(0.5 * k * (last - first) / np.pi)
        return integral * np.exp(-0.5j * k * (first + last) - 0.5 * (k * fringe) ** 2)

    spectrum = np.zeros(k.shape, dtype=complex)
    for start, end, curvature in edges:
        spectrum += rigidity * curvature * box(kz, start, end)
    spectrum *= box(kx, -half_width, half_width)
    spectrum *= np.exp(1j * (kx * x[0] + kz * z[0])) / (0.01 * (z[1] - z[0]))

    b = np.zeros((3, num_x, len(y), num_z + 1))
    for i in range(len(y)):
        sinh = np.where(k > 0.0, np.sinh(k * y[i]) / np.where(k > 0.0, k, 1.0), y[i])
        components = [1j * kx * sinh, np.cosh(k * y[i]), 1j * kz * sinh]
        for c in range(3):
            b[c, :, i, :-1] = np.fft.ifft2(components[c] * spectrum).real
    b[..., -1] = b[..., 0]  # periodic

    # keep the region around the orbit bump
    keep = (x > -0.085) & (x < 0.205)
    return dict(
        ds=z_last - z_first,
        xmin=x[keep][0],
        xmax=x[keep][-1],
        ymin=y[0],
        ymax=y[-1],
        bx=b[0][keep],
        by=b[1][keep],
        bz=b[2][keep],
    )


def tunes_and_beta(R):
    """Fractional tunes and Twiss functions from the one-turn map"""
    optics = {}
    for plane, i in (("x", 0), ("y", 2)):
        cos_mu = 0.5 * (R[i, i] + R[i + 1, i + 1])
        sin_mu = math.copysign(math.sqrt(1.0 - cos_mu**2), R[i, i + 1])
        optics[f"tune_{plane}"] = math.atan2(sin_mu, cos_mu) / (2.0 * math.pi) % 1.0
        optics[f"beta_{plane}"] = R[i, i + 1] / sin_mu
        optics[f"alpha_{plane}"] = 0.5 * (R[i, i] - R[i + 1, i + 1]) / sin_mu
    return optics


def linear_map(lattice, ref):
    return lattice.transfer_map(ref, fallback_identity_map=True).to_numpy()


sim = ImpactX()

# set numerical parameters and IO control
sim.space_charge = False
sim.slice_step_diagnostics = False

# domain decomposition & space charge mesh
sim.init_grids()

# reference particle
ref = sim.beam.ref
ref.set_charge_qe(1.0).set_mass_MeV(938.27231).set_kin_energy_MeV(800.0)

# lattice of the accumulator ring, without output in the beam position monitors
sim.lattice.load_file("sns_ring.madx", nslice=1)
ring = [
    e for e in sim.lattice if not isinstance(e, (elements.BeamMonitor, elements.Marker))
]
sim.lattice.clear()

# The lattice starts between the second and the third magnet of the chicane. Start at the
# quadrupole that follows the last magnet instead.
index = {e.name: i for i, e in enumerate(ring) if e.has_name}
start = index["qtv_a12"]
ring = [*ring[start:], *ring[:start]]
index = {e.name: i for i, e in enumerate(ring) if e.has_name}

# the magnets with hard edges, and the drifts in front of them
names = ["dh_a10", "dh_a11", "dh_a12", "dh_a13"]
magnets = [ring[index[name]] for name in names]
first, last = index["dh_a10_edge_entry"], index["dh_a13_edge_exit"]
drifts = [
    sum(e.ds for e in ring[index[a] + 1 : index[b]]) for a, b in zip(names, names[1:])
]
edges, bump_height = survey(magnets, drifts)

# replace them, with a part of the drifts at both ends
hard_edge = [
    elements.ExactDrift(name="in", ds=margin),
    *ring[first : last + 1],
    elements.ExactDrift(name="out", ds=margin),
]
fields = chicane_field(edges, ref.rigidity_Tm)
field_map = elements.FieldMap3D(
    name="chicane", **fields, follow_orbit=True, int_order=4, mapsteps=80
)
before, after = ring[first - 1], ring[last + 1]
before.ds -= margin
after.ds -= margin

# linear map of the chicane, and optics of the ring
results = {
    "bump_height": bump_height,
    "edges": edges,
    "fringe": fringe,
    "half_width": half_width,
    "margin": margin,
}
for name, chicane in [("hard_edge", hard_edge), ("field_map", [field_map])]:
    # the vertical focusing in the edges depends on the shape of the fringe field: the
    # integral of By (B0 - By) / B0^2 is gap * K2
    for e in chicane:
        if isinstance(e, elements.DipEdge):
            e.g = fringe
            e.K2 = 1.0 / math.sqrt(math.pi)
    lattice = elements.KnownElementsList(chicane)
    R_chicane = linear_map(lattice, ref)
    sim.lattice.clear()
    sim.lattice.extend([*ring[:first], *chicane, *ring[last + 1 :]])
    results[name] = {
        "R": R_chicane.astype(float).tolist(),
        **tunes_and_beta(linear_map(sim.lattice, ref).astype(float)),
    }

# linear map from the start of the ring to the chicane
upstream = elements.KnownElementsList(ring[:first])
results["R_upstream"] = linear_map(upstream, ref).astype(float).tolist()

# orbit of the reference particle in the map
num_slices = 40
probe = elements.FieldMap3D(
    **fields, follow_orbit=True, int_order=4, mapsteps=2, nslice=num_slices
)
probe_ref = ref.copy()
orbit = [[probe_ref.x, probe_ref.z]]
for _ in range(num_slices):
    push(probe_ref, probe)
    orbit.append([probe_ref.x, probe_ref.z])
results["orbit"] = orbit
results["angle_out"] = math.atan2(probe_ref.px, probe_ref.pz)

# a beam that is matched to the ring with the field map
turns = 50
emitt = 20.0e-6  # rms, m rad
optics = results["field_map"]
distr = distribution.Waterbag(
    **twiss(
        beta_x=optics["beta_x"],
        beta_y=optics["beta_y"],
        beta_t=1.0e4,
        emitt_x=emitt,
        emitt_y=emitt,
        emitt_t=1.0e-10,
        alpha_x=optics["alpha_x"],
        alpha_y=optics["alpha_y"],
        alpha_t=0.0,
    )
)
sim.add_particles(1.0e-9, distr, 1000)

monitor = elements.BeamMonitor("monitor", backend="h5", period_sample_intervals=turns)
sim.lattice.insert(0, monitor)
sim.periods = turns + 1
sim.track_particles()

results.update(turns=turns, emitt=emitt)
if amr.ParallelDescriptor.IOProcessor():
    with open("chicane.json", "w") as f:
        json.dump(results, f)

# clean shutdown
sim.finalize()
