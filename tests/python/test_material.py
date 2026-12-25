#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies the elements in which protons scatter and lose energy, Foil and
# Collimator, against the Bethe equation, the theory of Coulomb scattering and the nuclear
# cross sections, and it verifies the geometry of the material.
#
# -*- coding: utf-8 -*-

import glob

import numpy as np
import pytest

from impactx import Config, ImpactX, elements

mass_MeV = 938.27208943
mass_e_MeV = 0.51099895069
N_A = 6.02214076e23

# Z, A, density in g/cm^3, mean excitation energy in eV, density effect: a, k, x0, x1, C
materials = {
    "carbon": (6, 12.0107, 2.210, 78.0, (0.2076, 2.9532, -0.0090, 2.4817, 2.8926)),
    "copper": (29, 63.546, 8.960, 322.0, (0.1434, 2.9044, -0.0254, 3.2792, 4.4190)),
}


def kinematics(kin_energy):
    """gamma, beta*gamma, beta and the momentum in MeV of a proton"""
    gamma = 1.0 + kin_energy / mass_MeV
    bg = np.sqrt(gamma**2 - 1.0)
    return gamma, bg, bg / gamma, bg * mass_MeV


def stopping_power(material, kin_energy):
    """Bethe equation, in MeV cm^2/g"""
    Z, A, _, I_eV, (a, k, x0, x1, C) = materials[material]
    gamma, bg, beta, _ = kinematics(kin_energy)
    r = mass_e_MeV / mass_MeV
    T_max = 2.0 * mass_e_MeV * bg**2 / (1.0 + 2.0 * gamma * r + r**2)
    x = np.log10(bg)
    delta = 2.0 * np.log(10.0) * x - C + a * (x1 - x) ** k if x > x0 else 0.0
    L = np.log(2.0 * mass_e_MeV * bg**2 * T_max / (I_eV * 1.0e-6) ** 2)
    return 0.307075 * Z / A / beta**2 * (0.5 * L - beta**2 - 0.5 * delta)


def chi_c(material, kin_energy, thickness):
    """Characteristic angle: chi_c^2/theta^2 collisions have a larger angle than theta"""
    Z, A, *_ = materials[material]
    _, _, beta, p = kinematics(kin_energy)
    return np.sqrt(0.157 * Z * (Z + 1) / A * thickness) / (p * beta)


def track(
    element,
    npart,
    kin_energy,
    x=0.0,
    y=0.0,
    px=0.0,
    py=0.0,
    species="proton",
    w=None,
    diagnostics=False,
):
    """Track particles through an element

    Returns the beam as a dictionary of arrays and the number of lost particles.
    """
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = diagnostics
    sim.verbose = 0
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_species(species).set_kin_energy_MeV(kin_energy)

    ones = np.ones(npart)
    kwargs = dict(bunch_charge=1.0e-12) if w is None else dict(w=w)
    sim.beam.add_n_particles(
        x * ones,
        y * ones,
        0.0 * ones,
        px * ones,
        py * ones,
        0.0 * ones,
        ref.qm_ratio_SI,
        **kwargs,
    )
    sim.lattice.extend(element if isinstance(element, list) else [element])
    sim.track_particles()

    def arrays(pc):
        if pc.total_number_of_particles() == 0:
            return {"x": np.array([])}
        df = pc.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
        return {
            name: df[column].to_numpy().astype(np.float64)
            for name, column in [
                ("x", "position_x"),
                ("y", "position_y"),
                ("t", "position_t"),
                ("px", "momentum_x"),
                ("py", "momentum_y"),
                ("pt", "momentum_t"),
            ]
        }

    beam = arrays(sim.beam)
    lost = npart - len(beam["x"])
    beam["s"] = ref.s
    sim.finalize()
    return beam, lost


def energy_loss(beam, kin_energy):
    """energy loss in MeV"""
    return beam["pt"] * kinematics(kin_energy)[3]


def angle(beam, kin_energy):
    """polar angle"""
    beta = kinematics(kin_energy)[2]
    p = np.sqrt(1.0 - 2.0 * beam["pt"] / beta + beam["pt"] ** 2)
    return np.arcsin(np.hypot(beam["px"], beam["py"]) / p)


def expect_fraction(fraction, expected, npart, systematic=0.0):
    """Compare with an expected probability: 5 standard deviations"""
    tolerance = 5.0 * np.sqrt(expected * (1.0 - expected) / npart)
    assert fraction == pytest.approx(expected, abs=tolerance + systematic * expected)


@pytest.mark.parametrize(
    "material,thickness,kin_energy,theta",
    # The angles are exceeded by 70%, 50%, 20% and 5% of the protons, relative to chi_c. They
    # are from a numerical integration of the theory of multiple scattering,
    #   P(>theta) = 1 - theta int J_1(k theta) exp(-int (1 - J_0(k chi)) dn/dchi dchi) dk,
    # with the cross section of Rutherford, the screening angle of Moliere and the form
    # factor of the nucleus.
    [
        # a stripping foil: 4.3 collisions per proton
        ("carbon", 4.0e-4, 1000.0, [0.8012, 1.2742, 2.5221, 5.0199]),
        # 300 collisions per proton
        ("copper", 0.05, 200.0, [1.7738, 2.5089, 4.0191, 6.2471]),
    ],
)
def test_foil(material, thickness, kin_energy, theta):
    """Scattering angle, energy loss and nuclear interactions of protons in a thin foil"""
    npart = 200_000
    foil = elements.Foil(areal_density=10.0 * thickness, material=material)
    beam, lost = track(foil, npart, kin_energy)

    # Coulomb scattering: from the most likely angles ...
    th = angle(beam, kin_energy) / chi_c(material, kin_energy, thickness)
    for limit, expected in zip(theta, [0.7, 0.5, 0.2, 0.05]):
        expect_fraction(np.mean(th > limit), expected, npart, systematic=0.01)
    # ... to rare collisions with a large angle: more likely with some more collisions
    single = np.mean(th > 25.0)
    assert 0.0 < single < 5.0e-3
    assert single == pytest.approx(1.0 / 25.0**2, rel=0.35)
    # isotropic
    phi = np.arctan2(beam["py"], beam["px"])
    assert abs(np.mean(np.cos(phi))) < 5.0 / np.sqrt(2.0 * npart)
    assert abs(np.mean(np.sin(phi))) < 5.0 / np.sqrt(2.0 * npart)

    # energy loss: a few protons create delta electrons with a high energy
    dE = energy_loss(beam, kin_energy)
    assert np.all(dE >= 0.0)
    expected = stopping_power(material, kin_energy) * thickness
    assert np.mean(dE) == pytest.approx(
        expected, abs=5.0 * np.std(dE) / np.sqrt(npart), rel=0.01
    )
    assert np.median(dE) < np.mean(dE)

    # a thin element does not change the position and time
    for name in ["x", "y", "t", "s"]:
        assert np.all(beam[name] == 0.0)

    # inelastic interactions with nuclei
    A = materials[material][1]
    sigma = {"carbon": 0.261, "copper": 0.732}[material]  # barn
    expect_fraction(lost / npart, thickness * N_A / A * sigma * 1e-24, npart)


@pytest.mark.parametrize("nslice", [1, 4])
def test_thick_copper(nslice):
    """Energy loss, multiple scattering and absorption in 2 cm of copper"""
    npart = 20_000
    kin_energy = 1000.0
    ds = 0.02
    copper = elements.Collimator(
        ds=ds, material="copper", action="absorb", nslice=nslice
    )
    beam, lost = track(copper, npart, kin_energy)
    _, A, density, *_ = materials["copper"]
    thickness = density * ds * 100.0  # g/cm^2

    # inelastic interactions with nuclei
    absorption = 1.0 - np.exp(-thickness * N_A / A * 0.792e-24)
    expect_fraction(lost / npart, absorption, npart, systematic=0.005)

    # protons without elastic interaction with nuclei
    px = beam["px"]
    core = np.hypot(beam["px"], beam["py"]) < 0.03
    assert np.mean(core) > 0.85

    # energy loss: integrate the Bethe equation
    expected = kin_energy
    for _ in range(1000):
        expected -= stopping_power("copper", expected) * thickness / 1000
    dE = energy_loss(beam, kin_energy)[core]
    assert np.mean(dE) == pytest.approx(kin_energy - expected, rel=0.005)
    # straggling
    gamma, _, beta, _ = kinematics(kin_energy)
    bohr = np.sqrt(
        0.1569 * 29 / A * thickness * (1.0 - 0.5 * beta**2) / (1.0 - beta**2)
    )
    assert np.std(dE) == pytest.approx(bohr, rel=0.05)

    # scattering that is uniform along the path: offsets and angles are correlated. This is
    # for the second moments of all particles, not only of those with a small angle.
    assert np.std(beam["x"]) == pytest.approx(ds * np.std(px) / np.sqrt(3.0), rel=0.05)
    assert np.corrcoef(beam["x"], px)[0, 1] == pytest.approx(
        np.sqrt(3.0) / 2.0, abs=0.02
    )
    # longer path and lower velocity: the protons are late
    assert np.all(beam["t"] > 0.0)
    assert beam["s"] == pytest.approx(ds, rel=1.0e-6)


def test_range():
    """Protons stop: the range of 50 MeV protons in carbon is 1.1 cm"""
    npart = 2_000
    kin_energy = 50.0
    csda, energy = 0.0, kin_energy
    while energy > 1.0:
        step = 0.01 * energy / stopping_power("carbon", energy)
        energy *= 0.99
        csda += step / 2.210 * 0.01  # m
    assert 0.010 < csda < 0.012

    for ds, transmitted in [(0.94 * csda, True), (1.06 * csda, False)]:
        window = elements.Collimator(ds=ds, material="carbon", action="absorb")
        beam, lost = track(window, npart, kin_energy)
        if transmitted:
            assert len(beam["x"]) > 0.9 * npart
        else:
            assert len(beam["x"]) == 0


def test_density():
    """The energy loss is proportional to the density"""
    npart = 10_000
    dE = []
    for density in [0.0, 2210.0, 1105.0]:
        window = elements.Collimator(
            ds=1.0e-3, material="carbon", action="absorb", density=density
        )
        beam, _ = track(window, npart, 1000.0)
        dE.append(np.median(energy_loss(beam, 1000.0)))
    assert dE[1] == pytest.approx(dE[0], rel=0.02)
    # the density changes the most probable energy loss by a logarithm, too
    assert 0.44 < dE[2] / dE[0] < 0.5


def analytic_chord(x, y, xp, yp, length, a, b, elliptical):
    """Length of a straight line in a rectangle or an ellipse, by sampling"""
    s = (np.arange(20_000) + 0.5) / 20_000 * length
    u = (x + s * xp) / a if a > 0 else 0.0 * s
    v = (y + s * yp) / b if b > 0 else 0.0 * s
    inside = u**2 + v**2 < 1 if elliptical else (np.abs(u) < 1) & (np.abs(v) < 1)
    return np.mean(inside) * length * np.sqrt(1.0 + xp**2 + yp**2)


@pytest.mark.parametrize("action", ["transmit", "absorb"])
@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize("aperture", [(0.01, 0.02), (0.01, 0.0), (0.0, 0.02)])
def test_geometry(action, shape, aperture):
    """The path length in the material, with protons that cross the surface"""
    npart = 4_000
    ds = 1.0
    kin_energy = 1000.0
    rotation = 30.0  # deg
    c, s = np.cos(np.deg2rad(rotation)), np.sin(np.deg2rad(rotation))
    dx, dy = 2.0e-3, -1.0e-3
    beta = kinematics(kin_energy)[2]

    # low density: the energy loss is proportional to the path length in the material
    # and the scattering does not change the path
    density = 1.0

    lines = [  # in the frame of the collimator
        (0.0, 0.0, 0.0, 0.0),  # on axis
        (-0.03, 0.001, 0.05, 0.004),  # through a side, then out of the other side
        (0.002, 0.003, 0.003, 0.03),  # from the inside to the outside
        (0.031, -0.03, -0.02, 0.025),  # enters
        (0.012, 0.024, 0.001, 0.003),  # stays outside
        (0.0185, 0.0, -0.0195, 0.0410),  # across a corner
    ]
    collimator = elements.Collimator(
        ds=ds,
        material="carbon",
        aperture_x=aperture[0],
        aperture_y=aperture[1],
        shape=shape,
        action=action,
        density=density,
        dx=dx,
        dy=dy,
        rotation=rotation,
        nslice=3,
    )
    for x, y, xp, yp in lines:
        pz = 1.0 / np.sqrt(1.0 + xp**2 + yp**2)
        beam, _ = track(
            collimator,
            npart,
            kin_energy,
            x=c * x - s * y + dx,
            y=s * x + c * y + dy,
            px=pz * (c * xp - s * yp),
            py=pz * (s * xp + c * yp),
        )
        total = ds / pz
        path = analytic_chord(x, y, xp, yp, ds, *aperture, shape == "elliptical")
        if action == "transmit":
            path = total - path
        dE = energy_loss(beam, kin_energy)
        if path == 0.0:
            assert np.all(dE == 0.0)
            # an exact drift
            assert np.std(beam["x"]) < 1.0e-8
        else:
            # as in a solid slab with the thickness of this path
            slab = elements.Collimator(
                ds=path, material="carbon", action="absorb", density=density
            )
            expected, _ = track(slab, npart, kin_energy)
            assert np.median(dE) == pytest.approx(
                np.median(energy_loss(expected, kin_energy)), rel=0.05
            )
        # position at the exit
        x_out, y_out = x + ds * xp, y + ds * yp
        tol = 2.0e-5
        assert np.median(beam["x"]) == pytest.approx(
            c * x_out - s * y_out + dx, abs=tol
        )
        assert np.median(beam["y"]) == pytest.approx(
            s * x_out + c * y_out + dy, abs=tol
        )
        assert np.median(beam["t"]) == pytest.approx(
            (1.0 / pz - 1.0) * ds / beta, abs=tol
        )


@pytest.mark.parametrize("species", ["proton", "electron"])
def test_black(species):
    """A black absorber stops all particles that touch it, at its surface"""
    x = np.array([0.0, 0.009, -0.009, 0.011, 0.0, 0.0])
    px = np.array([0.0, 0.002, -0.0005, -0.01, 0.02, 0.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
    collimator = elements.Collimator(
        ds=1.0, material="black", aperture_x=0.01, name="slit"
    )
    beam, lost = track(
        collimator, len(x), 1000.0, x=x, y=y, px=px, species=species, diagnostics=True
    )
    assert lost == 3
    # open in y
    assert np.allclose(np.sort(beam["x"]), [-0.0095, 0.0, 0.0], atol=1.0e-7)

    io = pytest.importorskip("openpmd_api")
    (lost_file,) = glob.glob("diags/openPMD/particles_lost.*")
    series = io.Series(lost_file, io.Access.read_only)
    x_lost = series.iterations[0].particles["beam"].to_df()["position_x"].to_numpy()
    assert np.allclose(np.sort(x_lost), [0.01, 0.01, 0.011], atol=1.0e-7)


@pytest.mark.parametrize("areal_density", [0.0, 1.0])
def test_black_foil(areal_density):
    """A black foil stops all particles that hit it, also without a mass"""
    x = np.array([0.0, 0.009, 0.011])
    foil = elements.Foil(
        areal_density=areal_density, material="black", half_size_x=0.01, name="foil"
    )
    beam, lost = track(foil, len(x), 1000.0, x=x)
    assert lost == 2
    assert np.allclose(beam["x"], [0.011])


@pytest.mark.parametrize("element", ["foil", "collimator"])
def test_other_species(element):
    """The material model is only valid for protons"""
    el = {
        "foil": elements.Foil(areal_density=4.0e-3),
        "collimator": elements.Collimator(ds=0.1, material="copper"),
    }[element]
    with pytest.raises(RuntimeError, match="only implemented for protons"):
        track(el, 10, 1000.0, species="electron")


def test_foil_hits():
    """The size of the foil and the number of particles that hit it"""
    x = np.array([0.0, 0.004, 0.006, 0.0, 0.012, 0.0])
    y = np.array([0.0, 0.0, 0.0, 0.009, 0.0, 0.011])
    w = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * 1.0e6
    foil = elements.Foil(
        areal_density=4.0e-3, half_size_x=0.005, half_size_y=0.01, dx=0.002
    )
    assert foil.hits() == 0.0
    # twice through the same foil
    beam, _ = track([foil, foil], len(x), 1000.0, x=x, y=y, w=w)
    hit = np.array([True, True, True, True, False, False])
    assert np.array_equal(beam["pt"] != 0.0, hit)
    assert foil.hits() == pytest.approx(2.0 * np.sum(w[hit]))
    assert foil.hits(only_local=True) == pytest.approx(2.0 * np.sum(w[hit]))
    foil.reset_hits()
    assert foil.hits() == 0.0


def test_reference_and_map():
    """The reference particle and the envelope do not see the material"""
    sim = ImpactX()
    sim.verbose = 0
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_species("proton").set_kin_energy_MeV(1000.0)

    rtol = 1.0e-12 if Config.precision == "DOUBLE" else 1.0e-6
    collimator = elements.Collimator(ds=0.5, material="copper", aperture_x=0.01)
    R = collimator.transfer_map(ref).to_numpy()
    D = elements.Drift(ds=0.5).transfer_map(ref).to_numpy()
    assert np.allclose(R, D, rtol=rtol, atol=0.0)
    foil = elements.Foil(areal_density=1.0)
    assert np.array_equal(foil.transfer_map(ref).to_numpy(), np.eye(6))

    for el in [collimator, foil]:
        with pytest.raises(RuntimeError, match="not supported"):
            el.reverse()
    with pytest.raises(ValueError, match="must not be negative"):
        elements.Foil(areal_density=-1.0)
    with pytest.raises(ValueError, match="must not be negative"):
        collimator.density = -1.0
    sim.finalize()
