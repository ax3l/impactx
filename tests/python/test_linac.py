#!/usr/bin/env python3
#
# Copyright 2022-2026 ImpactX contributors
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# -*- coding: utf-8 -*-

import glob
import math

import numpy as np
import pytest
from scipy.integrate import trapezoid

from impactx import (
    Config,
    CoordSystem,
    ImpactX,
    coordinate_transformation,
    distribution,
    elements,
    push,
    twiss,
)
from impactx.linac import (
    BeamPositionMonitor,
    Cavity,
    CurrentMonitor,
    LinacElement,
    LinacLattice,
    LinacModel,
    Screen,
    WireScanner,
    enge_profile,
    pmq_profile,
    read_axis_field,
)

MASS_MEV = 939.294  # H-
BUNCH_FREQUENCY = 400.0e6
C0 = 299792458.0

# A short linac: two sequences, two cavities, where the second one has two gaps.
# The phases are for H-: the energy gain is q V cos(phase).
LATTICE = """<?xml version="1.0" ?>
<test>
 <LINE1 length="1.0" name="LINE1" bpmFrequency="800e6">
  <Cavities><Cavity name="CAV1" frequency="400e6" ampl="1.0" pos="0.5"/></Cavities>
  <accElement name="Q1" type="QUAD" pos="0.2" length="0.1">
   <parameters field="-10.0" aperture="0.04" aprt_type="1"/></accElement>
  <accElement name="HC1" type="DCH" pos="0.2" length="0.0">
   <parameters B="0.0" effLength="0.1"/></accElement>
  <accElement name="VC1" type="DCV" pos="0.2" length="0.0">
   <parameters B="0.0" effLength="0.1"/></accElement>
  <accElement name="G1" type="RFGAP" pos="0.5" length="0.0">
   <parameters E0L="1.0e-4" E0TL="0.8e-4" phase="120" mode="0" cavity="CAV1"
    aperture="0.03" aprt_type="1"/>
   <TTFs beta_min="0.05" beta_max="0.10">
    <polyT order="2" pcoefs="1.0 0.0 -1.5e-5"/><polyS order="0" pcoefs="0.0"/></TTFs>
  </accElement>
  <accElement name="BPM1" type="MARKER" pos="0.7" length="0.0"><parameters/></accElement>
  <accElement name="Q2" type="QUAD" pos="0.8" length="0.1">
   <parameters field="10.0" aperture_x="0.05" aperture_y="0.03" aprt_type="3"/></accElement>
 </LINE1>
 <LINE2 length="1.0" name="LINE2" bpmFrequency="800e6">
  <Cavities><Cavity name="CAV2" frequency="400e6" ampl="1.0" pos="0.3"/></Cavities>
  <accElement name="G2" type="RFGAP" pos="0.3" length="0.0">
   <parameters E0L="1.0e-4" E0TL="0.8e-4" phase="150" mode="0" cavity="CAV2"/>
   <TTFs beta_min="0.05" beta_max="0.10">
    <polyT order="2" pcoefs="1.0 0.0 -1.5e-5"/><polyS order="0" pcoefs="0.0"/></TTFs>
  </accElement>
  <accElement name="G3" type="RFGAP" pos="0.355" length="0.0">
   <parameters E0L="1.0e-4" E0TL="0.8e-4" phase="150" mode="0" cavity="CAV2"/>
   <TTFs beta_min="0.05" beta_max="0.10">
    <polyT order="2" pcoefs="1.0 0.0 -1.5e-5"/><polyS order="0" pcoefs="0.0"/></TTFs>
  </accElement>
  <accElement name="BPM2" type="MARKER" pos="0.6" length="0.0"><parameters/></accElement>
  <accElement name="WS2" type="MARKER" pos="0.7" length="0.0"><parameters/></accElement>
  <accElement name="END" type="MARKER" pos="1.0" length="0.0"><parameters/></accElement>
 </LINE2>
</test>
"""


@pytest.fixture
def lattice_file(tmp_path):
    file = tmp_path / "linac.xml"
    file.write_text(LATTICE)
    return file


@pytest.fixture
def linac(lattice_file):
    return LinacLattice.from_xml(lattice_file)


@pytest.fixture
def sim():
    sim = ImpactX()
    sim.particle_shape = 2
    sim.space_charge = "Ellipsoid3D"
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    ref = sim.beam.ref
    ref.set_charge_qe(-1.0).set_mass_MeV(MASS_MEV).set_kin_energy_MeV(2.5)
    yield sim
    sim.finalize()


def add_beam(sim, npart=2000):
    """Add 38 mA in every bucket"""
    ref = sim.beam.ref
    distr = distribution.Waterbag(
        **twiss(
            beta_x=0.3,
            beta_y=0.3,
            beta_t=100.0,
            emitt_x=1.0e-6,
            emitt_y=1.0e-6,
            emitt_t=1.0e-6,
            mean_x=0.4e-3,
            mean_y=-0.2e-3,
        )
    )
    sim.add_particles(38.0e-3 / BUNCH_FREQUENCY, distr, npart)
    return ref


def names_of(lattice, kind):
    return [e.name for e in lattice if isinstance(e, kind)]


def energy_gains(ref, lattice):
    """Energy gain of the reference particle in each RF gap, in MeV"""
    ref = ref.copy()
    gains = {}
    for e in lattice:
        before = ref.kin_energy_MeV
        ref.sedge = ref.s
        for _ in range(e.nslice):
            push(ref, e)
        if isinstance(e, elements.ShortRF):
            gains[e.name] = ref.kin_energy_MeV - before
    return gains


def test_read(linac):
    """All elements are read, at the right positions"""
    assert linac.length == pytest.approx(2.0)
    assert linac.sequences["LINE2"] == pytest.approx((1.0, 2.0))
    assert linac.bpm_frequencies == {"LINE1": 800.0e6, "LINE2": 800.0e6}
    assert linac["G3"].s == pytest.approx(1.355)
    assert linac["Q1"].settings["gradient"] == -10.0
    assert linac["Q1"].settings["aperture_x"] == pytest.approx(0.02)
    assert linac["Q2"].settings["aperture_shape"] == "rectangular"
    assert linac["Q2"].settings["aperture_y"] == pytest.approx(0.015)
    assert linac["G1"].settings["voltage"] == pytest.approx(1.0e5)
    assert linac["G1"].settings["ttf_T"] == [1.0, 0.0, -1.5e-5]
    assert linac["CAV1"].phase == 120.0
    assert linac["CAV2"].phase == 150.0
    assert [e.name for e in linac.select("quad", "LINE1")] == ["Q1", "Q2"]
    with pytest.raises(KeyError):
        linac["unknown"]


def test_read_multipoles(sim, tmp_path):
    """Multipoles are normal if the file does not list an orientation"""

    def read(attributes):
        quad = '<parameters field="-10.0" aperture="0.04" aprt_type="1"/>'
        assert quad in LATTICE
        file = tmp_path / "multipoles.xml"
        file.write_text(LATTICE.replace(quad, quad[:-2] + f" {attributes}/>"))
        return LinacLattice.from_xml(file)

    linac = read('poles="2, 5" kls="0.3, 4.0" skews="1, 0"')
    assert linac["Q1"].settings["multipoles"] == [(2, 0.3, True), (5, 4.0, False)]
    linac = read('poles="2, 5" kls="0.3, 4.0"')
    assert linac["Q1"].settings["multipoles"] == [(2, 0.3, False), (5, 4.0, False)]
    assert "Q1" in names_of(linac.build(sim.beam.ref), elements.Multipole)
    for attributes in (
        'poles="2, 5" kls="0.3"',
        'poles="2, 5" kls="0.3, 4.0" skews="1"',
        'kls="0.3"',
    ):
        with pytest.raises(ValueError, match="Q1.*same number"):
            read(attributes)


def test_read_part_of_file(lattice_file):
    linac = LinacLattice.from_xml(lattice_file, ["LINE2"])
    assert linac.length == pytest.approx(1.0)
    assert linac["G2"].s == pytest.approx(0.3)
    with pytest.raises(ValueError, match="LINE3"):
        LinacLattice.from_xml(lattice_file, ["LINE3"])


def test_build(sim, linac):
    """The ImpactX lattice has the right length, slices, and energy gain"""
    ref = sim.beam.ref
    lattice = linac.build(ref, ds_max=0.01)
    assert ref.s == 0.0  # not modified

    assert sum(e.ds for e in lattice) == pytest.approx(2.0, abs=1.0e-6)
    assert all(e.ds / e.nslice <= 0.01 * (1.0 + 1.0e-4) for e in lattice)
    # the quadrupole is split at the correctors in its center
    assert names_of(lattice, elements.ChrQuad) == ["Q1", "Q1", "Q2"]
    assert names_of(lattice, elements.ShortRF) == ["G1", "G2", "G3"]
    # rectangular apertures are thin elements
    assert names_of(lattice, elements.Aperture) == ["Q2", "Q2"]
    without = linac.build(ref, apertures=False)
    assert names_of(without, elements.Aperture) == []

    # each gap adds its voltage times the transit time factor times the cosine of its phase
    gains = energy_gains(ref, lattice)
    kappa = 2.0 * math.pi * 400.0e6 / (ref.beta * C0)
    ttf = 1.0 - 1.5e-5 * kappa**2
    # the transit time factor is taken at the mean velocity in the gap, not at the entrance
    assert gains["G1"] == pytest.approx(
        0.1 * ttf * math.cos(math.radians(60)), rel=0.02
    )
    assert gains["G2"] == pytest.approx(
        0.1 * ttf * math.cos(math.radians(30)), rel=0.04
    )


def test_constant_gap_model(sim, linac):
    """The energy gain follows from the effective voltage"""
    ref = sim.beam.ref
    gains = energy_gains(ref, linac.build(ref, gap_model="constant"))
    rtol = 1.0e-6 if Config.precision == "DOUBLE" else 2.0e-3
    assert gains["G1"] == pytest.approx(0.08 * math.cos(math.radians(60)), rel=rtol)
    assert gains["G2"] == pytest.approx(0.08 * math.cos(math.radians(30)), rel=rtol)

    # a gap without transit time factors needs this model
    linac["G2"].settings["ttf_T"] = []
    linac.build(ref, gap_model="constant")
    with pytest.raises(ValueError, match="G2 has no transit time factors"):
        linac.build(ref)


def test_timing(sim, linac):
    """A cavity keeps its timing when a cavity upstream changes"""
    ref = sim.beam.ref
    linac.set_timing(ref)
    timing = {name: c.timing for name, c in linac.cavities.items()}
    linac["CAV1"].phase = 140.0
    changed = linac.build(ref)
    assert timing == {name: c.timing for name, c in linac.cavities.items()}
    phases = [e.phase for e in changed if isinstance(e, elements.ShortRF)]

    # an earlier arrival at the second cavity needs a new timing
    linac.set_timing(ref)
    assert linac["CAV1"].timing == pytest.approx(timing["CAV1"], abs=1.0e-1)
    difference = linac["CAV2"].timing - timing["CAV2"]
    assert abs(math.remainder(difference, 360.0)) > 1.0
    assert len(phases) == 3


def test_insert(sim, linac):
    """Markers are replaced with ImpactX elements"""
    ref = sim.beam.ref
    slit = elements.Aperture(aperture_x=0.01, aperture_y=0.01, name="slit")
    lattice = linac.build(ref, insert={"BPM1": [slit, slit]}, apertures=False)
    assert names_of(lattice, elements.Aperture) == ["slit", "slit"]
    assert "BPM1" not in names_of(lattice, elements.Marker)
    with pytest.raises(ValueError, match="unknown"):
        linac.build(ref, insert={"unknown": slit})
    # elements with a length cannot be replaced, and neither can distributed fields
    with pytest.raises(ValueError, match="Q2"):
        linac.build(ref, insert={"Q2": slit})
    with pytest.raises(ValueError, match="G1"):
        linac.build(
            ref,
            insert={"G1": slit},
            field_sequences=["LINE1"],
            gap_profile=gaussian_profile,
        )


def test_rectangular_apertures(sim):
    """All magnets with a rectangular aperture have one at each end"""
    aperture = {
        "aperture_x": 0.01,
        "aperture_y": 0.02,
        "aperture_shape": "rectangular",
    }
    linac = LinacLattice()
    linac.length = 2.0
    linac.sequences = {"LINE": (0.0, 2.0)}
    linac.elements = [
        LinacElement(name, kind, s, length, "LINE", {**settings, **aperture})
        for name, kind, s, length, settings in [
            ("SOL", "solenoid", 0.2, 0.2, {"field": 0.1}),
            ("KICK", "kicker", 0.6, 0.2, {"field_x": 0.0, "field_y": 1.0e-3}),
            ("QUAD", "quad", 1.0, 0.2, {"gradient": 10.0}),
            ("HC", "hcorrector", 1.4, 0.0, {"field": 0.0, "effective_length": 0.1}),
        ]
    ]
    expected = [("SOL", 0.1), ("SOL", 0.3), ("KICK", 0.5), ("KICK", 0.7)]
    expected += [("QUAD", 0.9), ("QUAD", 1.1), ("HC", 1.4)]
    profile = enge_profile(0.2, 0.02)
    for options in (
        {},
        {"ds_max": 0.03},
        {"field_sequences": True},
        {"field_sequences": True, "quad_profile": lambda quad: profile},
    ):
        s, found = 0.0, []
        for e in linac.build(sim.beam.ref, **options):
            if isinstance(e, elements.Aperture):
                assert (e.aperture_x, e.aperture_y) == pytest.approx((0.01, 0.02))
                found.append((e.name, s))
            s += e.ds
        assert [name for name, _ in found] == [name for name, _ in expected]
        assert [s for _, s in found] == pytest.approx([s for _, s in expected])


def test_window(sim, tmp_path):
    """Vacuum windows are slabs of material"""

    def build(index, length, density_factor=0.5):
        window = f'''<accElement name="WIN" type="VACWIN" pos="0.7" length="{length}">
   <parameters material_index="{index}" density_factor="{density_factor}"/></accElement>'''
        marker = """<accElement name="BPM1" type="MARKER" pos="0.7" length="0.0"><parameters/></accElement>"""
        assert marker in LATTICE
        file = tmp_path / f"window_{index}.xml"
        file.write_text(LATTICE.replace(marker, window))
        return LinacLattice.from_xml(file).build(sim.beam.ref)

    for index, material in [(1, "aluminum"), (8, "black")]:
        lattice = build(index, 0.002)
        (window,) = [e for e in lattice if isinstance(e, elements.Collimator)]
        assert window.name == "WIN"
        assert window.ds == pytest.approx(0.002)
        assert window.material == material
        assert window.action == "absorb"
        assert window.aperture_x == 0.0 and window.aperture_y == 0.0
        assert window.density == pytest.approx(
            0.5 * elements.Collimator.default_density(material)
        )
        assert sum(e.ds for e in lattice) == pytest.approx(2.0)

    # without a density, there is no material, but a black absorber has no density
    for index, num_windows in [(1, 0), (8, 1)]:
        lattice = build(index, 0.002, density_factor=0.0)
        assert len(names_of(lattice, elements.Collimator)) == num_windows
        assert sum(e.ds for e in lattice) == pytest.approx(2.0)

    with pytest.raises(ValueError, match="needs a length"):
        build(0, 0.0)


def test_invalid_options(sim, linac):
    ref = sim.beam.ref
    with pytest.raises(ValueError, match="gap_model"):
        linac.build(ref, gap_model="unknown")
    with pytest.raises(ValueError, match="LINE3"):
        linac.build(ref, field_sequences=["LINE3"])
    with pytest.raises(ValueError, match="field_file"):
        linac.build(ref, field_sequences=["LINE1"])
    # alignment errors are not supported for distributed fields
    linac["G1"].settings["dx"] = 1.0e-3
    assert "G1" in names_of(linac.build(ref), elements.ShortRF)
    with pytest.raises(NotImplementedError, match="G1.*alignment"):
        linac.build(ref, field_sequences=["LINE1"], gap_profile=gaussian_profile)
    # lengths and angles
    linac["G3"].length = 0.01
    with pytest.raises(ValueError, match="G3.*length"):
        linac.build(ref)
    linac["G3"].length = 0.0
    linac["Q2"].kind = "bend"
    linac["Q2"].settings["angle"] = 0.0
    with pytest.raises(ValueError, match="Q2.*angle"):
        linac.build(ref)
    length, linac["Q2"].length = linac["Q2"].length, 0.0
    assert "Q2" not in names_of(linac.build(ref), elements.ExactCFbend)
    linac["Q2"].settings["angle"] = 0.1
    with pytest.raises(ValueError, match="Q2.*length"):
        linac.build(ref)
    linac["Q2"].length = length
    linac["Q2"].s = linac["Q1"].s + 0.05
    with pytest.raises(ValueError, match="overlaps"):
        linac.build(ref)


@pytest.mark.parametrize(
    "profile",
    [enge_profile(0.06, 0.03), pmq_profile(0.05, 0.01, 0.03)],
    ids=["enge", "pmq"],
)
def test_profiles(profile):
    """Profiles are symmetric, normalized and fall off at the ends"""
    z, f = profile
    assert trapezoid(f, z) == pytest.approx(1.0)
    assert np.allclose(z, -z[::-1])
    assert np.allclose(f, f[::-1])
    assert f[0] < 0.02 * f.max()
    # The effective length is close to the length of the magnet
    assert 1.0 / f.max() == pytest.approx(0.055, rel=0.15)


def test_read_axis_field(tmp_path):
    file = tmp_path / "field.dat"
    file.write_text("-0.01 0.0\n0.0 5.0\n0.01 0.0\n")
    z, f = read_axis_field(file)
    assert np.allclose(z, [-0.01, 0.0, 0.01])
    assert np.allclose(f, [0.0, 100.0, 0.0])


def gaussian_profile(gap):
    """RF field of a gap"""
    z = np.linspace(-0.025, 0.025, 201)
    f = np.exp(-0.5 * (z / 0.006) ** 2)
    return z, f / trapezoid(f, z)


def test_fields_agree_with_thin_gaps(sim, linac):
    """Thin gaps with the transit time factors of a field are equivalent to this field"""
    ref = sim.beam.ref
    kappa = 2.0 * math.pi * 400.0e6 / (ref.beta * C0)
    # T(kappa) = exp(-(kappa sigma)^2 / 2), as a Taylor series
    a = 0.5 * 0.006**2
    ttf = [1.0, 0.0, -a, 0.0, a**2 / 2, 0.0, -(a**3) / 6]
    assert a * kappa**2 < 0.4
    for name in ("G1", "G2", "G3"):
        linac[name].settings["ttf_T"] = ttf

    out = {}
    for model in (False, True):
        linac.reset_timing()
        lattice = linac.build(
            ref,
            field_sequences=model,
            gap_profile=gaussian_profile,
            apertures=False,
            dz_field=2.5e-4,
            dz_step=5.0e-4,
        )
        assert sum(e.ds for e in lattice) == pytest.approx(2.0, abs=1.0e-6)
        # initial conditions of a few particles, close to the axis
        sim.beam.clear_particles()
        start = np.zeros((5, 6))
        start[1:] = 1.0e-5 * np.eye(6)[:4]
        x, px, y, py, t, pt = start.T
        r = ref.copy()
        sim.space_charge = False
        sim.beam.add_n_particles(
            x, y, t, px, py, pt, ref.qm_ratio_SI, bunch_charge=1.0e-15
        )
        sim.lattice.clear()
        sim.lattice.extend(lattice)
        sim.track_particles()
        df = sim.beam.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
        phase_space = df[["position_x", "momentum_x", "position_y", "momentum_y"]]
        phase_space = phase_space.to_numpy()
        # columns of the transverse map
        M = (phase_space[1:] - phase_space[0]) / 1.0e-5
        out[model] = (sim.beam.ref.kin_energy_MeV, M)
        sim.beam.set_ref_particle(r)

    (W_thin, M_thin), (W_field, M_field) = out[False], out[True]
    assert W_thin > 2.6
    assert W_field - 2.5 == pytest.approx(W_thin - 2.5, rel=1.0e-2)
    atol = 0.02 * np.abs(M_thin).max()
    assert np.allclose(M_field, M_thin, rtol=0.0, atol=atol)


def test_instruments(sim):
    """Readings agree with the particle data"""
    ref = add_beam(sim)
    f = 2.0 * BUNCH_FREQUENCY
    instruments = {
        "bpm": BeamPositionMonitor("bpm", f),
        "current": CurrentMonitor("current"),
        "wire": WireScanner("wire", bins=40),
        "screen": Screen("screen", bins=(30, 20)),
    }
    sim.lattice.append(elements.ExactDrift(ds=0.1))
    sim.lattice.extend([i.element for i in instruments.values()])
    sim.track_particles()
    r = {name: i.reading for name, i in instruments.items()}

    m = sim.beam.beam_moments()
    charge = 38.0e-3 / BUNCH_FREQUENCY
    rtol = 1.0e-6 if Config.precision == "DOUBLE" else 1.0e-3
    assert r["current"]["charge"] == pytest.approx(charge, rel=rtol)
    assert r["bpm"]["x"] == pytest.approx(m["mean_x"])
    assert r["bpm"]["y"] == pytest.approx(m["mean_y"])
    k = 2.0 * math.pi * f / C0
    phase = math.degrees(k * (ref.t + m["mean_t"]))
    assert math.remainder(r["bpm"]["phase"] - phase, 360.0) == pytest.approx(
        0.0, abs=1.0e-6 if Config.precision == "DOUBLE" else 1.0e-1
    )
    amplitude = charge * math.exp(-0.5 * (k * m["sigma_t"]) ** 2)
    assert r["bpm"]["amplitude"] == pytest.approx(amplitude, rel=rtol)

    # all particles are in the profiles
    wire, screen = r["wire"], r["screen"]
    for axis in "xy":
        axis_mean = np.average(wire[f"{axis}_axis"], weights=wire[f"{axis}_profile"])
        bin_size = wire[f"{axis}_axis"][1] - wire[f"{axis}_axis"][0]
        assert wire[f"{axis}_profile"].sum() == pytest.approx(charge, rel=rtol)
        assert axis_mean == pytest.approx(m[f"mean_{axis}"], abs=0.1 * bin_size)
    assert screen["image"].shape == (20, 30)
    assert screen["image"].sum() == pytest.approx(charge, rel=rtol)
    image_x = screen["image"].sum(axis=0)
    bin_size = screen["x_axis"][1] - screen["x_axis"][0]
    mean_x = np.average(screen["x_axis"], weights=image_x)
    assert mean_x == pytest.approx(m["mean_x"], abs=0.1 * bin_size)


def test_instruments_without_beam(sim):
    """Instruments do not fail if all particles are lost"""
    add_beam(sim, npart=100)
    instruments = [
        BeamPositionMonitor("bpm", 800.0e6),
        CurrentMonitor("current"),
        WireScanner("wire"),
        Screen("screen"),
    ]
    absorber = elements.Aperture(
        aperture_x=1.0, aperture_y=1.0, action="absorb", name="absorber"
    )
    sim.lattice.append(absorber)
    sim.lattice.extend([i.element for i in instruments])
    sim.track_particles()
    assert instruments[0].reading["amplitude"] == 0.0
    assert instruments[1].reading["charge"] == 0.0
    assert np.all(instruments[2].reading["x_profile"] == 0.0)
    assert np.all(instruments[3].reading["image"] == 0.0)


def test_model(sim, linac):
    """Settings change the beam behind them, as in a simulation from the start"""
    add_beam(sim)
    # a lattice file can list a cavity without a gap
    linac.cavities["CAV3"] = Cavity("CAV3", 400.0e6)
    instruments = [
        BeamPositionMonitor(name, linac.bpm_frequencies["LINE1"])
        for name in ("BPM1", "BPM2")
    ]
    instruments += [WireScanner("WS2"), CurrentMonitor("END")]
    model = LinacModel(
        sim,
        linac,
        BUNCH_FREQUENCY,
        instruments,
        checkpoint_distance=0.4,
        margin=0.0,
        options={"ds_max": 0.05},
    )
    design = model.get_measurements()
    assert set(design) == {"BPM1", "BPM2", "WS2", "END"}
    # some particles are lost in the apertures
    current = abs(sim.beam.beam_moments()["charge_C"]) * BUNCH_FREQUENCY
    assert design["END"]["current"] == pytest.approx(current)
    assert 0.0 < current < 38.0e-3
    assert design["BPM1"]["frequency"] == 800.0e6
    assert design["WS2"]["x_histogram"].shape == (50, 2)

    settings = model.get_settings()
    assert set(settings) == {"Q1", "Q2", "HC1", "VC1", "CAV1", "CAV2", "CAV3"}
    assert settings["Q1"] == {"dB/dr": -10.0}
    assert settings["CAV2"]["phase"] == pytest.approx(math.radians(150.0))
    assert settings["CAV2"]["amp"] == 1.0

    # nothing to do
    model.update_optics({"Q1": {"dB/dr": -10.0}})
    model.track()
    assert model.get_measurements(["BPM1"]) == {"BPM1": design["BPM1"]}

    # the second cavity does not change the beam in front of it
    phase = settings["CAV2"]["phase"]
    model.update_optics({"CAV2": {"phase": phase + 0.3}})
    model.track()
    changed = model.get_measurements()
    assert changed["BPM1"] == design["BPM1"]
    assert abs(changed["BPM2"]["phi_avg"] - design["BPM2"]["phi_avg"]) > 1.0e-3

    # tracking from a checkpoint is the same as tracking from the start
    model.force_track()
    full = model.get_measurements()
    rtol = 1.0e-9 if Config.precision == "DOUBLE" else 1.0e-3
    for key in ("x_avg", "y_avg", "phi_avg", "amp_avg"):
        assert changed["BPM2"][key] == pytest.approx(full["BPM2"][key], rel=rtol)

    # a horizontal corrector only acts in the horizontal plane
    model.reset_optics()
    model.update_optics({"HC1": {"B": 2.0e-3}})
    model.track()
    kicked = model.get_measurements()
    kick = abs(2.0e-3 * 0.1 / sim.beam.ref.rigidity_Tm)
    assert abs(kicked["BPM1"]["x_avg"] - design["BPM1"]["x_avg"]) > 0.2 * kick
    assert kicked["BPM1"]["y_avg"] == pytest.approx(design["BPM1"]["y_avg"], rel=1e-2)

    # back to the design
    model.reset_optics()
    model.track()
    again = model.get_measurements()
    for name in ("BPM1", "BPM2"):
        assert again[name] == pytest.approx(design[name], rel=rtol)

    with pytest.raises(KeyError, match="unknown"):
        model.update_optics({"unknown": {"B": 0.0}})
    with pytest.raises(KeyError, match="setting"):
        model.update_optics({"Q1": {"B": 0.0}})


def test_model_lost_particles(sim, linac):
    """The lost particles are the ones for the current settings, not of all trackings"""
    io = pytest.importorskip("openpmd_api")
    npart = 2000
    add_beam(sim, npart)
    sim.diagnostics = True
    sim.slice_step_diagnostics = False

    # a slit in front of the first and behind the last checkpoint, and one at a multiple of the
    # checkpoint distance
    linac.add_marker("S1", 0.3)
    linac.add_marker("S2", 0.8)
    linac.add_marker("S3", 1.9)
    slits = {
        name: elements.Aperture(name=name, aperture_x=ax, aperture_y=1.0)
        for name, ax in (("S1", 3.0e-3), ("S2", 4.0e-3), ("S3", 5.0e-3))
    }
    model = LinacModel(
        sim,
        linac,
        BUNCH_FREQUENCY,
        checkpoint_distance=0.4,
        margin=0.0,
        options={"apertures": False, "insert": slits},
    )
    # no checkpoint is at an element
    assert all(
        abs(point.s - s) > 0.9e-3
        for point in model._checkpoints
        for e in linac.elements
        for s in (e.start, e.end)
    )

    def lost():
        """Number of lost particles in each slit"""
        (file,) = glob.glob("diags/openPMD/particles_lost.*")
        series = io.Series(file, io.Access.read_only)
        s_lost = series.iterations[0].particles["beam"].to_df()["s_lost"].to_numpy()
        # all particles are either in the beam or lost
        assert len(s_lost) + sim.beam.total_number_of_particles() == npart
        counts = [np.count_nonzero(np.abs(s_lost - s) < 1e-4) for s in (0.3, 0.8, 1.9)]
        assert sum(counts) == len(s_lost)
        return counts

    design = lost()
    assert min(design) > 0

    model.force_track()
    assert lost() == design

    # track again from the last checkpoint in front of the second cavity, behind the second slit
    model.update_optics({"CAV2": {"amp": 3.0}})
    model.track()
    changed = lost()
    assert changed[:2] == design[:2]
    assert changed[2] != design[2]
    model.force_track()
    assert lost() == changed

    # the second quadrupole ends behind the second slit, but starts in front of it
    model.reset_optics()
    model.update_optics({"Q2": {"dB/dr": 5.0}})
    model.track()
    changed = lost()
    assert changed[0] == design[0]
    model.force_track()
    assert lost() == changed

    model.reset_optics()
    model.track()
    assert lost() == design


def test_model_without_beam(sim, linac):
    """The model can track again if no particles arrived at the checkpoints"""
    add_beam(sim)
    linac.add_marker("S1", 0.5)
    slit = elements.Aperture(name="S1", aperture_x=1.0e-9, aperture_y=1.0e-9)
    model = LinacModel(
        sim,
        linac,
        BUNCH_FREQUENCY,
        [CurrentMonitor("BPM1"), CurrentMonitor("END")],
        checkpoint_distance=0.4,
        margin=0.0,
        options={"insert": {"S1": slit}},
    )

    def current():
        measurements = model.get_measurements()
        return [measurements[name]["current"] for name in ("BPM1", "END")]

    assert current() == [0.0, 0.0]
    # there is a checkpoint in front of the slit, and others between the slit and the cavity
    assert [point.state is not None for point in model._checkpoints] == [
        point.s < 0.5 for point in model._checkpoints
    ]
    model.update_optics({"CAV2": {"amp": 2.0}})
    model.track()
    assert current() == [0.0, 0.0]

    # open the slit
    slit.aperture_x = slit.aperture_y = 0.02
    model.force_track()
    assert min(current()) > 0.0


def test_model_settings_without_change(sim, linac):
    """Settings that are written back are not a change, also after a change of their unit"""
    add_beam(sim, npart=10)
    model = LinacModel(sim, linac, BUNCH_FREQUENCY)
    for phase in np.linspace(-180.0, 180.0, 1001):
        linac["CAV2"].phase = float(phase)
        model.update_optics(model.get_settings())
        model.update_optics({"CAV2": {"phase": math.radians(phase)}})
        assert model._first_change == math.inf
    model.update_optics({"CAV2": {"phase": 1.0}})
    assert model._first_change == linac["G2"].s


def test_model_after_error(sim, linac):
    """The model can track again after a tracking that stopped in the space charge model"""
    add_beam(sim)
    model = LinacModel(sim, linac, BUNCH_FREQUENCY, [BeamPositionMonitor("BPM2", 8e8)])
    design = model.get_measurements()

    coordinate_transformation(sim.beam, CoordSystem.t)
    model.force_track()
    assert sim.beam.coord_system == CoordSystem.s
    assert model.get_measurements() == design
