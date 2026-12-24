#!/usr/bin/env python3
#
# Copyright 2022-2026 The ImpactX Community
#
# Authors: Axel Huebl
# License: BSD-3-Clause-LBNL
#
# This set of tests verifies RF cavities with a tabulated waveform, RFWaveform, and elements that
# change during tracking, impactx.programs.
#
# -*- coding: utf-8 -*-

import math

import numpy as np
import pytest

from impactx import Config, ImpactX, Map6x6, elements, programs

c0 = 299792458.0
mass_eV = 938.27208943e6
circumference = 248.0
single = Config.precision == "SINGLE"


@pytest.fixture
def sim():
    sim = ImpactX()
    sim.space_charge = False
    sim.diagnostics = False
    sim.verbose = 0
    sim.init_grids()
    sim.beam.ref.set_species("proton").set_kin_energy_MeV(1000.0)
    yield sim
    sim.finalize()


def add_beam(sim, t, pt=0.0, px=0.0):
    ones = np.ones_like(t)
    sim.beam.add_n_particles(
        0.0 * ones,
        0.0 * ones,
        t,
        px * ones,
        0.0 * ones,
        pt * ones,
        sim.beam.ref.qm_ratio_SI,
        bunch_charge=1.0e-12,
    )


def get_beam(sim):
    df = sim.beam.to_df(local=True).reset_index(drop=True).sort_values("idcpu")
    beam = {
        name: df[column].to_numpy(dtype=np.float64)
        for name, column in [
            ("t", "position_t"),
            ("px", "momentum_x"),
            ("pt", "momentum_t"),
        ]
    }
    assert all(np.all(np.isfinite(values)) for values in beam.values())
    return beam


def ring(eta, ref, cavities):
    """A ring without transverse motion and with the slip factor eta

    The coordinate t changes by C/beta eta dp/p per turn. The slip factor of the drift is
    -1/gamma^2.
    """
    R = Map6x6.identity()
    R[5, 6] = -circumference * (eta + ref.gamma**-2) / ref.beta**2
    return [elements.Drift(ds=circumference), elements.LinearMap(R=R), *cavities]


@pytest.mark.parametrize("phase", [-90.0, -60.0, 25.0])
def test_waveform_is_short_rf(sim, phase):
    """A sine wave changes the beam and the reference particle like ShortRF"""
    ref = sim.beam.ref
    V, harmonic = 2.0e-3, 2
    t = np.linspace(-1.3, 1.3, 201) * circumference / ref.beta
    px, pt = 1.0e-3, 2.0e-3
    pt_ref, pz_ref = ref.pt, ref.pz

    def push(element):
        ref.pt, ref.pz = pt_ref, pz_ref
        sim.beam.clear(keep_mass=True, keep_charge=True)
        ref.pt, ref.pz = pt_ref, pz_ref
        add_beam(sim, t, pt=pt, px=px)
        element.push(sim.beam)
        return get_beam(sim), ref.gamma, ref.pz

    phi = math.radians(phase)
    gamma_out = ref.gamma + V * math.cos(phi)
    beta = 0.5 * (ref.beta + math.sqrt(1.0 - gamma_out**-2))
    short = elements.ShortRF(
        V=V, freq=harmonic * beta * c0 / circumference, phase=phase
    )
    n = 8192
    time = np.arange(n) / n - 0.5
    wave = elements.RFWaveform(
        V=V,
        waveform=np.cos(2.0 * np.pi * harmonic * time + phi).tolist(),
        circumference=circumference,
    )

    expected, gamma_short, pz_short = push(short)
    beam, gamma_wave, pz_wave = push(wave)
    assert gamma_wave == pytest.approx(gamma_short, rel=1.0e-6 if single else 1.0e-12)
    assert pz_wave == pytest.approx(pz_short, rel=1.0e-6 if single else 1.0e-12)
    atol = 2.0e-6 * V if not single else 3.0e-7
    np.testing.assert_allclose(beam["pt"], expected["pt"], rtol=0.0, atol=atol)
    np.testing.assert_allclose(beam["px"], expected["px"], rtol=0.0, atol=1.0e-9)
    assert np.ptp(beam["pt"]) > 0.5 * V

    # the linear map, for a small deviation from the reference particle
    np.testing.assert_allclose(
        wave.transfer_map(ref).to_numpy(),
        short.transfer_map(ref).to_numpy(),
        rtol=1.0e-5,
        atol=1.0e-7,
    )


def test_waveform_update(sim):
    """Values can be changed, and invalid values are rejected"""
    el = elements.RFWaveform(V=1.0, waveform=[0.0, 1.0], circumference=circumference)
    el.waveform = [1.0, 2.0, 3.0]
    assert el.waveform == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        el.waveform = [1.0]
    with pytest.raises(ValueError):
        el.circumference = 0.0
    with pytest.raises(ValueError):
        elements.RFWaveform(V=1.0, waveform=[], circumference=circumference)
    assert el.waveform == [1.0, 2.0, 3.0]
    assert el.circumference == circumference


@pytest.mark.parametrize("eta", [-0.2, 0.2])
def test_barrier_reflects(sim, eta):
    """A barrier confines particles up to its height in energy and loses the others"""
    ref = sim.beam.ref
    T = circumference / ref.beta
    voltage, width, center = 1.0e6, 0.05, 0.45

    # Energy to pass a barrier: per turn, the arrival time changes by T eta dp/p and the energy by
    # the voltage of the barrier, whose integral over the time is 2/pi of its width.
    delta_E = math.sqrt(
        2.0
        * voltage
        * (2.0 / math.pi * width)
        * ref.beta**2
        * ref.gamma
        * mass_eV
        / abs(eta)
    )
    pt_height = delta_E / (mass_eV * ref.beta_gamma)

    factors = np.array([-1.1, -0.95, -0.5, 0.5, 0.95, 1.1])
    add_beam(sim, np.zeros(6), pt=factors * pt_height)
    cavity = elements.RFWaveform(
        V=(1.0 if eta < 0.0 else -1.0) * voltage / mass_eV,
        waveform=programs.barrier_waveform(-center, center, width),
        circumference=circumference,
    )
    sim.lattice.extend(ring(eta, ref, [cavity]))

    extent = np.zeros(6)

    def record(sim):
        extent[:] = np.maximum(extent, np.abs(get_beam(sim)["t"]) / T)

    sim.hook["after_period"] = record
    # the slowest particle needs 1/(|eta| dp/p) turns for a revolution period
    sim.periods = int(1.5 / (abs(eta) * 0.5 * pt_height / ref.beta))
    sim.track_particles()

    inside = np.abs(factors) < 1.0
    assert np.all(extent[inside] > center - 0.5 * width)
    assert np.all(extent[inside] < center + 0.5 * width)
    assert np.all(extent[~inside] > 0.5)
    # reflected without a change of the absolute energy deviation, outside of the barrier
    beam = get_beam(sim)
    free = inside & (np.abs(beam["t"]) / T < center - 0.6 * width)
    assert np.count_nonzero(free) > 0
    np.testing.assert_allclose(
        np.abs(beam["pt"][free]), np.abs(factors[free]) * pt_height, rtol=2.0e-2
    )


def test_barrier_waveform():
    """Two half waves with opposite sign, also across the end of the period"""
    wave = np.array(programs.barrier_waveform(-0.25, 0.25, 0.1, 1000))
    assert (wave[250], wave[750]) == pytest.approx((-1.0, 1.0))
    assert np.count_nonzero(np.abs(wave) > 1.0e-9) == 2 * 99
    assert wave.sum() == pytest.approx(0.0, abs=1.0e-12)

    # touching half waves in the center of the gap are a full sine wave
    width = 1.0 / 18.0
    wave = np.array(
        programs.barrier_waveform(-0.5 + 0.5 * width, 0.5 - 0.5 * width, width, 1800)
    )
    time = np.arange(1800) / 1800
    sine = -np.sin(18.0 * np.pi * time) * ((time < width) | (time > 1.0 - width))
    np.testing.assert_allclose(wave, sine, atol=1.0e-12)

    for arguments in ((-0.2, 0.2, 0.0), (-0.2, 0.2, 0.6), (0.2, 0.2, 0.1)):
        with pytest.raises(ValueError):
            programs.barrier_waveform(*arguments)


@pytest.mark.parametrize("above_transition", [False, True])
def test_rf_program_synchrotron_tune(sim, above_transition):
    """Particles oscillate with the synchrotron tune in a stationary bucket"""
    ref = sim.beam.ref
    eta = 0.2 if above_transition else -0.2
    voltage, harmonic = 100.0e3, 2
    cavities = [elements.ShortRF(name=n, V=0.0, freq=1.0) for n in ("c1", "c2")]
    sim.lattice.extend(ring(eta, ref, cavities))
    sim.hook["before_period"] = programs.RFProgram(
        sim.lattice,
        ["c1", "c2"],
        harmonic=harmonic,
        voltage=voltage,
        above_transition=above_transition,
    )

    E = ref.gamma * mass_eV
    nu = math.sqrt(harmonic * abs(eta) * voltage / (2.0 * math.pi * ref.beta**2 * E))
    t0 = 1.0e-2
    add_beam(sim, np.array([t0]))
    # a quarter of an oscillation
    sim.periods = round(0.25 / nu)
    sim.track_particles()

    beam = get_beam(sim)
    turns = sim.periods
    pt0 = 2.0 * math.pi * nu * t0 * ref.beta**2 / (circumference * abs(eta))
    assert abs(beam["t"][0]) < 0.02 * t0
    sign = 1.0 if above_transition else -1.0
    assert beam["pt"][0] == pytest.approx(sign * pt0, rel=2.0e-2)
    assert turns > 100

    el = [e for e in sim.lattice if e.has_name][0]
    assert el.freq == pytest.approx(harmonic * ref.beta * c0 / circumference, rel=1e-6)
    assert el.V == pytest.approx(0.5 * voltage / mass_eV, rel=1.0e-6)
    assert el.phase == (90.0 if above_transition else -90.0)


def test_rf_program_ramp(sim):
    """The reference particle follows the magnetic rigidity"""
    ref = sim.beam.ref
    sim.lattice.extend(
        [
            elements.Drift(ds=0.5 * circumference),
            elements.ShortRF(name="cavity", V=0.0, freq=1.0),
            elements.Drift(ds=0.5 * circumference),
        ]
    )
    start = ref.rigidity_Tm
    ramp_time = 100 * circumference / (ref.beta * c0)

    def rigidity(time):
        return start * (1.0 + 2.0e-3 * (time / ramp_time) ** 2)

    phases = []
    rf = programs.RFProgram(
        sim.lattice, "cavity", harmonic=1, voltage=200.0e3, rigidity=rigidity
    )

    def before_period(sim):
        rf(sim)
        phases.append([e for e in sim.lattice if e.has_name][0].phase)

    sim.hook["before_period"] = before_period
    sim.periods = 100
    sim.track_reference(ref)

    assert ref.t / c0 == pytest.approx(ramp_time, rel=1.0e-2)
    gain = ref.rigidity_Tm / start - 1.0
    assert gain == pytest.approx(
        rigidity(ref.t / c0) / start - 1.0, rel=2.0e-2 if single else 1.0e-4
    )
    # the phase for the energy gain in the last turn, beta^2 E dp/p
    gain = ref.beta**2 * ref.gamma * mass_eV * 2.0 * 2.0e-3 * 0.995 / 100
    assert phases[0] == pytest.approx(-90.0, abs=1.0)
    assert phases[-1] == pytest.approx(
        -math.degrees(math.acos(gain / 200.0e3)), abs=1.0 if single else 0.2
    )
    if not single:
        assert np.all(np.diff(phases) > 0.0)

    rf.voltage = 10.0e3
    with pytest.raises(RuntimeError):
        rf.settings(ref)


def test_element_program(sim):
    """Attributes are functions of the time or of the turn"""
    ref = sim.beam.ref
    sim.lattice.extend(
        [
            elements.Quad(name="q1", ds=1.0, k=0.5),
            elements.Quad(name="q2", ds=1.0, k=-0.4),
            elements.Quad(name="q1", ds=1.0, k=0.3),
            elements.ExactMultipole(
                name="m", ds=1.0, k_normal=[0.0, 0.1], k_skew=[0.0, 0.2]
            ),
            elements.Kicker(name="kicker", xkick=0.0, ykick=0.0),
        ]
    )
    T = 4.0 / (ref.beta * c0)
    by_time = programs.ElementProgram(
        sim.lattice,
        ["q1", "q2"],
        relative=True,
        k=programs.table([0.0, 4.0 * T], [1, 2]),
    )
    by_turn = programs.ElementProgram(
        sim.lattice, "kicker", of="turn", xkick=lambda turn: 1.0e-3 * turn, ykick=7.0e-3
    )
    lists = programs.ElementProgram(
        sim.lattice, "m", of="turn", relative=True, k_normal=lambda turn: 1.0 + turn
    )

    history = []

    def before_period(sim):
        for program in (by_time, by_turn, lists):
            program(sim)
        q1, q2, q3, m, kicker = list(sim.lattice)
        history.append((q1.k, q2.k, q3.k, m.k_normal[1], kicker.xkick, kicker.ykick))

    sim.hook["before_period"] = before_period
    sim.periods = 3
    sim.track_reference(ref)

    turn = np.arange(3)
    expected = np.array(
        [
            0.5 * (1.0 + turn / 4.0),
            -0.4 * (1.0 + turn / 4.0),
            0.3 * (1.0 + turn / 4.0),
            0.1 * (1.0 + turn),
            1.0e-3 * turn,
            7.0e-3 + 0.0 * turn,
        ]
    ).T
    np.testing.assert_allclose(history, expected, rtol=1.0e-5, atol=1.0e-9)


def test_invalid_programs(sim):
    """Wrong names, attributes, and tables are rejected"""
    sim.lattice.append(elements.Quad(name="q1", ds=1.0, k=0.5))
    with pytest.raises(ValueError, match="q2"):
        programs.ElementProgram(sim.lattice, ["q1", "q2"], k=1.0)
    with pytest.raises(ValueError, match="voltage"):
        programs.ElementProgram(sim.lattice, "q1", voltage=1.0)
    with pytest.raises(ValueError):
        programs.ElementProgram(sim.lattice, "q1")
    with pytest.raises(ValueError):
        programs.ElementProgram(sim.lattice, "q1", of="energy", k=1.0)
    with pytest.raises(ValueError, match="freq|V"):
        programs.RFProgram(sim.lattice, "q1", harmonic=1, voltage=1.0)
    with pytest.raises(ValueError):
        programs.table([0.0, 0.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        programs.table([0.0, 1.0], [1.0])

    ramp = programs.table([1.0, 2.0], [10.0, 20.0])
    assert [ramp(t) for t in (0.0, 1.5, 3.0)] == [10.0, 15.0, 20.0]
