"""
This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL

Impedances of vacuum chambers and cavities as a function of the frequency.

Fields are proportional to exp(-i omega t): the impedance of an inductance has a negative
imaginary part. Impedances for fields that are proportional to exp(+j omega t) are the complex
conjugate.

.. code-block:: python

    f = np.linspace(0.0, 200.0e6, 2001)
    Z = impedance.resonator(
        f, shunt_impedance=50.0, quality_factor=1.0, resonance=100.0e6
    )
    elements.LongitudinalImpedance(circumference=248.0, **impedance.table(f, Z))
"""

import numpy as np

c0 = 299792458.0  # speed of light in m/s
mu0 = 1.2566370612685e-06  # vacuum permeability in H/m

__all__ = [
    "parallel_plates",
    "resistive_wall",
    "resonator",
    "table",
    "transverse_resistive_wall",
    "transverse_resonator",
]


def table(frequency, impedance):
    """Arguments ``frequency``, ``real``, and ``imag`` of the impedance elements

    Parameters
    ----------
    frequency : array_like
        frequencies in Hz, not negative and increasing
    impedance : array_like
        complex impedance at these frequencies

    Returns
    -------
    dict
        keyword arguments of ``LongitudinalImpedance``, ``TransverseImpedance``, and
        ``DetuningImpedance``
    """
    frequency = np.asarray(frequency, dtype=float)
    impedance = np.broadcast_to(np.asarray(impedance, dtype=complex), frequency.shape)
    return dict(
        frequency=frequency.tolist(),
        real=impedance.real.tolist(),
        imag=impedance.imag.tolist(),
    )


def _resonator_denominator(frequency, quality_factor, resonance):
    """f f_r + i Q (f_r^2 - f^2), which is not zero for any frequency f >= 0"""
    return frequency * resonance + 1j * quality_factor * (resonance**2 - frequency**2)


def resonator(frequency, shunt_impedance, quality_factor, resonance):
    """Longitudinal impedance of a resonator, R / (1 + i Q (f_r / f - f / f_r))

    Parameters
    ----------
    frequency : array_like
        frequencies in Hz
    shunt_impedance : float
        shunt impedance R in Ohm, the impedance at the resonance
    quality_factor : float
        quality factor Q
    resonance : float
        resonance frequency f_r in Hz

    Returns
    -------
    numpy.ndarray
        complex impedance in Ohm
    """
    f = np.asarray(frequency, dtype=float)
    return (
        shunt_impedance
        * f
        * resonance
        / _resonator_denominator(f, quality_factor, resonance)
    )


def transverse_resonator(frequency, shunt_impedance, quality_factor, resonance):
    """Transverse impedance of a resonator, (f_r / f) R / (1 + i Q (f_r / f - f / f_r))

    Parameters
    ----------
    frequency : array_like
        frequencies in Hz
    shunt_impedance : float
        shunt impedance R in Ohm/m, the impedance at the resonance
    quality_factor : float
        quality factor Q
    resonance : float
        resonance frequency f_r in Hz

    Returns
    -------
    numpy.ndarray
        complex impedance in Ohm/m
    """
    f = np.asarray(frequency, dtype=float)
    return (
        shunt_impedance
        * resonance**2
        / _resonator_denominator(f, quality_factor, resonance)
    )


def resistive_wall(frequency, length, radius, conductivity):
    """Longitudinal impedance of a round pipe with a thick resistive wall

    The skin depth must be smaller than the thickness of the wall and than the radius.

    Parameters
    ----------
    frequency : array_like
        frequencies in Hz
    length : float
        length of the pipe in m
    radius : float
        inner radius of the pipe in m
    conductivity : float
        conductivity of the wall in S/m

    Returns
    -------
    numpy.ndarray
        complex impedance in Ohm
    """
    omega = 2.0 * np.pi * np.asarray(frequency, dtype=float)
    surface_impedance = (1.0 - 1.0j) * np.sqrt(mu0 * omega / (2.0 * conductivity))
    return length * surface_impedance / (2.0 * np.pi * radius)


def transverse_resistive_wall(frequency, length, radius, conductivity, beta=1.0):
    """Transverse impedance of a round pipe with a thick resistive wall

    It follows from the longitudinal impedance and the Panofsky-Wenzel theorem,
    2 beta c / (radius^2 omega) times the longitudinal impedance, and increases towards low
    frequencies until the skin depth reaches the thickness of the wall.

    Parameters
    ----------
    frequency : array_like
        frequencies in Hz, larger than zero
    length : float
        length of the pipe in m
    radius : float
        inner radius of the pipe in m
    conductivity : float
        conductivity of the wall in S/m
    beta : float
        velocity of the beam in units of the speed of light

    Returns
    -------
    numpy.ndarray
        complex impedance in Ohm/m
    """
    f = np.asarray(frequency, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("transverse_resistive_wall: frequencies must be positive.")
    return (
        beta
        * c0
        / (np.pi * f * radius**2)
        * resistive_wall(f, length, radius, conductivity)
    )


def parallel_plates(round_impedance):
    """Transverse and detuning impedances of two parallel resistive plates

    The plates are above and below the beam. Their impedances are the one of a round pipe times
    the factors pi^2/24 or pi^2/12 (Yokoya factors). This is valid for resistive walls and a
    relativistic beam.

    Parameters
    ----------
    round_impedance : array_like
        transverse impedance of a round pipe with the radius of half of the distance of the
        plates, see ``transverse_resistive_wall``

    Returns
    -------
    dict
        impedances with the keys ``dipole_x`` and ``dipole_y`` for ``TransverseImpedance``, and
        ``detuning_x`` and ``detuning_y`` for ``DetuningImpedance``
    """
    unit = np.pi**2 / 24.0 * np.asarray(round_impedance)
    return dict(dipole_x=unit, dipole_y=2.0 * unit, detuning_x=-unit, detuning_y=unit)
