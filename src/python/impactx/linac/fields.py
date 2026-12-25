"""
Longitudinal profiles of quadrupole and RF fields.

A profile is a pair of arrays: positions in m relative to the center of the element, uniformly
spaced and ascending, and the field at these positions, normalized to an integral of 1.

This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL
"""

import numpy as np

# Enge coefficients of a quadrupole
#   M. Berz, B. Erdelyi, and K. Makino, "Fringe field effects in small rings of large
#   acceptance", Phys. Rev. ST Accel. Beams 3, 124001 (2000), DOI:10.1103/PhysRevSTAB.3.124001
ENGE_COEFFICIENTS = (0.296471, 4.533219, -2.270982, 1.068627, -0.036391, 0.022261)


def _normalize(z, f):
    """Scale a profile to an integral of 1, with the trapezoidal rule"""
    return f / np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(z))


def _cut_and_normalize(func, length, cutoff, dz):
    """Sample an even function that falls off outside of +-length/2, down to a cutoff level"""
    level = cutoff * func(np.zeros(1))[0]
    z_max = 0.5 * length
    while func(np.array([z_max]))[0] > level:
        z_max += dz
    n = int(np.ceil(z_max / dz))
    z = np.linspace(-z_max, z_max, 2 * n + 1)
    f = func(z)
    return z, _normalize(z, f)


def enge_profile(
    length, diameter, coefficients=ENGE_COEFFICIENTS, cutoff=1.0e-3, dz=2.0e-4
):
    """Profile of a quadrupole gradient with Enge fall-off at both ends.

    Parameters
    ----------
    length : float
        effective length of the quadrupole, in m
    diameter : float
        diameter of the aperture, in m, which is the length scale of the fringe fields
    coefficients : sequence of float
        coefficients of the polynomial in the exponent of the Enge function
    cutoff : float
        the profile ends where it falls below this fraction of its value in the center
    dz : float
        distance of the samples, in m

    Returns
    -------
    tuple of numpy.ndarray
        positions relative to the center, in m, and the profile, in 1/m
    """

    def func(z):
        u = (np.abs(z) - 0.5 * length) / diameter
        exponent = np.polynomial.polynomial.polyval(u, coefficients)
        return 1.0 / (1.0 + np.exp(np.clip(exponent, -30.0, 30.0)))

    return _cut_and_normalize(func, length, cutoff, dz)


def pmq_profile(length, inner_radius, outer_radius, cutoff=1.0e-2, dz=2.0e-4):
    """Profile of the gradient of a permanent magnet quadrupole of the Halbach type.

    K. Halbach, "Physical and optical properties of rare earth cobalt magnets",
    Nucl. Instrum. Methods 187, 109 (1981), DOI:10.1016/0029-554X(81)90477-8

    Parameters
    ----------
    length : float
        length of the magnet, in m
    inner_radius : float
        inner radius of the magnet material, in m
    outer_radius : float
        outer radius of the magnet material, in m
    cutoff : float
        the profile ends where it falls below this fraction of its value in the center
    dz : float
        distance of the samples, in m

    Returns
    -------
    tuple of numpy.ndarray
        positions relative to the center, in m, and the profile, in 1/m
    """
    r1, r2 = inner_radius, outer_radius

    def edge(z):
        v1 = 1.0 / np.sqrt(1.0 + (z / r1) ** 2)
        v2 = 1.0 / np.sqrt(1.0 + (z / r2) ** 2)
        bracket = v1**2 + v1 * v2 + v2**2 + 4.0 + 8.0 / (v1 * v2)
        return 0.5 - 0.0625 * z * (1.0 / r1 + 1.0 / r2) * (v1 * v2) ** 2 * bracket / (
            v1 + v2
        )

    def func(z):
        return edge(z - 0.5 * length) - edge(z + 0.5 * length)

    return _cut_and_normalize(func, length, cutoff, dz)


def read_axis_field(file):
    """Read an on-axis field from a text file.

    Parameters
    ----------
    file : str or path-like
        text file with two columns: the position relative to the center in m, ascending, and the
        field in arbitrary units

    Returns
    -------
    tuple of numpy.ndarray
        positions relative to the center, in m, and the profile, in 1/m
    """
    z, f = np.loadtxt(file, usecols=(0, 1), unpack=True)
    if np.any(np.diff(z) <= 0.0):
        raise ValueError(f"read_axis_field: positions in {file} must be ascending")
    return z, _normalize(z, f)
