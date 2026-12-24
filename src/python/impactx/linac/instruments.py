"""
Beam instrumentation that reads the beam during tracking.

An instrument provides an ImpactX element for the lattice, :py:attr:`Instrument.element`. After
tracking, :py:attr:`Instrument.reading` contains the values that were measured when the beam passed
the element for the last time.

This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL
"""

import math

import numpy as np

from impactx import Config, elements

C0 = 299792458.0  # speed of light, m/s


def _sum_over_ranks(array):
    """Sum an array over all MPI ranks"""
    if Config.have_mpi:
        from mpi4py import MPI

        if MPI.COMM_WORLD.size > 1:
            return MPI.COMM_WORLD.allreduce(array)
    return array


class Instrument:
    """Base class of all instruments"""

    def __init__(self, name):
        self.name = name  #: name of the instrument
        self.reading = {}  #: dictionary of measured values
        #: element for the lattice
        self.element = elements.Programmable(name=name)
        self.element.push = self._push
        self.element.ref_particle = lambda ref: None

    def _push(self, beam, step, period):
        if beam.total_number_of_particles(only_valid=True) == 0:
            moments = None
        else:
            moments = beam.beam_moments()
        self.reading = self.measure(beam, moments)

    def measure(self, beam, moments):
        """Measure the beam

        Parameters
        ----------
        beam : impactx.ParticleContainer
            the beam
        moments : dict or None
            the moments of the beam, None if all particles are lost

        Returns
        -------
        dict
            measured values
        """
        raise NotImplementedError


class BeamPositionMonitor(Instrument):
    """Position, phase and signal amplitude of the beam.

    The reading contains

    * ``x``, ``y``: position of the centroid, in m
    * ``phase``: arrival phase of the centroid at the frequency of the monitor, in degrees between
      -180 and 180, relative to the time t=0
    * ``amplitude``: Fourier component of the longitudinal charge density at the frequency of the
      monitor, in C, for a Gaussian beam of the same rms length
    """

    def __init__(self, name, frequency):
        super().__init__(name)
        self.frequency = frequency  #: in Hz

    def measure(self, beam, moments):
        if moments is None:
            return {"x": 0.0, "y": 0.0, "phase": 0.0, "amplitude": 0.0}
        k = 2.0 * math.pi * self.frequency / C0
        phase = math.degrees(
            math.remainder(k * (beam.ref.t + moments["mean_t"]), math.tau)
        )
        damping = math.exp(-0.5 * (k * moments["sigma_t"]) ** 2)
        return {
            "x": moments["mean_x"],
            "y": moments["mean_y"],
            "phase": phase,
            "amplitude": abs(moments["charge_C"]) * damping,
        }


class CurrentMonitor(Instrument):
    """Charge of the beam, as reading ``charge`` in C"""

    def measure(self, beam, moments):
        return {"charge": 0.0 if moments is None else abs(moments["charge_C"])}


class _ProfileMonitor(Instrument):
    def _particles(self, beam):
        """Positions x and y, and charge of the particles on this MPI rank"""
        df = beam.to_df(local=True)
        if df is None:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        charge = df["weighting"].to_numpy() * abs(beam.ref.charge)
        return df["position_x"].to_numpy(), df["position_y"].to_numpy(), charge

    @staticmethod
    def _edges(moments, axis, bins):
        """Bins that contain all particles, symmetric to the centroid"""
        center = moments[f"mean_{axis}"]
        width = max(moments[f"max_{axis}"] - center, center - moments[f"min_{axis}"])
        width = 1.05 * width or 1.0e-6
        return np.linspace(center - width, center + width, bins + 1)


class WireScanner(_ProfileMonitor):
    """Projected transverse profiles of the beam.

    The reading contains, for both planes ``x`` and ``y``

    * ``x_axis``: centers of the bins, in m
    * ``x_profile``: charge in the bins, in C
    * ``x_mean``, ``x_rms``: centroid and rms size of the beam, in m
    """

    def __init__(self, name, bins=50):
        super().__init__(name)
        self.bins = bins  #: number of bins

    def measure(self, beam, moments):
        reading = {}
        if moments is None:
            for axis in "xy":
                reading[f"{axis}_axis"] = np.zeros(self.bins)
                reading[f"{axis}_profile"] = np.zeros(self.bins)
                reading[f"{axis}_mean"] = 0.0
                reading[f"{axis}_rms"] = 0.0
            return reading

        x, y, charge = self._particles(beam)
        for axis, position in (("x", x), ("y", y)):
            edges = self._edges(moments, axis, self.bins)
            profile, _ = np.histogram(position, bins=edges, weights=charge)
            reading[f"{axis}_axis"] = 0.5 * (edges[1:] + edges[:-1])
            reading[f"{axis}_profile"] = _sum_over_ranks(profile)
            reading[f"{axis}_mean"] = moments[f"mean_{axis}"]
            reading[f"{axis}_rms"] = moments[f"sigma_{axis}"]
        return reading


class Screen(_ProfileMonitor):
    """Two-dimensional transverse image of the beam.

    The reading contains

    * ``x_axis``, ``y_axis``: centers of the bins, in m
    * ``image``: charge in the bins, in C, with the index order y, x
    * ``x_mean``, ``y_mean``: position of the centroid, in m
    """

    def __init__(self, name, bins=(50, 50)):
        super().__init__(name)
        self.bins = bins  #: number of bins in x and y

    def measure(self, beam, moments):
        if moments is None:
            return {
                "x_axis": np.zeros(self.bins[0]),
                "y_axis": np.zeros(self.bins[1]),
                "image": np.zeros((self.bins[1], self.bins[0])),
                "x_mean": 0.0,
                "y_mean": 0.0,
            }
        x, y, charge = self._particles(beam)
        x_edges = self._edges(moments, "x", self.bins[0])
        y_edges = self._edges(moments, "y", self.bins[1])
        image, _, _ = np.histogram2d(y, x, bins=(y_edges, x_edges), weights=charge)
        return {
            "x_axis": 0.5 * (x_edges[1:] + x_edges[:-1]),
            "y_axis": 0.5 * (y_edges[1:] + y_edges[:-1]),
            "image": _sum_over_ranks(image),
            "x_mean": moments["mean_x"],
            "y_mean": moments["mean_y"],
        }
