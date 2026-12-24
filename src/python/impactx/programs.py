"""
This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL

Programs that change the elements of a lattice during tracking, e.g., the voltage and phase of RF
cavities or the strength of magnets in a ring.

.. code-block:: python

    rf = RFProgram(
        sim.lattice, "cavity", harmonic=1, voltage=programs.table([0, 1e-3], [0, 40e3])
    )
    sim.hook["before_period"] = rf
"""

import math

import numpy as np

c0 = 299792458.0  # speed of light in m/s

__all__ = ["ElementProgram", "RFProgram", "barrier_waveform", "table"]


def table(times, values):
    """Linear interpolation of a table

    Parameters
    ----------
    times : array_like
        increasing times in s, or turns
    values : array_like
        values at these times

    Returns
    -------
    function
        the value as a function of the time, constant before the first and after the last time
    """
    times = np.array(times, dtype=float)
    values = np.array(values, dtype=float)
    if times.ndim != 1 or times.shape != values.shape or len(times) == 0:
        raise ValueError("table: times and values must have the same length")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("table: times must increase")
    return lambda t: float(np.interp(t, times, values))


def _find(lattice, names, attributes, what):
    """All elements with these names, which must have the attributes"""
    names = [names] if isinstance(names, str) else list(names)
    found = [el for el in lattice if el.has_name and el.name in names]
    missing = set(names) - {el.name for el in found}
    if missing or not names:
        raise ValueError(f"{what}: no elements with the names {sorted(missing)}")
    for el in found:
        for attribute in attributes:
            if not hasattr(el, attribute):
                raise ValueError(f"{what}: {el.name} has no attribute {attribute}")
    return found


def _evaluate(value, argument):
    """The value of a parameter, which is a number or a function"""
    return value(argument) if callable(value) else value


class ElementProgram:
    """Change attributes of elements as a function of the time or of the turn

    Call it with the simulation to set the attributes, e.g., as the hook ``before_period`` in every
    turn or as the hook ``before_element`` for changes within a turn.

    Parameters
    ----------
    lattice : impactx.elements.KnownElementsList
        the lattice
    names : str or list of str
        names of the elements. All elements with these names are changed.
    of : str
        ``"time"``: functions of the time of the reference particle in s, or ``"turn"``: functions
        of the turn, which is zero in the first turn
    relative : bool
        multiply the attributes at the creation of the program with the functions, also all entries
        of attributes that are lists
    **attributes
        functions for the attributes of the elements, or numbers
    """

    def __init__(self, lattice, names, *, of="time", relative=False, **attributes):
        if of not in ("time", "turn"):
            raise ValueError("ElementProgram: of must be 'time' or 'turn'")
        if not attributes:
            raise ValueError("ElementProgram: no attributes")
        self._of = of
        self._settings = [
            (el, attribute, value, getattr(el, attribute) if relative else None)
            for el in _find(lattice, names, attributes, "ElementProgram")
            for attribute, value in attributes.items()
        ]

    def __call__(self, sim):
        """Set the attributes for the current time or turn"""
        if self._of == "time":
            argument = sim.beam.ref.t / c0
        else:
            argument = sim.tracking_period
        for el, attribute, value, initial in self._settings:
            new = _evaluate(value, argument)
            if initial is not None:
                if isinstance(initial, (list, tuple)):
                    new = [new * v for v in initial]
                else:
                    new = new * initial
            setattr(el, attribute, new)


class RFProgram:
    """Voltage, frequency and phase of the RF cavities in a ring as functions of the time

    Use it as the hook ``before_period``. In every turn, the frequency is the harmonic of the
    revolution frequency of the reference particle. The phase is relative to the arrival of the
    reference particle at each cavity: 0 is the maximum energy gain, and the reference particle
    does not gain energy at -90 degrees (stable below transition) and at +90 degrees (stable above
    transition).

    Parameters
    ----------
    lattice : impactx.elements.KnownElementsList
        the ring
    names : str or list of str
        names of the :py:class:`impactx.elements.ShortRF` cavities, which share the voltage equally
    harmonic : int
        harmonic number
    voltage : float or function
        peak voltage per turn of all cavities in V, constant or as a function of the time in s
    phase : float or function, optional
        phase in degrees, constant or as a function of the time in s. The default is no
        acceleration.
    rigidity : function, optional
        magnetic rigidity of the ring in T m as a function of the time in s, instead of ``phase``:
        the phase is such that the momentum of the reference particle follows it
    above_transition : bool
        select the stable phase above transition for ``rigidity`` and for the default of ``phase``
    circumference : float, optional
        circumference in m, by default the length of the lattice
    """

    def __init__(
        self,
        lattice,
        names,
        harmonic,
        voltage,
        *,
        phase=None,
        rigidity=None,
        above_transition=False,
        circumference=None,
    ):
        if phase is not None and rigidity is not None:
            raise ValueError("RFProgram: use either phase or rigidity")
        if not harmonic > 0:
            raise ValueError("RFProgram: harmonic must be positive")
        self._cavities = _find(lattice, names, ("V", "freq", "phase"), "RFProgram")
        self._stable = 1.0 if above_transition else -1.0
        self.harmonic = harmonic
        self.voltage = voltage
        self.phase = 90.0 * self._stable if phase is None else phase
        self.rigidity = rigidity
        if circumference is None:
            circumference = sum(el.ds for el in lattice)
        if not circumference > 0.0:
            raise ValueError("RFProgram: circumference must be positive")
        self.circumference = circumference

    def settings(self, ref):
        """Settings of the cavities for the next turn

        Parameters
        ----------
        ref : impactx.RefPart
            reference particle at the start of the turn

        Returns
        -------
        tuple
            normalized voltage per turn of all cavities, frequency in Hz, and phase in degrees
        """
        time = ref.t / c0
        revolution = self.circumference / (ref.beta * c0)
        volt_to_gamma = abs(ref.charge_qe) / (1.0e6 * ref.mass_MeV)
        V = _evaluate(self.voltage, time) * volt_to_gamma

        if self.rigidity is None:
            phase = _evaluate(self.phase, time)
        else:
            beta_gamma = self.rigidity(time + revolution) * c0 * volt_to_gamma
            gain = math.hypot(1.0, beta_gamma) - ref.gamma
            if abs(gain) > V:
                raise RuntimeError(
                    f"RFProgram: the voltage is too small for the ramp at {time} s"
                )
            phase = self._stable * math.degrees(math.acos(gain / V)) if V > 0.0 else 0.0
        return V, self.harmonic / revolution, phase

    def __call__(self, sim):
        """Set the cavities for the next turn"""
        V, freq, phase = self.settings(sim.beam.ref)
        for cavity in self._cavities:
            cavity.V = V / len(self._cavities)
            cavity.freq = freq
            cavity.phase = phase


def barrier_waveform(early, late, width, num_values=1024):
    """Waveform of a barrier cavity, for :py:class:`impactx.elements.RFWaveform`

    Two half waves of a sine confine the beam between them: particles that arrive early lose energy
    and particles that arrive late gain energy. This is the stable direction below transition. Use
    a negative voltage above transition.

    Parameters
    ----------
    early, late : float
        center of the two half waves relative to the reference particle, in units of the
        revolution period
    width : float
        full width of a half wave in units of the revolution period
    num_values : int
        number of values in a revolution period

    Returns
    -------
    list
        the waveform, with a peak of one
    """
    if not 0.0 < width <= 0.5:
        raise ValueError("barrier_waveform: width must be in (0, 0.5]")
    if not early < late:
        raise ValueError("barrier_waveform: early must be smaller than late")
    time = np.arange(num_values) / num_values - 0.5
    waveform = np.zeros(num_values)
    for center, sign in ((early, -1.0), (late, 1.0)):
        distance = (time - center + 0.5) % 1.0 - 0.5
        inside = np.abs(distance) < 0.5 * width
        waveform[inside] += sign * np.cos(np.pi * distance[inside] / width)
    return waveform.tolist()
