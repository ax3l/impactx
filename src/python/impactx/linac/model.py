"""
Online model of a linac, e.g., for a virtual accelerator.

This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL
"""

import copy
import math

import numpy as np

from impactx import CoordSystem, coordinate_transformation, elements

from .instruments import BeamPositionMonitor, CurrentMonitor, Screen, WireScanner

# names of the settings in the interface, the attribute of the element or cavity, and the factor
# that converts to its unit
_SETTINGS = {
    "quad": {"dB/dr": ("gradient", 1.0)},
    "hcorrector": {"B": ("field", 1.0)},
    "vcorrector": {"B": ("field", 1.0)},
    "cavity": {"phase": ("phase", math.degrees(1.0)), "amp": ("amplitude", 1.0)},
}


# smallest distance between a checkpoint and an element, in m
_CHECKPOINT_GAP = 1.0e-3


class _Checkpoint:
    """State of the beam at a position in the lattice"""

    def __init__(self, s):
        self.s = s
        self.state = None  # None if no particles arrived
        self.element = elements.Programmable(name="checkpoint")
        self.element.push = self._save
        self.element.ref_particle = lambda ref: None

    def _save(self, beam, step, period):
        # tracking cannot continue from here without particles
        lost = beam.total_number_of_particles(only_valid=True) == 0
        self.state = None if lost else _save_beam(beam)


def _save_beam(beam):
    """Copy the reference particle and the particles of this MPI rank"""
    columns = ["position_x", "position_y", "position_t"]
    columns += ["momentum_x", "momentum_y", "momentum_t", "weighting"]
    df = beam.to_df(local=True)
    particles = None if df is None else df[columns].to_numpy().T.copy()
    return beam.ref.copy(), particles


def _restore_beam(beam, state):
    """Replace the reference particle and the particles of this MPI rank"""
    ref, particles = state
    beam.clear_particles()
    # a tracking that stopped with an error in the space charge model leaves the beam at fixed t
    if beam.coord_system != CoordSystem.s:
        coordinate_transformation(beam, CoordSystem.s)
    beam.set_ref_particle(ref)
    if particles is not None:
        x, y, t, px, py, pt, w = particles
        beam.add_n_particles(x, y, t, px, py, pt, ref.qm_ratio_SI, w=w)


class LinacModel:
    """Model of a linac that is updated and tracked repeatedly.

    This class has the interface of the class ``Model`` of the virtual accelerator ``virtaccl`` of
    the PyORBIT collaboration, and uses the same names and units for the settings and measurements
    as its PyORBIT model. It can thus be used with the same devices and servers, e.g., for EPICS.

    The settings are, for the elements and RF cavities of the lattice

    * quadrupoles: ``dB/dr`` [T/m]
    * correctors: ``B`` [T]
    * RF cavities: ``phase`` [rad] and ``amp``

    The measurements are, for the instruments

    * :py:class:`BeamPositionMonitor`: ``x_avg``, ``y_avg`` [m], ``phi_avg`` [rad], ``amp_avg`` [A],
      ``frequency`` [Hz]
    * :py:class:`WireScanner`: ``x_histogram``, with columns for the position [m] and the profile,
      ``x_avg``, ``x_sigma`` [m], and the same for ``y``, ``bin_number``
    * :py:class:`Screen`: ``xy_histogram``, ``x_axis``, ``y_axis``, ``x_avg``, ``y_avg`` [m]
    * :py:class:`CurrentMonitor`: ``current`` [A]

    Changes are tracked from the last checkpoint in front of the first changed element.
    Particle spin is not supported.

    Parameters
    ----------
    sim : impactx.ImpactX
        Simulation with initialized grids. Its beam and reference particle are the beam at the
        entrance of the linac. The lattice of the simulation is replaced.
    linac : LinacLattice
        lattice and design settings
    bunch_frequency : float
        frequency of the bunches in Hz, for the conversion from charge to average current
    instruments : list of Instrument
        instruments, which replace the markers of the same names
    checkpoint_distance : float
        distance of the checkpoints from which tracking can continue, in m
    margin : float
        Distance between a changed element and the checkpoint in front of it, in m. For distributed
        fields, this must be longer than the extent of a field from the center of its element.
    options : dict, optional
        options of the model, see :py:meth:`LinacLattice.build`
    """

    def __init__(
        self,
        sim,
        linac,
        bunch_frequency,
        instruments=(),
        checkpoint_distance=10.0,
        margin=1.0,
        options=None,
    ):
        self.sim = sim
        self.linac = linac
        self.bunch_frequency = bunch_frequency
        self.instruments = {i.name: i for i in instruments}
        self.margin = margin
        self.options = dict(options or {})

        self._initial = _save_beam(sim.beam)
        self._elements = {}
        for name, cavity in linac.cavities.items():
            gaps = [e.s for e in linac.select("gap") if e.settings["cavity"] == name]
            # a cavity without a gap does not change the beam: nothing to track again
            first = min(gaps, default=math.inf)
            self._elements[name] = ("cavity", cavity, first)
        for e in linac.elements:
            if e.kind in _SETTINGS:
                if e.name in self._elements:
                    raise ValueError(f"LinacModel: the name '{e.name}' is not unique")
                self._elements[e.name] = (e.kind, e.settings, e.start)

        # Checkpoints are markers in a copy of the lattice that shares all settings and cavities
        self._lattice = copy.copy(linac)
        self._lattice.elements = list(linac.elements)
        self._checkpoints = []
        insert = dict(self.options.pop("insert", None) or {})
        insert.update({name: i.element for name, i in self.instruments.items()})
        # No checkpoint is at the position of an element: it must be clear if particles that are
        # lost in the element are lost in front of the checkpoint or behind it.
        positions = np.array([s for e in linac.elements for s in (e.start, e.s, e.end)])
        for i in range(1, math.ceil(linac.length / checkpoint_distance)):
            s = i * checkpoint_distance
            while np.any(np.abs(positions - s) < _CHECKPOINT_GAP):
                s -= _CHECKPOINT_GAP
            point = _Checkpoint(s)
            name = f"checkpoint {i}"
            self._lattice.add_marker(name, point.s)
            self._checkpoints.append(point)
            insert[name] = point.element
        self.options["insert"] = insert

        self._first_change = -math.inf  # position of the first change; inf: no change
        self._design = self.get_settings()
        self.track()

    # -- settings ---------------------------------------------------------------------------------

    @staticmethod
    def _get(kind, item, attribute):
        return getattr(item, attribute) if kind == "cavity" else item[attribute]

    def get_settings(self, setting_names=None):
        """Current settings, as a dictionary of dictionaries, by the names of the elements"""
        names = self._elements if setting_names is None else setting_names
        settings = {}
        for name in names:
            kind, item, _ = self._elements[name]
            settings[name] = {
                key: self._get(kind, item, attribute) / factor
                for key, (attribute, factor) in _SETTINGS[kind].items()
            }
        return settings

    def update_optics(self, changed_optics):
        """Change settings. The beam is not tracked, see :py:meth:`track`.

        Parameters
        ----------
        changed_optics : dict
            new settings, as a dictionary of dictionaries, by the names of the elements
        """
        for name, settings in changed_optics.items():
            if name not in self._elements:
                raise KeyError(f"LinacModel: no magnet or cavity named '{name}'")
            kind, item, position = self._elements[name]
            for key, value in settings.items():
                if key not in _SETTINGS[kind]:
                    raise KeyError(f"LinacModel: '{name}' has no setting '{key}'")
                attribute, factor = _SETTINGS[kind][key]
                # the conversion of the unit has a rounding error
                current = self._get(kind, item, attribute)
                if math.isclose(value * factor, current, rel_tol=1.0e-14):
                    continue
                if kind == "cavity":
                    setattr(item, attribute, value * factor)
                else:
                    item[attribute] = value * factor
                self._first_change = min(self._first_change, position)

    def reset_optics(self):
        """Return to the design settings"""
        self.update_optics(self._design)

    # -- tracking ---------------------------------------------------------------------------------

    def track(self):
        """Track the beam, if settings have changed"""
        if self._first_change == math.inf:
            return
        lattice = self._lattice.build(self._initial[0], **self.options)

        start, state, s_min = 0, self._initial, None
        for point in reversed(self._checkpoints):
            if point.state is not None and point.s < self._first_change - self.margin:
                index = next(i for i, e in enumerate(lattice) if e is point.element)
                start, state, s_min = index + 1, point.state, point.state[0].s
                break

        _restore_beam(self.sim.beam, state)
        # keep the particles that are lost in front of the checkpoint
        self.sim.beam.clear_lost_particles(s_min)
        self.sim.lattice.clear()
        self.sim.lattice.extend(lattice[start:])
        self.sim.track_particles()
        self._first_change = math.inf

    def force_track(self):
        """Track the beam from the start of the linac"""
        self._first_change = -math.inf
        self.track()

    # -- measurements -----------------------------------------------------------------------------

    def get_measurements(self, measurement_names=None):
        """Measurements of the last tracking, as a dictionary of dictionaries, by the names of the
        instruments"""
        names = self.instruments if measurement_names is None else measurement_names
        return {name: self._measurement(self.instruments[name]) for name in names}

    def _measurement(self, instrument):
        r = instrument.reading
        if isinstance(instrument, BeamPositionMonitor):
            return {
                "frequency": instrument.frequency,
                "x_avg": r["x"],
                "y_avg": r["y"],
                # the interface defines phases with an offset of 180 degrees
                "phi_avg": math.radians(r["phase"]) % math.tau - math.pi,
                "amp_avg": r["amplitude"] * self.bunch_frequency,
            }
        if isinstance(instrument, CurrentMonitor):
            return {"current": r["charge"] * self.bunch_frequency}
        if isinstance(instrument, WireScanner):
            out = {"bin_number": instrument.bins}
            for axis in "xy":
                columns = (r[f"{axis}_axis"], r[f"{axis}_profile"])
                out[f"{axis}_histogram"] = np.column_stack(columns)
                out[f"{axis}_avg"] = r[f"{axis}_mean"]
                out[f"{axis}_sigma"] = r[f"{axis}_rms"]
            return out
        if isinstance(instrument, Screen):
            return {
                "xy_histogram": r["image"],
                "x_axis": r["x_axis"],
                "y_axis": r["y_axis"],
                "x_avg": r["x_mean"],
                "y_avg": r["y_mean"],
            }
        return dict(r)
