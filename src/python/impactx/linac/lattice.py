"""
Lattice of a proton or ion linac, with the settings of its magnets and RF cavities.

This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL
"""

import math
import os
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from impactx import elements, push

from .fields import read_axis_field

C0 = 299792458.0  # speed of light, m/s

# positions closer than this are the same, in m
TOLERANCE = 1.0e-5

# elements that can have a length
THICK_KINDS = ("quad", "bend", "solenoid", "kicker", "window")

# materials of vacuum windows in linac XML files, all others are black absorbers
WINDOW_MATERIALS = {
    0: "carbon",
    1: "aluminum",
    2: "iron",
    3: "copper",
    4: "tantalum",
    5: "tungsten",
    6: "platinum",
    7: "lead",
}


def _push_ref(ref, element):
    """Push a reference particle through all slices of an element"""
    ref.sedge = ref.s
    for _ in range(getattr(element, "nslice", 1)):
        push(ref, element)


@dataclass
class LinacElement:
    """An element of a linac at a fixed position.

    The settings depend on the ``kind``:

    * ``quad``: ``gradient`` [T/m]; ``multipoles``, a list of (order, integrated strength, skew)
      in the MAD-X convention, with order 1 for a quadrupole
    * ``bend``: ``angle``, ``e1``, ``e2`` [rad]; ``multipoles``
    * ``solenoid``: ``field`` [T]
    * ``gap``: ``cavity``, the name; ``voltage`` [V], the integral of the on-axis field;
      ``effective_voltage`` [V], including the transit time factor; ``ttf_T`` and ``ttf_S``,
      polynomials of the transit time factors, see :py:class:`impactx.elements.ShortRF`;
      ``mode``, the phase relative to the cavity in units of 180 degrees; ``field_file``
    * ``hcorrector``, ``vcorrector``: ``field`` [T], ``effective_length`` [m]
    * ``kicker``: ``field_x``, ``field_y`` [T]
    * ``window``: ``material``, see :py:class:`impactx.elements.Collimator`; ``density_factor``,
      relative to the default density of the material
    * ``marker``: ``type``, the type in the lattice file, e.g., of the instrument at this position

    Magnets and gaps also have ``aperture_x``, ``aperture_y``, the half-apertures [m], and
    ``aperture_shape``, either ``"elliptical"`` or ``"rectangular"``.
    All elements can have alignment errors ``dx``, ``dy`` [m] and ``rotation`` [degree].
    """

    name: str
    kind: str
    s: float  #: position of the center from the start of the lattice, in m
    length: float = 0.0  #: length, in m
    sequence: str = (
        ""  #: name of the sequence of elements that this element is a part of
    )
    settings: dict = field(default_factory=dict)

    @property
    def start(self):
        """Position of the entrance, in m"""
        return self.s - 0.5 * self.length

    @property
    def end(self):
        """Position of the exit, in m"""
        return self.s + 0.5 * self.length


@dataclass
class Cavity:
    """An RF cavity: one or more gaps that share a power source.

    The phase is the one of the reference particle in the center of the first gap, for the
    settings of the linac for which the cavities were timed, see
    :py:meth:`LinacLattice.set_timing`. The energy gain is proportional to the charge and to the
    cosine of the phase: negative ions are accelerated at phases around 180 degrees.
    """

    name: str
    frequency: float  #: in Hz
    amplitude: float = 1.0  #: relative to the voltage of the gaps
    phase: float = 0.0  #: in degrees
    #: phase of the cavity at the time t=0 for ``phase=0``, in degrees; None before the cavity is timed
    timing: Optional[float] = None

    @property
    def clock_phase(self):
        """Phase of the cavity at the time t=0, in degrees"""
        return math.remainder(self.phase + self.timing, 360.0)


def _floats(text):
    return [float(v) for v in text.replace(",", " ").split()] if text else []


def _aperture(p):
    """Aperture from the attributes of a lattice file, which are full sizes"""
    shape = int(float(p.get("aprt_type", 0)))
    if shape == 0:
        return {}
    a_x = float(p.get("aperture_x", p.get("aperture", 0.0)))
    a_y = float(p.get("aperture_y", p.get("aperture", 0.0)))
    return {
        "aperture_x": 0.5 * a_x,
        "aperture_y": 0.5 * a_y,
        "aperture_shape": "rectangular" if shape == 3 else "elliptical",
    }


def _multipoles(p, name):
    """Order, strength and orientation of the multipoles of an element of a lattice file"""
    orders, strengths = _floats(p.get("poles")), _floats(p.get("kls"))
    skews = _floats(p.get("skews")) or [0.0] * len(orders)
    if not len(orders) == len(strengths) == len(skews):
        raise ValueError(f"{name}: poles, kls and skews need the same number of values")
    return [(int(n), kl, bool(skew)) for n, kl, skew in zip(orders, strengths, skews)]


def _ttf(node, name):
    """Coefficients of a polynomial of the transit time factor"""
    poly = node.find(f"TTFs/{name}")
    if poly is None:
        return []
    coefficients = _floats(poly.get("pcoefs"))[: int(poly.get("order")) + 1]
    while coefficients and coefficients[-1] == 0.0:
        coefficients.pop()
    return coefficients


class LinacLattice:
    """Elements and RF cavities of a linac.

    The settings of the elements and of the cavities can be changed at any time.
    :py:meth:`build` creates the ImpactX lattice for the current settings.
    """

    def __init__(self):
        self.elements = []  #: list of :py:class:`LinacElement`
        self.cavities = {}  #: dictionary of :py:class:`Cavity`
        self.sequences = {}  #: positions of the start and end of each sequence, in m
        self.bpm_frequencies = {}  #: frequency of the BPMs in each sequence, in Hz
        self.length = 0.0  #: in m
        self.directory = "."  #: base directory of the field files

    def __getitem__(self, name):
        """The element or cavity with this name"""
        if name in self.cavities:
            return self.cavities[name]
        for element in self.elements:
            if element.name == name:
                return element
        raise KeyError(name)

    def select(self, kind=None, sequence=None):
        """List of all elements of a kind and/or in a sequence"""
        return [
            e
            for e in self.elements
            if (kind is None or e.kind == kind)
            and (sequence is None or e.sequence == sequence)
        ]

    @classmethod
    def from_xml(cls, file, sequences=None):
        """Read a lattice from a linac XML file.

        This is the format of the linac lattices of PyORBIT, as used for SNS and ESS.

        Parameters
        ----------
        file : str or path-like
            file name
        sequences : list of str, optional
            names of the consecutive sequences to read; all sequences by default

        Returns
        -------
        LinacLattice
        """
        self = cls()
        self.directory = os.path.dirname(os.path.abspath(file))
        root = ElementTree.parse(file).getroot()
        available = {node.get("name", node.tag): node for node in root}
        if sequences is None:
            sequences = list(available)

        for sequence in sequences:
            if sequence not in available:
                raise ValueError(
                    f"{file} has no sequence '{sequence}', only: {', '.join(available)}"
                )
            node = available[sequence]
            for cavity in node.iterfind("Cavities/Cavity"):
                name = cavity.get("name")
                self.cavities[name] = Cavity(
                    name=name,
                    frequency=float(cavity.get("frequency")),
                    amplitude=float(cavity.get("ampl")),
                )
            has_phase = set()
            items = sorted(
                node.iterfind("accElement"), key=lambda n: float(n.get("pos"))
            )
            for item in items:
                element = self._read_element(item, sequence)
                self.elements.append(element)
                # the phase of the cavity is the one of its first gap
                if element.kind == "gap":
                    cavity = element.settings["cavity"]
                    if cavity not in has_phase:
                        has_phase.add(cavity)
                        phase = float(item.find("parameters").get("phase"))
                        self.cavities[cavity].phase = phase
            start = self.length
            self.length += float(node.get("length"))
            self.sequences[sequence] = (start, self.length)
            if "bpmFrequency" in node.attrib:
                self.bpm_frequencies[sequence] = float(node.get("bpmFrequency"))
        return self

    def _read_element(self, node, sequence):
        """Convert an element of an XML file"""
        p = node.find("parameters")
        p = p.attrib if p is not None else {}

        def number(key, default=0.0):
            return float(p.get(key, default))

        xml_type = node.get("type")
        kind = "marker"
        settings = {"type": xml_type}
        if xml_type == "QUAD":
            kind = "quad"
            settings = {
                "gradient": number("field"),
                "multipoles": _multipoles(p, node.get("name")),
            }
        elif xml_type == "BEND":
            kind = "bend"
            settings = {
                "angle": number("theta"),
                "e1": number("ea1"),
                "e2": number("ea2"),
                "multipoles": _multipoles(p, node.get("name")),
            }
        elif xml_type == "SOLENOID":
            kind = "solenoid"
            settings = {"field": number("B")}
        elif xml_type == "RFGAP":
            kind = "gap"
            settings = {
                "cavity": p["cavity"],
                "voltage": 1.0e9 * number("E0L"),
                "effective_voltage": 1.0e9 * number("E0TL"),
                "mode": number("mode"),
                "ttf_T": _ttf(node, "polyT"),
                "ttf_S": _ttf(node, "polyS"),
                "field_file": p.get("EzFile"),
            }
        elif xml_type in ("DCH", "DCV"):
            kind = "hcorrector" if xml_type == "DCH" else "vcorrector"
            settings = {
                "field": number("B"),
                "effective_length": number("effLength"),
            }
        elif xml_type == "THICK_KICK":
            kind = "kicker"
            settings = {"field_x": number("Bx"), "field_y": number("By")}
        elif xml_type == "VACWIN":
            kind = "window"
            settings = {
                "material": WINDOW_MATERIALS.get(
                    int(number("material_index")), "black"
                ),
                "density_factor": number("density_factor", 1.0),
            }
        length = float(node.get("length", 0.0))
        if kind == "marker" and length != 0.0:
            raise ValueError(
                f"{node.get('name')}: unknown type {xml_type} with a finite length"
            )
        settings.update(_aperture(p))

        return LinacElement(
            name=node.get("name"),
            kind=kind,
            s=self.length + float(node.get("pos")),
            length=length,
            sequence=sequence,
            settings=settings,
        )

    def add_marker(self, name, s, sequence=""):
        """Add a marker at a position, in m from the start of the lattice"""
        self.elements.append(LinacElement(name, "marker", s, sequence=sequence))
        self.elements.sort(key=lambda e: e.s)

    def reset_timing(self):
        """Forget the timing of all cavities"""
        for cavity in self.cavities.values():
            cavity.timing = None

    def set_timing(self, ref, **kwargs):
        """Time the RF cavities to the arrival of the reference particle.

        For the current settings of the linac, the phase of the reference particle in the center
        of the first gap of each cavity becomes :py:attr:`Cavity.phase`.

        Each cavity keeps its timing when settings are changed later. The phase that the particles
        see then changes with their time of flight, as in the accelerator.

        Parameters
        ----------
        ref : impactx.RefPart
            reference particle at the entrance of the lattice
        kwargs
            options of the model, see :py:meth:`build`
        """
        self.reset_timing()
        self.build(ref, **kwargs)

    def build(
        self,
        ref,
        *,
        gap_model="ttf",
        field_sequences=(),
        quad_profile=None,
        gap_profile=None,
        ds_max=None,
        dz_field=1.0e-3,
        dz_step=2.0e-3,
        apertures=True,
        insert=None,
    ):
        """Create the ImpactX lattice for the current settings.

        Cavities that are not timed yet are timed here, see :py:meth:`set_timing`.

        Parameters
        ----------
        ref : impactx.RefPart
            reference particle at the entrance of the lattice, which is not modified
        gap_model : str
            model of the thin RF gaps: ``"ttf"`` uses transit time factors that depend on the
            velocity, ``"constant"`` uses the constant effective voltage of the gap
        field_sequences : list of str or bool
            Sequences in which all RF gaps and quadrupoles are represented by their distributed,
            possibly overlapping on-axis fields, see :py:class:`impactx.elements.OnAxisFieldMap`.
            ``True`` selects all sequences.
        quad_profile : callable, optional
            function that returns the profile of the gradient for a :py:class:`LinacElement`, e.g.,
            :py:func:`impactx.linac.enge_profile`, or None for a hard-edge quadrupole
        gap_profile : callable, optional
            function that returns the profile of the RF field for a :py:class:`LinacElement`; by
            default, the ``field_file`` of the gap is read
        ds_max : float, optional
            maximum distance of slices, i.e., of space charge kicks, in m
        dz_field : float
            distance of the samples of distributed fields, in m
        dz_step : float
            step size of the tracking in distributed fields, in m
        apertures : bool
            include the apertures of the magnets and gaps
        insert : dict, optional
            ImpactX elements, or lists of these, that replace the markers of the given names, e.g.,
            for beam instrumentation and scrapers

        Returns
        -------
        list
            ImpactX elements
        """
        if field_sequences is True:
            field_sequences = list(self.sequences)
        elif not field_sequences:
            field_sequences = []
        unknown = set(field_sequences) - set(self.sequences)
        if unknown:
            raise ValueError(f"unknown sequences: {', '.join(sorted(unknown))}")
        if gap_model not in ("ttf", "constant"):
            raise ValueError(f"unknown gap_model '{gap_model}'")
        insert = dict(insert or {})
        unknown = set(insert) - {e.name for e in self.elements}
        if unknown:
            raise ValueError(f"insert: no elements named {', '.join(sorted(unknown))}")

        builder = _Builder(self, ref.copy())
        builder.gap_model = gap_model
        builder.quad_profile = quad_profile
        builder.gap_profile = gap_profile or self._read_gap_profile
        builder.ds_max = ds_max
        builder.dz_field = dz_field
        builder.dz_step = dz_step
        builder.apertures = apertures
        builder.insert = insert
        return builder.run(set(field_sequences))

    def _read_gap_profile(self, gap):
        file = gap.settings.get("field_file")
        if not file:
            raise ValueError(f"{gap.name}: no field_file and no gap_profile")
        return read_axis_field(os.path.join(self.directory, file))


class _Field:
    """A distributed field of a quadrupole or RF gap"""

    def __init__(self, element, profile):
        self.element = element
        self.hard_edge = profile is None
        if self.hard_edge:
            self.start, self.end = element.start, element.end
        else:
            z = np.asarray(profile[0], dtype=float) + element.s
            f = np.asarray(profile[1], dtype=float)
            self.start, self.end = z[0], z[-1]
            self.z = z
            # integral, from the start of the profile
            self.integral = np.concatenate(
                [[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(z))]
            )

    def sample(self, z, a, b):
        """Average field around the positions z on a uniform grid within the range from a to b"""
        if self.hard_edge:
            inside = self.start <= 0.5 * (a + b) <= self.end
            return np.full_like(z, 1.0 / self.element.length if inside else 0.0)
        h = 0.5 * (z[1] - z[0])

        def average(lower, upper):
            delta = np.interp(upper, self.z, self.integral)
            delta = delta - np.interp(lower, self.z, self.integral)
            return delta / (upper - lower)

        return average(z - h, z + h)


class _Builder:
    """Creates the ImpactX elements from the start to the end of a linac"""

    def __init__(self, linac, ref):
        self.linac = linac
        self.ref = ref
        self.lattice = []
        self._gap_profiles = {}

    # -- helpers ----------------------------------------------------------------------------------

    def append(self, element):
        """Append an element and advance the reference particle"""
        self.lattice.append(element)
        _push_ref(self.ref, element)

    def nslice(self, ds):
        if self.ds_max is None:
            return 1
        return max(1, math.ceil(ds / self.ds_max - 1.0e-6))

    def alignment(self, element):
        return {
            key: element.settings[key]
            for key in ("dx", "dy", "rotation")
            if key in element.settings
        }

    def pipe(self, element):
        """Elliptical aperture, along the whole length of an element"""
        p = element.settings
        if not self.apertures or p.get("aperture_shape") != "elliptical":
            return {}
        return {key: p[key] for key in ("aperture_x", "aperture_y")}

    def append_aperture(self, element, shape=None):
        """Append a thin aperture"""
        p = element.settings
        if not self.apertures or p.get("aperture_shape", "") != (
            shape or p.get("aperture_shape")
        ):
            return
        self.append(
            elements.Aperture(
                aperture_x=p["aperture_x"],
                aperture_y=p["aperture_y"],
                shape=p["aperture_shape"],
                name=element.name,
                **self.alignment(element),
            )
        )

    # -- main loop --------------------------------------------------------------------------------

    def run(self, field_sequences):
        thick, thin, fields = [], [], []
        for e in self.linac.elements:
            if e.sequence in field_sequences and e.kind in ("quad", "gap"):
                fields.append(self.make_field(e))
            elif e.length > 0.0:
                thick.append(e)
            else:
                thin.append(e)
        unused = set(self.insert) - {e.name for e in thin}
        if unused:
            raise ValueError(
                f"insert: {', '.join(sorted(unused))} cannot be replaced, only thin elements can"
            )

        # all sections with a length, in order: (start, end, element or list of fields)
        sections = [(e.start, e.end, e) for e in thick]
        sections += self.make_regions(fields)
        sections.sort(key=lambda section: section[0])
        thin.sort(key=lambda e: e.s)

        # Positions on both sides of a section can differ by less than the tolerance. The drifts
        # in between are calculated from the nominal positions, thus these do not accumulate.
        position = 0.0
        for start, end, content in sections:
            if start < position - TOLERANCE:
                name = getattr(content, "name", "distributed fields")
                raise ValueError(f"{name} at {start} m overlaps with other elements")
            self.append_section(position, start, None, thin)
            self.append_section(start, end, content, thin)
            position = end
        self.append_section(position, self.linac.length, None, thin)
        for e in thin:
            self.append_thin(e)
        return self.lattice

    def append_section(self, start, end, content, thin):
        """Append a section, split at the positions of the thin elements in it"""
        first = True
        cut = start
        while thin and thin[0].s < end - TOLERANCE:
            e = thin.pop(0)
            if e.s > cut + TOLERANCE:
                self.append_piece(cut, e.s, content, first, False)
                first = False
                cut = e.s
            self.append_thin(e)
        if end > cut + TOLERANCE:
            self.append_piece(cut, end, content, first, True)

    def append_piece(self, a, b, content, first, last):
        if content is None:
            self.append_drift(b - a)
        elif isinstance(content, LinacElement):
            if content.kind not in THICK_KINDS:
                raise ValueError(
                    f"{content.name}: a {content.kind} must not have a length"
                )
            append = getattr(self, f"append_{content.kind}")
            append(content, b - a, first, last)
        else:
            self.append_fields(a, b, content)

    def append_drift(self, ds, **kwargs):
        self.append(elements.ExactDrift(ds=ds, nslice=self.nslice(ds), **kwargs))

    # -- thick elements ---------------------------------------------------------------------------

    def append_quad(self, e, ds, first, last):
        p = e.settings
        if first:
            self.append_aperture(e, "rectangular")
        # thin multipoles, within the pieces of the quadrupole
        multipoles = [m for m in p.get("multipoles", []) if m[1] != 0.0]
        n = 4 if multipoles else 1
        for i in range(n):
            self.append(
                elements.ChrQuad(
                    ds=ds / n,
                    k=p["gradient"],
                    unit=1,
                    nslice=self.nslice(ds / n),
                    name=e.name,
                    **self.alignment(e),
                    **self.pipe(e),
                )
            )
            if i % 2 == 0:
                self.append_multipoles(e, multipoles, 0.5 * ds / e.length)
        if last:
            self.append_aperture(e, "rectangular")

    def append_multipoles(self, e, multipoles, fraction):
        for order, strength, skew in multipoles:
            self.append(
                elements.Multipole(
                    multipole=order + 1,
                    K_normal=0.0 if skew else strength * fraction,
                    K_skew=strength * fraction if skew else 0.0,
                    name=e.name,
                    **self.alignment(e),
                )
            )

    def append_bend(self, e, ds, first, last):
        p = e.settings
        if p["angle"] == 0.0:
            raise ValueError(f"{e.name}: a bend needs an angle")
        rc = e.length / p["angle"]
        # In the file, the strengths of the multipoles are per length and include the sign of the
        # charge. Terms beyond the quadrupole are not known to be in use.
        k_normal, k_skew = [1.0 / rc, 0.0], [0.0, 0.0]
        for order, strength, skew in p.get("multipoles", []):
            if strength == 0.0:
                continue
            if order != 1:
                raise NotImplementedError(
                    f"{e.name}: only quadrupole components are supported in bends"
                )
            k = k_skew if skew else k_normal
            k[1] += -math.copysign(1.0, self.ref.charge_qe) * strength
        if first:
            self.append_aperture(e, "rectangular")
            self.append(
                elements.DipEdge(
                    psi=p.get("e1", 0.0),
                    rc=rc,
                    g=0.0,
                    K2=0.0,
                    name=e.name,
                    **self.alignment(e),
                )
            )
        self.append(
            elements.ExactCFbend(
                ds=ds,
                k_normal=k_normal,
                k_skew=k_skew,
                nslice=self.nslice(ds),
                name=e.name,
                **self.alignment(e),
                **self.pipe(e),
            )
        )
        if last:
            self.append(
                elements.DipEdge(
                    psi=p.get("e2", 0.0),
                    rc=rc,
                    g=0.0,
                    K2=0.0,
                    location="exit",
                    name=e.name,
                    **self.alignment(e),
                )
            )
            self.append_aperture(e, "rectangular")

    def append_solenoid(self, e, ds, first, last):
        bz = e.settings["field"] * self.ref.beta_gamma / self.ref.rigidity_Tm
        if first:
            self.append_aperture(e, "rectangular")
        self.append(
            elements.ChrAcc(
                ds=ds,
                ez=0.0,
                bz=bz,
                nslice=self.nslice(ds),
                name=e.name,
                **self.alignment(e),
                **self.pipe(e),
            )
        )
        if last:
            self.append_aperture(e, "rectangular")

    def append_kicker(self, e, ds, first, last):
        n = max(1, math.ceil(ds / (self.ds_max or ds) - 1.0e-6))
        if first:
            self.append_aperture(e, "rectangular")
        for _ in range(n):
            self.append_drift(0.5 * ds / n, name=e.name, **self.pipe(e))
            self.append_kick(e, e.settings["field_x"], e.settings["field_y"], ds / n)
            self.append_drift(0.5 * ds / n, name=e.name, **self.pipe(e))
        if last:
            self.append_aperture(e, "rectangular")

    def append_window(self, e, ds, first, last):
        material = e.settings["material"]
        factor = e.settings.get("density_factor", 1.0)
        if factor == 0.0 and material != "black":
            # no material: a Collimator with a density of zero has the default density
            self.append_drift(ds, name=e.name)
            return
        self.append(
            elements.Collimator(
                ds=ds,
                material=material,
                action="absorb",
                density=factor * elements.Collimator.default_density(material),
                nslice=self.nslice(ds),
                name=e.name,
            )
        )

    # -- thin elements ----------------------------------------------------------------------------

    def append_thin(self, e):
        if e.name in self.insert:
            inserted = self.insert[e.name]
            if not isinstance(inserted, (list, tuple)):
                inserted = [inserted]
            for element in inserted:
                self.append(element)
        elif e.kind == "gap":
            self.append_gap(e)
        elif e.kind == "hcorrector":
            self.append_aperture(e)
            self.append_kick(
                e, 0.0, e.settings["field"], e.settings["effective_length"]
            )
        elif e.kind == "vcorrector":
            self.append_aperture(e)
            self.append_kick(
                e, e.settings["field"], 0.0, e.settings["effective_length"]
            )
        elif e.kind == "marker":
            self.append(elements.Marker(e.name))
        elif e.kind == "window" or (e.kind == "bend" and e.settings["angle"] != 0.0):
            raise ValueError(f"{e.name}: a {e.kind} needs a length")

    def append_kick(self, e, field_x, field_y, length):
        self.append(
            elements.Kicker(
                xkick=-field_y * length,
                ykick=field_x * length,
                unit="T-m",
                name=e.name,
                **self.alignment(e),
            )
        )

    def append_gap(self, e):
        p = e.settings
        cavity = self.linac.cavities[p["cavity"]]
        if self.gap_model == "ttf":
            if not p["ttf_T"] and not p["ttf_S"]:
                raise ValueError(
                    f"{e.name} has no transit time factors: use gap_model='constant'"
                )
            # a polynomial without coefficients is zero
            voltage, ttf = (
                p["voltage"],
                {"ttf_T": p["ttf_T"] or [0.0], "ttf_S": p["ttf_S"]},
            )
        else:
            voltage, ttf = p["effective_voltage"], {"ttf_T": [1.0]}
        mc2_eV = self.ref.mass_MeV * 1.0e6
        mode = 180.0 * p.get("mode", 0.0)

        def gap(phase, driven):
            return elements.ShortRF(
                V=self.ref.charge_qe * cavity.amplitude * voltage / mc2_eV,
                freq=cavity.frequency,
                phase=math.remainder(phase + mode, 360.0),
                driven=driven,
                name=e.name,
                **ttf,
                **self.alignment(e),
                **self.pipe(e),
            )

        if cavity.timing is None:
            # the center of a thin gap is reached half-way between its entrance and its exit
            ref = self.ref.copy()
            _push_ref(ref, gap(cavity.phase, driven=False))
            t = 0.5 * (self.ref.t + ref.t)
            cavity.timing = -360.0 * math.remainder(cavity.frequency * t / C0, 1.0)

        self.append_aperture(e, "rectangular")
        self.append(gap(cavity.clock_phase, driven=True))

    # -- distributed fields -----------------------------------------------------------------------

    def make_field(self, e):
        if e.kind == "quad":
            return _Field(e, self.quad_profile(e) if self.quad_profile else None)
        key = e.settings.get("field_file") or e.name
        if key not in self._gap_profiles:
            self._gap_profiles[key] = self.gap_profile(e)
        return _Field(e, self._gap_profiles[key])

    def make_regions(self, fields):
        """Contiguous regions with distributed fields

        Regions are cut at the entrances and exits of quadrupoles and in the center of gaps, for
        hard edges and apertures, and between cavities.
        """
        gaps = sorted(
            (f for f in fields if f.element.kind == "gap"), key=lambda f: f.element.s
        )
        cuts = set()
        for f in fields:
            if f.hard_edge or (
                self.apertures and "aperture_shape" in f.element.settings
            ):
                cuts.update((f.element.start, f.element.end))
        for left, right in zip(gaps[:-1], gaps[1:]):
            if left.element.settings["cavity"] != right.element.settings["cavity"]:
                if left.end > right.start + TOLERANCE:
                    raise ValueError(
                        f"the fields of the RF cavities at {left.element.name} and "
                        f"{right.element.name} overlap"
                    )
                cuts.add(0.5 * (left.end + right.start))

        fields = sorted(fields, key=lambda f: f.start)
        regions = []
        for f in fields:
            start, end = max(f.start, 0.0), min(f.end, self.linac.length)
            if regions and start <= regions[-1][1] + TOLERANCE:
                regions[-1][1] = max(regions[-1][1], end)
                regions[-1][2].append(f)
            else:
                regions.append([start, end, [f]])

        out = []
        for start, end, content in regions:
            inner = sorted(c for c in cuts if start + TOLERANCE < c < end - TOLERANCE)
            edges = [start]
            for c in inner:
                if c > edges[-1] + TOLERANCE:
                    edges.append(c)
            edges.append(end)
            for a, b in zip(edges[:-1], edges[1:]):
                inside = [
                    f
                    for f in content
                    if f.start < b - TOLERANCE and f.end > a + TOLERANCE
                ]
                out.append((a, b, inside))
        return out

    def append_fields(self, a, b, fields):
        """Append a piece of a region with distributed fields"""
        ds = b - a
        n = max(4, math.ceil(ds / self.dz_field - 1.0e-6)) + 1
        z = np.linspace(a, b, n)
        nslice = self.nslice(ds)
        kwargs = {
            "ds": ds,
            "nslice": nslice,
            "mapsteps": max(1, math.ceil(ds / nslice / self.dz_step - 1.0e-6)),
        }

        quads = [f for f in fields if f.element.kind == "quad"]
        gaps = [f for f in fields if f.element.kind == "gap"]
        names = {f.element.name for f in fields}
        if len(names) == 1:
            kwargs["name"] = names.pop()

        # apertures of the quadrupoles at this position
        for f in quads:
            if f.element.start <= 0.5 * (a + b) <= f.element.end:
                kwargs.update(self.pipe(f.element))
            if abs(f.element.start - a) <= TOLERANCE:
                self.append_aperture(f.element, "rectangular")

        for f in fields:
            multipoles = f.element.settings.get("multipoles", [])
            if any(m[1] != 0.0 for m in multipoles) or self.alignment(f.element):
                raise NotImplementedError(
                    f"{f.element.name}: multipoles and alignment errors are not supported "
                    "for overlapping fields"
                )

        if quads:
            gradient = np.zeros_like(z)
            for f in quads:
                p = f.element.settings
                gradient += p["gradient"] * f.element.length * f.sample(z, a, b)
            kwargs["gradient"] = gradient

        cavity = None
        if gaps:
            cavity = self.linac.cavities[gaps[0].element.settings["cavity"]]
            if cavity.timing is None:
                self.time_cavity(cavity, a, gaps)
            kwargs.update(self.rf_field(cavity, gaps, z), phase=cavity.clock_phase)

        self.append(elements.OnAxisFieldMap(**kwargs))

        for f in quads:
            if abs(f.element.end - b) <= TOLERANCE:
                self.append_aperture(f.element, "rectangular")
        # apertures of the gaps in their center, which is always at the end of a piece
        for f in gaps:
            if abs(f.element.s - b) <= TOLERANCE:
                self.append_aperture(f.element)

    def rf_field(self, cavity, gaps, z):
        """Arguments of an element for the field of a cavity at the positions z"""
        ez = np.zeros_like(z)
        for f in gaps:
            p = f.element.settings
            sign = math.cos(math.pi * p.get("mode", 0.0))
            ez += sign * p["voltage"] * f.sample(z, z[0], z[-1])
        return {
            "ez": ez,
            "escale": self.ref.charge_qe
            * cavity.amplitude
            / (self.ref.mass_MeV * 1.0e6),
            "freq": cavity.frequency,
        }

    def time_cavity(self, cavity, a, gaps):
        """Find the timing for which the phase in the center of the first gap is as requested"""
        center = min(f.element.s for f in gaps)
        ds = center - a
        z = np.linspace(a, center, max(4, math.ceil(ds / self.dz_field)) + 1)
        field = self.rf_field(cavity, gaps, z)
        mapsteps = max(1, math.ceil(ds / self.dz_step))
        # the arrival time in the center depends on the phase, but only weakly
        t = self.ref.t + ds / self.ref.beta
        for _ in range(50):
            cavity.timing = -360.0 * math.remainder(cavity.frequency * t / C0, 1.0)
            ref = self.ref.copy()
            _push_ref(
                ref,
                elements.OnAxisFieldMap(
                    ds=ds, mapsteps=mapsteps, phase=cavity.clock_phase, **field
                ),
            )
            if abs(ref.t - t) * cavity.frequency / C0 < 1.0e-12:
                return
            t = ref.t
        raise RuntimeError(f"timing of the cavity {cavity.name} does not converge")
