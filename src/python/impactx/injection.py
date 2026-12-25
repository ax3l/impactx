"""
Charge-exchange injection into rings: stripping of negative hydrogen ions in a foil, injection
over many turns, and orbit bumps to paint the beam.

This file is part of ImpactX

Copyright 2022-2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL
"""

import math
from collections import namedtuple

import numpy as np

import amrex.space3d as amr

from . import Config, elements

StrippingFractions = namedtuple("StrippingFractions", ["h_minus", "h_zero", "proton"])
StrippingFractions.__doc__ = (
    """Fractions of the charge states behind a stripping foil"""
)

_MASS_H_MINUS_MEV = 939.29433  # H-
_N_A = 6.02214076e23  # 1/mol
_A_CARBON = 12.0107  # g/mol

# Cross sections for the loss of electrons at 800 MeV, in m^2 per carbon atom:
# from H- to H0, from H0 to H+, and from H- to H+
_REFERENCE_ENERGY_MEV = 800.0
_SIGMA_MINUS_ZERO = 0.676e-22
_SIGMA_ZERO_PLUS = 0.264e-22
_SIGMA_MINUS_PLUS = 0.012e-22


def _beta2(kin_energy_MeV):
    return 1.0 - (1.0 + kin_energy_MeV / _MASS_H_MINUS_MEV) ** -2


def stripping_fractions(areal_density, kin_energy_MeV):
    """Fractions of the charge states of negative hydrogen ions behind a carbon foil

    The cross sections are measured at 800 MeV and scaled with 1/beta^2 to other energies:

    * R. C. Webber and C. Hojvat, IEEE Trans. Nucl. Sci. 26, 4012 (1979)
    * M. S. Gulley et al., Phys. Rev. A 53, 3201 (1996)
    * W. Chou, M. Kostin, Z. Tang, arXiv:physics/0611157 (2006)

    Parameters
    ----------
    areal_density : float
        mass per area of the foil [kg/m^2], 1 ug/cm^2 is 1e-5 kg/m^2
    kin_energy_MeV : float
        kinetic energy of the ions [MeV]

    Returns
    -------
    StrippingFractions
        named tuple with the fractions ``h_minus``, ``h_zero``, and ``proton``
    """
    if areal_density < 0.0 or not kin_energy_MeV > 0.0:
        raise ValueError("areal_density and kin_energy_MeV must be positive")

    atoms = areal_density * _N_A / (1.0e-3 * _A_CARBON)  # per m^2
    atoms *= _beta2(_REFERENCE_ENERGY_MEV) / _beta2(kin_energy_MeV)

    loss_minus = _SIGMA_MINUS_ZERO + _SIGMA_MINUS_PLUS
    h_minus = math.exp(-loss_minus * atoms)
    h_zero = (
        _SIGMA_MINUS_ZERO
        / (loss_minus - _SIGMA_ZERO_PLUS)
        * (math.exp(-_SIGMA_ZERO_PLUS * atoms) - h_minus)
    )
    return StrippingFractions(h_minus, h_zero, 1.0 - h_minus - h_zero)


def _at(value, turn):
    """The value of a parameter in a turn, which is a number or a function of the turn"""
    return value(turn) if callable(value) else value


class Joho:
    """Binomial (Joho) distribution in one phase space plane

    The density in phase space is proportional to ``(1 - J/J_max)^(order - 1)`` for the action
    ``J < J_max``. The limit ``order = 0`` is a hollow ring (K-V distribution), ``order = 1`` is a
    uniformly filled ellipse, and the distribution becomes Gaussian for a large ``order``.

    W. Joho, *Representation of Beam Ellipses for Transport Calculations*, SIN-Report TM-11-14
    (1980)

    Parameters
    ----------
    order : float
        order of the distribution
    emitt : float
        rms emittance [m rad]. All particles are in an ellipse with the emittance
        ``2 (order + 1) emitt``.
    beta : float
        Twiss beta [m]
    alpha : float
        Twiss alpha
    center, center_p : float or function
        center in the position [m] and momentum, constant or as a function of the turn
    """

    def __init__(self, order, emitt, beta, alpha=0.0, center=0.0, center_p=0.0):
        if order < 0.0 or emitt < 0.0 or not beta > 0.0:
            raise ValueError("order and emitt must not be negative, beta must be > 0")
        self.order = order
        self.emitt = emitt
        self.beta = beta
        self.alpha = alpha
        self.center = center
        self.center_p = center_p

    def __call__(self, npart, turn, rng):
        """Draw positions and momenta"""
        radius2 = np.ones(npart)
        if self.order > 0.0:
            radius2 = 1.0 - rng.random(npart) ** (1.0 / self.order)
        amplitude = np.sqrt(2.0 * (self.order + 1.0) * self.emitt * radius2)
        phase = 2.0 * np.pi * rng.random(npart)
        u, v = amplitude * np.cos(phase), amplitude * np.sin(phase)
        q = math.sqrt(self.beta) * u
        p = (v - self.alpha * u) / math.sqrt(self.beta)
        return _at(self.center, turn) + q, _at(self.center_p, turn) + p


class UniformBunch:
    """Uniform distribution in time with a Gaussian energy spread

    All parameters are numbers or functions of the turn, e.g., for longitudinal painting.

    Parameters
    ----------
    t_min, t_max : float or function
        start and end of the injected bunch [m], relative to the reference particle
    pt : float or function
        mean energy deviation, as in the phase space variable ``pt``
    sigma_pt : float or function
        rms energy spread
    """

    def __init__(self, t_min, t_max, pt=0.0, sigma_pt=0.0):
        self.t_min = t_min
        self.t_max = t_max
        self.pt = pt
        self.sigma_pt = sigma_pt

    def __call__(self, npart, turn, rng):
        """Draw times and energies"""
        t = rng.uniform(_at(self.t_min, turn), _at(self.t_max, turn), npart)
        pt = rng.normal(_at(self.pt, turn), _at(self.sigma_pt, turn), npart)
        return t, pt


def _all_ranks(array):
    """Concatenate the arrays of all MPI ranks along the last axis"""
    if Config.have_mpi:
        from mpi4py import MPI

        if MPI.COMM_WORLD.size > 1:
            return np.concatenate(MPI.COMM_WORLD.allgather(array), axis=-1)
    return array


class ParticleBeam:
    """Draws particles from a given beam, with all correlations between the planes

    Use this for a beam that was tracked before, e.g., through an
    :py:class:`impactx.elements.LaserStripping`.

    Parameters
    ----------
    x, px, y, py, t, pt : array_like
        Phase space of the particles, relative to the reference particle. With MPI, the beam is
        the sum of the arrays of all ranks, which can have different numbers of particles: create
        the instance on all ranks.
    w : array_like, optional
        weights of the particles, all equal by default
    """

    def __init__(self, x, px, y, py, t, pt, w=None):
        particles = np.array([x, px, y, py, t, pt], dtype=np.float64)
        if particles.ndim != 2:
            raise ValueError("ParticleBeam: needs one-dimensional arrays of particles")
        n = particles.shape[1]
        w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError("ParticleBeam: needs a positive weight per particle")

        # The ranks can have different parts of the beam, and thus different sums of the weights
        particles, w = _all_ranks(particles), _all_ranks(w)
        if particles.shape[1] == 0:
            raise ValueError("ParticleBeam: needs arrays with at least one particle")
        if np.any(w < 0.0) or w.sum() == 0.0:
            raise ValueError("ParticleBeam: needs a positive weight per particle")
        self.particles = particles
        self.probability = w / w.sum()

    def __call__(self, npart, turn, rng):
        """Draw positions and momenta"""
        size = self.particles.shape[1]
        return self.particles[:, rng.choice(size, npart, p=self.probability)]


def _on_foil(foil, x, y):
    """Which positions are on the foil?"""
    angle = math.radians(foil.rotation)
    dx, dy = x - foil.dx, y - foil.dy
    u = math.cos(angle) * dx + math.sin(angle) * dy
    v = -math.sin(angle) * dx + math.cos(angle) * dy
    inside = np.ones(len(x), dtype=bool)
    if foil.half_size_x > 0.0:
        inside &= np.abs(u) <= foil.half_size_x
    if foil.half_size_y > 0.0:
        inside &= np.abs(v) <= foil.half_size_y
    return inside


class Injector:
    """Adds protons to the beam at the start of every turn

    The injection point is the start of the lattice. Use an instance as a hook:

    .. code-block:: python

       sim.hook["before_period"] = injector

    If there is a foil at the injection point, put it first in the lattice: the injected particles
    scatter in it, too.

    Parameters
    ----------
    x, y, t : callable
        Distributions in the planes (x, px), (y, py), and (t, pt), relative to the reference
        particle. These are functions of the number of particles, the turn, and a
        ``numpy.random.Generator``, which return the arrays of the positions and momenta, e.g.,
        :py:class:`Joho` and :py:class:`UniformBunch`.
    beam : callable
        Distribution in (x, px, y, py, t, pt) instead of the ones in the planes, a function that
        returns all six arrays, e.g., :py:class:`ParticleBeam`.
    npart : int
        number of simulation particles per turn, on all MPI ranks together
    charge_C : float
        charge that arrives at the injection point per turn [C]
    turns : int
        number of turns with injection, from the start of ``track_particles()``: every call of it
        starts with turn 0, and with the same random numbers
    foil : impactx.elements.Foil, optional
        Stripping foil. Ions that miss the foil and ions that are not stripped to protons do not
        enter the ring. Without a foil, all particles do.
    seed : int
        seed of the random numbers
    """

    def __init__(
        self,
        x=None,
        y=None,
        t=None,
        *,
        npart,
        charge_C,
        turns,
        beam=None,
        foil=None,
        seed=0,
    ):
        if foil is not None and foil.material != "carbon":
            raise ValueError("The stripping cross sections are only known for carbon")
        planes = [plane is not None for plane in (x, y, t)]
        if any(planes) if beam is not None else not all(planes):
            raise ValueError("Injector: needs either x, y and t, or a beam")
        self.x = x
        self.y = y
        self.t = t
        self.beam = beam
        self.npart = npart
        self.charge_C = charge_C
        self.turns = turns
        self.foil = foil
        self.seed = seed
        self._injected = 0.0
        self._missed = 0.0
        self._not_stripped = 0.0

    @staticmethod
    def _count(local, only_local):
        if Config.have_mpi and not only_local:
            from mpi4py import MPI

            return MPI.COMM_WORLD.allreduce(local)
        return local

    def injected(self, only_local=False):
        """Number of real particles that were injected

        Parameters
        ----------
        only_local : bool
            count only the particles of this MPI rank. Otherwise, this is a collective operation.
        """
        return self._count(self._injected, only_local)

    def missed(self, only_local=False):
        """Number of real particles that missed the foil, see :py:meth:`injected`"""
        return self._count(self._missed, only_local)

    def not_stripped(self, only_local=False):
        """Number of real particles that left the foil as H- or H0, see :py:meth:`injected`"""
        return self._count(self._not_stripped, only_local)

    def __call__(self, sim):
        """Inject the particles of the current turn"""
        turn = sim.tracking_period
        if turn >= self.turns:
            return

        rank, nranks = 0, 1
        if Config.have_mpi:
            rank = amr.ParallelDescriptor.MyProc()
            nranks = amr.ParallelDescriptor.NProcs()
        n = self.npart // nranks + (1 if rank < self.npart % nranks else 0)
        rng = np.random.default_rng([self.seed, turn, rank])
        if self.beam is not None:
            x, px, y, py, t, pt = self.beam(n, turn, rng)
        else:
            x, px = self.x(n, turn, rng)
            y, py = self.y(n, turn, rng)
            t, pt = self.t(n, turn, rng)

        beam = sim.beam
        ref = beam.ref
        weight = abs(self.charge_C / (ref.charge_qe * 1.602176634e-19)) / self.npart
        if self.foil is not None:
            hit = _on_foil(self.foil, x, y)
            x, px, y, py, t, pt = (a[hit] for a in (x, px, y, py, t, pt))
            self._missed += (n - len(x)) * weight
            protons = stripping_fractions(
                self.foil.areal_density, ref.kin_energy_MeV
            ).proton
            self._not_stripped += len(x) * weight * (1.0 - protons)
            weight *= protons
        self._injected += len(x) * weight

        beam.add_n_particles(
            x, y, t, px, py, pt, ref.qm_ratio_SI, w=np.full(len(x), weight)
        )


def root_waveform(turns, start, end):
    """A bump that changes with the square root of the time

    With this waveform, the painted beam has a uniform density.

    Parameters
    ----------
    turns : float
        duration in turns
    start, end : float
        values in turn 0 and after the last turn

    Returns
    -------
    function
        the value as a function of the turn
    """

    def waveform(turn):
        return start + (end - start) * math.sqrt(min(max(turn / turns, 0.0), 1.0))

    return waveform


class OrbitBump:
    """A closed orbit bump at the start of a ring, e.g., at the injection foil

    The kicks are calculated such that the closed orbit has the requested position and angle at
    the start of the lattice, and is not changed outside of the kickers. Kickers in the first half
    of the ring are after the start of the lattice, and kickers in the second half are before it.
    Two kickers per plane are needed on each side.

    The kicks are from the linear transfer maps. Nonlinear elements between the kickers, e.g.,
    sextupoles, leave a residual orbit.

    Parameters
    ----------
    lattice : impactx.elements.KnownElementsList
        the ring, which starts at the position of the bump
    ref : impactx.RefPart
        reference particle at the start of the lattice
    xkickers, ykickers : list of str
        names of the thin :py:class:`impactx.elements.Kicker` that deflect in x and in y
    """

    def __init__(self, lattice, ref, xkickers=(), ykickers=()):
        self._kickers = []  # element, attribute
        wanted = {}
        for attribute, names, row in (("xkick", xkickers, 1), ("ykick", ykickers, 3)):
            for name in names:
                wanted.setdefault(name, []).append((attribute, row))
        self._planes = [
            i for names, i in ((xkickers, 0), (ykickers, 2)) if len(names) > 0
        ]
        if not self._planes:
            raise ValueError("OrbitBump: no kickers")

        def transfer_map(part):
            part = elements.KnownElementsList(part)
            R = part.transfer_map(ref, fallback_identity_map=True).to_numpy()
            return R[:4, :4].astype(np.float64)

        # maps from the start of the lattice up to each kicker
        ring = list(lattice)
        position = np.cumsum([0.0] + [getattr(e, "ds", 0.0) for e in ring])
        found = {}
        for i, element in enumerate(ring):
            if not isinstance(element, elements.Kicker) or not element.has_name:
                continue
            name = element.name
            if name not in wanted:
                continue
            if name in found:
                raise ValueError(f"OrbitBump: {name} is not unique in the lattice")
            if element.to_dict()["unit"] != "dimensionless":
                raise ValueError(f"OrbitBump: {name} must have dimensionless kicks")
            found[name] = (element, transfer_map(ring[:i]), position[i])
        for name in wanted:
            if name not in found:
                raise ValueError(f"OrbitBump: there is no Kicker with the name {name}")

        # Effect of the kicks on the orbit, transported to the start of the lattice: after the
        # start, the sum of these is the negative orbit at the start, and the map R of a turn
        # transports the kicks before the start to the end of the lattice.
        R = transfer_map(ring)
        after, before = [], []
        for name, knobs in wanted.items():
            element, R_kicker, s = found[name]
            for attribute, row in knobs:
                kick = np.linalg.inv(R_kicker)[:, row]
                if s < 0.5 * position[-1]:
                    after.append((element, attribute, -kick))
                else:
                    before.append((element, attribute, R @ kick))

        self._solutions = []
        coordinates = [i + j for i in self._planes for j in (0, 1)]
        for side in (after, before):
            A = np.array([effect[coordinates] for _, _, effect in side]).T
            if len(side) < len(coordinates) or np.linalg.matrix_rank(A) < len(
                coordinates
            ):
                raise ValueError(
                    "OrbitBump: two independent kickers per plane are needed before and after "
                    "the start of the lattice"
                )
            kickers = [(element, attribute) for element, attribute, _ in side]
            self._solutions.append((kickers, np.linalg.pinv(A)))

    def kicks(self, x=0.0, px=0.0, y=0.0, py=0.0):
        """Kicks for an orbit at the start of the lattice

        Parameters
        ----------
        x, px, y, py : float
            position [m] and momentum of the orbit

        Returns
        -------
        list
            tuples of the element, the name of the attribute (``xkick`` or ``ykick``), and the kick
        """
        orbit = {0: (x, px), 2: (y, py)}
        for i, values in orbit.items():
            if i not in self._planes and any(values):
                raise ValueError("OrbitBump: there are no kickers in this plane")
        target = np.concatenate([orbit[i] for i in self._planes])
        return [
            (element, attribute, float(kick))
            for kickers, solution in self._solutions
            for (element, attribute), kick in zip(kickers, solution @ target)
        ]

    def set(self, x=0.0, px=0.0, y=0.0, py=0.0):
        """Set the kickers in the lattice for an orbit at the start of the lattice"""
        for element, attribute, kick in self.kicks(x, px, y, py):
            setattr(element, attribute, kick)
