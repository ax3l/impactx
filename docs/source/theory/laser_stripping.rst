.. _theory-laser-stripping:

Laser Stripping
===============

The element :py:class:`impactx.elements.LaserStripping` strips negative hydrogen ions to protons without a foil.
This takes three steps:

1. A magnet removes the outer electron: H\ :sup:`-` to H\ :sup:`0`.
2. Laser pulses excite the hydrogen atom from its ground state to a higher level.
3. A second magnet removes the excited electron: H\ :sup:`0*` to H\ :sup:`+`.

One field map covers both magnets and the space between them.
Particles are tracked as in :ref:`theory-field-maps`, and their charge changes where they lose an electron.
The kinetic momentum of a particle does not change in this moment.
Only protons leave the element: all other particles are lost, and are collected as in any aperture.
The method ``counts()`` returns how many particles reached the end of the element in every charge state.

The processes are random.
They happen in the planes between the integration steps, with rates for the electric field :math:`F = \beta \gamma c B_\perp` in the rest frame of the particle.
The integration steps must therefore be small compared to the distance in which a particle loses its electron.

Loss of the Outer Electron
--------------------------

The lifetime of the ions in an electric field is

.. math::

   \tau = \frac{A}{F} \exp \left( \frac{C}{F} \right)

with the measured values :math:`A = 3.073 \times 10^{-6}` s V/m and :math:`C = 4.414 \times 10^{9}` V/m [Keating1995]_.

Excitation
----------

A laser pulse with the wavelength :math:`\lambda` crosses the beam in the horizontal plane with the angle :math:`\alpha`, which is zero for a head-on collision.
It moves in the direction :math:`(-\sin\alpha, 0, -\cos\alpha)` and has its peak power at the time at which the reference particle is at its position.
In the rest frame of an atom that moves along the axis, its frequency is larger by the factor :math:`\gamma (1 + \beta \cos\alpha)`.
The default for :math:`\alpha` is the angle at which this frequency is the one of the transition for the reference particle.

An atom moves on a straight line through the pulse.
The pulse has a Gaussian power density with the rms sizes :math:`\sigma_x` in the plane of the crossing and :math:`\sigma_y`, the rms length :math:`\sigma_t`, and wavefronts with the curvatures :math:`\kappa_x` and :math:`\kappa_y`.
In the rest frame, the atom sees a Gaussian pulse with a linear change of the frequency, and the equations for a system of two levels are

.. math::

   \frac{d}{ds} \mathbf{R} = \begin{pmatrix} a \, e^{-s^2/4} \\ 0 \\ d + b \, s \end{pmatrix} \times \mathbf{R}

for the Bloch vector :math:`\mathbf{R}`, with the time :math:`s` in units of the rms duration of the power.
The parameters are different for every particle: the peak Rabi frequency :math:`a` depends on its position in the pulse, the detuning :math:`d` on its energy and angle, and the chirp :math:`b` on the curvature of the wavefronts.
A chirp moves all particles through the resonance and makes the excitation less sensitive to their energy spread.
The equations are solved for every particle with a Magnus expansion of fourth order [Blanes2009]_, which conserves the length of :math:`\mathbf{R}`.
A random number then decides if the particle is excited.

The detuning is the same for all energies if the beam has a dispersion with the derivative

.. math::

   D' = - \frac{\beta + \cos\alpha}{\sin\alpha}

at the position of the laser and no other correlations of the angle and the energy.

The matrix elements of the transitions are the ones of the hydrogen atom, for light with a linear polarization.
Several pulses can excite the atoms in steps, e.g., from the ground state to the second and then to the fourth level.

Loss of the Excited Electron
----------------------------

The excited state is a superposition of parabolic states with the quantum numbers :math:`n_1` and :math:`n_2`, which have different energies in an electric field.
A random number decides in which of them the atom is.
Each state loses its electron with the rate of [Damburg1979]_, with an energy from perturbation theory of fourth order.
For fields far below the classical limit, the rates are 3 to 13 % larger than the ones from numerical solutions of the Schrödinger equation.
Close to this limit, the difference is larger, but an atom usually loses its electron before it gets there.

Until then, the atom can also return to the ground state by spontaneous decay.
Without a field, the rate is the one of the superposition of states with the orbital quantum numbers that the laser excites.
Where the Stark effect is larger than the fine structure, the rate is the one of the parabolic state.

Limitations
-----------

The model does not include:

* the shift and the splitting of the energy levels by a magnetic field at the position of the laser: this field must be small
* photodetachment: the laser does not remove electrons from ions and excited atoms
* coherence between several laser pulses: an atom is either excited or not after every pulse
* spontaneous decay to other excited levels: the atom always returns to the ground state
* the change of the laser size while an atom crosses the pulse
* the recoil of the particle and the momentum of the electrons, which are not tracked
* particle spin

The map for the beam envelope is the one of a drift.
The reference particle moves on a straight line through the magnets and is a proton behind the element.

References
----------

.. [Keating1995] P. B. Keating et al., *Electric-field-induced electron detachment of 800-MeV H⁻ ions*, Phys. Rev. A **52**, 4547 (1995), `DOI:10.1103/PhysRevA.52.4547 <https://doi.org/10.1103/PhysRevA.52.4547>`__
.. [Blanes2009] S. Blanes, F. Casas, J. A. Oteo, and J. Ros, *The Magnus expansion and some of its applications*, Physics Reports **470**, 151 (2009), `DOI:10.1016/j.physrep.2008.11.001 <https://doi.org/10.1016/j.physrep.2008.11.001>`__
.. [Damburg1979] R. J. Damburg and V. V. Kolosov, *A hydrogen atom in a uniform electric field. III*, J. Phys. B: At. Mol. Phys. **12**, 2637 (1979), `DOI:10.1088/0022-3700/12/16/011 <https://doi.org/10.1088/0022-3700/12/16/011>`__

An experiment at the Spallation Neutron Source is described in S. Cousineau et al., *High efficiency laser-assisted H⁻ charge exchange for microsecond duration beams*, Phys. Rev. Accel. Beams **20**, 120402 (2017), `DOI:10.1103/PhysRevAccelBeams.20.120402 <https://doi.org/10.1103/PhysRevAccelBeams.20.120402>`__.
See the :ref:`example <examples-sns-laser-stripping>`.
