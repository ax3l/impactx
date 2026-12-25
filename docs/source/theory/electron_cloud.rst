.. _theory-electron-cloud:

Electron Clouds
===============

Electrons in the beam pipe are attracted by a beam with a positive charge and oscillate through its center while the beam passes.
If one part of the beam has an offset, the electrons follow it and deflect the next parts of the beam.
The oscillation of the beam can grow over many turns in a ring: this is the electron-proton (two-stream) instability.

The element :py:class:`impactx.elements.ElectronCloud` simulates the motion of the electrons during a passage of the beam, and the deflection of the beam.
There are two ways to use it:

* Every passage starts with a new cloud, and the density of this cloud is an input.
  A scan of the density shows for which density the beam becomes unstable.
* The electrons stay in the beam pipe from one passage to the next one.
  Lost beam particles and the residual gas create electrons, and electrons that hit the wall create secondary electrons.
  This is the build-up of the cloud, which results in its density.

Model
-----

The beam passes the position of the cloud, one slice after another in the order of the coordinate :math:`t`.
Only the transverse motion of the electrons is included, which is a good approximation if the beam is long compared to the radius of the beam pipe.
For electrons with the charge :math:`-e` and the mass :math:`m_e`,

.. math::

   \frac{d^2 \mathbf{x}_\perp}{d t^2} = - \frac{e}{m_e} \left( \mathbf{E}_b + \mathbf{E}_e \right).

:math:`\mathbf{E}_b` is the transverse field of the slice of the beam that passes at this time, and :math:`\mathbf{E}_e` is the one of the electrons.
Both are solutions of the two-dimensional Poisson equation with a potential of zero on the wall of the beam pipe, which can be elliptical or rectangular.
This includes the image charges of the beam and of the electrons.

A new cloud consists of electrons at rest, which have a uniform density in the pipe, or in a smaller ellipse or rectangle.
Without the models in the next section, electrons that hit the wall are lost.

A particle of the beam with the charge :math:`q` and the mass :math:`m` passes the cloud with the length :math:`L` in a short time compared to the motion of the electrons.
Its momentum changes by

.. math::

   \Delta p_{x,y} = \frac{q L}{\beta^2 \gamma m c^2} \, E_{e,x,y}(x, y, t)

in units of the momentum of the reference particle.
All other coordinates are constant.

Build-Up of the Cloud
---------------------

With the parameter ``circumference``, a passage covers the time until the beam comes back, and the next passage starts with the electrons at the end of the last one.
This time is centered at the reference particle, :math:`t = 0`.

**Sources.**
The number of new electrons is proportional to the line density of the beam.

* ``wall_source`` is the number of electrons from the wall for each beam particle and meter.
  For electrons from lost beam particles, this is the fraction of lost particles per meter times the number of electrons from each of them.
  The electrons start with a uniform density along the wall, and with a mean energy of 3.75 eV.
* ``gas_source`` is the number of electrons from the ionization of the residual gas for each beam particle and meter.
  This is the cross section for the ionization times the density of the gas.
  The electrons start at rest at the positions of the beam particles.

**Secondary electrons.**
An electron that hits the wall with the kinetic energy :math:`E_0` and the angle :math:`\theta_0` from the normal creates :math:`\delta(E_0, \theta_0)` electrons on average.
The model of Furman and Pivi [Furman2002]_ has three types of electrons:

* backscattered electrons with energies close to :math:`E_0`,
* rediffused electrons with all energies up to :math:`E_0`,
* true secondary electrons with energies of a few eV.

The surfaces ``copper`` and ``stainless_steel`` have the parameters of this publication, and ``titanium_nitride`` the ones of [Pivi2003]_, with the spectra of copper.
The first two are fits to measurements of samples.
The yield of a surface depends on its history: it decreases with the number of electrons that have hit it.
Its maximum for normal incidence is about 2 for these parameters.
``peak_yield`` changes this maximum with the yield of the true secondary electrons.
The yield for electrons with a low energy is from the backscattered electrons and does not change.
It determines how many electrons survive until the next passage.

One macro-electron represents all electrons from a hit: its number of electrons is multiplied by :math:`\delta`.
Its energy is random, with the spectrum of all emitted electrons, and its direction has the probability :math:`\propto \cos\theta`.
The method :py:meth:`~impactx.elements.ElectronCloud.secondary_yield` returns :math:`\delta`.

**Magnetic field.**
A uniform magnetic field acts on the electrons, e.g., the one of a dipole or of a solenoid.
The gyration is exact for any number of turns in a time step, and so is the drift in uniform fields.
A weak solenoid keeps the electrons close to the wall.

**Balance.**
The number of electrons increases until the field of the electrons at the wall is about as strong as the one of the beam.
New electrons then return to the wall with a low energy.
Most electrons are created at the end of a long bunch: they cross the pipe while the potential of the beam decreases, and gain energy.

Frequency of the Electrons
--------------------------

In a round beam with the radius :math:`a`, a uniform density, and :math:`\lambda` particles per meter with the charge :math:`e`, the electrons oscillate with

.. math::

   \omega_e = \frac{c}{a} \sqrt{2 \lambda r_e},

where :math:`r_e` is the classical radius of the electron.
This is about the frequency of the instability.
The number of oscillations during the passage is often large, e.g., about 100 for the bunches in the accumulator ring of the Spallation Neutron Source.

A spread of the revolution periods of the particles damps the oscillation of the beam (Landau damping).
The beam is stable if this damping is faster than the growth, which depends on the density of the electrons, on the length of the clouds, and on the beta functions.

Numerical Parameters
--------------------

The mesh covers the beam pipe with the same number of cells in x and y.
A cell must be smaller than the beam, which is often much smaller than the pipe.
The field is solved with finite differences of second order.
In the last cell before the wall, its error is a few percent.

The time from the first to the last particle of the beam has steps with a constant length.
With a ``circumference``, the steps cover the whole time between two passages.
The electrons need at least 6 steps for an oscillation in the center of the beam, and about 10 or more for accurate results.
A few particles far behind the beam make the steps longer.
The fields of the whole passage are in memory, e.g., 0.5 GB for 128 cells and 4000 steps.

The electrons are macro-particles with positions from a quasi-random sequence, in pairs on opposite sides of the center.
Without an offset of the beam, they have no dipole moment.
The noise of the beam accelerates the electrons and starts oscillations.
A beam that consists of pairs of particles at :math:`(x, y)` and :math:`(-x, -y)` with the same :math:`t` has no offset from noise.

.. warning::

   Noise in the beam increases the number of secondary electrons.
   For a bunch in the Spallation Neutron Source with 4000 time steps, :math:`10^5` random particles result in 2.5 times and :math:`10^6` in 2 times as many electrons as a beam without noise.
   This needs :math:`10^7` particles, or the parameter ``beam_smoothing``.

``beam_smoothing`` is the rms length of an average over the coordinate :math:`t` of the beam, with the weight :math:`\exp(-\sqrt{2} |t| / \mathrm{rms})`.
The electrons get the field of this average, which has the same charge.
It should be longer than an oscillation of the electrons, and much shorter than the bunch.
For the bunch above, 1.5 m (5 ns) results in the number of electrons without noise within 20% for :math:`10^5` particles, and within a few percent for :math:`10^6`.
The average also acts on the oscillations of the beam: do not use it to simulate an instability.

The macro-electrons get different numbers of electrons from the secondary emission.
If a few of them have most of the electrons, or if there are more than twice as many as ``num_electrons``, they are replaced by ``num_electrons`` macro-electrons with the same number of electrons.
They are a random selection, which keeps the total number of electrons.

Results should be compared for different numbers of cells, steps, electrons, and beam particles.

Limitations
-----------

The model does not include:

* positive ions from the residual gas, and electrons from synchrotron radiation
* magnetic fields that are not uniform, e.g., in quadrupoles, which can trap electrons
* longitudinal fields, and a change of the cloud along the beam pipe
* the time dependence of the losses: the electrons from lost particles are proportional to the beam at all times
* relativistic velocities of the electrons, and the magnetic field of the beam that would then act on them

A ring has electrons in many positions.
One element with the total length of all clouds needs less computing time.
In simulations for the Proton Storage Ring in Los Alamos, the instability grew faster with one cloud than with several shorter ones and in measurements [Shishlo2006]_.
The threshold from a single cloud is thus conservative.

A beam that fills a ring has no start.
Without a ``circumference``, the cloud starts at the first particle of the beam.
With it, the time grid starts half a turn before the reference particle.

A passage with random numbers, or with electrons from the last passage, cannot be reversed.
The electrons are not part of the files of the beam: to continue a simulation, save the property :py:attr:`~impactx.elements.ElectronCloud.electrons` of each MPI rank.

The linear map of the element is the identity: envelope tracking does not include the electrons.

References
----------

.. [Shishlo2006] A. Shishlo, S. Cousineau, V. Danilov, S. Henderson, J. Holmes, M. Plum, *Electron Cloud Self-Consistent Simulations for the SNS Ring*, Proc. EPAC 2006, p. 2832, `THPCH025 <https://proceedings.jacow.org/e06/PAPERS/THPCH025.PDF>`__

.. [Furman2002] M. A. Furman and M. T. F. Pivi, *Probabilistic model for the simulation of secondary electron emission*, Phys. Rev. ST Accel. Beams **5**, 124404 (2002), `DOI:10.1103/PhysRevSTAB.5.124404 <https://doi.org/10.1103/PhysRevSTAB.5.124404>`__

.. [Pivi2003] M. T. F. Pivi and M. A. Furman, *Electron cloud development in the Proton Storage Ring and in the Spallation Neutron Source*, Phys. Rev. ST Accel. Beams **6**, 034201 (2003), `DOI:10.1103/PhysRevSTAB.6.034201 <https://doi.org/10.1103/PhysRevSTAB.6.034201>`__

See the examples :ref:`examples-sns-ring-electron-cloud` and :ref:`examples-sns-ring-electron-cloud-build-up`.
