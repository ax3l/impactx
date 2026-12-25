.. _theory-electron-cloud:

Electron Clouds
===============

Electrons in the beam pipe are attracted by a beam with a positive charge and oscillate through its center while the beam passes.
If one part of the beam has an offset, the electrons follow it and deflect the next parts of the beam.
The oscillation of the beam can grow over many turns in a ring: this is the electron-proton (two-stream) instability.

The element :py:class:`impactx.elements.ElectronCloud` simulates the motion of the electrons during a passage of the beam, and the deflection of the beam.
It starts with a new cloud in every passage.
The density of this cloud is an input: a scan of the density shows for which density the beam becomes unstable.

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

At the start of a passage, the electrons are at rest and have a uniform density in the pipe, or in a smaller ellipse or rectangle.
Electrons that hit the wall are lost.

A particle of the beam with the charge :math:`q` and the mass :math:`m` passes the cloud with the length :math:`L` in a short time compared to the motion of the electrons.
Its momentum changes by

.. math::

   \Delta p_{x,y} = \frac{q L}{\beta^2 \gamma m c^2} \, E_{e,x,y}(x, y, t)

in units of the momentum of the reference particle.
All other coordinates are constant.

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
It is less accurate in the last two cells before the wall.

The time from the first to the last particle of the beam has steps with a constant length.
The electrons need at least 6 steps for an oscillation in the center of the beam, and about 10 or more for accurate results.
A few particles far behind the beam make the steps longer.
The fields of the whole passage are in memory, e.g., 0.5 GB for 128 cells and 4000 steps.

The electrons are macro-particles with positions from a quasi-random sequence, in pairs on opposite sides of the center.
Without an offset of the beam, they have no dipole moment.
The noise of the beam accelerates the electrons and starts oscillations.
A beam that consists of pairs of particles at :math:`(x, y)` and :math:`(-x, -y)` with the same :math:`t` has no offset from noise.
Results should be compared for different numbers of cells, steps, electrons, and beam particles.

Limitations
-----------

The model does not include:

* the build-up of the cloud, i.e., secondary electrons from the wall, and electrons from lost particles or from the residual gas
* electrons that remain from one passage to the next
* magnetic fields, e.g., in dipoles, and solenoids that suppress electron clouds: the clouds are in field-free sections
* longitudinal fields and the longitudinal motion of the electrons
* relativistic velocities of the electrons, and the magnetic field of the beam that would then act on them

A ring has electrons in many positions.
One element with the total length of all clouds needs less computing time.
In simulations for the Proton Storage Ring in Los Alamos, the instability grew faster with one cloud than with several shorter ones and in measurements [Shishlo2006]_.
The threshold from a single cloud is thus conservative.

A beam that fills a ring has no start.
The cloud then starts at the first particle of the beam.

The linear map of the element is the identity: envelope tracking does not include the electrons.

References
----------

.. [Shishlo2006] A. Shishlo, S. Cousineau, V. Danilov, S. Henderson, J. Holmes, M. Plum, *Electron Cloud Self-Consistent Simulations for the SNS Ring*, Proc. EPAC 2006, p. 2832, `THPCH025 <https://proceedings.jacow.org/e06/PAPERS/THPCH025.PDF>`__

See the example :ref:`examples-sns-ring-electron-cloud`.
