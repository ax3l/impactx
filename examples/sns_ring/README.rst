.. _examples-sns-ring:

SNS Accumulator Ring
====================

The accumulator ring of the Spallation Neutron Source (SNS) at Oak Ridge National Laboratory, with a circumference of 248 m, for protons with a kinetic energy of 800 MeV.

The MAD-X lattice is the one that is distributed with `PyORBIT3 <https://github.com/PyORBIT-Collaboration/PyORBIT3>`__.
The RF cavities have no frequency in this file, and the solenoids are off.

A transversely matched K-V beam with :math:`2 \times 10^{13}` protons and a constant line density is tracked for one turn, with 2.5D space charge.
Since the space charge force in this beam is linear, the one-turn map of the particles shows the shift of the incoherent tunes.

In this test, the tunes and Twiss functions without space charge must agree with the results of PyORBIT3, and the tune shift from space charge must agree with its analytical value to first order in the charge.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_ring.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_ring.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_ring.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_ring.py``

   .. literalinclude:: analysis_sns_ring.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_ring.py``.


.. _examples-sns-ring-injection:

SNS Accumulator Ring: Charge-Exchange Injection
===============================================

The accumulator ring is filled over many turns with H\ :sup:`-` ions from the linac, which lose their electrons in a carbon foil of 400 µg/cm\ :sup:`2`.
Eight kickers move the closed orbit away from the foil during the injection.
The beam is painted to a larger emittance, and the stored protons hit the foil less often.
See :ref:`usage-python-injection` for the injection and :py:class:`impactx.elements.Foil` for the scattering in the foil.

This example has 200 turns with injection, compared to about 1000 turns in the accelerator.

In this test, the actions of the painted beam must be uniformly distributed up to the action that corresponds to the distance of the closed orbit from the injection point, as expected for a bump that changes with the square root of the time.
The emittances and the number of foil hits per proton must agree with an independent calculation with the one-turn map, and 0.8% of the ions are not stripped.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_injection.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_injection.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_injection.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_injection.py``

   .. literalinclude:: analysis_sns_injection.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_injection.py``.


.. _examples-sns-ring-collimation:

SNS Accumulator Ring: Two-Stage Collimation
===========================================

Protons in the halo of the beam are removed with two stages of collimation in a straight section of the ring: a scraper of 5 mm tantalum scatters protons with a large amplitude, and three copper collimators with a length of 1.5 m each, which have a larger opening, absorb most of them.
See :py:class:`impactx.elements.Collimator` and the :ref:`theory of protons in material <theory-protons-in-material>`.

The positions and openings of the collimators are chosen for this example and are not the ones of the accelerator.

In this test, no protons of the beam core are lost, less than 1% of the halo remains after 100 turns, and the fraction of the losses in the collimation section must agree with a reference simulation with more particles.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_collimation.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_collimation.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_collimation.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_collimation.py``

   .. literalinclude:: analysis_sns_collimation.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_collimation.py``.


.. _examples-sns-ring-rf:

SNS Accumulator Ring: Dual-Harmonic RF and Longitudinal Impedance
=================================================================

The accumulator ring is filled over 1000 turns with :math:`1.4 \times 10^{14}` protons at a kinetic energy of 1 GeV.
RF cavities at the first and second harmonic of the revolution frequency keep the gap in the beam free of particles for the rise time of the extraction kickers of 250 ns.
The voltage of both harmonics is ramped to its nominal value of 40 kV and 20 kV in the first half of the injection.
See :py:class:`impactx.programs.RFProgram` for the RF program.

The beam changes its energy in the longitudinal space charge and in a broadband resonator, which is similar to the impedance of the extraction kickers, see :py:class:`impactx.elements.LongitudinalImpedance`.
The ring between the cavities is replaced by its linear map.

In this test, the gap must be free of particles at the end of the injection.
The rms length, the energy spread and the peak current must agree with an independent tracking code in the analysis script, which calculates the wakefields of the resonator in the time domain.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_rf.py``.

.. literalinclude:: run_sns_rf.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_rf.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_rf.py``

   .. literalinclude:: analysis_sns_rf.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_rf.py``.


.. _examples-sns-ring-instability:

SNS Accumulator Ring: Instability From the Extraction Kickers
=============================================================

The transverse impedance of the extraction kickers can drive a vertical instability of a coasting beam.
This example has the parameters of an experiment with :math:`7.7 \times 10^{13}` protons at 860 MeV, with a chromaticity of zero and without RF, in which the harmonic :math:`n = 12` with a frequency of 6 MHz was unstable:

* J. A. Holmes, S. Cousineau, V. Danilov, and Z. Liu, *ORBIT Benchmark of Extraction Kicker Instability Observed in SNS*, PAC09, `FR5PFP041 <https://accelconf.web.cern.ch/pac2009/papers/fr5pfp041.pdf>`__ (2009)

The real part of the impedance is the one that was derived from this experiment, 25 kΩ/m.
The imaginary part is an assumption of this example.
See :py:class:`impactx.elements.TransverseImpedance` and the :ref:`theory of ring impedances <theory-ring-impedances>`.

A beam without energy spread is unstable.
A beam with an energy spread of 0.5 MeV (rms) is stable, because particles with a different revolution period lose their common phase (Landau damping).
The beam in the experiment was unstable with this energy spread.
This example does not include space charge, which removes the Landau damping, see :ref:`examples-sns-ring-instability-space-charge`.

In this test, the growth time of the beam without energy spread must agree with the published value of 640 turns for a beta function of 12.9 m.
For both beams, the amplitude in every turn must agree with the solution of the linearized Vlasov equation.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_instability.py``.

.. literalinclude:: run_sns_instability.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_instability.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_instability.py``

   .. literalinclude:: analysis_sns_instability.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_instability.py``.


.. _examples-sns-ring-instability-space-charge:

SNS Accumulator Ring: Instability With Space Charge
===================================================

This example adds direct space charge to the :ref:`instability from the extraction kickers <examples-sns-ring-instability>`.
All parameters are the same, with an energy spread of 0.5 MeV (rms) as in the experiment.

Without space charge, the energy spread stabilizes the beam.
The space charge force acts from the local center of the beam and moves together with an oscillation of the beam.
It shifts the tunes of the particles by -0.037, but not the frequency of the oscillation.
This shift is much larger than the spread from the energy of the particles, so there are no particles with the frequency of the oscillation, which could damp it.
The beam is thus unstable, as in the experiment, and the instability grows nearly as fast as without energy spread.
References for this effect:

* J. A. Holmes, V. Danilov, and L. Jain, *Transverse Stability Studies of the SNS Ring*, Proc. Particle Accelerator Conference (PAC05), Knoxville, TPAT032 (2005)
* J. A. Holmes, S. Cousineau, V. Danilov, and Z. Liu, *ORBIT Benchmark of Extraction Kicker Instability Observed in SNS*, PAC09, `FR5PFP041 <https://accelconf.web.cern.ch/pac2009/papers/fr5pfp041.pdf>`__ (2009)

The oscillation has 5.8 periods along the beam, so the space charge model must resolve the local center of the beam: this example uses the ``"Sliced2D"`` model of :py:attr:`impactx.ImpactX.space_charge` with 30 slices per period.
The ``"2p5D"`` model uses the average transverse distribution of the whole beam, and gives a wrong growth rate.

The beam has a K-V distribution with an edge emittance of 100 mm mrad in both planes, which is an assumption of this example.
In a K-V distribution, the space charge force is linear, and the linearized Vlasov equation has a simple solution.

In this test, the amplitude in every turn must agree with this solution, with and without space charge.
The growth time with space charge, about 670 turns, must agree within 10% with the 640 turns that are expected for a beam without energy spread.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_instability_space_charge.py``.

.. literalinclude:: run_sns_instability_space_charge.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_instability_space_charge.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_instability_space_charge.py``

   .. literalinclude:: analysis_sns_instability_space_charge.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_instability_space_charge.py``.


.. _examples-sns-ring-beam-pipe:

SNS Accumulator Ring: Image Charges on the Beam Pipe
====================================================

A beam that is not in the center of the beam pipe attracts more charges of the opposite sign on the wall that is closer.
These image charges pull the whole beam towards this wall and change the coherent tunes, i.e., the tunes for oscillations of the center of the beam.
The space charge force within the beam changes the tunes of the particles, but does not act on the center of the beam.

A K-V beam with :math:`10^{14}` protons and an offset of 5 mm from the closed orbit is tracked for one turn in the lattice of the SNS ring, with 2.5D space charge in a round beam pipe.
See :py:attr:`impactx.ImpactX.space_charge_pipe_shape` for the walls.
As in the other examples for this ring, the pipe has a radius of 10 cm everywhere.

In this test, the center of the beam after one turn must agree with the linear map of the ring that includes the force of the image charges.
The walls shift the coherent tunes of this map by -0.011 in x and by -0.009 in y.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_beam_pipe.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_beam_pipe.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_beam_pipe.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_beam_pipe.py``

   .. literalinclude:: analysis_sns_beam_pipe.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_beam_pipe.py``.


.. _examples-sns-ring-chicane:

SNS Accumulator Ring: 3D Field of the Injection Chicane
=======================================================

Four dipole magnets move the closed orbit of the ring by 10 cm towards the injected beam.
The magnets are short and close to each other, so that their fringe fields overlap.
In this example, the four magnets and the drifts between them are replaced by one 3D map of the magnetic field, see :py:class:`impactx.elements.FieldMap3D`.
The reference particle follows its orbit in the field.

The field is an analytical model that fulfills Maxwell's equations.
The shape of its edges and the width of the poles, 60 cm, are chosen for this example and are not the ones of the accelerator.
For measured fields or fields from a field solver, see :ref:`usage-python-field-maps`.

In this test, the height of the orbit bump must agree with the one in magnets with hard edges, and the bump must be closed.
The orbit in the bump is closer to one side of the poles, where the field is lower.
This is a quadrupole error, which magnets with hard edges do not have.
The changes of the linear map and of the tunes of the ring must agree with this error to first order.
A matched beam is tracked for 50 turns, and its emittances must be conserved.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_chicane.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_chicane.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_chicane.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_chicane.py``

   .. literalinclude:: analysis_sns_chicane.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_chicane.py``.


.. _examples-sns-ring-detuning:

SNS Accumulator Ring: Detuning Impedance
========================================

The extraction kickers of the SNS ring are not round.
Besides the wakefields of an oscillating beam, see :ref:`examples-sns-ring-instability`, they have a detuning (quadrupolar) impedance: the current of the beam acts like a quadrupole, with the opposite sign in x and y.
See :py:class:`impactx.elements.DetuningImpedance` and the :ref:`theory of ring impedances <theory-ring-impedances>`.

In this example, a bunch of :math:`1.5 \times 10^{14}` protons with an energy of 1 GeV and a parabolic line density passes the kickers in 128 turns.
The impedance is a broadband resonator with a low-frequency limit of 40 kΩ/m for vertical oscillations, and the detuning impedance is half of it, as for two parallel plates.
These are assumptions of this example, not measurements.
The tune shift follows the current along the bunch: particles in its center have a different tune than the ones at its ends.
There is no space charge, which has a larger tune shift in this ring.

In this test, the tune shift of the particles in both planes and along the bunch must agree with the sum over the wakefields of all protons in front of them and in all previous turns.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_detuning.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_detuning.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_detuning.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_detuning.py``

   .. literalinclude:: analysis_sns_detuning.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_detuning.py``.


.. _examples-sns-ring-beam-loading:

SNS Accumulator Ring: Beam Loading of the RF Cavities
=====================================================

The bunch in the ring induces a voltage in the RF cavities, which rings for several turns.
If the bunch oscillates in its RF bucket, the voltage arrives with a delay and lets the oscillation grow or decay (Robinson instability).
See :py:class:`impactx.elements.LongitudinalResonator` and the :ref:`theory of ring impedances <theory-ring-impedances>`.

The three cavities for the first harmonic have two gaps each, with a shunt impedance of 2 kΩ and :math:`R/Q = 50` Ω per gap, see the first reference.
Their quality factor is 40, and the voltage decays within 13 turns, which is short compared to a synchrotron period of about 1100 turns.
The generator supplies a voltage of 40 kV for the bunch and compensates the voltage that a bunch without an oscillation induces.
This is a simplified model for the feedforward system of the accelerator, which also has feedback loops and the additional load of the power amplifiers.

In this example, a bunch with :math:`10^{13}` protons, an energy of 1 GeV, and an rms length of 30 ns starts with an offset of 6 ns, and passes the cavities in 5000 turns.
This is a short bunch with less charge and more turns than in the operation of the ring, to see the slow growth of the oscillation without the damping by the spread of the synchrotron tunes.
There is no space charge, and the ring is a linear map without the transverse motion.
The oscillation grows for cavities that are tuned below the RF frequency, and decays for cavities that are tuned above it, because the energy is below the transition energy of the ring.
The same impedance in :py:class:`impactx.elements.LongitudinalImpedance`, which assumes the same current in all previous turns, does not change the amplitude.

In this test, the center of the bunch in every turn and the voltage of the cavities must agree with an independent tracking, which sums the wakefields of all particles without a grid.
The growth rates must agree with the theory for the synchrotron sidebands.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_beam_loading.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_beam_loading.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_beam_loading.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_beam_loading.py``

   .. literalinclude:: analysis_sns_beam_loading.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_beam_loading.py``.


References:

* M. Blaskiewicz et al., *Ring RF and Longitudinal Dynamics in the SNS*, Proc. EPAC 2000, `TUP3B03 <https://accelconf.web.cern.ch/e00/PAPERS/TUP3B03.pdf>`__
* M. Blaskiewicz et al., *RF System for the SNS Accumulator Ring*, Proc. PAC 2001, `ROAA007 <https://jacow.org/p01/papers/ROAA007.pdf>`__


.. _examples-sns-ring-dipole-mode:

SNS Accumulator Ring: Dipole Mode of the RF Cavities
====================================================

The RF cavities for the first harmonic have a horizontal dipole mode with a high quality factor.
Its impedance was measured on a prototype with and without rods that damp the mode, see the reference.
The values in this example are read from a figure of this publication:

* without rods: 6 kΩ/m at 17.65 MHz with a quality factor of 150
* with rods: 3.2 kΩ/m at 17.82 MHz with a quality factor of 70

The mode can drive a horizontal instability of the beam, and its voltage lasts for several turns.
See :py:class:`impactx.elements.TransverseResonator` and the :ref:`theory of ring impedances <theory-ring-impedances>`.

In this example, a coasting beam with :math:`1.5 \times 10^{14}` protons at 1 GeV oscillates with 23 waves around the ring, as seen at a fixed time, and passes the cavities in 800 turns.
The cavities see this oscillation with the frequency :math:`(23 - Q_x) f_0`, which depends on the horizontal tune :math:`Q_x`.
The mode is narrow compared to the revolution frequency :math:`f_0`, so the growth of the oscillation depends on the tune:
for the tune of the lattice, 6.18, the oscillation is close to the resonance of the cavities with rods, and grows faster than without rods.
For a tune of 6.315, it is at the resonance of the cavities without rods, and the rods slow down the growth by a factor of five.

The model is simplified: the ring is a linear map, and all particles have the same energy.
A spread of the energy damps the oscillation, and space charge can remove this damping, see :ref:`examples-sns-ring-instability-space-charge`.
Smaller modes at other frequencies are not included.

In this test, the amplitude of the oscillation in every turn and the voltage of the cavities must agree with an independent tracking, which sums the wakefields of all particles without a grid.
The growth rates must agree with the impedance at the frequency of the oscillation.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_dipole_mode.py``.

.. literalinclude:: run_sns_dipole_mode.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_dipole_mode.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_dipole_mode.py``

   .. literalinclude:: analysis_sns_dipole_mode.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_dipole_mode.py``.


Reference:

* H. Hahn, M. Blaskiewicz, D. Davino, *Coupling Impedance Measurements of the SNS RF Cavity and Extraction Kicker Magnet*, Proc. PAC 2003, p. 3035, `RPPB010 <https://proceedings.jacow.org/p03/PAPERS/RPPB010.PDF>`__


.. _examples-sns-ring-electron-cloud:

SNS Accumulator Ring: Electron Cloud
====================================

Electrons in the beam pipe oscillate in the field of the bunch and can drive a transverse instability.
See :py:class:`impactx.elements.ElectronCloud` and the :ref:`theory of electron clouds <theory-electron-cloud>`.

This example follows simulations with the code ORBIT for :math:`1.5 \times 10^{14}` protons at 1 GeV in a beam pipe with a radius of 11 cm:

* A. Shishlo, S. Cousineau, V. Danilov, S. Henderson, J. Holmes, M. Plum, *Electron Cloud Self-Consistent Simulations for the SNS Ring*, Proc. EPAC 2006, p. 2832, `THPCH025 <https://proceedings.jacow.org/e06/PAPERS/THPCH025.PDF>`__

One cloud with a uniform density and a line charge density of 5 nC/m acts for the whole ring.
The publication cites this value from an earlier prediction, in which the design voltage of the RF cavities stabilizes a bunch with :math:`2 \times 10^{14}` protons.
The electrons are new in every turn, and their density does not depend on the losses of the beam.
In the publication, the electron density is the result of a simulation of the build-up of the cloud.

The model has further assumptions, which are not from the publication:
the bunch has a parabolic line density with a full length of 700 ns, and a uniform density in a circle with a radius of 3 cm.
The ring is a linear map with the tunes and the slip factor of the lattice, and with its average beta functions.
Space charge, chromaticity, and the RF cavities are not included.

The energy spread of the bunch damps the oscillation:

* Without an energy spread, the bunch is unstable.
  It oscillates at about 125 MHz, close to the frequency of the electrons in the center of the bunch, and the amplitude grows by more than a factor of 10 in 20 turns.
  The publication shows the growth at 116 to 120 MHz for this case.
* With an rms energy spread of 2.1 MeV, for 30% of the nominal RF voltage, the amplitude grows more slowly.
  In the publication, this spread suppresses the instability.
* With an rms energy spread of 3.8 MeV, the amplitude does not grow.
  This is the spread for the nominal RF voltage, if it is proportional to the square root of the voltage.

The threshold depends on the density of the electrons, which is not well known, and on the assumptions above.
To find the threshold for an energy spread, change ``electron_line_charge``.
Close to the threshold, the growth is slow and needs more turns and macro-particles.
For a spread of 2.1 MeV, the threshold is between 1 and 2 nC/m in 40 turns with 400000 beam particles and 40000 electrons.
With these numbers of particles, a bunch with a spread of 3.8 MeV is also stable for 60 turns at 5 nC/m.

In this test, the growth factors and the frequency of the oscillation must be in the ranges of this description.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_electron_cloud.py``.

.. literalinclude:: run_sns_electron_cloud.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_electron_cloud.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_electron_cloud.py``

   .. literalinclude:: analysis_sns_electron_cloud.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_electron_cloud.py``.


.. _examples-sns-ring-electron-cloud-build-up:

SNS Accumulator Ring: Build-Up of an Electron Cloud
===================================================

Protons that hit the beam pipe create electrons.
At the end of a long bunch, electrons cross the beam pipe, gain energy in the decreasing potential of the bunch, and create secondary electrons at the wall.
A few of them survive until the next passage of the bunch.
See :py:class:`impactx.elements.ElectronCloud` and the :ref:`theory of electron clouds <theory-electron-cloud>`.

This example has the parameters of simulations for the ring of the Spallation Neutron Source with a coating of titanium nitride:

* M. T. F. Pivi and M. A. Furman, *Electron cloud development in the Proton Storage Ring and in the Spallation Neutron Source*, Phys. Rev. ST Accel. Beams **6**, 034201 (2003), `DOI:10.1103/PhysRevSTAB.6.034201 <https://doi.org/10.1103/PhysRevSTAB.6.034201>`__

The bunch has a parabolic line density, which is an assumption of this example, and does not change.
Each case has three turns:

* In a section without a magnetic field and with a maximum secondary yield of 2, there are about 140 nC/m of electrons at the end of the bunch, and 12 nC/m of them are in the beam.
  The number is the same in the next turns.
  The publication has about 100 nC/m and more than 10 nC/m.
* With a maximum yield of 1.5, there are less than 5 nC/m.
* A solenoid field of 3 mT keeps the electrons at the wall, and there is no multiplication.
  Earlier simulations for this ring also found that a weak solenoid suppresses the multiplication: L. F. Wang, D. Raparia, J. Wei, S. Y. Zhang, *Mechanism of electron cloud clearing in the accumulator ring of the Spallation Neutron Source*, Phys. Rev. ST Accel. Beams **7**, 034401 (2004), `DOI:10.1103/PhysRevSTAB.7.034401 <https://doi.org/10.1103/PhysRevSTAB.7.034401>`__
* In a dipole field of 0.76 T, the electrons move only along the field lines, and there are about 35 nC/m.

The result without a magnetic field depends on the time steps.
An independent program, which calculates the radial field from the sorted electrons without a mesh, has 141 nC/m for the 4000 steps per turn of this example, and 107 nC/m for 20000 steps.

In this test, the numbers of electrons must be close to the independent program, and the other cases must have less electrons.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_electron_cloud_build_up.py``.

.. literalinclude:: run_sns_electron_cloud_build_up.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_ring/run_sns_electron_cloud_build_up.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_electron_cloud_build_up.py``

   .. literalinclude:: analysis_sns_electron_cloud_build_up.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_ring/analysis_sns_electron_cloud_build_up.py``.
