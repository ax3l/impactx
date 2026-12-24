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
