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
