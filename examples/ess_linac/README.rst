.. _examples-ess-linac:

ESS Linac: Medium Energy Beam Transport and Drift Tube Linac
============================================================

The normal-conducting part of the linac of the European Spallation Source (ESS) in Lund, behind the RFQ: the medium energy beam transport (MEBT) with three bunchers, and four tanks of the drift tube linac (DTL) with permanent magnet quadrupoles.
A proton beam with a current of 62.5 mA is accelerated from 3.62 MeV to 73.8 MeV.

The lattice file ``ess_mebt_dtl.xml`` is the one that is distributed with `PyORBIT3 <https://github.com/PyORBIT-Collaboration/PyORBIT3>`__, without unused attributes.
It has a constant effective voltage for every gap.
Space charge is modeled in 3D with integrated Green functions.
Apertures are not used, as in the reference.

In this test, the energy and the rms sizes along the linac must agree with the results of PyORBIT3.

Run
---

This example can be run as a **Python** script: ``python3 run_ess_linac.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_ess_linac.py
   :language: python3
   :caption: You can copy this file from ``examples/ess_linac/run_ess_linac.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_ess_linac.py``

   .. literalinclude:: analysis_ess_linac.py
      :language: python3
      :caption: You can copy this file from ``examples/ess_linac/analysis_ess_linac.py``.


.. _examples-ess-mebt-fields:

ESS Medium Energy Beam Transport with Overlapping Fields
========================================================

In a compact beam transport, the fringe fields of the quadrupoles overlap with each other and with the fields of the bunchers.
In this example, the gradients of the quadrupoles have Enge fall-offs, and the field of the bunchers is read from a file.
Particles are tracked through the sum of the fields, with :py:class:`impactx.elements.OnAxisFieldMap` elements.

In this test, the rms sizes must agree with the results of PyORBIT3 for the same fields.

Run
---

This example can be run as a **Python** script: ``python3 run_ess_mebt_fields.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_ess_mebt_fields.py
   :language: python3
   :caption: You can copy this file from ``examples/ess_linac/run_ess_mebt_fields.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_ess_mebt_fields.py``

   .. literalinclude:: analysis_ess_mebt_fields.py
      :language: python3
      :caption: You can copy this file from ``examples/ess_linac/analysis_ess_mebt_fields.py``.


.. _examples-ess-spoke:

ESS Spoke Linac: 3D Fields of Superconducting Cavities
======================================================

Behind the drift tube linac, the beam is accelerated in superconducting double-spoke cavities with a frequency of 352.21 MHz.
Their fields have no rotational symmetry: the focusing of the RF field is different in x and y.
A profile of the field on the axis is thus not enough, and particles are tracked through the fields on a 3D grid with :py:class:`impactx.elements.FieldMap3D` elements.

This example has two cryomodules with two cavities each, quadrupole doublets in between, and a proton beam with a current of 62.5 mA and an energy of 89.8 MeV, with 3D space charge.
The fields of the cavities are an analytical model that fulfills Maxwell's equations.
The fields, lengths and strengths of the elements are chosen for this example and are not the ones of the accelerator.
For fields from a field solver, see :ref:`usage-python-field-maps`.

In this test, the energy gain and the linear map of every cavity must agree with a numerical integration of the equations of motion in the analytical field.
No particles are lost, and the growth of the emittances from space charge is small.

Run
---

This example can be run as a **Python** script: ``python3 run_ess_spoke.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_ess_spoke.py
   :language: python3
   :caption: You can copy this file from ``examples/ess_linac/run_ess_spoke.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_ess_spoke.py``

   .. literalinclude:: analysis_ess_spoke.py
      :language: python3
      :caption: You can copy this file from ``examples/ess_linac/analysis_ess_spoke.py``.
