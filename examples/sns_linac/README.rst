.. _examples-sns-linac:

SNS Linac: Medium Energy Beam Transport and Drift Tube Linac
============================================================

The front end of the linac of the Spallation Neutron Source (SNS) at Oak Ridge National Laboratory: the medium energy beam transport (MEBT) with four bunchers, and the first tank of the drift tube linac (DTL).
A beam of H\ :sup:`-` ions with a current of 38 mA is accelerated from 2.5 MeV to 7.5 MeV.

The lattice file ``sns_mebt_dtl1.xml`` is an excerpt of the one that is distributed with `PyORBIT3 <https://github.com/PyORBIT-Collaboration/PyORBIT3>`__, where the lattice of the entire linac is available.
:py:class:`impactx.linac.LinacLattice` reads such files and times the RF cavities to the reference particle.
The gaps of the cavities are :py:class:`impactx.elements.ShortRF` elements with transit time factors, and space charge is modeled with a uniformly charged ellipsoid, ``Ellipsoid3D``.

In this test, the energy and the rms sizes along the linac must agree with the results of PyORBIT3, no particles are lost, and the emittances grow only moderately.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_linac.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_linac.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_linac/run_sns_linac.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_linac.py``

   .. literalinclude:: analysis_sns_linac.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_linac/analysis_sns_linac.py``.


.. _examples-sns-virtual-accelerator:

Virtual Accelerator: Orbit Correction and Phase Scan in the SNS Linac
=====================================================================

This example operates the same part of the SNS linac like an accelerator, with settings and measurements only.
:py:class:`impactx.linac.LinacModel` updates magnets and RF cavities, tracks the beam from the last checkpoint in front of the first change, and provides the measurements of beam position monitors, wire scanners and current monitors.

* The orbit of a beam with an initial offset is corrected with the measured response to the corrector magnets.
* The voltage of a buncher is found from a scan of its phase, with the time of flight to a beam position monitor.

The class has the interface of the models of the virtual accelerator `virtaccl <https://github.com/PyORBIT-Collaboration/virtual-accelerator>`__, and can be used there to serve the simulated beam line with EPICS.

In this test, the orbit is corrected to less than 50 micron, and the voltage of the buncher must agree with its value in the lattice file.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_virtual_accelerator.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_virtual_accelerator.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_linac/run_sns_virtual_accelerator.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_virtual_accelerator.py``

   .. literalinclude:: analysis_sns_virtual_accelerator.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_linac/analysis_sns_virtual_accelerator.py``.


.. _examples-sns-vacuum-window:

SNS Linac: Vacuum Window
========================

A beam of H\ :sup:`-` ions with an energy of 39.8 MeV, as behind the third tank of the drift tube linac, passes a vacuum window of 5 mm carbon.
The ions lose half of their energy and scatter in the window, see :py:class:`impactx.elements.Collimator` and the :ref:`theory of protons in material <theory-protons-in-material>`.

In this test, the energy loss must agree with the Bethe equation, the distribution of the scattering angles must agree with the Molière theory and the nuclear elastic scattering for protons that slow down continuously, and the losses must agree with the inelastic nuclear cross section.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_vacuum_window.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_vacuum_window.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_linac/run_sns_vacuum_window.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_vacuum_window.py``

   .. literalinclude:: analysis_sns_vacuum_window.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_linac/analysis_sns_vacuum_window.py``.


.. _examples-sns-lebt:

Electrostatic Low Energy Beam Transport of the SNS Linac
========================================================

The low energy beam transport (LEBT) of the SNS focuses the H\ :sup:`-` ions from the ion source into the radio-frequency quadrupole (RFQ).
At an energy of 65 keV, this is done on a length of only 12 cm with two electrostatic lenses.
The second lens is split into four segments, which steer the beam.

The lenses are one :py:class:`impactx.elements.FieldMap3D` element with a static electric field.
Inside of the lenses, the ions are decelerated to less than 40% of their energy.
The potential, relative to the grounded electrodes at both ends, is an analytical model that fulfills Laplace's equation.
Its shape is chosen for this example and is not the one of the electrodes in the accelerator, and space charge is not included.

In this test, no ion changes its energy between the entrance and the exit, to rounding errors.
The orbits of single ions and the linear map of the lenses must agree with a numerical integration of the equations of motion in the analytical field.


Run
---

This example can be run as a **Python** script: ``python3 run_sns_lebt.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_lebt.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_linac/run_sns_lebt.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_lebt.py``

   .. literalinclude:: analysis_sns_lebt.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_linac/analysis_sns_lebt.py``.
