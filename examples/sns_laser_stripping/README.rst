.. _examples-sns-laser-stripping:

SNS: Laser-Assisted Charge Exchange
===================================

Stripping foils limit the beam power of accumulator rings.
At the Spallation Neutron Source (SNS) at Oak Ridge National Laboratory, H\ :sup:`-` ions were stripped to protons without a foil:

1. a magnet removes the first electron,
2. pulses of a UV laser excite the hydrogen atoms from the ground state to the third level,
3. a second magnet removes the excited electron.

This example is based on the parameters of the experiment, S. Cousineau et al., `Phys. Rev. Accel. Beams 20, 120402 (2017) <https://doi.org/10.1103/PhysRevAccelBeams.20.120402>`__: ions with a kinetic energy of 982 MeV, a laser with a wavelength of 355 nm that crosses the beam at an angle of 37.5 degrees, and permanent magnets with 1.5 T.
The publication does not contain a field map, the emittances, the energy spread, and the direction in which the magnets deflect the beam.
These are assumptions in this example, and the momentum spread is chosen such that the efficiency without tailored dispersion is similar to the publication: magnets with soft edges that deflect the beam in the vertical direction, normalized emittances of 0.3 µm, and a relative momentum spread of :math:`2 \times 10^{-4}`.
The efficiency depends on them: magnets that deflect the beam in the plane of the laser change the Doppler shift, and without tailored dispersion a momentum spread of :math:`3 \times 10^{-4}` reduces the efficiency at 1 MW from 71 % to 60 %.
See :ref:`theory-laser-stripping` for the models.

The Doppler shift of the laser depends on the energy and on the angle of the ions.
Both effects cancel for a beam with the derivative of the dispersion :math:`D' = -(\beta + \cos\alpha)/\sin\alpha` at the laser.
The example calculates the efficiency for four values of the laser power with and without this dispersion, and for a range of angles of the laser.

In this test, the angle of the laser for the resonance must agree with the experiment, the efficiency for a peak power of 1 MW and 2 MW must agree with the simulations in the publication within 10 percentage points, and all efficiencies must agree with results for more particles.
The experiment reached :math:`(95 \pm 10)\,\%` with 1 MW.
At lower power, the difference to the simulations in the publication is larger: for 0.3 MW, they predict about 65 %, and this example 50 %.

Run
---

This example can be run as a **Python** script: ``python3 run_sns_laser_stripping.py``.
For `MPI-parallel <https://www.mpi-forum.org>`__ runs, prefix this line with ``mpiexec -n 4 ...`` or ``srun -n 4 ...``, depending on the system.

.. literalinclude:: run_sns_laser_stripping.py
   :language: python3
   :caption: You can copy this file from ``examples/sns_laser_stripping/run_sns_laser_stripping.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_sns_laser_stripping.py``

   .. literalinclude:: analysis_sns_laser_stripping.py
      :language: python3
      :caption: You can copy this file from ``examples/sns_laser_stripping/analysis_sns_laser_stripping.py``.
