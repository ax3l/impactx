.. _examples-essnusb-barrier-rf:

ESSnuSB Accumulator Ring: Barrier RF
====================================

For the proposed ESS neutrino Super Beam (ESSnuSB), an accumulator ring with a circumference of 384 m compresses the long pulses of the European Spallation Source (ESS) linac.
The ring is filled over about 600 turns with :math:`2.2 \times 10^{14}` protons at a kinetic energy of 2.5 GeV.
The beam from the linac has a gap of 133 ns per turn, and at least 100 ns must be free of beam for the kickers at the extraction.

The gap closes during the accumulation because of the energy spread of the beam and the longitudinal space charge.
A barrier cavity applies a single sine pulse with 9 times the revolution frequency in the gap, and reflects the ends of the bunch without an effect on its center.
See :py:class:`impactx.elements.RFWaveform` for the cavity, :py:func:`impactx.programs.barrier_waveform` for its waveform, and :py:class:`impactx.elements.LongitudinalImpedance` for the longitudinal space charge.

The parameters are from the `ESSnuSB conceptual design report <https://arxiv.org/abs/2206.01208>`__, Table 4.2 and Section 4.3.
The ring is a linear map with the slip factor of the lattice.
The ratio of 2 for the radius of the pipe and of the beam, which determines the space charge, is an assumption of this example.

In this test, the Lorentz factor, revolution period and slip factor must agree with the design report.
As in the report, 10 kV preserve the gap for a beam with an energy spread of 0.6 MeV (rms), which is controlled with RF cavities in the transfer line from the linac.
A beam with 2.3 MeV needs a higher voltage: with 20 kV, less than 0.15% of the beam is in the gap.

Run
---

This example can be run as a **Python** script: ``python3 run_essnusb_barrier_rf.py``.

.. literalinclude:: run_essnusb_barrier_rf.py
   :language: python3
   :caption: You can copy this file from ``examples/essnusb_ring/run_essnusb_barrier_rf.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_essnusb_barrier_rf.py``

   .. literalinclude:: analysis_essnusb_barrier_rf.py
      :language: python3
      :caption: You can copy this file from ``examples/essnusb_ring/analysis_essnusb_barrier_rf.py``.


.. _examples-essnusb-space-charge:

ESSnuSB Accumulator Ring: Space Charge Tune Shifts
==================================================

The beam in the ESSnuSB accumulator ring is painted to a large and uniform cross section, which limits the change of the betatron tunes by space charge.
This example calculates the tune shift of the particles in the full beam of :math:`2.2 \times 10^{14}` protons at the end of the accumulation, with a gap of 100 ns for the extraction.
The beam oscillates around the closed orbit with an amplitude of 5 mm, to also calculate the shift of the coherent tune from the image charges on the walls of the beam pipe.

The parameters are from the `ESSnuSB conceptual design report <https://arxiv.org/abs/2206.01208>`__, Section 4.2, which also uses a slice-by-slice 2D space charge model with an aperture of 200 mm for the image charges.
See the ``"Sliced2D"`` model of :py:attr:`impactx.ImpactX.space_charge`, and :py:attr:`impactx.ImpactX.space_charge_pipe_shape` for the walls.
The ring is a channel with constant focusing and the tunes of the lattice.
All particles are within an emittance of 70 mm mrad, as in the report.
The K-V distribution of the beam, ends of the beam with a length of 100 ns, a round pipe, and the amplitude of the oscillation are assumptions of this example.

In this test, the tune shift must agree with the analytical value for the local line density, -0.020 in the center of the beam, and must be lower at the ends.
The coherent tune shift must agree with the one from the image charges in a round pipe, -0.0010.
As in the report, the tune spread must be less than 0.05.

Run
---

This example can be run as a **Python** script: ``python3 run_essnusb_space_charge.py``.

.. literalinclude:: run_essnusb_space_charge.py
   :language: python3
   :caption: You can copy this file from ``examples/essnusb_ring/run_essnusb_space_charge.py``.


Analyze
-------

We run the following script to analyze correctness:

.. dropdown:: Script ``analysis_essnusb_space_charge.py``

   .. literalinclude:: analysis_essnusb_space_charge.py
      :language: python3
      :caption: You can copy this file from ``examples/essnusb_ring/analysis_essnusb_space_charge.py``.
