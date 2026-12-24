.. _theory-ring-impedances:

Impedances of Rings
===================

The elements :py:class:`impactx.elements.LongitudinalImpedance` and :py:class:`impactx.elements.TransverseImpedance` apply the wakefields of a whole ring at one position, once per turn.
In contrast to the wakefields for bends, which act within one passage of the beam, the wakefields of a ring can last for many turns.
Both elements use the revolution period :math:`T_0 = C / (\beta c)` of the reference particle for a ring with the circumference :math:`C`, and :math:`\omega_0 = 2 \pi / T_0`.
The line density is periodic with :math:`T_0`: the beam can fill the whole ring, and particles that are more than half a period behind or ahead of the reference particle act at the corresponding position in the ring.

**Sign convention.**
Fields are proportional to :math:`\exp(-i \omega t)`.
The impedance of an inductance :math:`L` is :math:`-i \omega L`, i.e., inductive impedances have a negative imaginary part and the impedance of space charge has a positive imaginary part.
Impedances for fields that are proportional to :math:`\exp(+j \omega t)` are the complex conjugate.
Impedances are given for frequencies :math:`\omega \geq 0`; those for negative frequencies follow from :math:`Z_\parallel(-\omega) = Z_\parallel^*(\omega)` and :math:`Z_\perp(-\omega) = -Z_\perp^*(\omega)`.


Longitudinal Impedance
----------------------

The current :math:`I(t) = \sum_n I_n \exp(-i n \omega_0 t)` was the same in all previous turns, and changes the energy of a particle by the charge times the voltage

.. math::

   V(t) = -2 \, \mathrm{Re} \sum_{n=1}^{M} \left[ Z_\parallel(n \omega_0) + i n \frac{Z_0 \, g}{2 \beta \gamma^2} \right] I_n \exp(-i n \omega_0 t),

where the second term is the space charge of a beam in a pipe for wavelengths that are long compared to the radius of the pipe in the frame of the beam.
A uniform round beam with the radius :math:`a` in a round pipe with the radius :math:`b` has the geometry factor :math:`g = 1 + 2 \ln(b/a)` on its axis.
The average current (:math:`n = 0`) does not change the energy.

The current is the one in this turn: the wakefields of a synchrotron oscillation, i.e., the sidebands of the revolution harmonics, are not included.
This is valid if the impedance does not change within the synchrotron frequency around the harmonics.


Transverse Impedance
--------------------

The deflecting voltage in one plane is

.. math::

   V_\perp(\omega) = \int (\mathbf{E} + \mathbf{v} \times \mathbf{B})_\perp \, ds = i \, Z_\perp(\omega) \, D(\omega),

where :math:`D` is the dipole moment of the current, i.e., the current times its position :math:`x`.
Some definitions of :math:`Z_\perp` include a factor of :math:`1/\beta` on the right-hand side of :math:`Z_\perp = V_\perp / (i D)`; multiply those impedances with :math:`\beta`.
The momentum of a particle with the charge :math:`q` changes by :math:`q V_\perp / (\beta c)`.

The dipole moment depends on the positions of the beam in all previous turns.
They follow from the betatron tune :math:`Q` and the Twiss parameters :math:`\alpha_x` and :math:`\beta_x` at the element: with the amplitude

.. math::

   a = x + i \left( \beta_x p_x + \alpha_x x \right),

a particle had the position :math:`\mathrm{Re} [a \exp(2 \pi i Q m)]` when it passed :math:`m` turns ago.
The dipole moment then has the frequencies :math:`(n + Q) \omega_0` for all integers :math:`n`, positive and negative.
A large tune spread, a fast change of the amplitude within a turn, and the average closed orbit, which does not oscillate, are not described by this approximation.
Quadrupolar (detuning) impedances are not included.

For a coasting beam with the average current :math:`I`, an oscillation with the frequency :math:`(n + Q) \omega_0` grows or decays exponentially with the rate per turn

.. math::

   \frac{1}{\tau} = -\frac{q \beta_x I}{2 \beta^2 E} \, \mathrm{Re} \, Z_\perp((n + Q) \omega_0),

where :math:`E` is the total energy.
The oscillations with :math:`n + Q < 0` (slow waves) are unstable, because a passive impedance has a negative real part at negative frequencies.
A spread of the tunes or of the revolution frequencies can stabilize them (Landau damping).
Direct space charge shifts the tunes of the particles, but not the frequency of the oscillation, and can thus remove this damping.
This needs a space charge model that follows the local center of the beam, see the ``"Sliced2D"`` model of :py:attr:`impactx.ImpactX.space_charge` and the :ref:`example for the SNS ring <examples-sns-ring-instability-space-charge>`.
The image charges on the walls of the beam pipe shift the frequency of the oscillation.
They are either part of :math:`\mathrm{Im} \, Z_\perp`, or of the space charge model with :py:attr:`impactx.ImpactX.space_charge_pipe_shape`: do not include them in both.


Numerics
--------

Particles are deposited with linear weights on a grid over one revolution period, which has eight points per wavelength of the highest harmonic :math:`M`.
The voltage is interpolated in the same way, and both filter functions are compensated in the sum over the harmonics.
Choose :math:`M` such that the bunch or the unstable oscillation is resolved, and not larger than needed: noise of the particles is also amplified by the impedance.


References:

* A. W. Chao, *Physics of Collective Beam Instabilities in High Energy Accelerators*, Wiley (1993)
* K. Y. Ng, *Physics of Intensity Dependent Beam Instabilities*, World Scientific (2006), `DOI:10.1142/5835 <https://doi.org/10.1142/5835>`__
