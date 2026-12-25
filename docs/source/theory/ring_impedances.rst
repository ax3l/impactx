.. _theory-ring-impedances:

Impedances of Rings
===================

The elements :py:class:`impactx.elements.LongitudinalImpedance`, :py:class:`impactx.elements.LongitudinalResonator`, :py:class:`impactx.elements.TransverseImpedance`, :py:class:`impactx.elements.TransverseResonator`, and :py:class:`impactx.elements.DetuningImpedance` apply the wakefields of a whole ring at one position, once per turn.
In contrast to the wakefields for bends, which act within one passage of the beam, the wakefields of a ring can last for many turns.
All of them use the revolution period :math:`T_0 = C / (\beta c)` of the reference particle for a ring with the circumference :math:`C`, and :math:`\omega_0 = 2 \pi / T_0`.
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
For the narrow resonances of RF cavities, use the element in the next section, and add both elements for the sum of their impedances.


Longitudinal Resonators
-----------------------

A resonator with the impedance

.. math::

   Z_\parallel(\omega) = \frac{R}{1 + i Q \left( \omega_r / \omega - \omega / \omega_r \right)}

rings for about :math:`Q / (\pi \omega_r / \omega_0)` turns after the passage of a bunch.
:py:class:`impactx.elements.LongitudinalResonator` remembers its voltage from turn to turn, and makes no assumption about the beam in the previous turns.
The voltage is the real part of a complex number :math:`\tilde{V}`, which oscillates and decays without a beam,

.. math::

   \tilde{V}(t) = \tilde{V}(0) \exp\left[ -(\alpha + i \bar\omega) t \right]
   \quad \text{with} \quad
   \alpha = \frac{\omega_r}{2 Q}, \quad
   \bar\omega = \sqrt{\omega_r^2 - \alpha^2},

and changes by :math:`-2 \alpha R \, (1 - i \alpha / \bar\omega) \, q` when a charge :math:`q` passes, which itself sees half of this change.
This is exact for a resonator.
It includes the filling of an empty cavity during the injection, changes of the current, different bunches in a ring, and the sidebands of synchrotron oscillations.

**Synchrotron sidebands.**
The center of a bunch oscillates with the frequency :math:`\Omega = Q_s \omega_0`, and the voltage of the previous turns arrives with a delay.
The amplitude of a short bunch in a linear RF bucket grows or decays exponentially with the rate per turn

.. math::

   \frac{1}{\tau} = \frac{q \, \eta \, C \, I}{4 \pi \beta^3 c \, E \, Q_s} \sum_{n = -\infty}^{\infty} (n \omega_0 + \Omega) \, \mathrm{Re} \, Z_\parallel(n \omega_0 + \Omega),

where :math:`I` is the average current, :math:`E` the total energy, and :math:`\eta = 1/\gamma_t^2 - 1/\gamma^2` the slip factor.
Each harmonic contributes the difference of the resistances of its two sidebands: the oscillation is stable below the transition energy (:math:`\eta < 0`) if the resonance is above the harmonic, and above the transition energy if it is below the harmonic (Robinson criterion).

The voltage of the beam does not include the one of the RF generator, see :py:class:`impactx.elements.ShortRF` and :py:class:`impactx.elements.RFWaveform`.
The sum of both acts on the beam.
A generator that is controlled by feedback loops can be modeled in a :py:attr:`hook <impactx.ImpactX.hook>`, which reads the voltage of the resonator.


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

The deflection is the same for all particles that pass at the same time.
In a vacuum chamber that is not round, it also depends on their own position, see `Detuning Impedance`_.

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


Transverse Resonators
---------------------

:py:class:`impactx.elements.TransverseResonator` is the transverse counterpart of the `Longitudinal Resonators`_, for the impedance

.. math::

   Z_\perp(\omega) = \frac{\omega_r}{\omega} \, \frac{R}{1 + i Q \left( \omega_r / \omega - \omega / \omega_r \right)}

with the shunt impedance :math:`R` in Ohm/m.
Its complex deflecting voltage oscillates and decays in the same way without a beam, and changes by

.. math::

   \Delta \tilde{V} = i \, \frac{\omega_r^2 R}{Q \, \bar\omega} \, q \, x

when a charge :math:`q` passes at the position :math:`x`.
The charge does not deflect itself.
The voltage follows from the positions of the beam in each turn: the element needs neither the tune nor the Twiss parameters, and includes changes of the amplitude, the average offset of the beam, and the sidebands of synchrotron oscillations (head-tail modes).

All particles should pass within half a revolution period before or behind the reference particle.
A bunch in an RF bucket fulfills this.
A beam that fills the ring does so only if all particles have the same revolution period: otherwise, particles drift away from the reference particle, and those that are more than half a period away act with their position in the next or previous turn.
Use :py:class:`impactx.elements.TransverseImpedance` for a beam that fills the ring and has a spread of its energy.


Detuning Impedance
------------------

In a vacuum chamber without rotational symmetry, a beam on the axis also deflects particles that are not on the axis, like a quadrupole.
The deflecting voltage in one plane is proportional to the position :math:`x` of the deflected particle and to the current of the beam,

.. math::

   V_\perp(x, t) = x \, \mathrm{Re} \left[ i \, Z_\mathrm{det}(0) \, I_0 + 2 i \sum_{n=1}^{M} Z_\mathrm{det}(n \omega_0) \, I_n \exp(-i n \omega_0 t) \right] .

:math:`Z_\mathrm{det}` is the detuning (or quadrupolar) impedance, with the same unit, sign convention, and symmetry in :math:`\omega` as the (dipolar) transverse impedance :math:`Z_\perp`.
The current is the one in this turn, as for the longitudinal impedance.
It does not depend on the positions of the beam, and :math:`Z_\mathrm{det}` is thus only needed at the harmonics of the revolution frequency.
Only :math:`\mathrm{Im} \, Z_\mathrm{det}` contributes at zero frequency.

The average current :math:`I_0` shifts the tune of every particle by

.. math::

   \Delta Q = \frac{q \beta_x I_0}{4 \pi \beta^2 E} \, \mathrm{Im} \, Z_\mathrm{det}(0) .

The remaining harmonics change this shift along the bunch, which is a source of a tune spread.
The frequency of a coherent oscillation in a coasting beam is shifted by the sum of :math:`\mathrm{Im} \, Z_\mathrm{det}(0)` and :math:`\mathrm{Im} \, Z_\perp((n + Q) \omega_0)`, but only :math:`\mathrm{Re} \, Z_\perp` lets it grow.

For a beam with :math:`\beta \approx 1`, the detuning impedances in x and y have the same absolute value and the opposite sign.
Two parallel resistive plates with the distance :math:`2 b` have the impedances of a round pipe with the radius :math:`b` times the factors

================ ===================== =====================
Plane            :math:`Z_\perp`       :math:`Z_\mathrm{det}`
================ ===================== =====================
parallel (x)     :math:`\pi^2 / 24`    :math:`-\pi^2 / 24`
normal (y)       :math:`\pi^2 / 12`    :math:`\pi^2 / 24`
================ ===================== =====================

see :py:func:`impactx.impedance.parallel_plates`.
The sum of both vanishes in x, because the plates do not change if the beam and the particle move together.

.. note::

   The value at zero frequency acts in every turn, and it is not the limit of the formula for a thick resistive wall, which diverges.
   Static magnetic fields penetrate the wall, and only its electric image charges and magnetic materials around it remain.
   Do not include the image charges both in :math:`Z_\mathrm{det}` and in the space charge model with :py:attr:`impactx.ImpactX.space_charge_pipe_shape`.


Numerics
--------

Particles are deposited with linear weights on a grid over one revolution period, which has eight points per wavelength of the highest harmonic :math:`M`.
The voltage is interpolated in the same way, and both filter functions are compensated in the sum over the harmonics.
Choose :math:`M` such that the bunch or the unstable oscillation is resolved, and not larger than needed: noise of the particles is also amplified by the impedance.

:py:class:`impactx.elements.LongitudinalResonator` and :py:class:`impactx.elements.TransverseResonator` use the same grid, from half a period before the reference particle to half a period behind it, and sum the wakefields in time from point to point.
Their effort is only proportional to :math:`M`.
The error of the linear interpolation is largest for a resonance close to the highest harmonic: choose :math:`M` a few times larger than :math:`\omega_r / \omega_0`.


References:

* A. W. Chao, *Physics of Collective Beam Instabilities in High Energy Accelerators*, Wiley (1993)
* K. Yokoya, *Resistive Wall Impedance of Beam Pipes of General Cross Section*, Part. Accel. 41, 221 (1993)
* K. W. Robinson, *Stability of Beam in Radiofrequency System*, Cambridge Electron Accelerator Report CEAL-1010 (1964)
* A. Burov and V. Danilov, *Suppression of Transverse Bunch Instabilities by Asymmetries in the Chamber Geometry*, Phys. Rev. Lett. 82, 2286 (1999), `DOI:10.1103/PhysRevLett.82.2286 <https://doi.org/10.1103/PhysRevLett.82.2286>`__
* A. Chao, S. Heifets, and B. Zotter, *Tune Shifts of Bunch Trains Due to Resistive Vacuum Chambers Without Circular Symmetry*, Phys. Rev. ST Accel. Beams 5, 111001 (2002), `DOI:10.1103/PhysRevSTAB.5.111001 <https://doi.org/10.1103/PhysRevSTAB.5.111001>`__
* K. Y. Ng, *Physics of Intensity Dependent Beam Instabilities*, World Scientific (2006), `DOI:10.1142/5835 <https://doi.org/10.1142/5835>`__
