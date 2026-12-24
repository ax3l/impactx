.. _theory-field-maps:

3D Field Maps
=============

The element :py:class:`impactx.elements.FieldMap3D` tracks particles through fields that are given by samples on a uniform 3D grid.
This section describes how the fields are interpolated and integrated, such that the map is symplectic for any samples.

Equations of Motion
-------------------

With the coordinates of :ref:`theory-coordinates-and-units` relative to a particle on the axis of the map, and the vector potential :math:`\mathbf{a} = q \mathbf{A} / p_0` and scalar potential :math:`\varphi = q \Phi / (p_0 c)`, the exact Hamiltonian is

.. math::

   H = - \sqrt{ \left( \frac{1}{\beta_0} - p_t - \varphi \right)^2 - \frac{1}{\beta_0^2 \gamma_0^2} - (p_x - a_x)^2 - (p_y - a_y)^2 } - \frac{p_t}{\beta_0} - a_z .

:math:`H` is not a sum of functions of only the momenta and only the positions.
It is integrated in steps with the generalized Störmer-Verlet scheme, Eq. (VI.3.4) in E. Hairer, C. Lubich, and G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer (2006), `DOI:10.1007/3-540-30666-8 <https://doi.org/10.1007/3-540-30666-8>`__.
It is symplectic, symmetric in time, and of second order in the step size.
Its implicit equations are solved to rounding errors with Newton's method.
With ``int_order=4``, five of these steps with different lengths form one step of fourth order (Suzuki's composition).

The field between two planes of samples is evaluated at the ends of the integration steps.
The step size should therefore not be much larger than the distance of the samples in z.

Potentials
----------

The potentials are cubic B-splines in x, y and z, so that the forces have continuous derivatives.
The fields that act on the particles are derivatives of the potentials.
They thus fulfill :math:`\nabla \cdot \mathbf{B} = 0` and Faraday's law exactly, also if the samples do not.

**Static magnetic field.**
The vector potential in each plane of samples follows from integrals of the field from the axis along the grid lines:

.. math::

   A_x &= - \frac{1}{2} \int_0^y B_z(x,y') \, dy' , \qquad
   A_y = \frac{1}{2} \int_0^x B_z(x',y) \, dx' , \\
   A_z &= \frac{1}{2} \int_0^y \left[ B_x(x,y') + B_x(0,y') \right] dy' - \frac{1}{2} \int_0^x \left[ B_y(x',y) + B_y(x',0) \right] dx' .

Where :math:`B_z` vanishes, the canonical momenta are the kinetic momenta.

**RF field.**
For the fields :math:`\mathbf{E} \cos(\omega t + \phi)` and :math:`\mathbf{B} \sin(\omega t + \phi)`, the potentials are :math:`\mathbf{A} \sin(\omega t + \phi)` and :math:`\Phi \cos(\omega t + \phi)`.
:math:`\mathbf{A}` follows from :math:`\mathbf{B}` as above, with the additional part :math:`-E_z(0,0,z) / \omega` in :math:`A_z`, and

.. math::

   \Phi = - \frac{1}{2} \int_0^x \left[ E_x(x',y) + E_x(x',0) \right] dx' - \frac{1}{2} \int_0^y \left[ E_y(x,y') + E_y(0,y') \right] dy' .

If there are only samples of the electric field, :math:`\Phi = 0` and :math:`\mathbf{A} = - \mathbf{E} / \omega`.
The magnetic field is then a derivative of the samples, which divides their errors by the distance :math:`h` of the samples.
Relative to an error of the electric field, the error of :math:`c \mathbf{B}` is larger by :math:`c / (\omega h)`, the ratio of the reduced RF wavelength and :math:`h`.

**Static electric field.**
The scalar potential has the same transverse integrals, and the integral of the field on the axis from the entrance:

.. math::

   \Phi = - \int_0^z E_z(0,0,z') \, dz' - \frac{1}{2} \int_0^x \left[ E_x(x',y) + E_x(x',0) \right] dx' - \frac{1}{2} \int_0^y \left[ E_y(x,y') + E_y(0,y') \right] dy' .

The potentials do not depend on time.
The total energy of each particle, the sum of its kinetic energy and :math:`q \Phi`, is thus conserved to rounding errors, independent of the step size.

At the end of a slice, the energy of the reference particle is its kinetic energy.
Inside of the field, :math:`p_t` of a particle is the difference of its total energy to the one of a reference particle on the axis.

Accuracy
--------

The forces are first derivatives of the cubic splines, with an error of third order in the distance :math:`h` of the samples.
The gradients for the linear map are second derivatives, with an error of second order: relative to the gradient of a field with the length :math:`\sigma`, it is about :math:`(h / \sigma)^2 / 12`.

Spin
----

The spins precess in the fields at the position of the particle with the Thomas-BMT equation.
The fields are derivatives of the potentials, as for the orbits.

The spin is rotated in the planes between the integration steps of second order, by the precession over half of the step before and half of the step after the plane.
This is symmetric in time, and has the same order as the orbit, ``int_order``.
Every rotation is exact, which conserves the length of the spin.
