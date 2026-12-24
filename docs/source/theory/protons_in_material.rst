.. _theory-protons-in-material:

Protons in Material
===================

The elements ``Foil`` and ``Collimator`` track protons and negative hydrogen ions through material, see :py:class:`impactx.elements.Foil` and :py:class:`impactx.elements.Collimator`.
A particle takes steps along straight lines.
The interactions of a step are sampled at a random position in the step, and the steps are shorter close to the surface of the material.
For every step, collisions with a small effect are summed up, and the few collisions with a large effect are sampled one by one.
The result does not depend on the step size and is valid for thin foils, in which a particle scatters only a few times, and for thick collimators.

The model includes:

* **energy loss** in collisions with electrons: Bethe equation with density effect.
  Collisions with a large energy transfer are sampled one by one, which results in the asymmetric distribution of the energy loss in thin material.
* **Coulomb scattering**: Rutherford cross section with the screening angle of Molière and a form factor of the nucleus.
  The Gaussian core and the tail of multiple scattering follow from the collisions.
* **elastic scattering with nuclei**: exponential distribution of the squared momentum transfer, with the recoil of the nucleus.
* **inelastic scattering with nuclei**: the particle is lost.

Particles are also lost if their kinetic energy falls below 1 MeV or if they turn around.
Lost particles are collected as in any other aperture.

The model does not include:

* secondary particles, e.g., from inelastic interactions with nuclei
* interference of Coulomb scattering and nuclear scattering
* shell corrections of the energy loss and nuclear resonances, which are important below some MeV
* the electrons of negative hydrogen ions: these particles scatter like protons.
  The fractions of the charge states behind a stripping foil are calculated in :py:func:`impactx.injection.stripping_fractions`.

The reference particle does not lose energy in the material.
The beam behind a thick window has a mean energy deviation, relative to the reference particle.

References:

* S. Navas et al. (Particle Data Group), *Review of Particle Physics*, Phys. Rev. D **110**, 030001 (2024), section *Passage of Particles Through Matter*, `DOI:10.1103/PhysRevD.110.030001 <https://doi.org/10.1103/PhysRevD.110.030001>`__
* G. R. Lynch and O. I. Dahl, *Approximations to multiple Coulomb scattering*, Nucl. Instrum. Methods Phys. Res. B **58**, 6 (1991), `DOI:10.1016/0168-583X(91)95671-Y <https://doi.org/10.1016/0168-583X(91)95671-Y>`__
