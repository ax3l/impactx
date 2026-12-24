/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_MATERIAL_MATERIALPUSH_H
#define IMPACTX_PARTICLES_MATERIAL_MATERIALPUSH_H

#include "elements/mixin/alignment.H"
#include "Material.H"
#include "MaterialRegion.H"
#include "particles/ImpactXParticleContainer.H"

#include <AMReX_REAL.H>


namespace impactx::particles::material
{
    /** Push all particles through a slab that is partly filled with material
     *
     * Particles drift outside of the material. Protons scatter and lose energy in the
     * material, @see ProtonScattering, and all particles are lost in Material::black. The
     * reference particle is not changed and must be advanced before.
     *
     * @param[inout] pc the particle container
     * @param material the material
     * @param region the transverse region that is filled with the material
     * @param alignment alignment errors of the region
     * @param length length of the slab in m
     * @param density density of the material in kg/m^3
     * @param thin the slab does not change the position and time of the particles
     */
    void MaterialPush (
        ImpactXParticleContainer & pc,
        Material material,
        MaterialRegion const & region,
        elements::mixin::Alignment alignment,
        amrex::ParticleReal length,
        amrex::ParticleReal density,
        bool thin
    );

    /** Number of particles in the material
     *
     * @param pc the particle container
     * @param region the transverse region that is filled with the material
     * @param alignment alignment errors of the region
     * @return sum of the weights of the particles on this MPI rank
     */
    double
    WeightInMaterial (
        ImpactXParticleContainer const & pc,
        MaterialRegion const & region,
        elements::mixin::Alignment alignment
    );

} // namespace impactx::particles::material

#endif // IMPACTX_PARTICLES_MATERIAL_MATERIALPUSH_H
