/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_MATERIAL_MATERIAL_H
#define IMPACTX_PARTICLES_MATERIAL_MATERIAL_H

#include <AMReX_Array.H>
#include <AMReX_Enum.H>
#include <AMReX_REAL.H>


namespace impactx::particles::material
{
    /** Materials of foils, windows and collimators */
    AMREX_ENUM(Material,
        black,     //!< absorbs every particle that touches it
        carbon,    //!< graphite
        aluminum,
        iron,
        copper,
        tantalum,
        tungsten,
        platinum,
        lead
    );

    /** Number of energies in the tables of the nuclear cross sections */
    static constexpr int num_cross_section_energies = 59;

    /** Properties of a material
     *
     * Trivially copyable, so that a copy can be captured in a kernel.
     */
    struct MaterialProperties
    {
        using Table = amrex::GpuArray<amrex::ParticleReal, num_cross_section_energies>;

        amrex::ParticleReal Z = 0; //!< atomic number
        amrex::ParticleReal A = 0; //!< atomic mass in g/mol
        amrex::ParticleReal density = 0; //!< density in kg/m^3
        amrex::ParticleReal X0 = 0; //!< radiation length in kg/m^2
        amrex::ParticleReal I = 0; //!< mean excitation energy in eV

        // density effect on the energy loss in the parametrization of Sternheimer
        amrex::ParticleReal dens_a = 0;
        amrex::ParticleReal dens_k = 0;
        amrex::ParticleReal dens_x0 = 0;
        amrex::ParticleReal dens_x1 = 0;
        amrex::ParticleReal dens_C = 0;
        amrex::ParticleReal dens_delta0 = 0;

        // cross sections of protons with the nuclei
        Table energy = {}; //!< kinetic energy in MeV
        Table sigma_elastic = {}; //!< elastic cross section in barn
        Table sigma_inelastic = {}; //!< inelastic cross section in barn
    };

    /** Look up the properties of a material
     *
     * @param material the material, all properties are zero for Material::black
     * @return the properties of the material
     */
    MaterialProperties
    get_properties (Material material);

} // namespace impactx::particles::material

#endif // IMPACTX_PARTICLES_MATERIAL_MATERIAL_H
