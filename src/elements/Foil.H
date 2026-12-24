/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_FOIL_H
#define IMPACTX_FOIL_H

#include "mixin/alignment.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/thin.H"
#include "particles/ImpactXParticleContainer.H"
#include "particles/material/Material.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <stdexcept>


namespace impactx::elements
{
    /** A thin foil, in which protons scatter and lose energy
     *
     * Host-only: it launches its own kernel with the scattering model, @see
     * particles::material::MaterialPush, and is never turned into a pusher.
     */
    struct FoilGPU
    : public mixin::LinearTransport<FoilGPU>,
      public mixin::Thin,
      public mixin::Alignment,
      public mixin::NoFinalize,
      public mixin::HostOnly
    {
        static constexpr auto type = "Foil";
        using PType = ImpactXParticleContainer::ParticleType;

        using Material = particles::material::Material;

        static constexpr Material DEFAULT_material = Material::carbon;
        static constexpr amrex::ParticleReal DEFAULT_half_size = 0;

        /** A thin foil, in which protons scatter and lose energy
         *
         * @param areal_density mass per area of the foil in kg/m^2
         * @param material the material
         * @param half_size_x horizontal half-size of the foil in m, zero for an unlimited foil
         * @param half_size_y vertical half-size of the foil in m, zero for an unlimited foil
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         */
        FoilGPU (
            amrex::ParticleReal areal_density,
            Material material = DEFAULT_material,
            amrex::ParticleReal half_size_x = DEFAULT_half_size,
            amrex::ParticleReal half_size_y = DEFAULT_half_size,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree
        )
        : Alignment(dx, dy, rotation_degree),
          m_material(material),
          m_half_size_x(half_size_x), m_half_size_y(half_size_y)
        {
            set_areal_density(areal_density);
        }

        /** Reverse the element (not supported: scattering is random) */
        void reverse ()
        {
            throw std::runtime_error("Foil: reverse() is not supported.");
        }

        /** Push all particles and count those that hit the foil
         *
         * @param[in,out] pc particle container to push
         * @param[in] step global step for diagnostics
         * @param[in] period for periodic lattices, this is the current period (turn or cycle)
         */
        void operator() (
            ImpactXParticleContainer & pc,
            int step,
            int period
        );

        /** This pushes the reference particle, which does not see the foil.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() ([[maybe_unused]] RefPart & AMREX_RESTRICT refpart) const
        {
            // nothing to do
        }

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map, which is the identity.
         *
         * The scattering is not part of the map.
         *
         * @param[in] refpart reference particle (unused)
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map ([[maybe_unused]] RefPart const & AMREX_RESTRICT refpart) const
        {
            return Map6x6::Identity();
        }

        /** Set the mass per area
         *
         * @param areal_density mass per area in kg/m^2
         */
        void set_areal_density (amrex::ParticleReal areal_density)
        {
            if (areal_density < amrex::ParticleReal(0)) {
                throw std::invalid_argument("Foil: areal_density must not be negative.");
            }
            m_areal_density = areal_density;
        }

        /** Number of real particles that hit the foil since the last reset
         *
         * A particle that hits the foil several times, e.g., in several turns, counts
         * several times.
         *
         * @param only_local count only the particles of this MPI rank
         */
        double hits (bool only_local = false) const;

        /** Set the number of hits to zero */
        void reset_hits () { m_hits = 0; }

        amrex::ParticleReal m_areal_density; //! mass per area in kg/m^2
        Material m_material; //! the material
        amrex::ParticleReal m_half_size_x; //! horizontal half-size in m
        amrex::ParticleReal m_half_size_y; //! vertical half-size in m

      private:
        double m_hits = 0; //! number of real particles that hit the foil on this MPI rank
    };

    /** Foil: element state plus common host-only metadata */
    using Foil = Element<FoilGPU>;

} // namespace impactx

#endif // IMPACTX_FOIL_H
