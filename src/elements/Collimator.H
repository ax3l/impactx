/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_COLLIMATOR_H
#define IMPACTX_COLLIMATOR_H

#include "Aperture.H"
#include "mixin/alignment.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/thick.H"
#include "particles/ImpactXParticleContainer.H"
#include "particles/material/Material.H"
#include "particles/material/MaterialRegion.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <cmath>
#include <stdexcept>


namespace impactx::elements
{
    /** A collimator of finite length, in which protons scatter and lose energy
     *
     * Host-only: it launches its own kernel with the scattering model, @see
     * particles::material::MaterialPush, and is never turned into a pusher.
     */
    struct CollimatorGPU
    : public mixin::LinearTransport<CollimatorGPU>,
      public mixin::Thick,
      public mixin::Alignment,
      public mixin::NoFinalize,
      public mixin::HostOnly
    {
        static constexpr auto type = "Collimator";
        using PType = ImpactXParticleContainer::ParticleType;

        using Material = particles::material::Material;
        using Shape = Aperture::Shape;
        using Action = Aperture::Action;

        static constexpr amrex::ParticleReal DEFAULT_aperture = 0;
        static constexpr amrex::ParticleReal DEFAULT_density = 0;
        static constexpr Shape DEFAULT_shape = Aperture::DEFAULT_shape;
        static constexpr Action DEFAULT_action = Aperture::DEFAULT_action;

        /** A collimator of finite length, in which protons scatter and lose energy
         *
         * The boundary of the material has the same conventions as @see Aperture: a
         * half-aperture of zero or less removes the boundary in that plane.
         *
         * @param ds Segment length in m
         * @param material the material
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         * @param shape shape of the boundary (rectangular, elliptical)
         * @param action opening in the material (transmit) or material inside of the
         *               boundary (absorb)
         * @param density density of the material in kg/m^3, zero for the default of the material
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param nslice number of slices used for the application of space charge
         */
        CollimatorGPU (
            amrex::ParticleReal ds,
            Material material,
            amrex::ParticleReal aperture_x = DEFAULT_aperture,
            amrex::ParticleReal aperture_y = DEFAULT_aperture,
            Shape shape = DEFAULT_shape,
            Action action = DEFAULT_action,
            amrex::ParticleReal density = DEFAULT_density,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            int nslice = DEFAULT_nslice
        )
        : Thick(ds, nslice),
          Alignment(dx, dy, rotation_degree),
          m_material(material), m_shape(shape), m_action(action),
          m_aperture_x(aperture_x), m_aperture_y(aperture_y)
        {
            set_density(density);
        }

        /** Reverse the element (not supported: scattering is random) */
        void reverse ()
        {
            throw std::runtime_error("Collimator: reverse() is not supported.");
        }

        /** Push the reference particle and all particles
         *
         * @param[in,out] pc particle container to push
         * @param[in] step global step for diagnostics
         * @param[in] period for periodic lattices, this is the current period (turn or cycle)
         */
        void operator() (
            ImpactXParticleContainer & pc,
            int step,
            int period
        ) const;

        /** This pushes the reference particle, which does not see the material.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (RefPart & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            // length of the current slice
            amrex::ParticleReal const slice_ds = m_ds / nslice();

            // assign intermediate parameter
            amrex::ParticleReal const step = slice_ds / std::sqrt(powi<2>(refpart.pt) - 1.0_prt);

            // advance position and momentum (drift)
            refpart.x += step * refpart.px;
            refpart.y += step * refpart.py;
            refpart.z += step * refpart.pz;
            refpart.t -= step * refpart.pt;

            // advance integrated path length
            refpart.s += slice_ds;
        }

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map of a drift.
         *
         * The material is not part of the map.
         *
         * @param[in] refpart reference particle
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map (RefPart const & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            // length of the current slice
            amrex::ParticleReal const slice_ds = m_ds / nslice();

            Map6x6 R = Map6x6::Identity();
            R(1,2) = slice_ds;
            R(3,4) = slice_ds;
            R(5,6) = slice_ds / (powi<2>(refpart.pt) - 1_prt);

            // apply the transverse rotation (roll) alignment error
            return rotate_aligned_map(R);
        }

        /** Set the density of the material
         *
         * @param density density in kg/m^3, zero for the default of the material
         */
        void set_density (amrex::ParticleReal density)
        {
            if (density < amrex::ParticleReal(0)) {
                throw std::invalid_argument("Collimator: density must not be negative.");
            }
            m_density = density;
        }

        Material m_material; //! the material
        Shape m_shape; //! shape of the boundary (rectangular, elliptical)
        Action m_action; //! action inside of the boundary (transmit, absorb)
        amrex::ParticleReal m_aperture_x; //! horizontal half-aperture in m
        amrex::ParticleReal m_aperture_y; //! vertical half-aperture in m
        amrex::ParticleReal m_density; //! density in kg/m^3, zero for the default of the material
    };

    /** Collimator: element state plus common host-only metadata */
    using Collimator = Element<CollimatorGPU>;

} // namespace impactx

#endif // IMPACTX_COLLIMATOR_H
