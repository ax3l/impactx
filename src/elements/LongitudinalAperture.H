/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_LONGITUDINALAPERTURE_H
#define IMPACTX_LONGITUDINALAPERTURE_H

#include "particles/ImpactXParticleContainer.H"
#include "mixin/beamoptic.H"
#include "mixin/gpuelement.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/thin.H"

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_SIMD.H>


namespace impactx::elements
{
    struct LongitudinalApertureGPU
    : public mixin::BeamOptic<LongitudinalApertureGPU>,
      public mixin::LinearTransport<LongitudinalApertureGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public amrex::simd::Vectorized<amrex::simd::native_simd_size_particlereal>
    {
        static constexpr auto type = "LongitudinalAperture";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr amrex::ParticleReal DEFAULT_aperture = 0;
        static constexpr amrex::ParticleReal DEFAULT_offset = 0;

        /** A thin element that removes particles by their arrival time and energy
         *
         * The particles with |t - offset_t| <= aperture_t and |pt - offset_pt| <= aperture_pt
         * remain in the beam. A half-aperture of zero or less disables the boundary in that
         * coordinate, the same convention as \see mixin::PipeAperture.
         *
         * @param aperture_t half-width of the accepted range in t (m), zero or less disables it
         * @param aperture_pt half-width of the accepted range in pt, zero or less disables it
         * @param offset_t center of the accepted range in t (m)
         * @param offset_pt center of the accepted range in pt
         */
        LongitudinalApertureGPU (
            amrex::ParticleReal aperture_t = DEFAULT_aperture,
            amrex::ParticleReal aperture_pt = DEFAULT_aperture,
            amrex::ParticleReal offset_t = DEFAULT_offset,
            amrex::ParticleReal offset_pt = DEFAULT_offset
        )
        : m_aperture_t(aperture_t), m_aperture_pt(aperture_pt),
          m_offset_t(offset_t), m_offset_pt(offset_pt)
        {
        }

        /** Reverse the element (no-op: lost particles are not restored) */
        void reverse () { /* no-op */ }

        /** Push all particles */
        using BeamOptic::operator();

        /** Compute and cache the constants for the push (none).
         *
         * @param refpart reference particle (unused)
         */
        void compute_constants ([[maybe_unused]] RefPart const & refpart)
        {
        }

        /** This is a longitudinal aperture functor, so that a variable of this type can be used
         *  like a longitudinal aperture function.
         *
         * @param x particle position in x (unused)
         * @param y particle position in y (unused)
         * @param t particle position in t
         * @param px particle momentum in x (unused)
         * @param py particle momentum in y (unused)
         * @param pt particle momentum in t
         * @param idcpu particle global index
         * @param refpart reference particle (unused)
         */
        template<typename T_Real=amrex::ParticleReal, typename T_IdCpu=uint64_t>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (
            [[maybe_unused]] T_Real const & AMREX_RESTRICT x,
            [[maybe_unused]] T_Real const & AMREX_RESTRICT y,
            T_Real const & AMREX_RESTRICT t,
            [[maybe_unused]] T_Real const & AMREX_RESTRICT px,
            [[maybe_unused]] T_Real const & AMREX_RESTRICT py,
            T_Real const & AMREX_RESTRICT pt,
            T_IdCpu & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            if (m_aperture_t > 0_prt) {
                auto const lost = powi<2>(t - m_offset_t) > powi<2>(m_aperture_t);
                amrex::ParticleIDWrapper<T_IdCpu>{idcpu}.make_invalid(lost);
            }
            if (m_aperture_pt > 0_prt) {
                auto const lost = powi<2>(pt - m_offset_pt) > powi<2>(m_aperture_pt);
                amrex::ParticleIDWrapper<T_IdCpu>{idcpu}.make_invalid(lost);
            }
        }

        /** This pushes the reference particle. */
        using Thin::operator();

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map.
         *
         * @param[in] refpart reference particle
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map ([[maybe_unused]] RefPart const & AMREX_RESTRICT refpart) const
        {
            // the aperture does not change the phase space of the remaining particles
            return Map6x6::Identity();
        }

        amrex::ParticleReal m_aperture_t; //! half-width of the accepted range in t (m)
        amrex::ParticleReal m_aperture_pt; //! half-width of the accepted range in pt
        amrex::ParticleReal m_offset_t; //! center of the accepted range in t (m)
        amrex::ParticleReal m_offset_pt; //! center of the accepted range in pt
    };

    /** LongitudinalAperture: GPU state plus common host-only metadata */
    using LongitudinalAperture = Element<LongitudinalApertureGPU>;

} // namespace impactx

IMPACTX_PUSH_EXTERN_TEMPLATE(impactx::elements::LongitudinalApertureGPU)

#endif // IMPACTX_LONGITUDINALAPERTURE_H
