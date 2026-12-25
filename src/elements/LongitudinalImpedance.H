/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_LONGITUDINAL_IMPEDANCE_H
#define IMPACTX_LONGITUDINAL_IMPEDANCE_H

#include "particles/ImpactXParticleContainer.H"
#include "particles/wakefields/RingImpedance.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/noparticleloss.H"
#include "mixin/thin.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <stdexcept>
#include <utility>


namespace impactx::elements
{
    /** The longitudinal impedance of a ring, concentrated at one position
     *
     * Host-only: it deposits the beam on a grid and launches its own kernels, @see
     * particles::wakefields::LongitudinalImpedancePush, and is never turned into a pusher.
     */
    struct LongitudinalImpedanceGPU
    : public mixin::LinearTransport<LongitudinalImpedanceGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "LongitudinalImpedance";
        using PType = ImpactXParticleContainer::ParticleType;

        using ImpedanceTable = particles::wakefields::ImpedanceTable;

        static constexpr amrex::ParticleReal DEFAULT_geometry_factor = 0;
        static constexpr int DEFAULT_num_harmonics = 64;

        /** The longitudinal impedance of a ring, concentrated at one position
         *
         * @param circumference circumference of the ring in m
         * @param impedance longitudinal impedance in Ohm as a function of the frequency
         * @param geometry_factor factor g of the longitudinal space charge impedance per turn
         *        Z/n = i Z_0 g / (2 beta gamma^2), zero without space charge
         * @param num_harmonics number of harmonics of the revolution frequency
         */
        LongitudinalImpedanceGPU (
            amrex::ParticleReal circumference,
            ImpedanceTable impedance,
            amrex::ParticleReal geometry_factor = DEFAULT_geometry_factor,
            int num_harmonics = DEFAULT_num_harmonics
        )
        : m_impedance(std::move(impedance)),
          m_geometry_factor(geometry_factor)
        {
            set_circumference(circumference);
            set_num_harmonics(num_harmonics);
        }

        /** Reverse the element (negate the impedance)
         *
         * The voltage depends only on the time coordinate of the particles, which this element
         * does not change.
         */
        void reverse ()
        {
            for (auto & v : m_impedance.m_real) { v = -v; }
            for (auto & v : m_impedance.m_imag) { v = -v; }
            m_geometry_factor = -m_geometry_factor;
        }

        /** Push all particles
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

        /** This pushes the reference particle, which does not lose energy. */
        using Thin::operator();

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map, which is the identity.
         *
         * The effect of the beam on itself is not part of the map.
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

        /** Set the circumference of the ring
         *
         * @param circumference circumference in m
         */
        void set_circumference (amrex::ParticleReal circumference)
        {
            if (!(circumference > amrex::ParticleReal(0))) {
                throw std::invalid_argument(
                    "LongitudinalImpedance: circumference must be positive.");
            }
            m_circumference = circumference;
        }

        /** Set the number of harmonics of the revolution frequency
         *
         * @param num_harmonics number of harmonics, at least one
         */
        void set_num_harmonics (int num_harmonics)
        {
            if (num_harmonics < 1) {
                throw std::invalid_argument(
                    "LongitudinalImpedance: num_harmonics must be at least 1.");
            }
            m_num_harmonics = num_harmonics;
        }

        amrex::ParticleReal m_circumference; //! circumference of the ring in m
        ImpedanceTable m_impedance; //! longitudinal impedance in Ohm
        amrex::ParticleReal m_geometry_factor; //! geometry factor of the space charge impedance
        int m_num_harmonics; //! number of harmonics of the revolution frequency
    };

    /** LongitudinalImpedance: element state plus common host-only metadata */
    using LongitudinalImpedance = Element<LongitudinalImpedanceGPU>;

} // namespace impactx

#endif // IMPACTX_LONGITUDINAL_IMPEDANCE_H
