/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_TRANSVERSE_IMPEDANCE_H
#define IMPACTX_TRANSVERSE_IMPEDANCE_H

#include "particles/ImpactXParticleContainer.H"
#include "particles/wakefields/RingImpedance.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/noparticleloss.H"
#include "mixin/thin.H"

#include <AMReX_Enum.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <stdexcept>
#include <utility>


namespace impactx::elements
{
    /** The transverse (dipole) impedance of a ring in one plane, concentrated at one position
     *
     * Host-only: it deposits the beam on a grid and launches its own kernels, @see
     * particles::wakefields::TransverseImpedancePush, and is never turned into a pusher.
     */
    struct TransverseImpedanceGPU
    : public mixin::LinearTransport<TransverseImpedanceGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "TransverseImpedance";
        using PType = ImpactXParticleContainer::ParticleType;

        using ImpedanceTable = particles::wakefields::ImpedanceTable;

        AMREX_ENUM_IN_CLASS(Plane,
            x,  //! horizontal
            y   //! vertical
        );

        static constexpr amrex::ParticleReal DEFAULT_alpha = 0;
        static constexpr int DEFAULT_num_harmonics = 64;

        /** The transverse (dipole) impedance of a ring in one plane, concentrated at one position
         *
         * @param plane plane of the oscillation and of the deflection
         * @param circumference circumference of the ring in m
         * @param tune betatron tune in this plane
         * @param beta Twiss beta function at this position in m
         * @param alpha Twiss alpha function at this position
         * @param impedance transverse impedance in Ohm/m as a function of the frequency
         * @param num_harmonics number of harmonics of the revolution frequency
         */
        TransverseImpedanceGPU (
            Plane plane,
            amrex::ParticleReal circumference,
            amrex::ParticleReal tune,
            amrex::ParticleReal beta,
            amrex::ParticleReal alpha,
            ImpedanceTable impedance,
            int num_harmonics = DEFAULT_num_harmonics
        )
        : m_plane(plane),
          m_tune(tune),
          m_alpha(alpha),
          m_impedance(std::move(impedance))
        {
            set_circumference(circumference);
            set_beta(beta);
            set_num_harmonics(num_harmonics);
        }

        /** Reverse the element (not supported: the deflection depends on the momenta) */
        void reverse ()
        {
            throw std::runtime_error("TransverseImpedance: reverse() is not supported.");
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

        /** This pushes the reference particle, which is not deflected. */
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
                throw std::invalid_argument("TransverseImpedance: circumference must be positive.");
            }
            m_circumference = circumference;
        }

        /** Set the Twiss beta function
         *
         * @param beta Twiss beta function in m
         */
        void set_beta (amrex::ParticleReal beta)
        {
            if (!(beta > amrex::ParticleReal(0))) {
                throw std::invalid_argument("TransverseImpedance: beta must be positive.");
            }
            m_beta = beta;
        }

        /** Set the number of harmonics of the revolution frequency
         *
         * @param num_harmonics number of harmonics, at least one
         */
        void set_num_harmonics (int num_harmonics)
        {
            if (num_harmonics < 1) {
                throw std::invalid_argument(
                    "TransverseImpedance: num_harmonics must be at least 1.");
            }
            m_num_harmonics = num_harmonics;
        }

        Plane m_plane; //! plane of the oscillation and of the deflection
        amrex::ParticleReal m_circumference; //! circumference of the ring in m
        amrex::ParticleReal m_tune; //! betatron tune
        amrex::ParticleReal m_beta; //! Twiss beta function in m
        amrex::ParticleReal m_alpha; //! Twiss alpha function
        ImpedanceTable m_impedance; //! transverse impedance in Ohm/m
        int m_num_harmonics; //! number of harmonics of the revolution frequency
    };

    /** TransverseImpedance: element state plus common host-only metadata */
    using TransverseImpedance = Element<TransverseImpedanceGPU>;

} // namespace impactx

#endif // IMPACTX_TRANSVERSE_IMPEDANCE_H
