/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_DETUNING_IMPEDANCE_H
#define IMPACTX_DETUNING_IMPEDANCE_H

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
    /** The detuning (quadrupolar) impedance of a ring in one plane, concentrated at one position
     *
     * Host-only: it deposits the beam on a grid and launches its own kernels, @see
     * particles::wakefields::DetuningImpedancePush, and is never turned into a pusher.
     */
    struct DetuningImpedanceGPU
    : public mixin::LinearTransport<DetuningImpedanceGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "DetuningImpedance";
        using PType = ImpactXParticleContainer::ParticleType;

        using ImpedanceTable = particles::wakefields::ImpedanceTable;

        AMREX_ENUM_IN_CLASS(Plane,
            x,  //! horizontal
            y   //! vertical
        );

        static constexpr int DEFAULT_num_harmonics = 64;

        /** The detuning (quadrupolar) impedance of a ring in one plane, at one position
         *
         * @param plane plane of the deflection
         * @param circumference circumference of the ring in m
         * @param impedance detuning impedance in Ohm/m as a function of the frequency
         * @param num_harmonics number of harmonics of the revolution frequency
         */
        DetuningImpedanceGPU (
            Plane plane,
            amrex::ParticleReal circumference,
            ImpedanceTable impedance,
            int num_harmonics = DEFAULT_num_harmonics
        )
        : m_plane(plane),
          m_impedance(std::move(impedance))
        {
            set_circumference(circumference);
            set_num_harmonics(num_harmonics);
        }

        /** Reverse the element (negate the impedance)
         *
         * The deflection depends only on the position and the time coordinate of the particles,
         * which this element does not change.
         */
        void reverse ()
        {
            for (auto & v : m_impedance.m_real) { v = -v; }
            for (auto & v : m_impedance.m_imag) { v = -v; }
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
                throw std::invalid_argument("DetuningImpedance: circumference must be positive.");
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
                    "DetuningImpedance: num_harmonics must be at least 1.");
            }
            m_num_harmonics = num_harmonics;
        }

        Plane m_plane; //! plane of the deflection
        amrex::ParticleReal m_circumference; //! circumference of the ring in m
        ImpedanceTable m_impedance; //! detuning impedance in Ohm/m
        int m_num_harmonics; //! number of harmonics of the revolution frequency
    };

    /** DetuningImpedance: element state plus common host-only metadata */
    using DetuningImpedance = Element<DetuningImpedanceGPU>;

} // namespace impactx

#endif // IMPACTX_DETUNING_IMPEDANCE_H
