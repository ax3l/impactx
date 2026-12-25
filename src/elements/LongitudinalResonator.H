/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_LONGITUDINAL_RESONATOR_H
#define IMPACTX_LONGITUDINAL_RESONATOR_H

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

#include <complex>
#include <optional>
#include <stdexcept>


namespace impactx::elements
{
    /** A resonator in a ring that remembers its voltage from turn to turn
     *
     * For example, a mode of an RF cavity with a high quality factor. In contrast to
     * LongitudinalImpedance, the line density of the beam can change from turn to turn, e.g., in
     * a synchrotron oscillation.
     *
     * Host-only: it deposits the beam on a grid and launches its own kernels, @see
     * particles::wakefields::LongitudinalResonatorPush, and is never turned into a pusher.
     */
    struct LongitudinalResonatorGPU
    : public mixin::LinearTransport<LongitudinalResonatorGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "LongitudinalResonator";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr bool DEFAULT_steady_state = false;
        static constexpr int DEFAULT_num_harmonics = 64;

        /** A resonator in a ring that remembers its voltage from turn to turn
         *
         * @param circumference circumference of the ring in m
         * @param shunt_impedance shunt impedance R in Ohm, the impedance at the resonance
         * @param quality_factor quality factor Q, larger than 0.5
         * @param resonance resonance frequency in Hz
         * @param steady_state the beam had the same line density in all turns before its first
         *        passage, otherwise there was no beam
         * @param num_harmonics number of harmonics of the revolution frequency
         */
        LongitudinalResonatorGPU (
            amrex::ParticleReal circumference,
            amrex::ParticleReal shunt_impedance,
            amrex::ParticleReal quality_factor,
            amrex::ParticleReal resonance,
            bool steady_state = DEFAULT_steady_state,
            int num_harmonics = DEFAULT_num_harmonics
        )
        : m_steady_state(steady_state)
        {
            set_circumference(circumference);
            m_resonator.m_shunt_impedance = shunt_impedance;
            set_quality_factor(quality_factor);
            set_resonance(resonance);
            set_num_harmonics(num_harmonics);
        }

        /** Reverse the element (not supported: the voltage of the previous turns has decayed) */
        void reverse ()
        {
            throw std::runtime_error("LongitudinalResonator: reverse() is not supported.");
        }

        /** Push all particles, and advance the voltage by one turn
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
                    "LongitudinalResonator: circumference must be positive.");
            }
            m_circumference = circumference;
        }

        /** Set the quality factor
         *
         * @param quality_factor quality factor, larger than 0.5
         */
        void set_quality_factor (amrex::ParticleReal quality_factor)
        {
            if (!(quality_factor > amrex::ParticleReal(0.5))) {
                throw std::invalid_argument(
                    "LongitudinalResonator: quality_factor must be larger than 0.5.");
            }
            m_resonator.m_quality_factor = quality_factor;
        }

        /** Set the resonance frequency
         *
         * @param resonance resonance frequency in Hz
         */
        void set_resonance (amrex::ParticleReal resonance)
        {
            if (!(resonance > amrex::ParticleReal(0))) {
                throw std::invalid_argument("LongitudinalResonator: resonance must be positive.");
            }
            m_resonator.m_resonance = resonance;
        }

        /** Set the number of harmonics of the revolution frequency
         *
         * @param num_harmonics number of harmonics, at least one
         */
        void set_num_harmonics (int num_harmonics)
        {
            if (num_harmonics < 1) {
                throw std::invalid_argument(
                    "LongitudinalResonator: num_harmonics must be at least 1.");
            }
            m_num_harmonics = num_harmonics;
        }

        amrex::ParticleReal m_circumference; //! circumference of the ring in m
        particles::wakefields::Resonator m_resonator; //! parameters of the resonator
        bool m_steady_state; //! same line density in all turns before the first passage?
        int m_num_harmonics; //! number of harmonics of the revolution frequency

        /** Complex voltage in V, induced in all previous turns, at the next passage of the
         *  reference particle. No value before the first passage. */
        std::optional<std::complex<double>> m_voltage;
    };

    /** LongitudinalResonator: element state plus common host-only metadata */
    using LongitudinalResonator = Element<LongitudinalResonatorGPU>;

} // namespace impactx

#endif // IMPACTX_LONGITUDINAL_RESONATOR_H
