/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_TRANSVERSE_RESONATOR_H
#define IMPACTX_TRANSVERSE_RESONATOR_H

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

#include <complex>
#include <optional>
#include <stdexcept>


namespace impactx::elements
{
    /** A transverse (dipole) resonator in a ring that remembers its voltage from turn to turn
     *
     * For example, a dipole mode of an RF cavity with a high quality factor. In contrast to
     * TransverseImpedance, the positions of the beam in the previous turns are not assumed to be
     * a betatron oscillation with a constant amplitude, and no Twiss parameters are needed.
     *
     * Host-only: it deposits the beam on a grid and launches its own kernels, @see
     * particles::wakefields::TransverseResonatorPush, and is never turned into a pusher.
     */
    struct TransverseResonatorGPU
    : public mixin::LinearTransport<TransverseResonatorGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "TransverseResonator";
        using PType = ImpactXParticleContainer::ParticleType;

        AMREX_ENUM_IN_CLASS(Plane,
            x,  //! horizontal
            y   //! vertical
        );

        static constexpr int DEFAULT_num_harmonics = 64;

        /** A transverse (dipole) resonator in a ring that remembers its voltage from turn to turn
         *
         * @param plane plane of the oscillation and of the deflection
         * @param circumference circumference of the ring in m
         * @param shunt_impedance shunt impedance R in Ohm/m, the impedance at the resonance
         * @param quality_factor quality factor Q, larger than 0.5
         * @param resonance resonance frequency in Hz
         * @param num_harmonics number of harmonics of the revolution frequency
         */
        TransverseResonatorGPU (
            Plane plane,
            amrex::ParticleReal circumference,
            amrex::ParticleReal shunt_impedance,
            amrex::ParticleReal quality_factor,
            amrex::ParticleReal resonance,
            int num_harmonics = DEFAULT_num_harmonics
        )
        : m_plane(plane)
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
            throw std::runtime_error("TransverseResonator: reverse() is not supported.");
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
                throw std::invalid_argument(
                    "TransverseResonator: circumference must be positive.");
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
                    "TransverseResonator: quality_factor must be larger than 0.5.");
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
                throw std::invalid_argument("TransverseResonator: resonance must be positive.");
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
                    "TransverseResonator: num_harmonics must be at least 1.");
            }
            m_num_harmonics = num_harmonics;
        }

        Plane m_plane; //! plane of the oscillation and of the deflection
        amrex::ParticleReal m_circumference; //! circumference of the ring in m
        particles::wakefields::Resonator m_resonator; //! parameters of the resonator
        int m_num_harmonics; //! number of harmonics of the revolution frequency

        /** Complex deflecting voltage in V, induced in all previous turns, at the next passage of
         *  the reference particle. No value before the first passage. */
        std::optional<std::complex<double>> m_voltage;
    };

    /** TransverseResonator: element state plus common host-only metadata */
    using TransverseResonator = Element<TransverseResonatorGPU>;

} // namespace impactx

#endif // IMPACTX_TRANSVERSE_RESONATOR_H
