/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_RFWAVEFORM_H
#define IMPACTX_RFWAVEFORM_H

#include "particles/ImpactXParticleContainer.H"
#include "particles/wakefields/InterpolateLinear1D.H"
#include "mixin/alignment.H"
#include "mixin/beamoptic.H"
#include "mixin/gpuelement.H"
#include "mixin/lineartransport.H"
#include "mixin/pipeaperture.H"
#include "mixin/thin.H"

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_TrackedVector.H>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>


namespace impactx::elements
{
    /** The prepared pusher for a cavity with a tabulated waveform.
     *
     * Holds the particle-facing configuration and a bounded, non-owning view of the waveform,
     * resolved to the execution space of one element slice.
     */
    struct RFWaveformPusher
    : public mixin::ParticlePush<RFWaveformPusher>,
      public mixin::Thin,
      public mixin::Alignment,
      public mixin::PipeAperture
    {
        static constexpr auto type = "RFWaveform";
        using PType = ImpactXParticleContainer::ParticleType;

        /** The particle-facing configuration of a cavity with a tabulated waveform
         *
         * @param V normalized voltage
         * @param circumference circumference of the ring in m
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         */
        RFWaveformPusher (
            amrex::ParticleReal V,
            amrex::ParticleReal circumference,
            amrex::ParticleReal dx,
            amrex::ParticleReal dy,
            amrex::ParticleReal rotation_degree,
            amrex::ParticleReal aperture_x,
            amrex::ParticleReal aperture_y
        )
        : Alignment(dx, dy, rotation_degree),
          PipeAperture(aperture_x, aperture_y),
          m_V(V), m_circumference(circumference)
        {
        }

        /** Push all particles on a tile */
        using mixin::ParticlePush<RFWaveformPusher>::operator();

        /** This is an RF waveform functor, so that a variable of this type can be used like a
         *  function.
         *
         * @param x particle position in x (unused)
         * @param y particle position in y (unused)
         * @param t particle position in t
         * @param px particle momentum in x
         * @param py particle momentum in y
         * @param pt particle momentum in t
         * @param idcpu particle global index (unused)
         * @param refpart reference particle (unused)
         */
        template<typename T_Real=amrex::ParticleReal, typename T_IdCpu=uint64_t>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (
            [[maybe_unused]] T_Real const & AMREX_RESTRICT x,
            [[maybe_unused]] T_Real const & AMREX_RESTRICT y,
            T_Real const & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real & AMREX_RESTRICT pt,
            [[maybe_unused]] T_IdCpu const & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // the waveform starts half a revolution period before the reference particle
            auto const time = static_cast<amrex::Real>(t * m_inv_period + 0.5_prt);
            auto const gain = static_cast<amrex::ParticleReal>(
                particles::wakefields::InterpolatePeriodicLinear1D(
                    time, m_waveform, m_num_values));

            // momenta are normalized by the momentum of the reference particle, which changes
            px = px * m_bgi / m_bgf;
            py = py * m_bgi / m_bgf;
            pt = (pt * m_bgi - m_V * (gain - m_gain_ref)) / m_bgf;
        }

        /** This pushes the reference particle. */
        using Thin::operator();

        amrex::ParticleReal m_V; //! normalized voltage
        amrex::ParticleReal m_circumference; //! circumference of the ring in m

        //! non-owning, device-copyable; valid for the launch it was prepared for
        amrex::ParticleReal const * m_waveform = nullptr;
        int m_num_values = 0; //! number of values of the waveform

        // constants that are independent of the individually tracked particle
        amrex::ParticleReal m_inv_period = 0; //! inverse of c times the revolution period in 1/m
        amrex::ParticleReal m_gain_ref = 0; //! waveform at the reference particle
        amrex::ParticleReal m_bgi = 1; //! beta*gamma of the reference particle before the cavity
        amrex::ParticleReal m_bgf = 1; //! beta*gamma of the reference particle behind the cavity
    };

    /** A short RF cavity of a ring with a tabulated waveform, which it owns.
     *
     * Particle pushes run against @see RFWaveformPusher.
     */
    struct RFWaveformGPU
    : public mixin::BeamOptic<RFWaveformGPU>,
      public mixin::LinearTransport<RFWaveformGPU>,
      public RFWaveformPusher
    {
        /** A short RF cavity of a ring with a tabulated waveform
         *
         * The waveform repeats with the revolution period of the reference particle.
         *
         * @param V normalized voltage, energy gain/(m*c^2) for a value of one in the waveform
         * @param waveform values at equidistant times over one revolution period. The first value
         *        is half a period before the reference particle.
         * @param circumference circumference of the ring in m
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         */
        RFWaveformGPU (
            amrex::ParticleReal V,
            std::vector<amrex::ParticleReal> waveform,
            amrex::ParticleReal circumference,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            amrex::ParticleReal aperture_x = DEFAULT_aperture_x,
            amrex::ParticleReal aperture_y = DEFAULT_aperture_y
        )
        : RFWaveformPusher(V, circumference, dx, dy, rotation_degree, aperture_x, aperture_y)
        {
            set_circumference(circumference);
            set_waveform(std::move(waveform));
        }

        /** Reverse the element (negate V) */
        void reverse () { m_V = -m_V; }

        /** Push all particles */
        using mixin::BeamOptic<RFWaveformGPU>::operator();

        /** This pushes the reference particle.
         *
         * @param[in,out] refpart reference particle
         */
        void operator() (RefPart & AMREX_RESTRICT refpart) const
        {
            amrex::ParticleReal const bgi = refpart.beta_gamma();
            refpart.pt -= m_V * value(0);
            amrex::ParticleReal const bgf = refpart.beta_gamma();

            refpart.px *= bgf / bgi;
            refpart.py *= bgf / bgi;
            refpart.pz *= bgf / bgi;
        }

        /** This pushes the covariance matrix. */
        using mixin::LinearTransport<RFWaveformGPU>::operator();

        /** Prepare the pusher for one element slice
         *
         * @param refpart reference particle, already advanced for this slice
         * @return a pusher holding an execution-space view of the waveform
         */
        [[nodiscard]] RFWaveformPusher make_particle_pusher (RefPart const & refpart) const
        {
            RFWaveformPusher pusher = *this;
            pusher.Alignment::compute_constants(refpart);
            pusher.m_waveform = m_waveform_data.device_const().data();
            pusher.m_num_values = static_cast<int>(m_waveform_data.host_const().size());

            RefPart const before = before_cavity(refpart);
            pusher.m_inv_period = inverse_period(before, refpart);
            pusher.m_gain_ref = value(0);
            pusher.m_bgi = before.beta_gamma();
            pusher.m_bgf = refpart.beta_gamma();
            return pusher;
        }

        /** This function returns the linear transport map.
         *
         * This is a nonlinear element: this is the map for small deviations from the reference
         * particle, with the slope of the waveform between its neighboring values.
         *
         * @param[in] refpart reference particle, behind the cavity
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST
        Map6x6
        transport_map (RefPart const & AMREX_RESTRICT refpart) const
        {
            RefPart const before = before_cavity(refpart);
            amrex::ParticleReal const bgi = before.beta_gamma();
            amrex::ParticleReal const bgf = refpart.beta_gamma();

            amrex::ParticleReal const step =
                amrex::ParticleReal(1) / static_cast<amrex::ParticleReal>(waveform().size());
            amrex::ParticleReal const slope = (value(step) - value(-step)) /
                (amrex::ParticleReal(2) * step) * inverse_period(before, refpart);

            Map6x6 R = Map6x6::Identity();
            R(2,2) = bgi / bgf;
            R(4,4) = bgi / bgf;
            R(6,5) = -m_V * slope / bgf;
            R(6,6) = bgi / bgf;

            // apply the transverse rotation (roll) alignment error
            return rotate_aligned_map(R);
        }

        /** Values of the waveform */
        [[nodiscard]] std::vector<amrex::ParticleReal> const & waveform () const
        {
            return m_waveform_data.host_const();
        }

        /** Set the values of the waveform
         *
         * @param waveform values at equidistant times over one revolution period, at least two
         */
        void set_waveform (std::vector<amrex::ParticleReal> waveform)
        {
            if (waveform.size() < 2u) {
                throw std::invalid_argument("RFWaveform: waveform needs at least two values!");
            }
            m_waveform_data.host() = std::move(waveform);
        }

        /** Set the circumference of the ring
         *
         * @param circumference circumference in m
         */
        void set_circumference (amrex::ParticleReal circumference)
        {
            if (!(circumference > amrex::ParticleReal(0))) {
                throw std::invalid_argument("RFWaveform: circumference must be positive.");
            }
            m_circumference = circumference;
        }

        /** Release device storage; host configuration survives for reuse */
        void finalize () { m_waveform_data.release_gpu(); }

      private:
        /** The waveform at a time
         *
         * @param time time after the reference particle in units of the revolution period
         */
        [[nodiscard]] amrex::ParticleReal value (amrex::ParticleReal time) const
        {
            return static_cast<amrex::ParticleReal>(
                particles::wakefields::InterpolatePeriodicLinear1D(
                    static_cast<amrex::Real>(time + amrex::ParticleReal(0.5)),
                    waveform().data(), static_cast<int>(waveform().size())));
        }

        /** The reference particle before the cavity
         *
         * @param refpart reference particle behind the cavity
         */
        [[nodiscard]] RefPart before_cavity (RefPart const & refpart) const
        {
            RefPart before = refpart;
            before.pt += m_V * value(0);
            return before;
        }

        /** Inverse of c times the revolution period
         *
         * With the mean velocity in the cavity, so that the element can be reversed.
         */
        [[nodiscard]] amrex::ParticleReal
        inverse_period (RefPart const & before, RefPart const & behind) const
        {
            return amrex::ParticleReal(0.5) * (before.beta() + behind.beta()) / m_circumference;
        }

        //! the waveform this element owns, mirrored to the device on demand
        amrex::Gpu::TrackedVector<amrex::ParticleReal> m_waveform_data;
    };

    /** RFWaveform: GPU state plus common host-only metadata */
    using RFWaveform = Element<RFWaveformGPU>;

} // namespace impactx

IMPACTX_PUSH_EXTERN_TEMPLATE(impactx::elements::RFWaveformGPU)

#endif // IMPACTX_RFWAVEFORM_H
