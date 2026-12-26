/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Chad Mitchell, Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_SHORTRF_H
#define IMPACTX_SHORTRF_H

#include "particles/ImpactXParticleContainer.H"
#include "RFGap.H"
#include "helper/Kinematics.H"
#include "mixin/gpuelement.H"
#include "mixin/alignment.H"
#include "mixin/beamoptic.H"
#include "mixin/thin.H"
#include "mixin/nofinalize.H"
#include "mixin/pipeaperture.H"
#include "mixin/lineartransport.H"
#include "mixin/spintransport.H"

#include <ablastr/constant.H>

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_Particle.H>
#include <AMReX_REAL.H>
#include <AMReX_SIMD.H>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace impactx::elements
{
    /** The prepared pusher for a short RF cavity without transit time factors: a plain kick
     *
     * One of the two particle maps of @see ShortRFGPU. The energy gain depends only on the
     * arrival time of a particle.
     */
    struct ShortRFPusher
    : public mixin::ParticlePush<ShortRFPusher>,
      public mixin::Thin,
      public mixin::Alignment,
      public mixin::PipeAperture,
      public mixin::SpinTransport,
      public amrex::simd::Vectorized<amrex::simd::native_simd_size_particlereal>
    {
        static constexpr auto type = "ShortRF";
        using PType = ImpactXParticleContainer::ParticleType;

        /** Compute the constants of the kick
         *
         * @param[in] refpart reference particle, already advanced through the cavity
         * @param[in] V Normalized RF voltage V = maximum energy gain/(m*c^2)
         * @param[in] k RF wavenumber 2 pi freq / c in 1/m
         * @param[in] phi RF phase of the reference particle in rad
         */
        ShortRFPusher (
            RefPart const & refpart,
            amrex::ParticleReal V,
            amrex::ParticleReal k,
            amrex::ParticleReal phi
        )
        : Alignment(DEFAULT_dx, DEFAULT_dy, DEFAULT_rotation_degree),
          PipeAperture(DEFAULT_aperture_x, DEFAULT_aperture_y),
          m_V(V), m_k(k), m_phi(phi), m_V_cos_phi(V * std::cos(phi))
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            // access reference particle values (final, initial):
            amrex::ParticleReal const ptf_ref = refpart.pt;
            amrex::ParticleReal const pti_ref = ptf_ref + m_V_cos_phi;
            m_bgf = std::sqrt(powi<2>(ptf_ref) - 1.0_prt);
            m_bgi = std::sqrt(powi<2>(pti_ref) - 1.0_prt);
            m_ibgf = 1.0_prt / m_bgf;
            m_ibetaf = -ptf_ref / m_bgf;
        }

        /** Push all particles on a tile */
        using mixin::ParticlePush<ShortRFPusher>::operator();

        /** This pushes the reference particle. */
        using Thin::operator();

        /** This is a shortrf functor, so that a variable of this type can be used like a
         *  shortrf function.
         *
         * The constants of the alignment (@see Alignment::compute_constants) must be computed
         * before pushing particles through this operator.
         *
         * @param x particle position in x (unused)
         * @param y particle position in y (unused)
         * @param t particle position in t
         * @param px particle momentum in x
         * @param py particle momentum in y
         * @param pt particle momentum in t
         * @param idcpu particle global index: particles that are decelerated to rest are lost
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
            T_IdCpu & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {

            using namespace amrex::literals; // for _rt and _prt
            using namespace std; // for cmath(float)

            // initial conversion from static to dynamic units:
            px = px * m_bgi;
            py = py * m_bgi;
            pt = pt * m_bgi;

            // initialize output values
            // T_Real xout = x;
            // T_Real yout = y;
            // T_Real tout = t;
            // T_Real pxout = px;
            // T_Real pyout = py;
            T_Real ptout = pt;

            // advance position and momentum in dynamic units
            // xout = x;
            // pxout = px;

            // yout = y;
            // pyout = py;

            // tout = t;
            ptout = pt - m_V * cos(m_k * t + m_phi) + m_V_cos_phi;

            // assign updated values
            // x = xout;
            // y = yout;
            // t = tout;
            // px = pxout;
            // py = pyout;
            pt = ptout;

            // final conversion from dynamic to static units:
            px = px * m_ibgf;
            py = py * m_ibgf;
            pt = pt * m_ibgf;

            // particles that are decelerated to rest are lost:
            // this is rare, thus only touch idcpu if needed
            auto const stopped = !moves_forward(px, py, pt, m_ibetaf);
            if (amrex::simd::stdx::any_of(stopped)) {
                amrex::ParticleIDWrapper<T_IdCpu>{idcpu}.make_invalid(stopped);
            }
        }

        /** This operator pushes the particle spin.
         *
         * @param x particle position in x
         * @param y particle position in y
         * @param t particle position in t
         * @param px particle momentum in x
         * @param py particle momentum in y
         * @param pt particle momentum in t
         * @param sx particle spin x-component
         * @param sy particle spin y-component
         * @param sz particle spin z-component
         * @param idcpu particle global index: particles that are decelerated to rest are lost
         * @param refpart reference particle
         */
        template<typename T_Real=amrex::ParticleReal, typename T_IdCpu=uint64_t>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void spin_and_phasespace_push (
            T_Real const & AMREX_RESTRICT x,
            T_Real const & AMREX_RESTRICT y,
            T_Real const & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real & AMREX_RESTRICT pt,
            T_Real & AMREX_RESTRICT sx,
            T_Real & AMREX_RESTRICT sy,
            T_Real & AMREX_RESTRICT sz,
            T_IdCpu & AMREX_RESTRICT idcpu,
            RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using namespace std; // for cmath(float)

            // reference particle relativistic factors, before and after the
            // cavity: the reference particle carries pt = -gamma of the final
            // state, and gained m_V_cos_phi passing through
            amrex::ParticleReal const gyro_anomaly = refpart.gyromagnetic_anomaly;
            amrex::ParticleReal const gamf = -refpart.pt;
            amrex::ParticleReal const gami = gamf - m_V_cos_phi;

            // initialize the three components of the axis-angle vector
            T_Real lambdax = 0_prt;
            T_Real lambday = 0_prt;
            T_Real lambdaz = 0_prt;

            // The ShortRF model is based on the impulse associated with the
            // on-axis longitudinal electric field Ez.  As a result, only this
            // contribution is considered below.

            // Integrated magnetic field normalized by q/mc (half-step):
            T_Real const Bx = 0_prt;
            T_Real const By = 0_prt;
            T_Real const Bz = 0_prt;

            // Integrated electric field normalized by q/mc^2 (half-step):
            T_Real const Ex = 0.0_prt;
            T_Real const Ey = 0.0_prt;
            T_Real const Ez = 0.5_prt * m_V * cos(m_k * t + m_phi);

            // Quantities required to evaluate the full Thomas-BMT precession vector (before phase space kick).
            amrex::ParticleReal beta = m_bgi / gami;
            amrex::ParticleReal ibeta = gami / m_bgi;
            T_Real Pnorm = sqrt(1_prt - 2_prt * pt * ibeta + pt*pt);
            T_Real iPnorm = 1_prt/Pnorm;
            T_Real gamma = gami * (1_prt - pt*beta);
            T_Real Ps = sqrt(Pnorm*Pnorm - px*px - py*py);
            T_Real ux = px * iPnorm;
            T_Real uy = py * iPnorm;
            T_Real uz = Ps * iPnorm;

            // Zero curvature
            amrex::ParticleReal const h = 0.0_prt;

            // Evaluation of the full Thomas-BMT precession vector.
            tbmt_precession_vector(x,ux,uy,uz,gamma,h,gyro_anomaly,Bx,By,Bz,Ex,Ey,Ez,lambdax,lambday,lambdaz);

            // push the spin vector using the generator just determined (half spin-kick)
            rotate_spin(lambdax, lambday, lambdaz, sx, sy, sz);

            // phase space push
            (*this)(x, y, t, px, py, pt, idcpu, refpart);

            // Quantities required to evaluate the full Thomas-BMT precession vector (after phase space kick).
            beta = m_bgf / gamf;
            ibeta = gamf / m_bgf;
            Pnorm = sqrt(1_prt - 2_prt * pt * ibeta + pt*pt);
            iPnorm = 1_prt/Pnorm;
            gamma = gamf * (1_prt - pt*beta);
            Ps = sqrt(Pnorm*Pnorm - px*px - py*py);
            ux = px * iPnorm;
            uy = py * iPnorm;
            uz = Ps * iPnorm;

            // Evaluation of the full Thomas-BMT precession vector.
            tbmt_precession_vector(x,ux,uy,uz,gamma,h,gyro_anomaly,Bx,By,Bz,Ex,Ey,Ez,lambdax,lambday,lambdaz);

            // push the spin vector using the generator just determined (half spin-kick)
            rotate_spin(lambdax, lambday, lambdaz, sx, sy, sz);
        }

      private:
        // constants that are independent of the individually tracked particle
        amrex::ParticleReal m_V; //! normalized (max) RF voltage drop
        amrex::ParticleReal m_k; //! RF wavenumber in 1/m
        amrex::ParticleReal m_phi; //! phase of the reference particle in rad
        amrex::ParticleReal m_V_cos_phi; //! energy gain of the reference particle
        amrex::ParticleReal m_bgi; //! reference beta*gamma before the cavity
        amrex::ParticleReal m_bgf; //! reference beta*gamma after the cavity
        amrex::ParticleReal m_ibgf; //! reference 1/(beta*gamma) after the cavity
        amrex::ParticleReal m_ibetaf; //! reference 1/beta after the cavity
    };

    /** A short RF cavity
     *
     * The parameters select one of two particle maps:
     *   - without transit time factors, a plain energy kick, @see ShortRFPusher
     *   - with transit time factors, the full map of an accelerating gap, @see RFGapPusher
     */
    struct ShortRFGPU
    : public mixin::BeamOptic<ShortRFGPU>,
      public mixin::LinearTransport<ShortRFGPU>,
      public mixin::Thin,
      public mixin::Alignment,
      public mixin::PipeAperture,
      public mixin::NoFinalize
    {
        static constexpr auto type = "ShortRF";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr amrex::ParticleReal DEFAULT_phase = -90;
        static constexpr bool DEFAULT_driven = false;

        /** A short RF cavity element
         *
         * @param V Normalized RF voltage V = maximum energy gain/(m*c^2);
         *     with transit time factors: V = q int E(z) dz / (m c^2)
         * @param freq RF frequency in Hz
         * @param phase RF phase in the center of the cavity in deg,
         *     of the reference particle (driven = false) or at t = 0 (driven = true)
         *     phi = 0:  maximum energy gain (on-crest)
         *     phi = -90 deg:  zero-crossing for bunching
         *     phi = 90 deg:  zero-crossing for debunching
         * @param ttf_T coefficients of the polynomial T(kappa) of the even transit time
         *     factor, ascending, kappa in 1/m; T = 1 if only ttf_S is given
         * @param ttf_S coefficients of the polynomial S(kappa) of the odd transit time
         *     factor, ascending, kappa in 1/m; S = 0 if only ttf_T is given
         * @param driven the RF phase follows the global time instead of the reference particle
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         */
        ShortRFGPU (
            amrex::ParticleReal V,
            amrex::ParticleReal freq,
            amrex::ParticleReal phase = DEFAULT_phase,
            std::vector<amrex::ParticleReal> const & ttf_T = {},
            std::vector<amrex::ParticleReal> const & ttf_S = {},
            bool driven = DEFAULT_driven,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            amrex::ParticleReal aperture_x = DEFAULT_aperture_x,
            amrex::ParticleReal aperture_y = DEFAULT_aperture_y
        )
        : Alignment(dx, dy, rotation_degree),
          PipeAperture(aperture_x, aperture_y),
          m_V(V), m_phase(phase), m_driven(driven),
          m_freq(freq), m_ttf_T(ttf_T, "ttf_T"), m_ttf_S(ttf_S, "ttf_S")
        {
            check(m_freq, m_ttf_T, m_ttf_S);
        }

        /** RF frequency in Hz */
        [[nodiscard]] amrex::ParticleReal freq () const { return m_freq; }

        /** Set the RF frequency
         *
         * @param freq RF frequency in Hz
         */
        void set_freq (amrex::ParticleReal freq)
        {
            check(freq, m_ttf_T, m_ttf_S);
            m_freq = freq;
        }

        /** Polynomial T(kappa) of the even transit time factor, kappa in 1/m */
        [[nodiscard]] TransitTimePolynomial const & ttf_T () const { return m_ttf_T; }

        /** Set the even transit time factor
         *
         * @param coefficients coefficients of the polynomial T(kappa), ascending
         */
        void set_ttf_T (std::vector<amrex::ParticleReal> const & coefficients)
        {
            TransitTimePolynomial const ttf_T(coefficients, "ttf_T");
            check(m_freq, ttf_T, m_ttf_S);
            m_ttf_T = ttf_T;
        }

        /** Polynomial S(kappa) of the odd transit time factor, kappa in 1/m */
        [[nodiscard]] TransitTimePolynomial const & ttf_S () const { return m_ttf_S; }

        /** Set the odd transit time factor
         *
         * @param coefficients coefficients of the polynomial S(kappa), ascending
         */
        void set_ttf_S (std::vector<amrex::ParticleReal> const & coefficients)
        {
            TransitTimePolynomial const ttf_S(coefficients, "ttf_S");
            check(m_freq, m_ttf_T, ttf_S);
            m_ttf_S = ttf_S;
        }

        /** Are transit time factors given? This selects the full map of the gap. */
        [[nodiscard]] bool has_transit_time_factors () const
        {
            return !m_ttf_T.empty() || !m_ttf_S.empty();
        }

        /** Reverse the element (negate V) */
        void reverse () { m_V = -m_V; }

        /** Push all particles */
        using BeamOptic::operator();

        /** Prepare the pusher for one element slice
         *
         * This selects the particle map, once for all particles.
         *
         * @param refpart reference particle, already advanced for this slice
         * @param spin whether the pusher is used for spin tracking
         * @return the pusher of the selected particle map
         */
        [[nodiscard]] std::variant<ShortRFPusher, RFGapPusher>
        make_particle_pusher (RefPart const & refpart, bool spin = false) const
        {
            if (has_transit_time_factors()) {
                if (spin) {
                    throw std::runtime_error(
                        "ShortRF: spin tracking is not implemented with transit time factors "
                        "(ttf_T, ttf_S)!");
                }
                return prepare(gap(), refpart);
            }
            return prepare(
                ShortRFPusher(refpart, m_V, wavenumber(), phase_at(refpart.t)), refpart);
        }

        /** This pushes the reference particle.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        void operator() (RefPart & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt

            if (has_transit_time_factors())
            {
                TransitTimePolynomial const one({1_prt}, "ttf_T");
                m_gap.emplace(
                    refpart, m_V, wavenumber(), phase_at(0_prt),
                    m_ttf_T.empty() ? one : m_ttf_T, m_ttf_S, m_driven);
                return;
            }

            // advance pt
            amrex::ParticleReal const ptf = refpart.pt - m_V * std::cos(phase_at(refpart.t));
            if (!(ptf < -1.0_prt)) {
                throw std::runtime_error(
                    "ShortRF: the reference particle is decelerated to rest!");
            }

            // advance momentum (px,py,pz)
            amrex::ParticleReal const bgi = refpart.beta_gamma();
            refpart.pt = ptf;
            amrex::ParticleReal const bgf = refpart.beta_gamma();
            refpart.px = refpart.px * bgf / bgi;
            refpart.py = refpart.py * bgf / bgi;
            refpart.pz = refpart.pz * bgf / bgi;
        }

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map.
         *
         * This is a nonlinear element: the linearized map is returned here.
         *
         * @param[in] refpart reference particle, already advanced through the cavity
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map (RefPart const & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            // apply the transverse rotation (roll) alignment error
            if (has_transit_time_factors()) {
                return rotate_aligned_map(gap().transport_map());
            }

            amrex::ParticleReal const phi = phase_at(refpart.t);

            // access reference particle values (final, initial):
            amrex::ParticleReal const ptf_ref = refpart.pt;
            amrex::ParticleReal const pti_ref = ptf_ref + m_V * std::cos(phi);
            amrex::ParticleReal const bgf = std::sqrt(powi<2>(ptf_ref) - 1.0_prt);
            amrex::ParticleReal const bgi = std::sqrt(powi<2>(pti_ref) - 1.0_prt);

            // assign linear map matrix elements
            Map6x6 R = Map6x6::Identity();
            R(2,2) = bgi/bgf;
            R(4,4) = bgi/bgf;
            R(6,5) = wavenumber()*m_V*std::sin(phi)/bgf;
            R(6,6) = bgi/bgf;

            // apply the transverse rotation (roll) alignment error
            return rotate_aligned_map(R);
        }

        amrex::ParticleReal m_V; //! normalized (max) RF voltage drop.
        amrex::ParticleReal m_phase; //! RF phase in degrees.
        bool m_driven; //! the RF phase follows the global time

      private:
        /** Transit time factors are functions of the RF wavenumber, which cannot be zero */
        static void check (
            amrex::ParticleReal freq,
            TransitTimePolynomial const & ttf_T,
            TransitTimePolynomial const & ttf_S
        )
        {
            if (!(freq > 0) && !(ttf_T.empty() && ttf_S.empty())) {
                throw std::invalid_argument(
                    "ShortRF: freq must be > 0 with transit time factors (ttf_T, ttf_S)!");
            }
        }

        /** RF wavenumber 2 pi freq / c in 1/m */
        [[nodiscard]] amrex::ParticleReal wavenumber () const
        {
            using namespace amrex::literals; // for _rt and _prt
            using ablastr::constant::math::pi;
            using ablastr::constant::SI::c;
            return 2.0_prt * pi / c * m_freq;
        }

        /** RF phase of the reference particle in rad
         *
         * @param t global time of the reference particle, times c, in m
         */
        [[nodiscard]] amrex::ParticleReal phase_at (amrex::ParticleReal t) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using ablastr::constant::math::pi;
            amrex::ParticleReal const phi = m_phase * pi / 180.0_prt;
            return m_driven ? phi + wavenumber() * t : phi;
        }

        /** The full map of the gap for the last push of the reference particle */
        [[nodiscard]] RFGapPusher const & gap () const
        {
            if (!m_gap) {
                throw std::runtime_error("ShortRF: the reference particle must be pushed first!");
            }
            return *m_gap;
        }

        /** Add alignment errors and aperture of this element to a pusher */
        template<typename T_Pusher>
        [[nodiscard]] T_Pusher prepare (T_Pusher pusher, RefPart const & refpart) const
        {
            static_cast<mixin::Alignment &>(pusher) = *this;
            static_cast<mixin::PipeAperture &>(pusher) = *this;
            pusher.mixin::Alignment::compute_constants(refpart);
            return pusher;
        }

        amrex::ParticleReal m_freq; //! RF frequency in Hz.
        TransitTimePolynomial m_ttf_T; //! even transit time factor T(kappa)
        TransitTimePolynomial m_ttf_S; //! odd transit time factor S(kappa)

        //! full map of the gap; found by the const push of the reference particle, thus mutable
        mutable std::optional<RFGapPusher> m_gap;
    };

    /** ShortRF: GPU state plus common host-only metadata */
    using ShortRF = Element<ShortRFGPU>;

} // namespace impactx

IMPACTX_PUSH_EXTERN_TEMPLATE(impactx::elements::ShortRFGPU)

#endif // IMPACTX_SHORTRF_H
