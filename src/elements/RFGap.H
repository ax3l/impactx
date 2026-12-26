/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_RFGAP_H
#define IMPACTX_RFGAP_H

#include "particles/ImpactXParticleContainer.H"
#include "helper/Kinematics.H"
#include "mixin/alignment.H"
#include "mixin/beamoptic.H"
#include "mixin/pipeaperture.H"
#include "mixin/thin.H"

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_Particle.H>
#include <AMReX_REAL.H>
#include <AMReX_SIMD.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>


namespace impactx::elements
{
    /** A polynomial with a small, fixed capacity, so that it can live in a GPU element
     *
     * The value is c[0] + c[1] * x + c[2] * x^2 + ...
     */
    struct TransitTimePolynomial
    {
        static constexpr int max_coefficients = 8;

        TransitTimePolynomial () = default;

        /** Create from coefficients in ascending order
         *
         * @param coefficients polynomial coefficients, lowest order first; empty is zero
         * @param what name of the parameter for the error message
         */
        TransitTimePolynomial (
            std::vector<amrex::ParticleReal> const & coefficients,
            std::string const & what
        )
          : m_size(static_cast<int>(coefficients.size()))
        {
            if (coefficients.size() > max_coefficients) {
                throw std::invalid_argument(
                    "ShortRF: " + what + " supports at most " +
                    std::to_string(max_coefficients) + " polynomial coefficients!");
            }
            std::copy(coefficients.begin(), coefficients.end(), m_c.begin());
        }

        /** Is this polynomial without coefficients? */
        [[nodiscard]] bool empty () const { return m_size == 0; }

        /** The coefficients in ascending order */
        [[nodiscard]] std::vector<amrex::ParticleReal> coefficients () const
        {
            return {m_c.begin(), m_c.begin() + m_size};
        }

        /** The value of the polynomial at x */
        [[nodiscard]] amrex::ParticleReal value (amrex::ParticleReal const x) const
        {
            amrex::ParticleReal p = 0;
            for (int i = m_size - 1; i >= 0; --i) {
                p = p * x + m_c[i];
            }
            return p;
        }

        /** The first derivative of the polynomial at x */
        [[nodiscard]] amrex::ParticleReal derivative (amrex::ParticleReal const x) const
        {
            amrex::ParticleReal p = 0;
            for (int i = m_size - 1; i >= 1; --i) {
                p = p * x + static_cast<amrex::ParticleReal>(i) * m_c[i];
            }
            return p;
        }

    private:
        std::array<amrex::ParticleReal, max_coefficients> m_c{};
        int m_size = 0;
    };

    /** The prepared pusher for a short RF cavity with transit time factors: the full gap map
     *
     * One of the two particle maps of @see ShortRFGPU.
     *
     * The on-axis field of the accelerating gap (drift tube linac, coupled cavity, ...) is
     * E(z) cos(k t + phi), and it enters through its integral V and its transit time factors
     *
     *   T(kappa) = int E(z) cos(kappa z) dz / int E(z) dz,
     *   S(kappa) = int E(z) sin(kappa z) dz / int E(z) dz,
     *
     * as functions of the wavenumber kappa = 2 pi freq / (beta c) of the RF seen by a
     * particle that crosses the gap. A particle gains the energy
     * V I0(K r) (T cos phi - S sin phi) in the center of the gap, with K = kappa/gamma,
     * and receives the consistent radial kick and the change of its arrival time.
     *
     * The factors are evaluated for the reference particle at the average of its energies
     * before and after the gap. The map is the exact flow of a generator that is linear in
     * the energy deviation, thus it is symplectic, and time-reversible for V -> -V.
     */
    struct RFGapPusher
    : public mixin::ParticlePush<RFGapPusher>,
      public mixin::Thin,
      public mixin::Alignment,
      public mixin::PipeAperture,
      public amrex::simd::Vectorized<amrex::simd::native_simd_size_particlereal>
    {
        static constexpr auto type = "ShortRF";
        using PType = ImpactXParticleContainer::ParticleType;

        /** Push the reference particle, and compute the constants of the gap with it
         *
         * @param[in,out] refpart reference particle
         * @param[in] V normalized gap voltage V = q int E(z) dz / (m c^2)
         * @param[in] k RF wavenumber 2 pi freq / c in 1/m
         * @param[in] phase RF phase in the center of the gap in rad,
         *     of the reference particle (driven = false) or at t = 0 (driven = true)
         * @param[in] ttf_T polynomial T(kappa), kappa in 1/m
         * @param[in] ttf_S polynomial S(kappa), kappa in 1/m
         * @param[in] driven the RF phase follows the global time, not the reference particle
         */
        RFGapPusher (
            RefPart & refpart,
            amrex::ParticleReal V,
            amrex::ParticleReal k,
            amrex::ParticleReal phase,
            TransitTimePolynomial const & ttf_T,
            TransitTimePolynomial const & ttf_S,
            bool driven
        )
        : Alignment(DEFAULT_dx, DEFAULT_dy, DEFAULT_rotation_degree),
          PipeAperture(DEFAULT_aperture_x, DEFAULT_aperture_y),
          m_k(k)
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            amrex::ParticleReal const gammai = refpart.gamma();
            m_bgi = refpart.beta_gamma();

            // The transit time factors depend on the energy in the middle of the gap, which
            // depends on the energy gain; likewise a driven phase and the time jump.
            // Both dependencies are weak, so that a fixed-point iteration converges rapidly.
            constexpr int max_iterations = 100;
            amrex::ParticleReal const tol =
                4_prt * std::numeric_limits<amrex::ParticleReal>::epsilon();
            amrex::ParticleReal gamma = gammai;
            amrex::ParticleReal bg = m_bgi;
            amrex::ParticleReal T = 0, S = 0, dT = 0, dS = 0;
            m_dgamma = 0;
            m_h_ref = 0;
            for (int i = 0; i < max_iterations; ++i)
            {
                gamma = gammai + 0.5_prt * m_dgamma;
                if (!(gamma > 1_prt) || !(gammai + m_dgamma > 1_prt)) {
                    throw std::runtime_error(
                        "ShortRF: the reference particle is decelerated to rest!");
                }
                bg = std::sqrt((gamma - 1_prt) * (gamma + 1_prt));

                amrex::ParticleReal const kappa = m_k * gamma / bg;
                T = ttf_T.value(kappa);
                S = ttf_S.value(kappa);
                dT = ttf_T.derivative(kappa);
                dS = ttf_S.derivative(kappa);

                m_phi = driven ? phase + m_k * (refpart.t + m_h_ref) : phase;
                auto const [sin_phi, cos_phi] = amrex::Math::sincos(m_phi);

                amrex::ParticleReal const dgamma = V * (T * cos_phi - S * sin_phi);
                amrex::ParticleReal const h =
                    0.5_prt * V / powi<3>(bg) * (dT * sin_phi + dS * cos_phi);
                bool const converged =
                    std::abs(dgamma - m_dgamma) <= tol * std::abs(V) &&
                    m_k * std::abs(h - m_h_ref) <= tol;
                m_dgamma = dgamma;
                m_h_ref = h;
                if (converged) { break; }
            }

            // constants for the particle push
            amrex::ParticleReal const K = m_k / bg;
            amrex::ParticleReal const h0 = 0.5_prt * V / powi<3>(bg);
            m_quarter_K2 = 0.25_prt * K * K;
            m_VT = V * T;
            m_VS = V * S;
            m_h_dT = h0 * dT;
            m_h_dS = h0 * dS;
            m_h_T = h0 * 2_prt * gamma / K * T;
            m_h_S = h0 * 2_prt * gamma / K * S;

            // advance energy and time
            refpart.pt = refpart.pt - m_dgamma;
            refpart.t = refpart.t + 2_prt * m_h_ref;
            m_bgf = refpart.beta_gamma();
            m_ibgf = 1_prt / m_bgf;
            m_ibetaf = 1_prt / refpart.beta();

            // advance momentum (px,py,pz)
            refpart.px = refpart.px * m_bgf / m_bgi;
            refpart.py = refpart.py * m_bgf / m_bgi;
            refpart.pz = refpart.pz * m_bgf / m_bgi;
        }

        /** Push all particles on a tile */
        using mixin::ParticlePush<RFGapPusher>::operator();

        /** This pushes the reference particle. */
        using Thin::operator();

        /** This is an RF gap functor, so that a variable of this type can be used like an
         *  RF gap function.
         *
         * The constants of the alignment (@see Alignment::compute_constants) must be computed
         * before pushing particles through this operator.
         *
         * With u = (K r/2)^2, the generator of the map is
         *
         *   G = G0(x,y,t) + 2 h(x,y,t) (pt - pt_ref),
         *   G0 = V/k I0 (T sin phi + S cos phi),
         *   h  = V/(2 (beta gamma)^3)
         *        [I0 (T' sin phi + S' cos phi) + gamma r I1 (T sin phi + S cos phi)],
         *
         * where h stems from the dependence of G0 on the energy. It is split into three
         * maps that share a single evaluation of the fields in the center of the gap: half of
         * the time jump (implicit), the kick by G0, half of the time jump (explicit).
         *
         * @param x particle position in x (unchanged)
         * @param y particle position in y (unchanged)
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
            T_Real const & AMREX_RESTRICT x,
            T_Real const & AMREX_RESTRICT y,
            T_Real & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real & AMREX_RESTRICT pt,
            T_IdCpu & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // Modified Bessel functions as power series in u = (K r/2)^2:
            //   I0(K r) = sum u^n/(n!)^2  and  I1(K r) = (K r/2) i1,  i1 = d(I0)/du.
            // The relative error is below 1e-12 for K r < 2 and below 1e-6 for K r < 4.
            // 1/(n!)^2, local to this function for access on the device
            constexpr amrex::ParticleReal i0_coef[n_bessel + 1] = {
                amrex::ParticleReal(1.0),
                amrex::ParticleReal(1.0),
                amrex::ParticleReal(1.0 / 4.0),
                amrex::ParticleReal(1.0 / 36.0),
                amrex::ParticleReal(1.0 / 576.0),
                amrex::ParticleReal(1.0 / 14400.0),
                amrex::ParticleReal(1.0 / 518400.0),
                amrex::ParticleReal(1.0 / 25401600.0),
                amrex::ParticleReal(1.0 / 1625702400.0),
                amrex::ParticleReal(1.0 / 131681894400.0),
                amrex::ParticleReal(1.0 / 13168189440000.0)
            };
            T_Real const u = m_quarter_K2 * (x*x + y*y);
            T_Real i0 = i0_coef[n_bessel];
            T_Real i1 = static_cast<amrex::ParticleReal>(n_bessel) * i0_coef[n_bessel];
            for (int n = n_bessel - 1; n >= 1; --n) {
                i0 = i0 * u + i0_coef[n];
                i1 = i1 * u + static_cast<amrex::ParticleReal>(n) * i0_coef[n];
            }
            i0 = i0 * u + 1_prt;

            // h = h_sin * sin(phi) + h_cos * cos(phi)
            T_Real const h_sin = i0 * m_h_dT + u * i1 * m_h_T;
            T_Real const h_cos = i0 * m_h_dS + u * i1 * m_h_S;

            // arrival time tc in the center of the gap, relative to the reference particle:
            // tc - (h(tc) - h_ref) = t, from Newton's method (converges quadratically)
            T_Real tc = t;
            for (int i = 0; i < n_newton; ++i) {
                auto const [s, c] = amrex::Math::sincos(m_k * tc + m_phi);
                T_Real const residual = tc - (h_sin * s + h_cos * c - m_h_ref) - t;
                tc = tc - residual / (1_prt - m_k * (h_sin * c - h_cos * s));
            }
            auto const [s, c] = amrex::Math::sincos(m_k * tc + m_phi);

            // h, its derivative in t, and in x: hr * x
            //   d(u i1)/du = I0 by the Bessel differential equation
            T_Real const h = h_sin * s + h_cos * c;
            T_Real const ht = m_k * (h_sin * c - h_cos * s);
            T_Real const hr = 2_prt * m_quarter_K2 * (
                (i1 * m_h_dT + i0 * m_h_T) * s + (i1 * m_h_dS + i0 * m_h_S) * c);

            // initial conversion from static to dynamic units
            T_Real pxd = px * m_bgi;
            T_Real pyd = py * m_bgi;
            T_Real ptd = pt * m_bgi;

            // first half of the time jump
            pxd = pxd - ptd * hr * x;
            pyd = pyd - ptd * hr * y;
            ptd = ptd * (1_prt - ht);

            // kick in the center of the gap: energy, relative to the reference, and momenta
            T_Real const kr = 2_prt * m_quarter_K2 / m_k * i1 * (m_VT * s + m_VS * c);
            pxd = pxd - kr * x;
            pyd = pyd - kr * y;
            ptd = ptd - i0 * (m_VT * c - m_VS * s) + m_dgamma;

            // second half of the time jump
            ptd = ptd / (1_prt + ht);
            pxd = pxd - ptd * hr * x;
            pyd = pyd - ptd * hr * y;
            t = tc + (h - m_h_ref);

            // final conversion from dynamic to static units
            px = pxd * m_ibgf;
            py = pyd * m_ibgf;
            pt = ptd * m_ibgf;

            // particles that are decelerated to rest are lost:
            // this is rare, thus only touch idcpu if needed
            auto const stopped = !moves_forward(px, py, pt, m_ibetaf);
            if (amrex::simd::stdx::any_of(stopped)) {
                amrex::ParticleIDWrapper<T_IdCpu>{idcpu}.make_invalid(stopped);
            }
        }

        /** This function returns the linear transport map.
         *
         * Without the transverse rotation (roll) alignment error.
         *
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map () const
        {
            using namespace amrex::literals; // for _rt and _prt

            auto const [s, c] = amrex::Math::sincos(m_phi);
            amrex::ParticleReal const ht = m_k * (m_h_dT * c - m_h_dS * s);
            amrex::ParticleReal const VTS = m_VT * s + m_VS * c;

            // This is a nonlinear element: the linearized map is returned here.
            Map6x6 R = Map6x6::Identity();
            R(2,1) = -2_prt * m_quarter_K2 / m_k * VTS / m_bgf;
            R(2,2) = m_bgi / m_bgf;
            R(4,3) = R(2,1);
            R(4,4) = R(2,2);
            R(5,5) = (1_prt + ht) / (1_prt - ht);
            R(6,5) = m_k * VTS / (1_prt - ht * ht) / m_bgf;
            R(6,6) = (1_prt - ht) / (1_prt + ht) * m_bgi / m_bgf;

            return R;
        }

      private:
        static constexpr int n_newton = 3; //! iterations for the arrival time
        static constexpr int n_bessel = 10; //! highest power of u in I0

        // Constants of the gap that are independent of the individually tracked particle.
        amrex::ParticleReal m_k = 0; //! RF wavenumber in 1/m
        amrex::ParticleReal m_phi = 0; //! phase of the reference particle in rad
        amrex::ParticleReal m_bgi = 1; //! reference beta*gamma before the gap
        amrex::ParticleReal m_bgf = 1; //! reference beta*gamma after the gap
        amrex::ParticleReal m_ibgf = 1; //! reference 1/(beta*gamma) after the gap
        amrex::ParticleReal m_ibetaf = 1; //! reference 1/beta after the gap
        amrex::ParticleReal m_dgamma = 0; //! energy gain of the reference particle
        amrex::ParticleReal m_h_ref = 0; //! half the time jump of the reference particle
        amrex::ParticleReal m_quarter_K2 = 0; //! K^2/4 in 1/m^2
        amrex::ParticleReal m_VT = 0, m_VS = 0; //! V T, V S
        amrex::ParticleReal m_h_dT = 0, m_h_dS = 0; //! T', S' terms of h
        amrex::ParticleReal m_h_T = 0, m_h_S = 0; //! T, S terms of h
    };

} // namespace impactx

#endif // IMPACTX_RFGAP_H
