/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ONAXISFIELDMAP_H
#define IMPACTX_ONAXISFIELDMAP_H

#include "particles/ImpactXParticleContainer.H"
#include "helper/Kinematics.H"
#include "helper/UniformSpline.H"
#include "mixin/alignment.H"
#include "mixin/beamoptic.H"
#include "mixin/gpuelement.H"
#include "mixin/lineartransport.H"
#include "mixin/pipeaperture.H"
#include "mixin/thick.H"

#include <ablastr/constant.H>

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_Particle.H>
#include <AMReX_REAL.H>
#include <AMReX_SIMD.H>
#include <AMReX_SmallMatrix.H>
#include <AMReX_TrackedVector.H>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace impactx::elements
{
    /** Coefficients of one integration step of an on-axis field map
     *
     * A step is a drift in a uniform solenoid field, followed by a kick by the RF field and
     * the quadrupole field, integrated over the step. The values are the same for all
     * particles: they are found once per element slice, with the reference particle.
     */
    struct OnAxisFieldMapStep
    {
        // drift
        amrex::ParticleReal length = 0; //!< length of the drift in m
        amrex::ParticleReal half_b = 0; //!< q Bz/(2 m c) in 1/m
        amrex::ParticleReal inv_bg = 0; //!< 1/(beta*gamma) of the reference particle
        amrex::ParticleReal inv_beta = 0; //!< 1/beta of the reference particle

        // kick: w = x^2 + y^2, psi = k t + phase
        //   G0 = (s0 + s1 w + s2 w^2) sin psi + (c1 w + c2 w^2) cos psi + d2 (w cos psi)^2
        //      + g (x^2 - y^2)/2
        //   h = (h1 w + h2 w^2) cos psi, from the energy dependence of G0
        amrex::ParticleReal phase = 0; //!< RF phase of the reference particle in rad
        amrex::ParticleReal dgamma = 0; //!< energy gain of the reference particle
        amrex::ParticleReal s0 = 0, s1 = 0, s2 = 0;
        amrex::ParticleReal c1 = 0, c2 = 0;
        amrex::ParticleReal d2 = 0;
        amrex::ParticleReal h1 = 0, h2 = 0;
        amrex::ParticleReal g = 0; //!< integrated quadrupole gradient q G/(m c) in 1/m
    };

    /** The prepared pusher for an on-axis field map.
     *
     * Holds the particle-facing configuration and a non-owning view of the coefficients of the
     * integration steps, resolved to the execution space of one element slice.
     */
    struct OnAxisFieldMapPusher
    : public mixin::ParticlePush<OnAxisFieldMapPusher>,
      public mixin::Thick,
      public mixin::Alignment,
      public mixin::PipeAperture,
      public amrex::simd::Vectorized<amrex::simd::native_simd_size_particlereal>
    {
        static constexpr auto type = "OnAxisFieldMap";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr amrex::ParticleReal DEFAULT_scale = 1;
        static constexpr amrex::ParticleReal DEFAULT_freq = 0;
        static constexpr amrex::ParticleReal DEFAULT_phase = 0;
        static constexpr int DEFAULT_mapsteps = 10;

        /** The particle-facing configuration of an on-axis field map
         *
         * @param ds Segment length in m
         * @param escale Scaling factor of the on-axis RF electric field in 1/m
         * @param freq RF frequency in Hz
         * @param phase RF driven phase in deg
         * @param bscale Scaling factor of the on-axis solenoid field in T
         * @param gscale Scaling factor of the quadrupole gradient in T/m
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         * @param mapsteps number of integration steps per slice
         * @param nslice number of slices used for the application of space charge
         */
        OnAxisFieldMapPusher (
            amrex::ParticleReal ds,
            amrex::ParticleReal escale,
            amrex::ParticleReal freq,
            amrex::ParticleReal phase,
            amrex::ParticleReal bscale,
            amrex::ParticleReal gscale,
            amrex::ParticleReal dx,
            amrex::ParticleReal dy,
            amrex::ParticleReal rotation_degree,
            amrex::ParticleReal aperture_x,
            amrex::ParticleReal aperture_y,
            int mapsteps,
            int nslice
        )
          : Thick(ds, nslice),
            Alignment(dx, dy, rotation_degree),
            PipeAperture(aperture_x, aperture_y),
            m_escale(escale), m_freq(freq), m_phase(phase),
            m_bscale(bscale), m_gscale(gscale), m_mapsteps(mapsteps)
        {
        }

        /** Reverse the element (negate ds): the field profiles are traversed backwards */
        void reverse () { Thick::reverse(); }

        /** Push all particles on a tile */
        using mixin::ParticlePush<OnAxisFieldMapPusher>::operator();

        /** This is an on-axis field map functor, so that a variable of this type can be used
         *  like an on-axis field map function.
         *
         * The pusher must be prepared through ``make_particle_pusher`` on the owning element
         * before particles are pushed through this operator.
         *
         * @param x particle position in x
         * @param y particle position in y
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
            T_Real & AMREX_RESTRICT x,
            T_Real & AMREX_RESTRICT y,
            T_Real & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real & AMREX_RESTRICT pt,
            T_IdCpu & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            namespace stdx = amrex::simd::stdx;

            T_Real const xi = x, yi = y, ti = t;
            T_Real const pxi = px, pyi = py, pti = pt;

            // initial conversion from static to dynamic units
            px = px * m_bgi;
            py = py * m_bgi;
            pt = pt * m_bgi;

            auto valid = drift(m_steps[0], x, y, t, px, py, pt);
            for (int j = 0; j < m_mapsteps; ++j) {
                kick(m_steps[j], x, y, t, px, py, pt);
                valid = drift(m_steps[j + 1], x, y, t, px, py, pt) && valid;
            }

            // final conversion from dynamic to static units
            px = px / m_bgf;
            py = py / m_bgf;
            pt = pt / m_bgf;

            // particles that are decelerated to rest are lost, with their initial coordinates
            x = stdx::select(valid, x, xi);
            y = stdx::select(valid, y, yi);
            t = stdx::select(valid, t, ti);
            px = stdx::select(valid, px, pxi);
            py = stdx::select(valid, py, pyi);
            pt = stdx::select(valid, pt, pti);
            amrex::ParticleIDWrapper<T_IdCpu>{idcpu}.make_invalid(!valid);
        }

        /** Exact drift in a uniform solenoid field, with canonical momenta (dynamic units)
         *
         * @return false if the particle is decelerated to rest: its coordinates are not finite
         */
        template<typename T_Real>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        auto drift (
            OnAxisFieldMapStep const & step,
            T_Real & AMREX_RESTRICT x,
            T_Real & AMREX_RESTRICT y,
            T_Real & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real const & AMREX_RESTRICT pt
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // canonical to kinetic momenta
            T_Real const ux = px + step.half_b * y;
            T_Real const uy = py - step.half_b * x;

            T_Real const nx = ux * step.inv_bg;
            T_Real const ny = uy * step.inv_bg;
            T_Real const nt = pt * step.inv_bg;
            auto const kin = kinematic_terms(nx, ny, nt, step.inv_beta);
            T_Real const l_p = step.length * step.inv_bg * kin.inv_pz;

            t = t + step.length * kin.dt_ds;
            if (step.half_b == 0_prt) {
                x = x + l_p * ux;
                y = y + l_p * uy;
            } else {
                // the kinetic momenta rotate by the angle q Bz/(m c) * length/pz
                amrex::ParticleReal const b = 2_prt * step.half_b;
                T_Real const angle = b * l_p;
                auto const [s, c] = amrex::Math::sincos(angle);
                T_Real const f = s / b;
                T_Real const g = s * s / ((1_prt + c) * b);  // (1 - c)/b
                x = x + f * ux + g * uy;
                y = y + f * uy - g * ux;

                // kinetic to canonical momenta
                px = c * ux + s * uy - step.half_b * y;
                py = c * uy - s * ux + step.half_b * x;
            }

            return moves_forward(nx, ny, nt, step.inv_beta);
        }

        /** Kick by the RF field and the quadrupole field of a step (dynamic units)
         *
         * The generator G0(x,y,t) + 2 h(x,y,t) (pt - pt_ref) is split into three maps that
         * share one evaluation of the RF fields, @see RFGapPusher: half of the time jump
         * (implicit), the kick by G0, half of the time jump (explicit).
         */
        template<typename T_Real>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void kick (
            OnAxisFieldMapStep const & step,
            T_Real const & AMREX_RESTRICT x,
            T_Real const & AMREX_RESTRICT y,
            T_Real & AMREX_RESTRICT t,
            T_Real & AMREX_RESTRICT px,
            T_Real & AMREX_RESTRICT py,
            T_Real & AMREX_RESTRICT pt
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            if (m_k > 0_prt)
            {
                T_Real const w = x*x + y*y;
                T_Real const hw = w * (step.h1 + step.h2 * w);

                // time tc of the kick: tc - h(tc) = t, from Newton's method
                T_Real tc = t;
                for (int i = 0; i < n_newton; ++i) {
                    auto const [s, c] = amrex::Math::sincos(m_k * tc + step.phase);
                    tc = tc - (tc - hw * c - t) / (1_prt + m_k * hw * s);
                }
                auto const [s, c] = amrex::Math::sincos(m_k * tc + step.phase);

                // derivative of h in t, and in x: hr * x
                T_Real const ht = -m_k * hw * s;
                T_Real const hr = 2_prt * (step.h1 + 2_prt * step.h2 * w) * c;

                // first half of the time jump
                px = px - pt * hr * x;
                py = py - pt * hr * y;
                pt = pt * (1_prt - ht);

                // kick
                T_Real const gs = step.s0 + w * (step.s1 + step.s2 * w);
                T_Real const gc = w * (step.c1 + step.c2 * w);
                T_Real const gd = 2_prt * step.d2 * w * c;
                T_Real const gr = 2_prt * (
                    (step.s1 + 2_prt * step.s2 * w) * s +
                    (step.c1 + 2_prt * step.c2 * w + gd) * c);
                px = px - gr * x;
                py = py - gr * y;
                pt = pt - m_k * (gs * c - (gc + gd * w) * s) + step.dgamma;

                // second half of the time jump
                pt = pt / (1_prt + ht);
                px = px - pt * hr * x;
                py = py - pt * hr * y;
                t = tc + hw * c;
            }

            px = px - step.g * x;
            py = py + step.g * y;
        }

        amrex::ParticleReal m_escale; //! scaling factor for the RF electric field in 1/m
        amrex::ParticleReal m_freq; //! RF frequency in Hz
        amrex::ParticleReal m_phase; //! RF driven phase in deg
        amrex::ParticleReal m_bscale; //! scaling factor for the solenoid field in T
        amrex::ParticleReal m_gscale; //! scaling factor for the quadrupole gradient in T/m
        int m_mapsteps; //! number of integration steps per slice

        static constexpr int n_newton = 2; //! iterations for the time of a kick

        //! mapsteps + 1 steps, the last one without a kick;
        //! non-owning, device-copyable; valid for the launch it was prepared for
        OnAxisFieldMapStep const * m_steps = nullptr;

        // Computed during the reference-particle push and consumed during the particle push.
        // mutable: written by the const reference push before the element is copied
        // into the particle-push functor.
        mutable amrex::ParticleReal m_k = 0; //! RF wavenumber in 1/m, zero without an RF field
        mutable amrex::ParticleReal m_bgi = 1; //! reference beta*gamma before the slice
        mutable amrex::ParticleReal m_bgf = 1; //! reference beta*gamma after the slice
    };

    /** An on-axis field map: the canonical element that owns its field profiles.
     *
     * Particles are tracked through the superposition of an RF electric field, a solenoid field
     * and a quadrupole field, which can overlap. Each of them is given by its on-axis profile.
     */
    struct OnAxisFieldMapGPU
    : public mixin::BeamOptic<OnAxisFieldMapGPU>,
      public mixin::LinearTransport<OnAxisFieldMapGPU>,
      public OnAxisFieldMapPusher
    {
        /** Superimposed RF, solenoid and quadrupole fields, given by their on-axis profiles
         *
         * Each profile is sampled on a uniform grid that spans the element from its entrance to
         * its exit, and interpolated with a cubic spline. An empty profile is zero.
         *
         * The Hamiltonian is integrated with a second-order symplectic splitting: exact drifts
         * in the solenoid field, and kicks by the RF and quadrupole fields that are integrated
         * over a step. The RF field is a solution of Maxwell's equations, expanded to third
         * order in the radius; the solenoid field and the quadrupole field are expanded to
         * leading order. The dependence on time is exact, and the dependence on the energy is
         * exact except for the (small) velocity dependence of the radial RF kick, which is
         * linearized.
         *
         * @param ds Segment length in m
         * @param ez profile of the on-axis RF electric field Ez, >= 2 samples or none
         * @param escale Scaling factor for ez in 1/m: peak electric field * q/(m c^2)
         * @param freq RF frequency in Hz
         * @param phase RF driven phase in deg: Ez is proportional to cos(2 pi freq t + phase)
         * @param bz profile of the on-axis solenoid field Bz, >= 2 samples or none
         * @param bscale Scaling factor for bz in T
         * @param gradient profile of the quadrupole gradient dBy/dx, >= 2 samples or none
         * @param gscale Scaling factor for gradient in T/m
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         * @param mapsteps number of integration steps per slice
         * @param nslice number of slices used for the application of space charge
         */
        OnAxisFieldMapGPU (
            amrex::ParticleReal ds,
            std::vector<amrex::ParticleReal> ez = {},
            amrex::ParticleReal escale = DEFAULT_scale,
            amrex::ParticleReal freq = DEFAULT_freq,
            amrex::ParticleReal phase = DEFAULT_phase,
            std::vector<amrex::ParticleReal> bz = {},
            amrex::ParticleReal bscale = DEFAULT_scale,
            std::vector<amrex::ParticleReal> gradient = {},
            amrex::ParticleReal gscale = DEFAULT_scale,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            amrex::ParticleReal aperture_x = DEFAULT_aperture_x,
            amrex::ParticleReal aperture_y = DEFAULT_aperture_y,
            int mapsteps = DEFAULT_mapsteps,
            int nslice = DEFAULT_nslice
        )
          : OnAxisFieldMapPusher(ds, escale, freq, phase, bscale, gscale, dx, dy,
                                 rotation_degree, aperture_x, aperture_y, mapsteps, nslice)
        {
            set_ez(std::move(ez));
            set_bz(std::move(bz));
            set_gradient(std::move(gradient));

            if (m_mapsteps <= 0) {
                throw std::invalid_argument("OnAxisFieldMap: mapsteps must be > 0!");
            }
            check_freq();
        }

        /** Push all particles */
        using mixin::BeamOptic<OnAxisFieldMapGPU>::operator();

        /** This pushes the reference particle.
         *
         * This also finds the coefficients of the integration steps for the particle push, and
         * the linear map.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST
        void operator() (RefPart & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;
            using ablastr::constant::math::pi;
            using ablastr::constant::SI::c;

            // ez and freq can be changed one after the other
            check_freq();

            // an element without length has no effect
            bool const has_length = m_ds != 0;
            bool const has_rf = has_length && !m_ez.empty();
            m_k = has_rf ? 2_prt * pi / c * m_freq : 0_prt;
            amrex::ParticleReal const phase = m_phase * pi / 180_prt;
            // q/(m c) in 1/(T m)
            amrex::ParticleReal const q_mc = refpart.qm_ratio_SI() / c;

            // location in the profiles, which a reversed element traverses backwards
            amrex::ParticleReal const length = std::abs(m_ds);
            amrex::ParticleReal const slice_ds = m_ds / nslice();
            amrex::ParticleReal zin = refpart.s - refpart.sedge;
            if (m_ds < 0 && zin <= 0.5_prt * std::abs(slice_ds)) { zin += length; }
            amrex::ParticleReal const h = slice_ds / static_cast<amrex::ParticleReal>(m_mapsteps);

            amrex::ParticleReal gamma = refpart.gamma();
            m_bgi = refpart.beta_gamma();
            amrex::ParticleReal bg = m_bgi;
            amrex::ParticleReal t = refpart.t;

            auto & steps = m_step_coefficients.host();
            steps.assign(static_cast<std::size_t>(m_mapsteps) + 1u, OnAxisFieldMapStep{});
            m_map = Map6x6::Identity();

            for (int j = 0; has_length && j <= m_mapsteps; ++j)
            {
                OnAxisFieldMapStep & step = steps[j];

                // drift between the centers of the kicks
                bool const first = j == 0;
                bool const last = j == m_mapsteps;
                amrex::ParticleReal const j_prt = static_cast<amrex::ParticleReal>(j);
                amrex::ParticleReal const z0 = first ? zin : zin + (j_prt - 0.5_prt) * h;
                amrex::ParticleReal const z1 = last ? zin + slice_ds : zin + (j_prt + 0.5_prt) * h;
                step.length = (first || last) ? 0.5_prt * h : h;
                step.half_b = 0.5_prt * q_mc * m_bscale * mean(m_bz, z0, z1);
                step.inv_bg = 1_prt / bg;
                step.inv_beta = gamma / bg;
                t += step.length * step.inv_beta;
                linear_drift(step);
                if (last) { break; }

                // kick, integrated over the step
                amrex::ParticleReal const u0 = (zin + j_prt * h) / length;
                amrex::ParticleReal const u1 = (zin + (j_prt + 1_prt) * h) / length;
                step.g = q_mc * m_gscale * h * mean(m_gradient, u0 * length, u1 * length);
                if (has_rf)
                {
                    step.phase = std::fmod(m_k * t + phase, 2_prt * pi);
                    auto const [sin_psi, cos_psi] = amrex::Math::sincos(step.phase);

                    // integrals of the field e0 and of its derivatives over the step
                    auto const e0 = m_ez(u0);
                    auto const e1 = m_ez(u1);
                    amrex::ParticleReal const il = 1_prt / length;
                    amrex::ParticleReal const k2 = m_k * m_k;
                    amrex::ParticleReal const A0 =
                        m_escale * h * mean(m_ez, u0 * length, u1 * length);
                    amrex::ParticleReal const D0 = m_escale * (e1.f - e0.f);
                    amrex::ParticleReal const D1 = m_escale * (e1.df - e0.df) * il;
                    amrex::ParticleReal const D2 = m_escale * (e1.ddf - e0.ddf) * il * il;

                    // energy in the middle of the kick
                    step.dgamma = A0 * cos_psi;
                    amrex::ParticleReal const gamma_mid = gamma + 0.5_prt * step.dgamma;
                    gamma += step.dgamma;
                    if (!(gamma_mid > 1_prt) || !(gamma > 1_prt)) {
                        throw std::runtime_error(
                            "OnAxisFieldMap: the reference particle is decelerated to rest!");
                    }
                    bg = std::sqrt((gamma - 1_prt) * (gamma + 1_prt));
                    amrex::ParticleReal const bg_mid =
                        std::sqrt((gamma_mid - 1_prt) * (gamma_mid + 1_prt));

                    // The Hamiltonian of the RF field in the gauge without transverse vector
                    // potential, i.e., with canonical = kinetic transverse momenta, is
                    //   -az = sin(psi) [e0/k - k (r^2/4 e0 - r^4/64 (e0'' + k^2 e0))]
                    //   Phi/beta = cos(psi)/beta [r^2/4 e0' - r^4/64 (e0''' + k^2 e0')]
                    step.s0 = A0 / m_k;
                    step.s1 = -0.25_prt * m_k * A0;
                    step.s2 = m_k * (D1 + k2 * A0) / 64_prt;
                    amrex::ParticleReal const f1 = 0.25_prt * D0;
                    amrex::ParticleReal const f2 = -(D2 + k2 * D0) / 64_prt;
                    step.c1 = f1 * gamma_mid / bg_mid;
                    step.c2 = f2 * gamma_mid / bg_mid;
                    // second order in Phi: Phi^2/(2 (beta gamma)^3)
                    //   int e0'^2 over the step, from Simpson's rule
                    auto const em = m_ez(0.5_prt * (u0 + u1));
                    step.d2 = powi<2>(m_escale * il) * h / 192_prt / powi<3>(bg_mid) *
                        (powi<2>(e0.df) + 4_prt * powi<2>(em.df) + powi<2>(e1.df));
                    // d(1/beta)/d(pt) = 1/(beta*gamma)^3, half of it on each side of the kick
                    step.h1 = 0.5_prt * f1 / powi<3>(bg_mid);
                    step.h2 = 0.5_prt * f2 / powi<3>(bg_mid);

                    linear_kick(step, sin_psi, cos_psi);
                }
                else
                {
                    linear_kick(step, 0_prt, 0_prt);
                }
            }

            // advance position (x,y,z)
            refpart.x = refpart.x + slice_ds * refpart.px / m_bgi;
            refpart.y = refpart.y + slice_ds * refpart.py / m_bgi;
            refpart.z = refpart.z + slice_ds * refpart.pz / m_bgi;

            // advance time and energy
            refpart.t = t;
            refpart.pt = -gamma;
            m_bgf = bg;

            // advance momentum (px,py,pz)
            refpart.px = refpart.px * m_bgf / m_bgi;
            refpart.py = refpart.py * m_bgf / m_bgi;
            refpart.pz = refpart.pz * m_bgf / m_bgi;

            // convert the linear map from dynamic to static units
            for (int i = 1; i < 7; ++i) {
                for (int j = 1; j < 7; ++j) {
                    amrex::ParticleReal const scale_in = j % 2 == 0 ? m_bgi : 1_prt;
                    amrex::ParticleReal const scale_fin = i % 2 == 0 ? m_bgf : 1_prt;
                    m_map(i, j) = m_map(i, j) * scale_in / scale_fin;
                }
            }

            // advance integrated path length
            refpart.s = refpart.s + slice_ds;
        }

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map.
         *
         * The reference particle must be pushed first.
         *
         * @param[in] refpart reference particle
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map ([[maybe_unused]] RefPart const & AMREX_RESTRICT refpart) const
        {
            // apply the transverse rotation (roll) alignment error
            return rotate_aligned_map(m_map);
        }

        /** Prepare the pusher for one element slice
         *
         * @param refpart reference particle, already advanced for this slice
         * @return a pusher holding an execution-space view of the step coefficients
         */
        [[nodiscard]] OnAxisFieldMapPusher make_particle_pusher (RefPart const & refpart) const
        {
            OnAxisFieldMapPusher pusher = *this;
            pusher.Alignment::compute_constants(refpart);
            pusher.m_steps = m_step_coefficients.device_const().data();
            return pusher;
        }

        /** Profile of the on-axis RF electric field */
        [[nodiscard]] std::vector<amrex::ParticleReal> ez () const { return m_ez.samples(); }
        /** Profile of the on-axis solenoid field */
        [[nodiscard]] std::vector<amrex::ParticleReal> bz () const { return m_bz.samples(); }
        /** Profile of the quadrupole gradient */
        [[nodiscard]] std::vector<amrex::ParticleReal> gradient () const
        {
            return m_gradient.samples();
        }

        /** Replace the profile of the on-axis RF electric field */
        void set_ez (std::vector<amrex::ParticleReal> profile)
        {
            m_ez = make_profile(std::move(profile), "ez");
        }
        /** Replace the profile of the on-axis solenoid field */
        void set_bz (std::vector<amrex::ParticleReal> profile)
        {
            m_bz = make_profile(std::move(profile), "bz");
        }
        /** Replace the profile of the quadrupole gradient */
        void set_gradient (std::vector<amrex::ParticleReal> profile)
        {
            m_gradient = make_profile(std::move(profile), "gradient");
        }

        /** Release device storage; host configuration survives for reuse */
        void finalize ()
        {
            m_step_coefficients.release_gpu();
        }

    private:
        /** An RF field needs a frequency */
        void check_freq () const
        {
            if (!m_ez.empty() && !(m_freq > 0)) {
                throw std::invalid_argument("OnAxisFieldMap: ez requires a freq > 0!");
            }
        }

        /** Validate and interpolate a profile */
        static UniformSpline
        make_profile (std::vector<amrex::ParticleReal> profile, std::string const & what)
        {
            if (profile.size() == 1) {
                throw std::invalid_argument(
                    "OnAxisFieldMap: " + what + " needs at least 2 samples or none!");
            }
            return UniformSpline(std::move(profile));
        }

        /** Mean value of a profile between two locations in m */
        [[nodiscard]] amrex::ParticleReal
        mean (UniformSpline const & f, amrex::ParticleReal z0, amrex::ParticleReal z1) const
        {
            if (f.empty()) { return 0; }
            amrex::ParticleReal const length = std::abs(m_ds);
            return (f(z1 / length).integral - f(z0 / length).integral) * length / (z1 - z0);
        }

        /** Advance the linear map (dynamic units) by @see drift, linearized */
        void linear_drift (OnAxisFieldMapStep const & step) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            amrex::ParticleReal const l_p = step.length * step.inv_bg;
            amrex::ParticleReal const hb = step.half_b;
            auto const [s, c] = amrex::Math::sincos(2_prt * hb * l_p);
            amrex::ParticleReal const f = hb == 0_prt ? l_p : s / (2_prt * hb);
            amrex::ParticleReal const g = hb == 0_prt ? 0_prt : s * s / ((1_prt + c) * 2_prt * hb);
            for (int j = 1; j < 7; ++j) {
                amrex::ParticleReal const ux = m_map(2,j) + hb * m_map(3,j);
                amrex::ParticleReal const uy = m_map(4,j) - hb * m_map(1,j);
                m_map(1,j) += f * ux + g * uy;
                m_map(3,j) += f * uy - g * ux;
                m_map(2,j) = c * ux + s * uy - hb * m_map(3,j);
                m_map(4,j) = c * uy - s * ux + hb * m_map(1,j);
                m_map(5,j) += step.length * powi<3>(step.inv_bg) * m_map(6,j);
            }
        }

        /** Advance the linear map (dynamic units) by @see kick, linearized */
        void linear_kick (
            OnAxisFieldMapStep const & step,
            amrex::ParticleReal sin_psi,
            amrex::ParticleReal cos_psi
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const gr = 2_prt * (step.s1 * sin_psi + step.c1 * cos_psi);
            amrex::ParticleReal const gt = m_k * m_k * step.s0 * sin_psi;
            for (int j = 1; j < 7; ++j) {
                m_map(2,j) -= (gr + step.g) * m_map(1,j);
                m_map(4,j) -= (gr - step.g) * m_map(3,j);
                m_map(6,j) += gt * m_map(5,j);
            }
        }

        UniformSpline m_ez; //! profile of the on-axis RF electric field
        UniformSpline m_bz; //! profile of the on-axis solenoid field
        UniformSpline m_gradient; //! profile of the quadrupole gradient

        // mutable: written by the const reference push, and read by the particle push
        mutable amrex::Gpu::TrackedVector<OnAxisFieldMapStep> m_step_coefficients{0u};
        mutable Map6x6 m_map = Map6x6::Identity(); //! linearized map
    };

    /** OnAxisFieldMap: GPU state plus common host-only metadata */
    using OnAxisFieldMap = Element<OnAxisFieldMapGPU>;

} // namespace impactx

IMPACTX_PUSH_EXTERN_TEMPLATE(impactx::elements::OnAxisFieldMapGPU)

#endif // IMPACTX_ONAXISFIELDMAP_H
