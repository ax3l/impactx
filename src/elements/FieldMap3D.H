/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_FIELDMAP3D_H
#define IMPACTX_FIELDMAP3D_H

#include "particles/ImpactXParticleContainer.H"
#include "helper/FieldMap.H"
#include "helper/Kinematics.H"
#include "mixin/alignment.H"
#include "mixin/beamoptic.H"
#include "mixin/gpuelement.H"
#include "mixin/lineartransport.H"
#include "mixin/pipeaperture.H"
#include "mixin/spintransport.H"
#include "mixin/thick.H"

#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_Particle.H>
#include <AMReX_REAL.H>
#include <AMReX_TrackedVector.H>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>


namespace impactx::elements
{
    /** The start of an integration step of a 3D field map: a plane of constant z */
    struct FieldMap3DPlane
    {
        amrex::ParticleReal step = 0; //!< distance to the next plane in m
        amrex::ParticleReal phase = 0; //!< RF phase in rad for a particle with t = 0
        //! static electric potential on the axis relative to the start of the slice, without the
        //! scaling factor
        amrex::ParticleReal potential = 0;
    };

    /** Potentials at a position, times q/p0 of the reference particle
     *
     * Only the parts that enter the equations of motion: the scalar potential phi (divided by c)
     * and the transverse components of the vector potential, and all derivatives in x, y and t.
     */
    struct FieldMap3DPotential
    {
        amrex::ParticleReal ax = 0, ay = 0;
        amrex::ParticleReal dax_dx = 0, dax_dy = 0, dax_dt = 0;
        amrex::ParticleReal day_dx = 0, day_dy = 0, day_dt = 0;
        amrex::ParticleReal daz_dx = 0, daz_dy = 0, daz_dt = 0;
        amrex::ParticleReal phi = 0, dphi_dx = 0, dphi_dy = 0, dphi_dt = 0;
    };

    /** Phase space coordinates in the frame of a 3D field map
     *
     * Relative to a particle that moves along the z axis of the map with the momentum that the
     * reference particle has at the entrance of the slice. The momenta are canonical, and
     * normalized to the momentum of this particle.
     */
    struct FieldMap3DCoordinates
    {
        amrex::ParticleReal x = 0, y = 0, t = 0;
        amrex::ParticleReal px = 0, py = 0, pt = 0;
    };

    /** The prepared pusher for a 3D field map.
     *
     * Holds the particle-facing configuration and non-owning views of the potentials,
     * resolved to the execution space of one element slice.
     */
    struct FieldMap3DPusher
    : public mixin::ParticlePush<FieldMap3DPusher>,
      public mixin::Thick,
      public mixin::Alignment,
      public mixin::PipeAperture,
      public mixin::SpinTransport
    {
        static constexpr auto type = "FieldMap3D";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr amrex::ParticleReal DEFAULT_scale = 1;
        static constexpr amrex::ParticleReal DEFAULT_freq = 0;
        static constexpr amrex::ParticleReal DEFAULT_phase = 0;
        static constexpr bool DEFAULT_follow_orbit = false;
        static constexpr amrex::ParticleReal DEFAULT_x_in = 0;
        static constexpr amrex::ParticleReal DEFAULT_phi_in = 0;
        static constexpr int DEFAULT_int_order = 2;
        static constexpr int DEFAULT_mapsteps = 10;

        /** The particle-facing configuration of a 3D field map
         *
         * @param ds length of the map in m
         * @param bscale Scaling factor of the magnetic field
         * @param escale Scaling factor of the electric or RF field in 1/m
         * @param freq RF frequency in Hz, or zero for a static electric field
         * @param phase RF driven phase in deg
         * @param follow_orbit does the reference particle follow its orbit in the field?
         * @param x_in horizontal position of the reference particle at the entrance in m
         * @param phi_in horizontal angle of the reference particle at the entrance in deg
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         * @param int_order order used for the symplectic integration (2 or 4)
         * @param mapsteps number of integration steps per slice
         * @param nslice number of slices used for the application of space charge
         */
        FieldMap3DPusher (
            amrex::ParticleReal ds,
            amrex::ParticleReal bscale,
            amrex::ParticleReal escale,
            amrex::ParticleReal freq,
            amrex::ParticleReal phase,
            bool follow_orbit,
            amrex::ParticleReal x_in,
            amrex::ParticleReal phi_in,
            amrex::ParticleReal dx,
            amrex::ParticleReal dy,
            amrex::ParticleReal rotation_degree,
            amrex::ParticleReal aperture_x,
            amrex::ParticleReal aperture_y,
            int int_order,
            int mapsteps,
            int nslice
        )
          : Thick(ds, nslice),
            Alignment(dx, dy, rotation_degree),
            PipeAperture(aperture_x, aperture_y),
            m_bscale(bscale), m_escale(escale), m_freq(freq), m_phase(phase),
            m_follow_orbit(follow_orbit), m_x_in(x_in), m_phi_in(phi_in),
            m_int_order(int_order), m_mapsteps(mapsteps)
        {
        }

        /** Reverse the element (negate ds): the map is traversed backwards */
        void reverse () { Thick::reverse(); }

        /** Push all particles on a tile */
        using mixin::ParticlePush<FieldMap3DPusher>::operator();

        /** This is a 3D field map functor, so that a variable of this type can be used like a
         *  3D field map function.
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
         * @param idcpu particle global index: particles that leave the map are lost
         * @param refpart reference particle (unused)
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator() (
            amrex::ParticleReal & AMREX_RESTRICT x,
            amrex::ParticleReal & AMREX_RESTRICT y,
            amrex::ParticleReal & AMREX_RESTRICT t,
            amrex::ParticleReal & AMREX_RESTRICT px,
            amrex::ParticleReal & AMREX_RESTRICT py,
            amrex::ParticleReal & AMREX_RESTRICT pt,
            uint64_t & AMREX_RESTRICT idcpu,
            [[maybe_unused]] RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            amrex::ParticleReal sx = 0, sy = 0, sz = 0;
            push<false>(x, y, t, px, py, pt, sx, sy, sz, idcpu, 0);
        }

        /** This pushes the particle spin, and the phase space like the functor above.
         *
         * The spin is advanced with the Thomas-BMT equation. The integration steps of the orbit
         * are combined with rotations of the spin in the planes between them, by half of the
         * precession over the step before and the step after a plane. This is symmetric and has
         * the order of the integration of the orbit.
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
         * @param idcpu particle global index: particles that leave the map are lost
         * @param refpart reference particle, for its gyromagnetic anomaly
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void spin_and_phasespace_push (
            amrex::ParticleReal & AMREX_RESTRICT x,
            amrex::ParticleReal & AMREX_RESTRICT y,
            amrex::ParticleReal & AMREX_RESTRICT t,
            amrex::ParticleReal & AMREX_RESTRICT px,
            amrex::ParticleReal & AMREX_RESTRICT py,
            amrex::ParticleReal & AMREX_RESTRICT pt,
            amrex::ParticleReal & AMREX_RESTRICT sx,
            amrex::ParticleReal & AMREX_RESTRICT sy,
            amrex::ParticleReal & AMREX_RESTRICT sz,
            uint64_t & AMREX_RESTRICT idcpu,
            RefPart const & AMREX_RESTRICT refpart
        ) const
        {
            push<true>(x, y, t, px, py, pt, sx, sy, sz, idcpu, refpart.gyromagnetic_anomaly);
        }

        /** Push the phase space of a particle, and its spin
         *
         * @tparam spin push the spin
         * @param[in,out] x,y,t,px,py,pt phase space of the particle
         * @param[in,out] sx,sy,sz spin of the particle
         * @param[in,out] idcpu particle global index: particles that leave the map are lost
         * @param gyro_anomaly gyromagnetic anomaly
         */
        template<bool spin>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void push (
            amrex::ParticleReal & AMREX_RESTRICT x,
            amrex::ParticleReal & AMREX_RESTRICT y,
            amrex::ParticleReal & AMREX_RESTRICT t,
            amrex::ParticleReal & AMREX_RESTRICT px,
            amrex::ParticleReal & AMREX_RESTRICT py,
            amrex::ParticleReal & AMREX_RESTRICT pt,
            [[maybe_unused]] amrex::ParticleReal & AMREX_RESTRICT sx,
            [[maybe_unused]] amrex::ParticleReal & AMREX_RESTRICT sy,
            [[maybe_unused]] amrex::ParticleReal & AMREX_RESTRICT sz,
            uint64_t & AMREX_RESTRICT idcpu,
            [[maybe_unused]] amrex::ParticleReal gyro_anomaly
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            if (m_num_steps == 0) { return; }

            FieldMap3DCoordinates c{x, y, t, px, py, pt};

            // from the frame of the reference particle to the frame of the map
            if (m_rotate_in) {
                rotate(c, 0_prt, m_angle_in, m_inv_beta);
                if constexpr (spin) { rotate_spin(0_prt, m_angle_in, 0_prt, sx, sy, sz); }
            }
            c.x += m_ref_in.x;
            c.px += m_ref_in.px;

            FieldMap3DPotential a;
            bool valid = potential(0, c, a);
            if constexpr (spin) {
                if (valid) {
                    precess(0, 0.5_prt * m_planes[0].step, c, a, gyro_anomaly, sx, sy, sz);
                }
            }
            for (int j = 0; valid && j < m_num_steps; ++j) {
                // coordinates of a lost particle are those of its last complete step
                FieldMap3DCoordinates next = c;
                valid = step(j, next, a);
                if (valid) {
                    c = next;
                    if constexpr (spin) {
                        // the step of the last plane is zero
                        amrex::ParticleReal const length =
                            0.5_prt * (m_planes[j].step + m_planes[j + 1].step);
                        precess(j + 1, length, c, a, gyro_anomaly, sx, sy, sz);
                    }
                }
            }

            // from the frame of the map to the frame of the reference particle, and from its
            // momentum at the entrance of the slice to the one at the exit
            x = c.x - m_ref_out.x;
            y = c.y;
            t = c.t - m_ref_out.t;
            px = (c.px - m_ref_out.px) * m_momentum_ratio;
            py = c.py * m_momentum_ratio;
            pt = (c.pt - m_ref_out.pt) * m_momentum_ratio;
            if (m_rotate_out && valid) {
                c = FieldMap3DCoordinates{x, y, t, px, py, pt};
                rotate(c, m_angle_out, 0_prt, m_inv_beta_out);
                x = c.x; y = c.y; t = c.t; px = c.px;
                if constexpr (spin) { rotate_spin(0_prt, -m_angle_out, 0_prt, sx, sy, sz); }
            }

            if (!valid) { amrex::ParticleIDWrapper<uint64_t>{idcpu}.make_invalid(); }
        }

        /** One integration step, from plane j to plane j + 1
         *
         * With the exact Hamiltonian of a charged particle in a vector and a scalar potential,
         *
         *   H = -sqrt((1/beta - pt - phi)^2 - 1/(beta gamma)^2 - (px - ax)^2 - (py - ay)^2)
         *       - pt/beta - az(x,y,t;z),
         *
         * this is the generalized Stoermer-Verlet scheme for a Hamiltonian that is not
         * separable, E. Hairer, Ch. Lubich, and G. Wanner, Geometric Numerical Integration,
         * 2nd ed, Springer (2006), Eq. (VI.3.4): with q = (x,y,t) and p = (px,py,pt),
         *
         *   p' = p - h/2 dH/dq(p',q,z)
         *   q1 = q + h/2 [dH/dp(p',q,z) + dH/dp(p',q1,z+h)]
         *   p1 = p' - h/2 dH/dq(p',q1,z+h)
         *
         * It is symplectic, symmetric in time and of second order. The implicit equations are
         * solved to rounding errors. They are explicit without transverse components of the
         * vector potential and without a scalar potential.
         * Rounding errors are relative to the size of the grid, for a particle close to the axis,
         * and to the vector potential, for a particle with a small canonical momentum.
         *
         * @tparam planar the particle moves in the horizontal plane y = 0, @see potential
         * @param j index of the step
         * @param[in,out] c coordinates of the particle
         * @param[in,out] a the potential at the position of the particle, before and after the step
         * @return false if the particle leaves the map or if there is no solution
         */
        template<bool planar = false>
        AMREX_GPU_HOST_DEVICE AMREX_INLINE
        bool step (int j, FieldMap3DCoordinates & c, FieldMap3DPotential & a) const
        {
            using namespace amrex::literals; // for _rt and _prt

            constexpr int max_iterations = 20;
            constexpr amrex::ParticleReal tolerance =
                4_prt * std::numeric_limits<amrex::ParticleReal>::epsilon();
#ifdef AMREX_SINGLE_PRECISION_PARTICLES
            constexpr amrex::ParticleReal newton_tolerance = 1.0e-6_prt;
#else
            constexpr amrex::ParticleReal newton_tolerance = 1.0e-13_prt;
#endif
            amrex::ParticleReal const h = m_planes[j].step;
            amrex::ParticleReal const hh = 0.5_prt * h;

            // first half of the kick, with Newton's method for the momenta
            amrex::ParticleReal const px0 = c.px;
            amrex::ParticleReal const py0 = c.py;
            amrex::ParticleReal const pt0 = c.pt;
            bool converged = false;
            for (int i = 0; i < max_iterations && !converged; ++i)
            {
                amrex::ParticleReal const ux = c.px - a.ax;
                amrex::ParticleReal const uy = c.py - a.ay;
                amrex::ParticleReal const ut = c.pt + a.phi;
                amrex::ParticleReal const g =
                    hh * kinematic_terms(ux, uy, ut, m_inv_beta).inv_pz;
                amrex::ParticleReal const ge = g * (m_inv_beta - ut);
                amrex::ParticleReal const rx = (px0 - c.px) +
                    (g * (ux * a.dax_dx + uy * a.day_dx) - ge * a.dphi_dx + hh * a.daz_dx);
                amrex::ParticleReal const ry = (py0 - c.py) +
                    (g * (ux * a.dax_dy + uy * a.day_dy) - ge * a.dphi_dy + hh * a.daz_dy);
                amrex::ParticleReal const rt = (pt0 - c.pt) +
                    (g * (ux * a.dax_dt + uy * a.day_dt) - ge * a.dphi_dt + hh * a.daz_dt);

                // the Jacobian without the (small) derivatives of the energy and pz
                amrex::ParticleReal dpx, dpy;
                solve(1_prt - g * a.dax_dx, -g * a.day_dx, -g * a.dax_dy, 1_prt - g * a.day_dy,
                      rx, ry, dpx, dpy);
                amrex::ParticleReal const dpt = rt + g * (a.dax_dt * dpx + a.day_dt * dpy);
                c.px += dpx;
                c.py += dpy;
                c.pt += dpt;
                converged = norm(dpx, dpy, dpt) <= tolerance * (
                    norm(px0, py0, pt0) + norm(c.px, c.py, c.pt) + norm(a.ax, a.ay, a.phi) +
                    amrex::Math::abs(hh) * norm(a.daz_dx, a.daz_dy, a.daz_dt) +
                    amrex::Math::abs(ge) * norm(a.dphi_dx, a.dphi_dy, a.dphi_dt));
            }
            if (!converged) { return false; }

            // drift, with Newton's method for the positions
            auto const kin =
                kinematic_terms(c.px - a.ax, c.py - a.ay, c.pt + a.phi, m_inv_beta);
            amrex::ParticleReal const vx = (c.px - a.ax) * kin.inv_pz;
            amrex::ParticleReal const vy = (c.py - a.ay) * kin.inv_pz;
            amrex::ParticleReal const vt = kin.dt_ds;
            amrex::ParticleReal const x0 = c.x + hh * vx;
            amrex::ParticleReal const y0 = c.y + hh * vy;
            amrex::ParticleReal const t0 = c.t + hh * vt;
            amrex::ParticleReal const scale =
                norm(c.x, c.y, c.t) + norm(m_xmin, m_ymin, 0_prt) +
                amrex::Math::abs(h) * (norm(vx, vy, vt) + amrex::Math::abs(c.pt));
            c.x += h * vx;
            c.y += h * vy;
            c.t += h * vt;
            converged = false;
            for (int i = 0; i < max_iterations && !converged; ++i)
            {
                if (!potential<planar>(j + 1, c, a)) { return false; }

                // solve with the potentials linearized at this position
                amrex::ParticleReal dx = 0_prt, dy = 0_prt, dt = 0_prt;
                bool solved = false;
                for (int k = 0; k < max_iterations && !solved; ++k)
                {
                    amrex::ParticleReal const ux =
                        c.px - (a.ax + a.dax_dx * dx + a.dax_dy * dy + a.dax_dt * dt);
                    amrex::ParticleReal const uy =
                        c.py - (a.ay + a.day_dx * dx + a.day_dy * dy + a.day_dt * dt);
                    amrex::ParticleReal const ut =
                        c.pt + (a.phi + a.dphi_dx * dx + a.dphi_dy * dy + a.dphi_dt * dt);
                    auto const kin1 = kinematic_terms(ux, uy, ut, m_inv_beta);
                    amrex::ParticleReal const g = hh * kin1.inv_pz;
                    amrex::ParticleReal const rt = (t0 - c.t) + hh * kin1.dt_ds - dt;
                    amrex::ParticleReal const rx = (x0 - c.x) + g * ux - dx - g * a.dax_dt * rt;
                    amrex::ParticleReal const ry = (y0 - c.y) + g * uy - dy - g * a.day_dt * rt;
                    amrex::ParticleReal ddx, ddy;
                    solve(1_prt + g * a.dax_dx, g * a.dax_dy, g * a.day_dx, 1_prt + g * a.day_dy,
                          rx, ry, ddx, ddy);
                    dx += ddx;
                    dy += ddy;
                    dt += rt;
                    solved = norm(ddx, ddy, rt) <= tolerance * scale;
                }
                if (!solved) { return false; }
                // the potentials at the position before this correction are used for the kicks
                converged = norm(dx, dy, dt) <= newton_tolerance * scale;
                c.x += dx;
                c.y += dy;
                c.t += dt;
            }
            if (!converged) { return false; }

            // second half of the kick
            amrex::ParticleReal const ux = c.px - a.ax;
            amrex::ParticleReal const uy = c.py - a.ay;
            amrex::ParticleReal const ut = c.pt + a.phi;
            amrex::ParticleReal const g = hh * kinematic_terms(ux, uy, ut, m_inv_beta).inv_pz;
            amrex::ParticleReal const ge = g * (m_inv_beta - ut);
            c.px += g * (ux * a.dax_dx + uy * a.day_dx) - ge * a.dphi_dx + hh * a.daz_dx;
            c.py += g * (ux * a.dax_dy + uy * a.day_dy) - ge * a.dphi_dy + hh * a.daz_dy;
            c.pt += g * (ux * a.dax_dt + uy * a.day_dt) - ge * a.dphi_dt + hh * a.daz_dt;
            return true;
        }

        /** Evaluate the potentials
         *
         * @tparam planar leave out the terms that drive a motion in y: the reference particle
         *         stays in the plane y = 0, also if the samples are not exactly symmetric to it
         * @param j index of the plane
         * @param c coordinates of the particle
         * @param[out] a the potentials
         * @return false if the particle is outside of the map
         */
        template<bool planar = false>
        AMREX_GPU_HOST_DEVICE AMREX_INLINE
        bool potential (int j, FieldMap3DCoordinates const & c, FieldMap3DPotential & a) const
        {
            using namespace amrex::literals; // for _rt and _prt

            Functions f;
            if (!interpolate(m_coefficients, j, c, f)) { return false; }
            int const nf = m_num_functions;

            a = FieldMap3DPotential{};
            if (m_static_factor != 0_prt) {
                a.ax = m_static_factor * f.value[0];
                a.ay = m_static_factor * f.value[1];
                a.dax_dx = m_static_factor * f.dx[0];
                a.dax_dy = m_static_factor * f.dy[0];
                a.day_dx = m_static_factor * f.dx[1];
                a.day_dy = m_static_factor * f.dy[1];
                a.daz_dx = m_static_factor * f.dx[2];
                a.daz_dy = m_static_factor * f.dy[2];
            }
            if (m_k > 0_prt) {
                int const e = nf - (m_has_scalar ? 4 : 3);
                auto const [sin_psi, cos_psi] =
                    amrex::Math::sincos(m_k * c.t + m_planes[j].phase);
                amrex::ParticleReal const s = -m_electric_factor * sin_psi / m_k;
                amrex::ParticleReal const ds_dt = -m_electric_factor * cos_psi;
                a.ax += s * f.value[e];
                a.ay += s * f.value[e+1];
                a.dax_dx += s * f.dx[e];
                a.dax_dy += s * f.dy[e];
                a.dax_dt = ds_dt * f.value[e];
                a.day_dx += s * f.dx[e+1];
                a.day_dy += s * f.dy[e+1];
                a.day_dt = ds_dt * f.value[e+1];
                a.daz_dx += s * f.dx[e+2];
                a.daz_dy += s * f.dy[e+2];
                a.daz_dt = ds_dt * f.value[e+2];
                if (m_has_scalar) {
                    amrex::ParticleReal const p = m_electric_factor * cos_psi;
                    a.phi = p * f.value[e+3];
                    a.dphi_dx = p * f.dx[e+3];
                    a.dphi_dy = p * f.dy[e+3];
                    a.dphi_dt = -m_electric_factor * m_k * sin_psi * f.value[e+3];
                }
            } else if (m_has_scalar) {
                a.phi = m_electric_factor * (m_planes[j].potential + f.value[nf-1]);
                a.dphi_dx = m_electric_factor * f.dx[nf-1];
                a.dphi_dy = m_electric_factor * f.dy[nf-1];
            }
            if constexpr (planar) {
                a.ay = a.day_dx = a.day_dy = a.day_dt = 0_prt;
                a.dax_dy = a.daz_dy = a.dphi_dy = 0_prt;
            }
            return true;
        }

        /** Values and transverse derivatives of the functions on the grid, @see FieldMap::plane:
         *  the static vector potential, followed by the potentials of the electric field */
        struct Functions
        {
            static constexpr int max = 7; //!< largest number of functions
            amrex::ParticleReal value[max] = {};
            amrex::ParticleReal dx[max] = {};
            amrex::ParticleReal dy[max] = {};
        };

        /** Interpolate the functions on the grid in a plane
         *
         * @param coefficients B-spline coefficients of all planes
         * @param j index of the plane
         * @param c coordinates of the particle
         * @param[out] f the functions, which must be zero
         * @return false if the particle is outside of the map
         */
        AMREX_GPU_HOST_DEVICE AMREX_INLINE
        bool interpolate (
            amrex::ParticleReal const * coefficients,
            int j,
            FieldMap3DCoordinates const & c,
            Functions & f
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const fx = (c.x - m_xmin) * m_inv_dx;
            amrex::ParticleReal const fy = (c.y - m_ymin) * m_inv_dy;
            bool const inside =
                fx >= 0_prt && fx <= static_cast<amrex::ParticleReal>(m_nx - 1) &&
                fy >= 0_prt && fy <= static_cast<amrex::ParticleReal>(m_ny - 1);
            if (!inside) { return false; }  // also true for a position that is not a number

            int const ix = amrex::min(static_cast<int>(fx), m_nx - 2);
            int const iy = amrex::min(static_cast<int>(fy), m_ny - 2);
            amrex::ParticleReal wx[4], dwx[4], wy[4], dwy[4];
            weights(fx - static_cast<amrex::ParticleReal>(ix), m_inv_dx, wx, dwx);
            weights(fy - static_cast<amrex::ParticleReal>(iy), m_inv_dy, wy, dwy);

            int const nf = m_num_functions;
            amrex::ParticleReal const * const plane =
                coefficients + static_cast<long>(j) * m_plane_size;
            for (int kx = 0; kx < 4; ++kx)
            {
                amrex::ParticleReal line[Functions::max] = {}, dline[Functions::max] = {};
                for (int ky = 0; ky < 4; ++ky) {
                    amrex::ParticleReal const * const v =
                        plane + ((ix + kx) * (m_ny + 2) + iy + ky) * nf;
                    for (int i = 0; i < nf; ++i) {
                        line[i] += wy[ky] * v[i];
                        dline[i] += dwy[ky] * v[i];
                    }
                }
                for (int i = 0; i < nf; ++i) {
                    f.value[i] += wx[kx] * line[i];
                    f.dx[i] += dwx[kx] * line[i];
                    f.dy[i] += wx[kx] * dline[i];
                }
            }
            return true;
        }

        /** Rotate the spin by its precession in the field at a position
         *
         * @param j index of the plane
         * @param length length of the precession in m
         * @param c coordinates of the particle, inside of the map
         * @param a the potentials at this position
         * @param gyro_anomaly gyromagnetic anomaly
         * @param[in,out] sx,sy,sz the spin
         */
        AMREX_GPU_HOST_DEVICE AMREX_INLINE
        void precess (
            int j,
            amrex::ParticleReal length,
            FieldMap3DCoordinates const & c,
            FieldMap3DPotential const & a,
            amrex::ParticleReal gyro_anomaly,
            amrex::ParticleReal & AMREX_RESTRICT sx,
            amrex::ParticleReal & AMREX_RESTRICT sy,
            amrex::ParticleReal & AMREX_RESTRICT sz
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // derivatives in z of the potentials that are not part of the equations of motion
            Functions f;
            interpolate(m_derivatives, j, c, f);
            int const nf = m_num_functions;
            amrex::ParticleReal dax_dz = 0_prt, day_dz = 0_prt, dphi_dz = 0_prt;
            if (m_static_factor != 0_prt) {
                dax_dz = m_static_factor * f.value[0];
                day_dz = m_static_factor * f.value[1];
            }
            if (m_k > 0_prt) {
                int const e = nf - (m_has_scalar ? 4 : 3);
                auto const [sin_psi, cos_psi] =
                    amrex::Math::sincos(m_k * c.t + m_planes[j].phase);
                amrex::ParticleReal const s = -m_electric_factor * sin_psi / m_k;
                dax_dz += s * f.value[e];
                day_dz += s * f.value[e+1];
                if (m_has_scalar) { dphi_dz = m_electric_factor * cos_psi * f.value[e+3]; }
            } else if (m_has_scalar) {
                dphi_dz = m_electric_factor * f.value[nf-1];
            }

            // the fields q B/(m c) and q E/(m c^2) in 1/m
            amrex::ParticleReal const bg = m_beta_gamma;
            amrex::ParticleReal const bx = bg * (a.daz_dy - day_dz);
            amrex::ParticleReal const by = bg * (dax_dz - a.daz_dx);
            amrex::ParticleReal const bz = bg * (a.day_dx - a.dax_dy);
            amrex::ParticleReal const ex = -bg * (a.dphi_dx + a.dax_dt);
            amrex::ParticleReal const ey = -bg * (a.dphi_dy + a.day_dt);
            amrex::ParticleReal const ez = -bg * (dphi_dz + a.daz_dt);

            // direction of the kinetic momentum, and energy
            amrex::ParticleReal const ux = c.px - a.ax;
            amrex::ParticleReal const uy = c.py - a.ay;
            amrex::ParticleReal const ut = c.pt + a.phi;
            amrex::ParticleReal const uz = kinematic_terms(ux, uy, ut, m_inv_beta).pz;
            amrex::ParticleReal const inv_u = 1_prt / std::sqrt(ux * ux + uy * uy + uz * uz);
            amrex::ParticleReal const gamma = m_gamma - ut * bg;

            amrex::ParticleReal omega_x, omega_y, omega_z;
            tbmt_precession_vector(
                0_prt, ux * inv_u, uy * inv_u, uz * inv_u, gamma, 0_prt, gyro_anomaly,
                bx, by, bz, ex, ey, ez, omega_x, omega_y, omega_z);
            rotate_spin(
                length * omega_x, length * omega_y, length * omega_z, sx, sy, sz);
        }

        /** The static magnetic field at a position, in T
         *
         * The pusher must be prepared for spin tracking, @see m_derivatives.
         *
         * @param j index of the plane
         * @param c coordinates of the particle
         * @param[out] bx,by,bz the field, zero outside of the map
         */
        AMREX_GPU_HOST_DEVICE AMREX_INLINE
        void magnetic_field (
            int j,
            FieldMap3DCoordinates const & c,
            amrex::ParticleReal & AMREX_RESTRICT bx,
            amrex::ParticleReal & AMREX_RESTRICT by,
            amrex::ParticleReal & AMREX_RESTRICT bz
        ) const
        {
            bx = by = bz = amrex::ParticleReal(0);
            Functions a, da_dz;
            if (!interpolate(m_coefficients, j, c, a)) { return; }
            interpolate(m_derivatives, j, c, da_dz);
            bx = m_bscale * (a.dy[2] - da_dz.value[1]);
            by = m_bscale * (da_dz.value[0] - a.dx[2]);
            bz = m_bscale * (a.dx[1] - a.dy[0]);
        }

        /** Values and derivatives of the four cubic B-splines in an interval
         *
         * @param u position in the interval, 0 <= u <= 1
         * @param inv_h inverse length of the interval
         * @param[out] w values
         * @param[out] dw derivatives
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static void weights (
            amrex::ParticleReal u,
            amrex::ParticleReal inv_h,
            amrex::ParticleReal (&w)[4],
            amrex::ParticleReal (&dw)[4]
        )
        {
            using namespace amrex::literals; // for _rt and _prt

            constexpr amrex::ParticleReal sixth = 1_prt / 6_prt;
            amrex::ParticleReal const v = 1_prt - u;
            w[0] = sixth * v * v * v;
            w[1] = sixth * ((3_prt * u - 6_prt) * u * u + 4_prt);
            w[2] = sixth * ((3_prt * v - 6_prt) * v * v + 4_prt);
            w[3] = sixth * u * u * u;
            amrex::ParticleReal const hi = 0.5_prt * inv_h;
            dw[0] = -hi * v * v;
            dw[1] = hi * (3_prt * u - 4_prt) * u;
            dw[2] = -hi * (3_prt * v - 4_prt) * v;
            dw[3] = hi * u * u;
        }

        /** Exact rotation of the coordinate plane around the y axis, in a region without field
         *
         * This is the map of @see PRot.
         *
         * @param[in,out] c coordinates, with px relative to the reference orbit
         * @param angle0 angle of the reference orbit to the z axis before the rotation
         * @param angle1 angle of the reference orbit to the z axis after the rotation
         * @param inv_beta 1/beta of the reference particle
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static void rotate (
            FieldMap3DCoordinates & c,
            amrex::ParticleReal angle0,
            amrex::ParticleReal angle1,
            amrex::ParticleReal inv_beta
        )
        {
            auto const [sin0, cos0] = amrex::Math::sincos(angle0);
            auto const [sin_theta, cos_theta] = amrex::Math::sincos(angle1 - angle0);

            amrex::ParticleReal const ux = c.px + sin0;
            amrex::ParticleReal const pz = kinematic_terms(ux, c.py, c.pt, inv_beta).pz;
            amrex::ParticleReal const f = c.x / (pz * cos_theta - ux * sin_theta);
            c.x = pz * f;
            c.y += c.py * sin_theta * f;
            c.t += (inv_beta - c.pt) * sin_theta * f;
            c.px = c.px * cos_theta + (pz - cos0) * sin_theta;
        }

        /** Solve a system of two linear equations: a00 x + a01 y = b0, a10 x + a11 y = b1 */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static void solve (
            amrex::ParticleReal a00, amrex::ParticleReal a01,
            amrex::ParticleReal a10, amrex::ParticleReal a11,
            amrex::ParticleReal b0, amrex::ParticleReal b1,
            amrex::ParticleReal & x, amrex::ParticleReal & y
        )
        {
            amrex::ParticleReal const inv_det = amrex::ParticleReal(1) / (a00 * a11 - a01 * a10);
            x = (b0 * a11 - b1 * a01) * inv_det;
            y = (b1 * a00 - b0 * a10) * inv_det;
        }

        /** Sum of absolute values */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static amrex::ParticleReal
        norm (amrex::ParticleReal a, amrex::ParticleReal b, amrex::ParticleReal c)
        {
            return amrex::Math::abs(a) + amrex::Math::abs(b) + amrex::Math::abs(c);
        }

        amrex::ParticleReal m_bscale; //! scaling factor for the magnetic field
        amrex::ParticleReal m_escale; //! scaling factor for the electric or RF field in 1/m
        amrex::ParticleReal m_freq; //! RF frequency in Hz, or zero for a static electric field
        amrex::ParticleReal m_phase; //! RF driven phase in deg
        bool m_follow_orbit; //! does the reference particle follow its orbit in the field?
        amrex::ParticleReal m_x_in; //! position of the reference particle at the entrance in m
        amrex::ParticleReal m_phi_in; //! angle of the reference particle at the entrance in deg
        int m_int_order; //! order used for the symplectic integration (2 or 4)
        int m_mapsteps; //! number of integration steps per slice

        // the grid
        int m_nx = 0, m_ny = 0; //! number of samples
        amrex::ParticleReal m_xmin = 0, m_ymin = 0; //! position of the first sample in m
        amrex::ParticleReal m_inv_dx = 0, m_inv_dy = 0; //! inverse distance of the samples in 1/m

        //! m_num_steps + 1 planes, and their B-spline coefficients;
        //! non-owning, device-copyable; valid for the launch they were prepared for
        FieldMap3DPlane const * m_planes = nullptr;
        amrex::ParticleReal const * m_coefficients = nullptr;
        //! derivatives of the coefficients in z, only prepared for spin tracking
        amrex::ParticleReal const * m_derivatives = nullptr;

        // Computed during the reference-particle push and consumed during the particle push.
        // mutable: written by the const reference push before the element is copied
        // into the particle-push functor.
        mutable int m_num_steps = 0; //! number of steps in the slice, zero without a length
        mutable amrex::ParticleReal m_static_factor = 0; //! bscale * q/p0 in 1/(T m)
        mutable amrex::ParticleReal m_electric_factor = 0; //! escale/(beta*gamma) in 1/m
        mutable amrex::ParticleReal m_k = 0; //! RF wavenumber in 1/m, zero without an RF field
        mutable int m_num_functions = 0; //! number of functions, @see FieldMap::plane
        mutable int m_plane_size = 0; //! number of coefficients per plane
        mutable bool m_has_scalar = false; //! is there a scalar potential?
        mutable amrex::ParticleReal m_gamma = 1; //! gamma before the slice
        mutable amrex::ParticleReal m_beta_gamma = 0; //! beta*gamma before the slice
        mutable amrex::ParticleReal m_inv_beta = 1; //! 1/beta before the slice
        mutable amrex::ParticleReal m_inv_beta_out = 1; //! 1/beta after the slice
        mutable amrex::ParticleReal m_momentum_ratio = 1; //! momentum before/after the slice
        mutable FieldMap3DCoordinates m_ref_in; //! reference particle in the map, before the slice
        mutable FieldMap3DCoordinates m_ref_out; //! reference particle in the map, after the slice
        mutable bool m_rotate_in = false; //! the slice starts with a rotated frame
        mutable bool m_rotate_out = false; //! the slice ends with a rotated frame
        mutable amrex::ParticleReal m_angle_in = 0; //! angle of the reference orbit in rad
        mutable amrex::ParticleReal m_angle_out = 0; //! angle of the reference orbit in rad
    };

    /** A 3D field map: the canonical element that owns its field.
     *
     * Particles are tracked through a static magnetic field and a static electric field or an RF
     * field, which can overlap. They are given on a uniform 3D grid.
     */
    struct FieldMap3DGPU
    : public mixin::BeamOptic<FieldMap3DGPU>,
      public mixin::LinearTransport<FieldMap3DGPU>,
      public FieldMap3DPusher
    {
        /** Symplectic tracking in a field on a 3D grid
         *
         * The grid spans the element from its entrance to its exit. The field is interpolated
         * through its potentials, @see FieldMap, and integrated with the exact
         * Hamiltonian, @see FieldMap3DPusher::step.
         *
         * By default, the reference particle moves on a straight line, the axis of the map, and
         * only its energy and time change. With follow_orbit, it follows its orbit in the
         * horizontal plane, and the coordinates of the beam are relative to it at the entrance
         * and at the exit of the element. Then, the field must vanish at both ends.
         *
         * @param ds length of the map in m
         * @param map samples of the field, shared with copies of this element
         * @param bscale Scaling factor of the magnetic field; the scaled field is in T
         * @param escale Scaling factor of the electric or RF field; the scaled fields are
         *        E q/(m c^2) and c B q/(m c^2) in 1/m
         * @param freq RF frequency in Hz, or zero for a static electric field
         * @param phase RF driven phase in deg: the fields are E(x,y,z) cos(2 pi freq t + phase)
         *        and B(x,y,z) sin(2 pi freq t + phase)
         * @param follow_orbit does the reference particle follow its orbit in the field?
         * @param x_in horizontal position of the reference particle in the map at the entrance
         *        in m, with follow_orbit
         * @param phi_in horizontal angle of the reference particle to the axis of the map at the
         *        entrance in deg, with follow_orbit
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param aperture_x horizontal half-aperture in m
         * @param aperture_y vertical half-aperture in m
         * @param int_order order used for the symplectic integration (2 or 4)
         * @param mapsteps number of integration steps per slice
         * @param nslice number of slices used for the application of space charge
         */
        FieldMap3DGPU (
            amrex::ParticleReal ds,
            std::shared_ptr<FieldMap const> map,
            amrex::ParticleReal bscale = DEFAULT_scale,
            amrex::ParticleReal escale = DEFAULT_scale,
            amrex::ParticleReal freq = DEFAULT_freq,
            amrex::ParticleReal phase = DEFAULT_phase,
            bool follow_orbit = DEFAULT_follow_orbit,
            amrex::ParticleReal x_in = DEFAULT_x_in,
            amrex::ParticleReal phi_in = DEFAULT_phi_in,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            amrex::ParticleReal aperture_x = DEFAULT_aperture_x,
            amrex::ParticleReal aperture_y = DEFAULT_aperture_y,
            int int_order = DEFAULT_int_order,
            int mapsteps = DEFAULT_mapsteps,
            int nslice = DEFAULT_nslice
        );

        /** Reject options that the element cannot run with */
        void check () const;

        /** Push all particles */
        using mixin::BeamOptic<FieldMap3DGPU>::operator();

        /** This pushes the reference particle.
         *
         * This also prepares the planes of the field for the particle push, and the linear map.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST
        void operator() (RefPart & AMREX_RESTRICT refpart) const;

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
         * @param spin also prepare for a push of the spin?
         * @return a pusher holding execution-space views of the field
         */
        [[nodiscard]] FieldMap3DPusher
        make_particle_pusher (RefPart const & refpart, bool spin = true) const;

        /** The samples of the field */
        [[nodiscard]] FieldMap const & field () const { return *m_field; }

        /** Release device storage; host configuration survives for reuse */
        void finalize ()
        {
            m_plane_data.release_gpu();
            m_coefficient_data.release_gpu();
            m_derivative_data.release_gpu();
        }

    private:
        /** Prepare the planes between the integration steps
         *
         * @param z0 position of the first plane in m
         * @param length distance to the last plane in m
         * @param t time c*t of the reference particle at the first plane in m
         * @return a pusher holding host views of the field
         */
        FieldMap3DPusher
        prepare_planes (amrex::ParticleReal z0, amrex::ParticleReal length, double t) const;

        /** A 6x6 matrix for x, y, t, px, py, pt, in double precision */
        using LinearMap = std::array<std::array<double, 6>, 6>;

        /** Advance the reference particle through the prepared planes
         *
         * @param pusher a pusher with host views of the field
         * @param[in,out] ref the reference particle in the map
         * @param[in,out] linear the linear map to advance, or a null pointer
         */
        void track_orbit (
            FieldMap3DPusher const & pusher,
            FieldMap3DCoordinates & ref,
            LinearMap * linear
        ) const;

        /** Set the momentum of the reference particle to which the fields are relative
         *
         * @param gamma relativistic gamma
         * @param beta_gamma relativistic beta*gamma
         * @param qm_ratio charge to mass ratio in C/kg
         */
        void set_momentum (
            amrex::ParticleReal gamma,
            amrex::ParticleReal beta_gamma,
            amrex::ParticleReal qm_ratio
        ) const;

        /** Find the reference orbit between two slices in static fields, from the entrance
         *
         * @param z position in the map in m
         * @param refpart reference particle at this position
         * @return coordinates in the map
         */
        FieldMap3DCoordinates
        static_orbit (amrex::ParticleReal z, RefPart const & refpart) const;

        std::shared_ptr<FieldMap const> m_field; //! samples of the field

        // mutable: written by the const reference push, and read by the particle push
        mutable amrex::Gpu::TrackedVector<FieldMap3DPlane> m_plane_data{0u};
        mutable amrex::Gpu::TrackedVector<amrex::ParticleReal> m_coefficient_data{0u};
        mutable amrex::Gpu::TrackedVector<amrex::ParticleReal> m_derivative_data{0u};
        mutable std::vector<double> m_plane_positions; //! from 0 to 1, @see FieldMap::plane
        mutable Map6x6 m_map = Map6x6::Identity(); //! linearized map

        // reference orbit after the last slice, for the next one
        mutable amrex::ParticleReal m_orbit_z = -1; //! position in the map in m
        mutable FieldMap3DCoordinates m_orbit; //! coordinates in the map
    };

    /** FieldMap3D: GPU state plus common host-only metadata */
    using FieldMap3D = Element<FieldMap3DGPU>;

} // namespace impactx

IMPACTX_PUSH_EXTERN_TEMPLATE(impactx::elements::FieldMap3DGPU)

#endif // IMPACTX_FIELDMAP3D_H
