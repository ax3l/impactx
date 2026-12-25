/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_ELECTRONCLOUD_CLOUD_ELECTRONS_H
#define IMPACTX_PARTICLES_ELECTRONCLOUD_CLOUD_ELECTRONS_H

#include "PipePoisson.H"
#include "SecondaryEmission.H"
#include "particles/spacecharge/BeamPipe.H"

#include <ablastr/constant.H>

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_Random.H>

#include <array>
#include <cmath>
#include <limits>
#include <vector>


namespace impactx::particles::electroncloud
{
    /** The macro-electrons on this MPI rank, in the memory of the host
     *
     * The components are the position x, y in m, the velocity ux, uy, uz in units of c, and the
     * number of electrons per m of the beam pipe.
     */
    struct ElectronState
    {
        static constexpr int num_components = 6; //! x, y, ux, uy, uz, w
        std::array<std::vector<double>, num_components> m_data;
    };

    /** Motion of electrons in a uniform magnetic field, for a given time step
     *
     * The electric field is constant during a time step. It is applied at once in the middle of
     * the step, so that the motion from step to step is exact if the electric field is uniform:
     * for the drift of the electrons, a step can have many gyrations.
     */
    struct Gyration
    {
        amrex::Real m_omega = 0; //! gyration angle per c dt in 1/m
        amrex::Real m_direction[3] = {}; //! unit vector along the magnetic field
        amrex::Real m_sin_half = 0; //! sine of half of the gyration angle in a step
        amrex::Real m_cos_half = 1; //! cosine of half of the gyration angle in a step
        amrex::Real m_filter = 1; //! part of the perpendicular kick that changes the velocity
        amrex::Real m_shift = 0; //! change of the position by the rest of this kick in m

        /** No magnetic field */
        Gyration () = default;

        /** Prepare the motion in a magnetic field
         *
         * @param magnetic_field components x, y, z in T
         * @param step time step c dt in m
         */
        Gyration (std::array<amrex::ParticleReal, 3> const & magnetic_field, double step);

        /** Apply the change of the velocity by an electric field
         *
         * @param[in] dux,duy change of the velocity without a magnetic field
         * @param[in,out] x,y position in m
         * @param[out] du change of the velocity
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void kick (
            amrex::Real dux, amrex::Real duy,
            amrex::Real & x, amrex::Real & y, amrex::Real (&du)[3]
        ) const
        {
            du[0] = dux;
            du[1] = duy;
            du[2] = 0;
            if (m_omega == amrex::Real(0)) { return; }

            amrex::Real const * const b = m_direction;
            amrex::Real const parallel = dux * b[0] + duy * b[1];
            x -= m_shift * duy * b[2];
            y += m_shift * dux * b[2];
            for (int l = 0; l < 3; ++l) {
                amrex::Real const along = parallel * b[l];
                du[l] = along + m_filter * (du[l] - along);
            }
        }

        /** Move an electron in the magnetic field
         *
         * @param[in,out] x,y position in m
         * @param[in,out] u velocity in units of c
         * @param[in] step time c dt in m
         * @param[in] sin_half,cos_half sine and cosine of half of the gyration angle in this time
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void move (
            amrex::Real & x, amrex::Real & y, amrex::Real (&u)[3],
            amrex::Real step, amrex::Real sin_half, amrex::Real cos_half
        ) const
        {
            using namespace amrex::literals;

            if (m_omega == 0.0_rt) {
                x += u[0] * step;
                y += u[1] * step;
                return;
            }

            amrex::Real const * const b = m_direction;
            amrex::Real const parallel = u[0] * b[0] + u[1] * b[1] + u[2] * b[2];
            amrex::Real const cross[3] = {
                u[1] * b[2] - u[2] * b[1],
                u[2] * b[0] - u[0] * b[2],
                u[0] * b[1] - u[1] * b[0]
            };
            amrex::Real const sine = 2.0_rt * sin_half * cos_half;
            amrex::Real const one_minus_cosine = 2.0_rt * sin_half * sin_half;
            amrex::Real change[3];
            for (int l = 0; l < 3; ++l) {
                amrex::Real const along = parallel * b[l];
                amrex::Real const perpendicular = u[l] - along;
                change[l] = along * step +
                    (perpendicular * sine - cross[l] * one_minus_cosine) / m_omega;
                u[l] -= perpendicular * one_minus_cosine + cross[l] * sine;
            }
            x += change[0];
            y += change[1];
        }

        /** Move an electron for a full time step, or not at all if the step is zero */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void move (
            amrex::Real & x, amrex::Real & y, amrex::Real (&u)[3], amrex::Real step
        ) const
        {
            if (step == amrex::Real(0)) { return; }
            move(x, y, u, step, m_sin_half, m_cos_half);
        }

        /** Move an electron for a part of a time step */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void move_part (
            amrex::Real & x, amrex::Real & y, amrex::Real (&u)[3], amrex::Real step
        ) const
        {
            amrex::Real const half = amrex::Real(0.5) * m_omega * step;
            move(x, y, u, step, std::sin(half), std::cos(half));
        }
    };

    /** The macro-electrons on this MPI rank, which move in a beam pipe */
    class CloudElectrons
    {
    public:
        /** New electrons in a time step, on this MPI rank */
        struct Sources
        {
            int m_num_wall = 0; //! number of macro-electrons from the wall
            int m_num_gas = 0; //! number of macro-electrons from the residual gas
            amrex::Real m_wall_weight = 0; //! electrons per m for each of them
            amrex::Real m_gas_weight = 0;

            //! charge of the beam at the nodes in arbitrary units, for the electrons from the gas
            amrex::Real const * m_gas_nodes = nullptr;
            amrex::Real m_gas_sum = 0; //! sum of these charges
        };

        /** Data for the kernels on the device */
        struct View
        {
            amrex::Real * AMREX_RESTRICT m_x; //! horizontal position in m
            amrex::Real * AMREX_RESTRICT m_y; //! vertical position in m
            amrex::Real * AMREX_RESTRICT m_ux; //! horizontal velocity in units of c
            amrex::Real * AMREX_RESTRICT m_uy; //! vertical velocity in units of c
            amrex::Real * AMREX_RESTRICT m_uz; //! longitudinal velocity in units of c
            amrex::Real * AMREX_RESTRICT m_w; //! electrons per m, zero for lost electrons

            PipeMesh m_mesh;
            spacecharge::BeamPipe m_pipe;
            SecondaryEmission m_wall;
            Gyration m_gyration;
            amrex::Real m_half_mc2; //! half of the rest energy of an electron in eV

            /** Change the velocity of an electron and move it
             *
             * Electrons that hit the wall are absorbed or replaced by an emitted electron.
             *
             * @tparam is_shared are there other threads that add to the same sums?
             * @param[in] i index of the electron
             * @param[in] phi change of the velocity at the nodes, as a potential
             * @param[in] step time step c dt in m
             * @param[in,out] sums number of electrons per m that hit the wall, and energy in eV/m
             *                     that stays there
             * @param[in] engine random number generator
             */
            template <bool is_shared>
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void push (
                long i,
                amrex::Real const * AMREX_RESTRICT phi,
                amrex::Real step,
                amrex::Real * AMREX_RESTRICT sums,
                amrex::RandomEngine const & engine
            ) const
            {
                using namespace amrex::literals;

                if (m_w[i] <= 0.0_rt) { return; }

                amrex::Real const x_0 = m_x[i], y_0 = m_y[i];
                amrex::Real x = x_0, y = y_0;
                amrex::Real u[3] = {m_ux[i], m_uy[i], m_uz[i]};
                amrex::Real du[3];
                kick(phi, x, y, du);
                for (int l = 0; l < 3; ++l) { u[l] += du[l]; }
                m_gyration.move(x, y, u, step);
                if (m_pipe.is_inside(x, y)) {
                    save(i, x, y, u);
                    return;
                }

                // The electron hits the wall after a part of this step. At this time, it did not
                // get the whole kick for the time from half a step before to half a step after it.
                amrex::Real nx = 0, ny = 0;
                amrex::Real const part = find_wall(x_0, y_0, x, y, nx, ny);
                amrex::Real speed_2 = 0;
                for (int l = 0; l < 3; ++l) {
                    u[l] += (part - 0.5_rt) * du[l];
                    speed_2 += u[l] * u[l];
                }
                amrex::Real const energy = m_half_mc2 * speed_2;
                amrex::Real const w = m_w[i];
                m_w[i] = 0.0_rt;
                add<is_shared>(&sums[0], w);
                add<is_shared>(&sums[1], w * energy);
                if (!m_wall.m_emits || !(energy > 0.0_rt)) { return; }

                amrex::Real const cos_angle = amrex::min(
                    1.0_rt, std::abs(u[0] * nx + u[1] * ny) / std::sqrt(speed_2));
                auto const yields = m_wall.yields(energy, cos_angle);
                amrex::Real const emitted_energy = m_wall.random_energy(energy, yields, engine);
                m_w[i] = w * yields.total();
                add<is_shared>(&sums[1], -m_w[i] * emitted_energy);
                emit(emitted_energy, nx, ny, u, engine);
                start(i, x, y, u, phi, part, step);
            }

            /** Create an electron on the wall, with the energy of electrons from lost particles
             *
             * @param[in] i index of the electron
             * @param[in] w electrons per m
             * @param[in] phi change of the velocity at the nodes, as a potential
             * @param[in] step time step c dt in m
             * @param[in] engine random number generator
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void create_at_wall (
                long i, amrex::Real w, amrex::Real const * AMREX_RESTRICT phi, amrex::Real step,
                amrex::RandomEngine const & engine
            ) const
            {
                using namespace amrex::literals;
                using ablastr::constant::math::pi;

                // random position on the wall with a uniform density per length
                amrex::Real const a = m_pipe.m_aperture_x;
                amrex::Real const b = m_pipe.m_aperture_y;
                amrex::Real x = 0, y = 0, nx = 0, ny = 0;
                if (m_pipe.m_shape == spacecharge::BeamPipeShape::elliptical)
                {
                    amrex::Real sine = 0, cosine = 1;
                    for (int trial = 0; trial < SecondaryEmission::max_trials; ++trial) {
                        amrex::Real const angle = 2.0_rt * pi * amrex::Random(engine);
                        sine = std::sin(angle);
                        cosine = std::cos(angle);
                        amrex::Real const length = std::hypot(a * sine, b * cosine);
                        if (amrex::Random(engine) * amrex::max(a, b) <= length) { break; }
                    }
                    x = inside * a * cosine;
                    y = inside * b * sine;
                    amrex::Real const norm = std::hypot(b * cosine, a * sine);
                    nx = -b * cosine / norm;
                    ny = -a * sine / norm;
                }
                else
                {
                    amrex::Real const side = amrex::Random(engine) < 0.5_rt ? 1.0_rt : -1.0_rt;
                    amrex::Real const along = 2.0_rt * amrex::Random(engine) - 1.0_rt;
                    if (amrex::Random(engine) * (a + b) < b) {
                        x = inside * side * a;
                        y = inside * along * b;
                        nx = -side;
                    } else {
                        x = inside * along * a;
                        y = inside * side * b;
                        ny = -side;
                    }
                }

                m_w[i] = w;
                amrex::Real u[3];
                emit(SecondaryEmission::random_primary_energy(engine), nx, ny, u, engine);
                start(i, x, y, u, phi, amrex::Random(engine), step);
            }

            /** Create an electron at rest at the position of a beam particle
             *
             * @param[in] i index of the electron
             * @param[in] sources the new electrons
             * @param[in] phi change of the velocity at the nodes, as a potential
             * @param[in] step time step c dt in m
             * @param[in] engine random number generator
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void create_from_gas (
                long i, Sources const & sources, amrex::Real const * AMREX_RESTRICT phi,
                amrex::Real step, amrex::RandomEngine const & engine
            ) const
            {
                using namespace amrex::literals;

                // random node with the distribution of the beam
                amrex::Real const target = amrex::Random(engine) * std::abs(sources.m_gas_sum);
                amrex::Real sum = 0;
                long node = 0;
                for (long k = 0; k < m_mesh.size() && sum <= target; ++k) {
                    amrex::Real const value = std::abs(sources.m_gas_nodes[k]);
                    if (value > 0.0_rt) { node = k; }
                    sum += value;
                }
                amrex::Real const i_x = static_cast<amrex::Real>(node % m_mesh.num_nodes());
                amrex::Real const i_y = static_cast<amrex::Real>(node / m_mesh.num_nodes());
                amrex::Real x = m_mesh.m_x_lo +
                    (i_x + amrex::Random(engine) - 0.5_rt) / m_mesh.m_inv_hx;
                amrex::Real y = m_mesh.m_y_lo +
                    (i_y + amrex::Random(engine) - 0.5_rt) / m_mesh.m_inv_hy;
                if (!m_pipe.is_inside(x, y)) { to_wall(x, y); }

                m_w[i] = sources.m_gas_weight;
                amrex::Real u[3] = {0.0_rt, 0.0_rt, 0.0_rt};
                start(i, x, y, u, phi, amrex::Random(engine), step);
            }

            /** Add the electron to the nodes
             *
             * @tparam is_shared are there other threads that add to the same nodes?
             * @param[in] i index of the electron
             * @param[in,out] number number of electrons per m at the nodes
             */
            template <bool is_shared>
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void deposit (long i, amrex::Real * AMREX_RESTRICT number) const
            {
                using namespace amrex::literals;

                amrex::Real const w = m_w[i];
                if (w <= 0.0_rt) { return; }

                int ii = 0, jj = 0;
                amrex::Real wx = 0, wy = 0;
                m_mesh.weights(m_x[i], m_y[i], ii, jj, wx, wy);
                amrex::Real * const node = &number[m_mesh.index(ii, jj)];
                int const n = m_mesh.num_nodes();
                add<is_shared>(&node[0], w * (1.0_rt - wx) * (1.0_rt - wy));
                add<is_shared>(&node[1], w * wx * (1.0_rt - wy));
                add<is_shared>(&node[n], w * (1.0_rt - wx) * wy);
                add<is_shared>(&node[n + 1], w * wx * wy);
            }

        private:
            //! rounding errors must not move electrons on the wall out of the beam pipe
            static constexpr amrex::Real inside =
                amrex::Real(1) - amrex::Real(4) * std::numeric_limits<amrex::Real>::epsilon();

            /** Add to a sum */
            template <bool is_shared>
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            static void add (amrex::Real * sum, amrex::Real value)
            {
                if constexpr (is_shared) {
                    amrex::Gpu::Atomic::AddNoRet(sum, value);
                } else {
                    *sum += value;
                }
            }

            /** Save the position and the velocity of an electron */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void save (
                long i, amrex::Real x, amrex::Real y, amrex::Real const (&u)[3]
            ) const
            {
                m_x[i] = x;
                m_y[i] = y;
                m_ux[i] = u[0];
                m_uy[i] = u[1];
                m_uz[i] = u[2];
            }

            /** Change of the velocity by the electric field during a time step */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void kick (
                amrex::Real const * AMREX_RESTRICT phi,
                amrex::Real & x, amrex::Real & y, amrex::Real (&du)[3]
            ) const
            {
                amrex::Real dux = 0, duy = 0;
                m_mesh.electric_field(phi, x, y, dux, duy);
                m_gyration.kick(dux, duy, x, y, du);
            }

            /** Move a position behind the wall to the wall, on the line to the center */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void to_wall (amrex::Real & x, amrex::Real & y) const
            {
                amrex::Real const u = std::abs(x) / m_pipe.m_aperture_x;
                amrex::Real const v = std::abs(y) / m_pipe.m_aperture_y;
                amrex::Real const r = m_pipe.m_shape == spacecharge::BeamPipeShape::elliptical ?
                    std::hypot(u, v) : amrex::max(u, v);
                x *= inside / r;
                y *= inside / r;
            }

            /** Find the position where an electron hits the wall, on a straight line
             *
             * @param[in] x_0,y_0 position in the pipe
             * @param[in,out] x,y position behind the wall, which is moved to the wall
             * @param[out] nx,ny unit vector normal to the wall, into the pipe
             * @return part of the line up to the wall, 0 to 1
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            amrex::Real find_wall (
                amrex::Real x_0, amrex::Real y_0, amrex::Real & x, amrex::Real & y,
                amrex::Real & nx, amrex::Real & ny
            ) const
            {
                using namespace amrex::literals;

                amrex::Real const a = m_pipe.m_aperture_x;
                amrex::Real const b = m_pipe.m_aperture_y;
                amrex::Real const u = x_0 / a, du = x / a - u;
                amrex::Real const v = y_0 / b, dv = y / b - v;
                amrex::Real part = 1.0_rt;
                if (m_pipe.m_shape == spacecharge::BeamPipeShape::elliptical)
                {
                    // (u + part du)^2 + (v + part dv)^2 = 1
                    amrex::Real const p = du * du + dv * dv;
                    amrex::Real const q = u * du + v * dv;
                    amrex::Real const r = amrex::max(1.0_rt - u * u - v * v, 0.0_rt);
                    amrex::Real const root = std::sqrt(q * q + p * r);
                    if (q > 0.0_rt) { part = r / (q + root); }
                    else if (p > 0.0_rt) { part = (root - q) / p; }
                }
                else
                {
                    if (du != 0.0_rt) {
                        part = amrex::min(part, (std::copysign(1.0_rt, du) - u) / du);
                    }
                    if (dv != 0.0_rt) {
                        part = amrex::min(part, (std::copysign(1.0_rt, dv) - v) / dv);
                    }
                }
                part = amrex::Clamp(part, 0.0_rt, 1.0_rt);
                x = x_0 + part * (x - x_0);
                y = y_0 + part * (y - y_0);
                to_wall(x, y);

                if (m_pipe.m_shape == spacecharge::BeamPipeShape::elliptical) {
                    nx = -x / (a * a);
                    ny = -y / (b * b);
                    amrex::Real const norm = std::hypot(nx, ny);
                    nx /= norm;
                    ny /= norm;
                } else if (std::abs(x) * b > std::abs(y) * a) {
                    nx = -std::copysign(1.0_rt, x);
                    ny = 0.0_rt;
                } else {
                    nx = 0.0_rt;
                    ny = -std::copysign(1.0_rt, y);
                }
                return part;
            }

            /** Velocity of an electron that is emitted from the wall, with a cosine law
             *
             * @param[in] energy kinetic energy in eV
             * @param[in] nx,ny unit vector normal to the wall, into the pipe
             * @param[out] u velocity in units of c
             * @param[in] engine random number generator
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void emit (
                amrex::Real energy, amrex::Real nx, amrex::Real ny, amrex::Real (&u)[3],
                amrex::RandomEngine const & engine
            ) const
            {
                using namespace amrex::literals;
                using ablastr::constant::math::pi;

                amrex::Real const speed = std::sqrt(energy / m_half_mc2);
                amrex::Real const sin_angle_2 = amrex::Random(engine);
                amrex::Real const normal = speed * std::sqrt(1.0_rt - sin_angle_2);
                amrex::Real const tangential = speed * std::sqrt(sin_angle_2);
                amrex::Real const azimuth = 2.0_rt * pi * amrex::Random(engine);
                amrex::Real const along = tangential * std::cos(azimuth);
                u[0] = normal * nx - along * ny;
                u[1] = normal * ny + along * nx;
                u[2] = tangential * std::sin(azimuth);
            }

            /** Start an electron during a time step and move it to the end of the step
             *
             * @param[in] i index of the electron
             * @param[in] x,y position in m
             * @param[in] u velocity in units of c
             * @param[in] phi change of the velocity at the nodes, as a potential
             * @param[in] part time of the start as a part of the time step, 0 to 1
             * @param[in] step time step c dt in m
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void start (
                long i, amrex::Real x, amrex::Real y, amrex::Real (&u)[3],
                amrex::Real const * AMREX_RESTRICT phi, amrex::Real part, amrex::Real step
            ) const
            {
                using namespace amrex::literals;

                // The next kick is for the time from half a step before to half a step after the
                // end of this step. This is the rest, which can have both signs.
                amrex::Real x_kick = x, y_kick = y;
                amrex::Real du[3];
                kick(phi, x_kick, y_kick, du);
                for (int l = 0; l < 3; ++l) { u[l] += (0.5_rt - part) * du[l]; }
                m_gyration.move_part(x, y, u, (1.0_rt - part) * step);
                if (!m_pipe.is_inside(x, y)) { to_wall(x, y); }
                save(i, x, y, u);
            }
        };

        /** A beam pipe without electrons
         *
         * @param mesh 2D mesh
         * @param pipe beam pipe
         * @param wall emission of secondary electrons from the wall
         * @param gyration motion in the magnetic field during a time step
         * @param num_pairs number of pairs of electrons on all ranks
         * @param max_new maximum number of new macro-electrons in a time step on this rank
         */
        CloudElectrons (
            PipeMesh const & mesh,
            spacecharge::BeamPipe const & pipe,
            SecondaryEmission const & wall,
            Gyration const & gyration,
            int num_pairs,
            int max_new
        );

        /** Fill the pipe with electrons at rest, or a part of it with the same shape
         *
         * This is a sequence with a low discrepancy (R2, a generalization of the golden ratio),
         * which has less noise than random numbers. The electrons are pairs at (x, y) and
         * (-x, -y): the cloud has no dipole moment. The positions do not depend on the number of
         * MPI ranks.
         *
         * @param size_x,size_y half size of the cloud in m
         * @param line_density number of electrons per m
         */
        void fill (double size_x, double size_y, double line_density);

        /** Replace the electrons on this rank by the ones from an earlier passage */
        void load (ElectronState const & state);

        /** The electrons on this rank, without the lost ones */
        [[nodiscard]] ElectronState state () const;

        /** Deposit the electrons on the mesh */
        void deposit () { push_and_deposit(nullptr, 0, Sources{}); }

        /** Push the electrons, add new ones, then deposit all of them on the mesh
         *
         * @param phi change of the velocity at the nodes, as a potential. Without it, the electrons
         *            are only deposited.
         * @param step time step c dt in m
         * @param sources new electrons in this step
         */
        void push_and_deposit (
            amrex::Real const * phi, amrex::Real step, Sources const & sources);

        /** Keep the weights of the macro-electrons and their number in a useful range
         *
         * With electrons from the wall, the weights become different: few macro-electrons then
         * have most of the electrons. Electrons with a large weight are split, and ones with a
         * small weight are removed at random. All of them then have the same weight. This does not
         * change the number of electrons.
         */
        void control_population ();

        /** Number of electrons per m at the nodes, summed over all MPI ranks. The last two values
         *  are the number of electrons per m that hit the wall in the last time step, and the
         *  energy in eV/m that they left there. */
        [[nodiscard]] amrex::Gpu::DeviceVector<amrex::Real> const & number () const
        {
            return m_number;
        }

    private:
        /** Set the memory for the electrons, without the electrons that are there now */
        void allocate (long capacity);

        /** Number of macro-electrons on this rank after control_population(), which acts if there
         *  are more than twice as many */
        [[nodiscard]] long target () const;

        std::array<amrex::Gpu::DeviceVector<amrex::Real>, ElectronState::num_components> m_data;
        View m_view{};
        int m_num_pairs; //! number of pairs of macro-electrons on all ranks
        int m_max_new; //! maximum number of new macro-electrons in a time step
        long m_num = 0; //! number of macro-electrons, including the lost ones
        int m_steps = 0; //! number of calls to control_population

        amrex::Gpu::DeviceVector<amrex::Real> m_number;
        //! the same for the electrons of each thread
        std::vector<std::vector<amrex::Real>> m_number_threads;
    };

    /** Sum the values of an array on the device over all MPI ranks */
    void
    sum_over_ranks (amrex::Gpu::DeviceVector<amrex::Real> & values);

} // namespace impactx::particles::electroncloud

#endif // IMPACTX_PARTICLES_ELECTRONCLOUD_CLOUD_ELECTRONS_H
