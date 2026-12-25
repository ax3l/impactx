/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "ElectronCloudPush.H"

#include "particles/wakefields/InterpolateLinear1D.H"

#include <ablastr/constant.H>
#include <ablastr/warn_manager/WarnManager.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_OpenMP.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>


namespace impactx::particles::electroncloud
{
namespace
{
    using spacecharge::BeamPipe;
    using spacecharge::BeamPipeShape;
    using wakefields::LinearWeights1D;

    /** Grid in time from the first to the last particle of the beam */
    struct TimeGrid
    {
        int m_num_points; //! number of points
        amrex::Real m_first; //! coordinate t of the first point in m
        amrex::Real m_step; //! distance of the points in m, zero for a beam without a length
        amrex::Real m_inv_step; //! inverse distance of the points, zero for a beam without a length
    };

    TimeGrid
    get_time_grid (ImpactXParticleContainer & pc, int num_steps)
    {
        auto const [x_min, y_min, t_min, x_max, y_max, t_max] = pc.MinAndMaxPositions();
        amrex::ignore_unused(x_min, y_min, x_max, y_max);

        TimeGrid grid{};
        grid.m_num_points = num_steps + 1;
        grid.m_first = static_cast<amrex::Real>(t_min);
        grid.m_step = static_cast<amrex::Real>(t_max - t_min) / static_cast<amrex::Real>(num_steps);
        grid.m_inv_step = grid.m_step > amrex::Real(0) ? amrex::Real(1) / grid.m_step
                                                       : amrex::Real(0);
        return grid;
    }

    /** Sum the values of an array on the device over all MPI ranks */
    void
    sum_over_ranks (amrex::Gpu::DeviceVector<amrex::Real> & values)
    {
        if (amrex::ParallelContext::NProcsSub() == 1) { return; }

        amrex::Gpu::HostVector<amrex::Real> buffer(values.size());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(), buffer.begin());
        amrex::ParallelAllReduce::Sum(
            buffer.data(), static_cast<int>(buffer.size()),
            amrex::ParallelContext::CommunicatorSub());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, buffer.begin(), buffer.end(), values.begin());
    }

    /** Deposit the charge of the beam on the 2D mesh at each point in time
     *
     * @param[in] pc particle container
     * @param[in] mesh 2D mesh
     * @param[in] pipe beam pipe: particles outside of it are not deposited
     * @param[in] grid grid in time
     * @return number of beam particles at the nodes, summed over all MPI ranks. The last value is
     *         the number of particles outside of the pipe.
     */
    amrex::Gpu::DeviceVector<amrex::Real>
    deposit_beam (
        ImpactXParticleContainer & pc,
        PipeMesh const & mesh,
        BeamPipe const & pipe,
        TimeGrid const & grid
    )
    {
        using namespace amrex::literals;

        BL_PROFILE("impactx::electroncloud::deposit_beam");

        long const size = mesh.size();
        amrex::Gpu::DeviceVector<amrex::Real> d_sum(grid.m_num_points * size + 1, 0.0_rt);
        amrex::Real * const sum_ptr = d_sum.data();
        amrex::Real * const outside_ptr = sum_ptr + grid.m_num_points * size;
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                auto const * const AMREX_RESTRICT part_x = soa.GetRealData(RealSoA::x).dataPtr();
                auto const * const AMREX_RESTRICT part_y = soa.GetRealData(RealSoA::y).dataPtr();
                auto const * const AMREX_RESTRICT part_t = soa.GetRealData(RealSoA::t).dataPtr();
                auto const * const AMREX_RESTRICT part_w = soa.GetRealData(RealSoA::w).dataPtr();

                // amrex::For: different particles add to the same nodes
                amrex::For(pti.numParticles(), [=] AMREX_GPU_DEVICE (long ip)
                {
                    auto const x = static_cast<amrex::Real>(part_x[ip]);
                    auto const y = static_cast<amrex::Real>(part_y[ip]);
                    auto const w = static_cast<amrex::Real>(part_w[ip]);
                    if (!pipe.is_inside(x, y)) {
                        amrex::HostDevice::Atomic::Add(outside_ptr, w);
                        return;
                    }

                    int i = 0, j = 0, k = 0;
                    amrex::Real wx = 0, wy = 0, wt = 0;
                    mesh.weights(x, y, i, j, wx, wy);
                    LinearWeights1D(static_cast<amrex::Real>(part_t[ip]), grid.m_num_points,
                                    grid.m_first, grid.m_inv_step, k, wt);
                    for (int dk = 0; dk <= 1; ++dk) {
                        amrex::Real * const node = &sum_ptr[(k + dk) * size + mesh.index(i, j)];
                        amrex::Real const w_k = w * (dk == 0 ? 1.0_rt - wt : wt);
                        int const n = mesh.num_nodes();
                        amrex::HostDevice::Atomic::Add(
                            &node[0], w_k * (1.0_rt - wx) * (1.0_rt - wy));
                        amrex::HostDevice::Atomic::Add(&node[1], w_k * wx * (1.0_rt - wy));
                        amrex::HostDevice::Atomic::Add(&node[n], w_k * (1.0_rt - wx) * wy);
                        amrex::HostDevice::Atomic::Add(&node[n + 1], w_k * wx * wy);
                    }
                });
            }
        }
        sum_over_ranks(d_sum);
        return d_sum;
    }

    /** Sums over the particles of the beam at each point in time */
    struct BeamMoments
    {
        static constexpr int num = 5; //! number of sums: 1, x, y, x^2, y^2

        /** Number of particles at a point in time */
        [[nodiscard]] double number (int k) const { return m_sums[k * num]; }

        /** Mean of x, y, x^2 or y^2 (moment 1 to 4) at a point in time, zero without particles */
        [[nodiscard]] double mean (int k, int moment) const
        {
            return number(k) > 0.0 ? m_sums[k * num + moment] / number(k) : 0.0;
        }

        amrex::Gpu::HostVector<amrex::Real> m_sums; //! the sums for each point in time
    };

    /** Calculate the sums over the beam from the number of particles at the nodes
     *
     * The nodes have the sum over 1, x and y without an error from the linear weights. The
     * squares are only for warnings.
     *
     * @param[in] particles number of particles at the nodes for each point in time
     * @param[in] mesh 2D mesh
     * @param[in] num_points number of points in time
     */
    BeamMoments
    get_moments (
        amrex::Gpu::DeviceVector<amrex::Real> const & particles,
        PipeMesh const & mesh,
        int num_points
    )
    {
        constexpr int num = BeamMoments::num;
        BeamMoments moments;
        moments.m_sums.resize(static_cast<std::size_t>(num_points) * num);

        amrex::Gpu::DeviceVector<amrex::Real> d_sums(moments.m_sums.size());
        amrex::Real * const sums_ptr = d_sums.data();
        amrex::Real const * const particles_ptr = particles.data();
        long const size = mesh.size();
        amrex::ParallelFor(num_points, [=] AMREX_GPU_DEVICE (int k)
        {
            amrex::Real const * const values = &particles_ptr[k * size];
            amrex::Real sums[num] = {};
            for (int j = 0; j < mesh.num_nodes(); ++j) {
                amrex::Real const y = mesh.m_y_lo + static_cast<amrex::Real>(j) / mesh.m_inv_hy;
                for (int i = 0; i < mesh.num_nodes(); ++i) {
                    amrex::Real const x =
                        mesh.m_x_lo + static_cast<amrex::Real>(i) / mesh.m_inv_hx;
                    amrex::Real const v = values[mesh.index(i, j)];
                    sums[0] += v;
                    sums[1] += v * x;
                    sums[2] += v * y;
                    sums[3] += v * x * x;
                    sums[4] += v * y * y;
                }
            }
            for (int l = 0; l < num; ++l) { sums_ptr[k * num + l] = sums[l]; }
        });
        amrex::Gpu::copy(
            amrex::Gpu::deviceToHost, d_sums.begin(), d_sums.end(), moments.m_sums.begin());
        return moments;
    }

    /** The macro-electrons on this MPI rank */
    struct Electrons
    {
        /** Data for the kernels on the device */
        struct View
        {
            amrex::Real * AMREX_RESTRICT m_x; //! horizontal position in m
            amrex::Real * AMREX_RESTRICT m_y; //! vertical position in m
            amrex::Real * AMREX_RESTRICT m_ux; //! horizontal velocity in units of c
            amrex::Real * AMREX_RESTRICT m_uy; //! vertical velocity in units of c
            int * AMREX_RESTRICT m_is_lost; //! did the electron hit the wall?

            PipeMesh m_mesh;
            BeamPipe m_pipe;

            /** Change the velocity and move the electron
             *
             * @param[in] i index of the electron
             * @param[in] phi change of the velocity at the nodes, as a potential
             * @param[in] step duration in m
             */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void push (long i, amrex::Real const * AMREX_RESTRICT phi, amrex::Real step) const
            {
                if (m_is_lost[i]) { return; }

                amrex::Real dux = 0, duy = 0;
                m_mesh.electric_field(phi, m_x[i], m_y[i], dux, duy);
                m_ux[i] += dux;
                m_uy[i] += duy;
                m_x[i] += m_ux[i] * step;
                m_y[i] += m_uy[i] * step;
                if (!m_pipe.is_inside(m_x[i], m_y[i])) { m_is_lost[i] = 1; }
            }

            /** Add the electron to the nodes
             *
             * @tparam is_shared are there other threads that add to the same nodes?
             * @param[in] i index of the electron
             * @param[in,out] number number of macro-electrons at the nodes
             */
            template <bool is_shared>
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            void deposit (long i, amrex::Real * AMREX_RESTRICT number) const
            {
                using namespace amrex::literals;

                if (m_is_lost[i]) { return; }

                int ii = 0, jj = 0;
                amrex::Real wx = 0, wy = 0;
                m_mesh.weights(m_x[i], m_y[i], ii, jj, wx, wy);
                amrex::Real * const node = &number[m_mesh.index(ii, jj)];
                int const n = m_mesh.num_nodes();
                amrex::Real const w[4] = {
                    (1.0_rt - wx) * (1.0_rt - wy), wx * (1.0_rt - wy),
                    (1.0_rt - wx) * wy, wx * wy
                };
                int const offset[4] = {0, 1, n, n + 1};
                for (int l = 0; l < 4; ++l) {
                    if constexpr (is_shared) {
                        amrex::Gpu::Atomic::AddNoRet(&node[offset[l]], w[l]);
                    } else {
                        node[offset[l]] += w[l];
                    }
                }
            }
        };

        /** Electrons at rest with a uniform density
         *
         * This is a sequence with a low discrepancy (R2, a generalization of the golden ratio),
         * which has less noise than random numbers. The electrons are pairs at (x, y) and
         * (-x, -y): the cloud has no dipole moment. The positions do not depend on the number of
         * MPI ranks.
         *
         * @param mesh 2D mesh
         * @param pipe beam pipe
         * @param size_x,size_y half size of the cloud in m
         * @param num_pairs number of pairs of electrons on all ranks
         */
        Electrons (
            PipeMesh const & mesh,
            BeamPipe const & pipe,
            amrex::Real size_x,
            amrex::Real size_y,
            int num_pairs
        )
        {
            using ablastr::constant::math::pi;

            constexpr double g = 1.32471795724474602596; // solution of g^3 = g + 1
            // rounding errors must not move electrons next to the wall out of the beam pipe
            constexpr double inside = 1.0 - 4.0 * std::numeric_limits<amrex::Real>::epsilon();
            int const num_ranks = amrex::ParallelContext::NProcsSub();
            int const rank = amrex::ParallelContext::MyProcSub();
            amrex::Gpu::HostVector<amrex::Real> x, y;
            for (int pair = rank; pair < num_pairs; pair += num_ranks)
            {
                double u = 0.5 + (pair + 1.0) / g;
                double v = 0.5 + (pair + 1.0) / (g * g);
                u -= std::floor(u);
                v -= std::floor(v);
                double px = 2.0 * u - 1.0;
                double py = 2.0 * v - 1.0;
                if (pipe.m_shape == BeamPipeShape::elliptical) {
                    double const r = std::sqrt(u);
                    px = r * std::cos(2.0 * pi * v);
                    py = r * std::sin(2.0 * pi * v);
                }
                for (int sign : {1, -1}) {
                    x.push_back(static_cast<amrex::Real>(sign * inside * px * size_x));
                    y.push_back(static_cast<amrex::Real>(sign * inside * py * size_y));
                }
            }

            m_x.resize(x.size());
            m_y.resize(x.size());
            m_ux.resize(x.size(), amrex::Real(0));
            m_uy.resize(x.size(), amrex::Real(0));
            m_is_lost.resize(x.size(), 0);
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, x.begin(), x.end(), m_x.begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, y.begin(), y.end(), m_y.begin());
            m_view = View{
                m_x.data(), m_y.data(), m_ux.data(), m_uy.data(), m_is_lost.data(), mesh, pipe
            };

            m_number.resize(mesh.size());
#ifndef AMREX_USE_GPU
            m_number_threads.resize(amrex::OpenMP::get_max_threads());
            for (auto & number : m_number_threads) { number.resize(mesh.size()); }
#endif
        }

        /** Push the electrons, then deposit them on the mesh
         *
         * @param phi change of the velocity at the nodes, as a potential. Without it, the
         *            electrons are only deposited.
         * @param step duration in m
         */
        void push_and_deposit (amrex::Real const * phi = nullptr, amrex::Real step = 0)
        {
            using namespace amrex::literals;

            auto const num_electrons = static_cast<long>(m_x.size());
            auto const num_nodes = static_cast<long>(m_number.size());
            amrex::Real * const number = m_number.data();
            View const view = m_view;
#ifdef AMREX_USE_GPU
            amrex::ParallelFor(num_nodes, [=] AMREX_GPU_DEVICE (long i) { number[i] = 0.0_rt; });
            amrex::ParallelFor(num_electrons, [=] AMREX_GPU_DEVICE (long i)
            {
                if (phi) { view.push(i, phi, step); }
                view.deposit<true>(i, number);
            });
            amrex::Gpu::streamSynchronize();
#else
            // each thread has its own copy of the nodes: atomic operations are slow on CPUs
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(static_cast<int>(m_number_threads.size()))
#endif
            {
                auto & own_vector = m_number_threads[amrex::OpenMP::get_thread_num()];
                amrex::Real * const own = own_vector.data();
                std::fill(own_vector.begin(), own_vector.end(), 0.0_rt);
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < num_electrons; ++i) {
                    if (phi) { view.push(i, phi, step); }
                    view.deposit<false>(i, own);
                }
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < num_nodes; ++i) {
                    number[i] = 0.0_rt;
                    for (auto const & part : m_number_threads) { number[i] += part[i]; }
                }
            }
#endif
            sum_over_ranks(m_number);
        }

        amrex::Gpu::DeviceVector<amrex::Real> m_x, m_y, m_ux, m_uy;
        amrex::Gpu::DeviceVector<int> m_is_lost;
        View m_view{};

        //! number of macro-electrons at the nodes, summed over all MPI ranks
        amrex::Gpu::DeviceVector<amrex::Real> m_number;
        //! the same for the electrons of each thread
        std::vector<std::vector<amrex::Real>> m_number_threads;
    };

    /** Change the momenta of the beam in the field of the cloud
     *
     * @param[in,out] pc particle container
     * @param[in] mesh 2D mesh
     * @param[in] pipe beam pipe: particles outside of it are not changed
     * @param[in] grid grid in time
     * @param[in] phi change of the momenta at the nodes for each point in time, as a potential
     */
    void
    push_beam (
        ImpactXParticleContainer & pc,
        PipeMesh const & mesh,
        BeamPipe const & pipe,
        TimeGrid const & grid,
        amrex::Gpu::DeviceVector<amrex::Real> const & phi
    )
    {
        using namespace amrex::literals;

        BL_PROFILE("impactx::electroncloud::push_beam");

        long const size = mesh.size();
        amrex::Real const * const phi_ptr = phi.data();
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                auto const * const AMREX_RESTRICT part_x = soa.GetRealData(RealSoA::x).dataPtr();
                auto const * const AMREX_RESTRICT part_y = soa.GetRealData(RealSoA::y).dataPtr();
                auto const * const AMREX_RESTRICT part_t = soa.GetRealData(RealSoA::t).dataPtr();
                auto * const AMREX_RESTRICT part_px = soa.GetRealData(RealSoA::px).dataPtr();
                auto * const AMREX_RESTRICT part_py = soa.GetRealData(RealSoA::py).dataPtr();

                amrex::ParallelFor(pti.numParticles(), [=] AMREX_GPU_DEVICE (long ip)
                {
                    auto const x = static_cast<amrex::Real>(part_x[ip]);
                    auto const y = static_cast<amrex::Real>(part_y[ip]);
                    if (!pipe.is_inside(x, y)) { return; }

                    int k = 0;
                    amrex::Real wt = 0;
                    LinearWeights1D(static_cast<amrex::Real>(part_t[ip]), grid.m_num_points,
                                    grid.m_first, grid.m_inv_step, k, wt);
                    amrex::Real dpx_0 = 0, dpy_0 = 0, dpx_1 = 0, dpy_1 = 0;
                    mesh.electric_field(&phi_ptr[k * size], x, y, dpx_0, dpy_0);
                    mesh.electric_field(&phi_ptr[(k + 1) * size], x, y, dpx_1, dpy_1);
                    part_px[ip] += static_cast<amrex::ParticleReal>(
                        (1.0_rt - wt) * dpx_0 + wt * dpx_1);
                    part_py[ip] += static_cast<amrex::ParticleReal>(
                        (1.0_rt - wt) * dpy_0 + wt * dpy_1);
                });
            }
        }
        // the potential must exist until the kernels on the device are done
        amrex::Gpu::streamSynchronize();
    }

    /** Warn if the time step or the cells are too large
     *
     * @param moments sums over the particles of the beam
     * @param mesh 2D mesh
     * @param num_points number of points in time
     * @param number_to_kick deflection of an electron per m from the field gradient of the beam,
     *                       for one beam particle and an area of 1 m^2
     * @param step time step in m
     */
    void
    check_resolution (
        BeamMoments const & moments,
        PipeMesh const & mesh,
        int num_points,
        double number_to_kick,
        double step
    )
    {
        // Phase advance of the electrons per step in a round or elliptical beam with a uniform
        // density, which has the half sizes 2 sigma_x and 2 sigma_y.
        double max_phase_advance = 0.0;
        double total = 0.0, total_xx = 0.0, total_yy = 0.0;
        for (int k = 0; k < num_points; ++k) {
            total += moments.number(k);
            total_xx += moments.number(k) * moments.mean(k, 3);
            total_yy += moments.number(k) * moments.mean(k, 4);
        }
        if (total <= 0.0) { return; }
        double const sigma_x = std::sqrt(total_xx / total);
        double const sigma_y = std::sqrt(total_yy / total);
        double const pi = ablastr::constant::math::pi_v<double>;
        double const min_sigma = std::min(sigma_x, sigma_y);
        double const area = 4.0 * pi * min_sigma * 0.5 * (sigma_x + sigma_y);
        for (int k = 0; k < num_points; ++k) {
            max_phase_advance = std::max(
                max_phase_advance, moments.number(k) * std::abs(number_to_kick) / area * step);
        }
        max_phase_advance = std::sqrt(max_phase_advance);

        if (max_phase_advance > 1.0) {
            ablastr::warn_manager::WMRecordWarning(
                "ElectronCloud",
                "The oscillation of the electrons in the beam has less than 6 time steps "
                "per period (" + std::to_string(2.0 * pi / max_phase_advance) + "). "
                "Increase num_steps.",
                ablastr::warn_manager::WarnPriority::high
            );
        }
        if (sigma_x * mesh.m_inv_hx < 1.0 || sigma_y * mesh.m_inv_hy < 1.0) {
            ablastr::warn_manager::WMRecordWarning(
                "ElectronCloud",
                "The rms size of the beam is smaller than a cell of the mesh, which covers the "
                "beam pipe. Increase num_cells.",
                ablastr::warn_manager::WarnPriority::high
            );
        }
    }
} // namespace

    ElectronCloudHistory
    ElectronCloudPush (
        ImpactXParticleContainer & pc,
        ElectronCloudModel const & model,
        std::shared_ptr<PipePoisson const> & solver
    )
    {
        using namespace amrex::literals;
        namespace SI = ablastr::constant::SI;

        ElectronCloudHistory history;
        if (pc.TotalNumberOfParticles(false, false) == 0) { return history; }

        if (!solver || !solver->is_for(model.m_pipe, model.m_num_cells)) {
            solver = std::make_shared<PipePoisson const>(model.m_pipe, model.m_num_cells);
        }
        PipeMesh const mesh = solver->mesh();
        long const size = mesh.size();
        TimeGrid const grid = get_time_grid(pc, model.m_num_steps);
        int const num_points = grid.m_num_points;
        double const step = grid.m_step;

        // number of particles at all nodes: number of the point in time, y, and x
        auto field = deposit_beam(pc, mesh, model.m_pipe, grid);
        BeamMoments const beam = get_moments(field, mesh, num_points);

        // physical constants
        RefPart const & ref = pc.GetRefParticle();
        double const beta = ref.beta();
        double const q_e = SI::q_e;
        double const beam_charge = static_cast<double>(ref.charge_qe()) * q_e;
        double const mc2_eV = 1.0e6 * static_cast<double>(ref.mass_MeV());
        double const electron_mc2_eV = static_cast<double>(SI::m_e) *
            static_cast<double>(SI::c) * static_cast<double>(SI::c) / q_e;

        // Number of electrons per m for a macro-electron
        auto const size_x = static_cast<double>(
            model.m_cloud_size_x.value_or(model.m_pipe.m_aperture_x));
        auto const size_y = static_cast<double>(
            model.m_cloud_size_y.value_or(model.m_pipe.m_aperture_y));
        double const area = size_x * size_y *
            (model.m_pipe.m_shape == BeamPipeShape::elliptical ?
                ablastr::constant::math::pi_v<double> : 4.0);
        int const num_pairs = (model.m_num_electrons + 1) / 2;
        double const weight = static_cast<double>(model.m_density) * area / (2.0 * num_pairs);

        // Potential times these factors: change of the velocity of the electrons (dx/dt / c) for
        // each m of the time step, and of the momentum of the beam. The electrons have the
        // charge -e.
        double const electron_factor = -1.0 / electron_mc2_eV;
        double const beam_factor = static_cast<double>(ref.charge_qe()) *
            static_cast<double>(model.m_length) /
            (mc2_eV * beta * static_cast<double>(ref.beta_gamma()));

        // A beam particle passes with the line charge density q / (beta step) in a time step: this
        // is the integral over the time step, which does not depend on it.
        double const beam_to_electrons = beam_charge / beta * electron_factor;
        check_resolution(beam, mesh, num_points, beam_to_electrons / SI::epsilon_0, step);

        {
            double number_inside = 0.0;
            for (int k = 0; k < num_points; ++k) { number_inside += beam.number(k); }
            amrex::Gpu::HostVector<amrex::Real> outside(1);
            amrex::Gpu::copy(
                amrex::Gpu::deviceToHost, field.end() - 1, field.end(), outside.begin());
            if (outside[0] > 0.01 * number_inside) {
                ablastr::warn_manager::WMRecordWarning(
                    "ElectronCloud",
                    "More than 1% of the beam is outside of the beam pipe of the electron cloud. "
                    "Use elements with an aperture to remove these particles.",
                    ablastr::warn_manager::WarnPriority::high
                );
            }
        }

        // two charge densities for each point in time: electrons and beam
        PipePoisson::Workspace workspace(*solver, 2);
        amrex::Gpu::DeviceVector<amrex::Real> charge(2 * size);
        amrex::Gpu::DeviceVector<amrex::Real> phi(2 * size);
        amrex::Gpu::DeviceVector<amrex::Real> kick(size);
        amrex::Gpu::HostVector<amrex::Real> number(size);
        amrex::Real * const field_ptr = field.data();
        amrex::Real * const charge_ptr = charge.data();
        amrex::Real * const phi_ptr = phi.data();
        amrex::Real * const kick_ptr = kick.data();

        Electrons electrons(
            mesh, model.m_pipe,
            static_cast<amrex::Real>(size_x), static_cast<amrex::Real>(size_y), num_pairs);
        electrons.push_and_deposit();

        {
        BL_PROFILE("impactx::electroncloud::track_electrons");
        for (int k = 0; k < num_points; ++k)
        {
            // record line densities and centers
            amrex::Gpu::copy(
                amrex::Gpu::deviceToHost,
                electrons.m_number.begin(), electrons.m_number.end(), number.begin());
            double sum = 0.0, sum_x = 0.0, sum_y = 0.0;
            for (int j = 0; j < mesh.num_nodes(); ++j) {
                for (int i = 0; i < mesh.num_nodes(); ++i) {
                    double const v = number[mesh.index(i, j)];
                    sum += v;
                    sum_x += v * (mesh.m_x_lo + i / static_cast<double>(mesh.m_inv_hx));
                    sum_y += v * (mesh.m_y_lo + j / static_cast<double>(mesh.m_inv_hy));
                }
            }
            bool const is_end = k == 0 || k == num_points - 1;
            history.m_t.push_back(grid.m_first + k * step);
            history.m_beam_line_density.push_back(
                step > 0.0 ? beam.number(k) / (beta * step * (is_end ? 0.5 : 1.0)) : 0.0);
            history.m_beam_mean_x.push_back(beam.mean(k, 1));
            history.m_beam_mean_y.push_back(beam.mean(k, 2));
            history.m_line_density.push_back(weight * sum);
            history.m_mean_x.push_back(sum > 0.0 ? sum_x / sum : 0.0);
            history.m_mean_y.push_back(sum > 0.0 ? sum_y / sum : 0.0);

            // the potential of the electrons in V, and the change of their velocity by the beam
            auto const from_electrons = static_cast<amrex::Real>(-q_e * weight);
            auto const from_beam = static_cast<amrex::Real>(beam_to_electrons);
            amrex::Real const * const number_ptr = electrons.m_number.data();
            amrex::Real * const field_k = &field_ptr[k * size];
            amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
            {
                charge_ptr[i] = from_electrons * number_ptr[i];
                charge_ptr[size + i] = from_beam * field_k[i];
            });
            workspace.solve(charge_ptr, phi_ptr);

            // the field of the electrons acts on themselves for a time step
            auto const to_electrons = static_cast<amrex::Real>(
                electron_factor * step * (is_end ? 0.5 : 1.0));
            auto const to_beam = static_cast<amrex::Real>(beam_factor);
            amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
            {
                field_k[i] = to_beam * phi_ptr[i];
                kick_ptr[i] = phi_ptr[size + i] + to_electrons * phi_ptr[i];
            });
            amrex::Gpu::streamSynchronize();

            if (k + 1 < num_points) { electrons.push_and_deposit(kick_ptr, grid.m_step); }
        }
        }

        push_beam(pc, mesh, model.m_pipe, grid, field);
        return history;
    }

} // namespace impactx::particles::electroncloud
