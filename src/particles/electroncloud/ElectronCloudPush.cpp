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
#include <AMReX_ParallelContext.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>


namespace impactx::particles::electroncloud
{
namespace
{
    using spacecharge::BeamPipe;
    using spacecharge::BeamPipeShape;
    using wakefields::LinearWeights1D;

    /** Grid in time from the first to the last particle of the beam, or over a whole turn */
    struct TimeGrid
    {
        int m_num_points; //! number of points
        amrex::Real m_first; //! coordinate t of the first point in m
        amrex::Real m_step; //! distance of the points in m, zero for a beam without a length
        amrex::Real m_inv_step; //! inverse distance of the points, zero for a beam without a length
        amrex::Real m_period; //! c times the revolution period in m, zero for a single passage

        /** Linear weights for a particle
         *
         * @param[in] part_t coordinate t of the particle in m
         * @param[out] k point in time before the particle
         * @param[out] wt weight of the point k + 1
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void weights (amrex::ParticleReal part_t, int & k, amrex::Real & wt) const
        {
            auto t = static_cast<amrex::Real>(part_t);
            if (m_period > amrex::Real(0)) {
                // particles in another turn act at the same time in this one
                t -= m_period * std::floor((t - m_first) / m_period);
            }
            LinearWeights1D(t, m_num_points, m_first, m_inv_step, k, wt);
        }
    };

    TimeGrid
    get_time_grid (ImpactXParticleContainer & pc, ElectronCloudModel const & model)
    {
        double first = 0.0, length = 0.0;
        TimeGrid grid{};
        if (model.m_circumference) {
            length = static_cast<double>(*model.m_circumference) /
                static_cast<double>(pc.GetRefParticle().beta());
            first = -0.5 * length;
            grid.m_period = static_cast<amrex::Real>(length);
        } else {
            auto const [x_min, y_min, t_min, x_max, y_max, t_max] = pc.MinAndMaxPositions();
            amrex::ignore_unused(x_min, y_min, x_max, y_max);
            first = static_cast<double>(t_min);
            length = static_cast<double>(t_max - t_min);
        }
        grid.m_num_points = model.m_num_steps + 1;
        grid.m_first = static_cast<amrex::Real>(first);
        grid.m_step = static_cast<amrex::Real>(length / model.m_num_steps);
        grid.m_inv_step = grid.m_step > amrex::Real(0) ? amrex::Real(1) / grid.m_step
                                                       : amrex::Real(0);
        return grid;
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
                    grid.weights(part_t[ip], k, wt);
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

    /** Average the beam over the time
     *
     * This solves (1 - tau^2 d^2/dt^2) n = n_0, which is an average with the weight
     * exp(-|t| / tau) and the rms length sqrt(2) tau. The number of particles at each node is
     * constant, and there is no average over the first and the last point in time.
     *
     * @param[in,out] field number of particles at all nodes: point in time, y, and x
     * @param[in] size number of nodes for a point in time
     * @param[in] grid grid in time
     * @param[in] rms_length rms length of the average in m
     */
    void
    smooth_beam (
        amrex::Gpu::DeviceVector<amrex::Real> & field, long size, TimeGrid const & grid,
        double rms_length
    )
    {
        if (!(rms_length > 0.0) || !(grid.m_step > amrex::Real(0))) { return; }

        BL_PROFILE("impactx::electroncloud::smooth_beam");

        // The density is the number of particles per weight, which is 1/2 for the first and the
        // last point. The equations are symmetric and the same for all nodes: elimination without
        // pivoting from the first to the last point, then the solution in the other direction.
        double const step = grid.m_step;
        double const k_t = 0.5 * rms_length * rms_length / (step * step);
        int const last = grid.m_num_points - 1;
        std::vector<double> upper(last + 1);
        amrex::Real * const field_ptr = field.data();
        for (int k = 0; k <= last; ++k)
        {
            bool const is_end = k == 0 || k == last;
            double const diagonal = is_end ? 0.5 + k_t : 1.0 + 2.0 * k_t;
            double const pivot = diagonal - (k > 0 ? k_t * upper[k - 1] : 0.0);
            upper[k] = k_t / pivot;
            auto const inv_pivot = static_cast<amrex::Real>(1.0 / pivot);
            auto const lower = static_cast<amrex::Real>(k > 0 ? k_t : 0.0);
            amrex::Real * const now = &field_ptr[k * size];
            amrex::Real const * const before = k > 0 ? now - size : now;
            amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
            {
                now[i] = (now[i] + lower * before[i]) * inv_pivot;
            });
        }
        for (int k = last - 1; k >= 0; --k)
        {
            auto const factor = static_cast<amrex::Real>(upper[k]);
            amrex::Real * const now = &field_ptr[k * size];
            amrex::Real const * const after = now + size;
            amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
            {
                now[i] += factor * after[i];
            });
        }
        // from the density to the number of particles
        for (int k : {0, last}) {
            amrex::Real * const now = &field_ptr[k * size];
            amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
            {
                now[i] *= amrex::Real(0.5);
            });
        }
        amrex::Gpu::streamSynchronize();
    }

    /** Use the same beam at the first and at the last point in time, which are the same in a ring
     *
     * @param[in,out] field number of particles at all nodes: point in time, y, and x
     * @param[in] size number of nodes for a point in time
     * @param[in] grid grid in time
     */
    void
    close_turn (
        amrex::Gpu::DeviceVector<amrex::Real> & field, long size, TimeGrid const & grid
    )
    {
        if (!(grid.m_period > amrex::Real(0))) { return; }

        amrex::Real * const first = field.data();
        amrex::Real * const last = &first[(grid.m_num_points - 1) * size];
        amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE (long i)
        {
            amrex::Real const mean = amrex::Real(0.5) * (first[i] + last[i]);
            first[i] = mean;
            last[i] = mean;
        });
        amrex::Gpu::streamSynchronize();
    }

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
                    grid.weights(part_t[ip], k, wt);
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

    /** Center and rms size of the whole beam in m */
    struct BeamSize
    {
        double m_x = 0.0, m_y = 0.0, m_sigma_x = 0.0, m_sigma_y = 0.0;
    };

    BeamSize
    get_size (BeamMoments const & moments, int num_points)
    {
        double total = 0.0, sums[4] = {};
        for (int k = 0; k < num_points; ++k) {
            total += moments.number(k);
            for (int l = 0; l < 4; ++l) { sums[l] += moments.number(k) * moments.mean(k, l + 1); }
        }
        if (total <= 0.0) { return {}; }

        for (auto & sum : sums) { sum /= total; }
        return {
            sums[0], sums[1],
            std::sqrt(std::max(sums[2] - sums[0] * sums[0], 0.0)),
            std::sqrt(std::max(sums[3] - sums[1] * sums[1], 0.0))
        };
    }

    /** Nodes in the beam: in the ellipse with the half sizes 2 sigma_x and 2 sigma_y, which is the
     *  whole beam for a uniform density. The result has at least one node for all beams. */
    std::vector<long>
    get_nodes_in_beam (BeamSize const & beam, PipeMesh const & mesh)
    {
        double const hx = 1.0 / static_cast<double>(mesh.m_inv_hx);
        double const hy = 1.0 / static_cast<double>(mesh.m_inv_hy);
        double const half_x = std::max(2.0 * beam.m_sigma_x, hx);
        double const half_y = std::max(2.0 * beam.m_sigma_y, hy);
        std::vector<long> nodes;
        for (int j = 0; j < mesh.num_nodes(); ++j) {
            for (int i = 0; i < mesh.num_nodes(); ++i) {
                double const u = (static_cast<double>(mesh.m_x_lo) + i * hx - beam.m_x) / half_x;
                double const v = (static_cast<double>(mesh.m_y_lo) + j * hy - beam.m_y) / half_y;
                if (u * u + v * v <= 1.0) { nodes.push_back(mesh.index(i, j)); }
            }
        }
        return nodes;
    }

    /** Warn if the time step or the cells are too large
     *
     * @param moments sums over the particles of the beam
     * @param size size of the beam
     * @param mesh 2D mesh
     * @param num_points number of points in time
     * @param number_to_kick deflection of an electron per m from the field gradient of the beam,
     *                       for one beam particle and an area of 1 m^2
     * @param step time step in m
     */
    void
    check_resolution (
        BeamMoments const & moments,
        BeamSize const & size,
        PipeMesh const & mesh,
        int num_points,
        double number_to_kick,
        double step
    )
    {
        double const min_sigma = std::min(size.m_sigma_x, size.m_sigma_y);
        if (min_sigma * static_cast<double>(std::min(mesh.m_inv_hx, mesh.m_inv_hy)) <= 0.0) {
            return;
        }

        // Phase advance of the electrons per step in a round or elliptical beam with a uniform
        // density, which has the half sizes 2 sigma_x and 2 sigma_y.
        double const pi = ablastr::constant::math::pi_v<double>;
        double const area = 4.0 * pi * min_sigma * 0.5 * (size.m_sigma_x + size.m_sigma_y);
        double max_phase_advance = 0.0;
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
        if (size.m_sigma_x * static_cast<double>(mesh.m_inv_hx) < 1.0 ||
            size.m_sigma_y * static_cast<double>(mesh.m_inv_hy) < 1.0)
        {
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
        std::shared_ptr<PipePoisson const> & solver,
        std::optional<ElectronState> & electrons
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
        TimeGrid const grid = get_time_grid(pc, model);
        int const num_points = grid.m_num_points;
        double const step = grid.m_step;

        // number of particles at all nodes: number of the point in time, y, and x
        auto field = deposit_beam(pc, mesh, model.m_pipe, grid);
        smooth_beam(field, size, grid, static_cast<double>(model.m_beam_smoothing));
        close_turn(field, size, grid);
        BeamMoments const beam = get_moments(field, mesh, num_points);
        BeamSize const beam_size = get_size(beam, num_points);
        std::vector<long> const nodes_in_beam = get_nodes_in_beam(beam_size, mesh);

        // physical constants
        RefPart const & ref = pc.GetRefParticle();
        double const beta = ref.beta();
        double const q_e = SI::q_e;
        double const beam_charge = static_cast<double>(ref.charge_qe()) * q_e;
        double const mc2_eV = 1.0e6 * static_cast<double>(ref.mass_MeV());
        double const electron_mc2_eV = static_cast<double>(SI::m_e) *
            static_cast<double>(SI::c) * static_cast<double>(SI::c) / q_e;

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
        check_resolution(
            beam, beam_size, mesh, num_points, beam_to_electrons / SI::epsilon_0, step);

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
        amrex::Real * const field_ptr = field.data();
        amrex::Real * const charge_ptr = charge.data();
        amrex::Real * const phi_ptr = phi.data();
        amrex::Real * const kick_ptr = kick.data();

        // New electrons from the wall and from the residual gas. The number of new macro-electrons
        // over all time steps is at least the one of the whole cloud.
        int const num_pairs = (model.m_num_electrons + 1) / 2;
        int const num_ranks = amrex::ParallelContext::NProcsSub();
        auto const num_new = static_cast<int>(std::ceil(
            2.0 * num_pairs / (static_cast<double>(num_ranks) * model.m_num_steps)));
        CloudElectrons::Sources sources;
        if (model.m_wall_source > amrex::ParticleReal(0)) { sources.m_num_wall = num_new; }
        if (model.m_gas_source > amrex::ParticleReal(0)) { sources.m_num_gas = num_new; }
        int const max_new = sources.m_num_wall + sources.m_num_gas;

        SecondaryEmission const wall = get_secondary_emission(model.m_wall, model.m_peak_yield);
        CloudElectrons cloud(
            mesh, model.m_pipe, wall, Gyration(model.m_magnetic_field, step), num_pairs, max_new);
        if (model.m_circumference && electrons)
        {
            cloud.load(*electrons);
        }
        else
        {
            auto const size_x = static_cast<double>(
                model.m_cloud_size_x.value_or(model.m_pipe.m_aperture_x));
            auto const size_y = static_cast<double>(
                model.m_cloud_size_y.value_or(model.m_pipe.m_aperture_y));
            double const area = size_x * size_y *
                (model.m_pipe.m_shape == BeamPipeShape::elliptical ?
                    ablastr::constant::math::pi_v<double> : 4.0);
            cloud.fill(size_x, size_y, static_cast<double>(model.m_density) * area);
        }
        cloud.deposit();

        {
        BL_PROFILE("impactx::electroncloud::track_electrons");
        amrex::Gpu::HostVector<amrex::Real> number(cloud.number().size());
        for (int k = 0; k < num_points; ++k)
        {
            // record line densities and centers
            amrex::Gpu::copy(
                amrex::Gpu::deviceToHost,
                cloud.number().begin(), cloud.number().end(), number.begin());
            double sum = 0.0, sum_x = 0.0, sum_y = 0.0, sum_in_beam = 0.0;
            for (int j = 0; j < mesh.num_nodes(); ++j) {
                for (int i = 0; i < mesh.num_nodes(); ++i) {
                    double const v = number[mesh.index(i, j)];
                    sum += v;
                    sum_x += v * (mesh.m_x_lo + i / static_cast<double>(mesh.m_inv_hx));
                    sum_y += v * (mesh.m_y_lo + j / static_cast<double>(mesh.m_inv_hy));
                }
            }
            for (long const node : nodes_in_beam) { sum_in_beam += number[node]; }
            bool const is_end = k == 0 || k == num_points - 1;
            history.m_t.push_back(grid.m_first + k * step);
            history.m_beam_line_density.push_back(
                step > 0.0 ? beam.number(k) / (beta * step * (is_end ? 0.5 : 1.0)) : 0.0);
            history.m_beam_mean_x.push_back(beam.mean(k, 1));
            history.m_beam_mean_y.push_back(beam.mean(k, 2));
            history.m_line_density.push_back(sum);
            history.m_mean_x.push_back(sum > 0.0 ? sum_x / sum : 0.0);
            history.m_mean_y.push_back(sum > 0.0 ? sum_y / sum : 0.0);
            history.m_center_density.push_back(
                sum_in_beam * static_cast<double>(mesh.m_inv_hx) *
                static_cast<double>(mesh.m_inv_hy) / static_cast<double>(nodes_in_beam.size()));
            history.m_wall_electrons.push_back(number[size]);
            history.m_wall_energy.push_back(q_e * number[size + 1]);

            // the potential of the electrons in V, and the change of their velocity by the beam
            auto const from_electrons = static_cast<amrex::Real>(-q_e);
            auto const from_beam = static_cast<amrex::Real>(beam_to_electrons);
            amrex::Real const * const number_ptr = cloud.number().data();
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

            if (k + 1 < num_points)
            {
                // The electrons are created while the beam passes. In a ring, the first point in
                // time also has the half time step at the end of the last turn.
                double const passing = beam.number(k) *
                    (k == 0 && grid.m_period > 0.0_rt ? 2.0 : 1.0);
                double const per_electron = passing / (static_cast<double>(num_ranks) * num_new);
                auto now = sources;
                now.m_wall_weight = static_cast<amrex::Real>(
                    static_cast<double>(model.m_wall_source) * per_electron);
                now.m_gas_weight = static_cast<amrex::Real>(
                    static_cast<double>(model.m_gas_source) * per_electron);
                now.m_gas_nodes = &charge_ptr[size];
                now.m_gas_sum = static_cast<amrex::Real>(beam_to_electrons * beam.number(k));
                if (passing <= 0.0) { now.m_num_wall = 0; now.m_num_gas = 0; }

                if (model.has_new_electrons()) { cloud.control_population(); }
                cloud.push_and_deposit(kick_ptr, grid.m_step, now);
            }
            else
            {
                // the second half of the kick at the end of the passage
                cloud.push_and_deposit(kick_ptr, 0.0_rt, CloudElectrons::Sources{});
            }
        }
        }
        electrons = cloud.state();

        push_beam(pc, mesh, model.m_pipe, grid, field);
        return history;
    }

} // namespace impactx::particles::electroncloud
