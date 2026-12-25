/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "CloudElectrons.H"

#include <ablastr/constant.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_OpenMP.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cstddef>


namespace impactx::particles::electroncloud
{
namespace
{
    using spacecharge::BeamPipeShape;

    //! number of sums over the electrons that hit the wall
    constexpr long num_wall_sums = 2;

    /** Copy an array on the device to the host */
    std::vector<double>
    to_host (amrex::Gpu::DeviceVector<amrex::Real> const & device, long num)
    {
        amrex::Gpu::HostVector<amrex::Real> buffer(num);
        amrex::Gpu::copy(
            amrex::Gpu::deviceToHost, device.begin(), device.begin() + num, buffer.begin());
        return {buffer.begin(), buffer.end()};
    }

    /** Copy an array on the host to the first values of an array on the device */
    void
    to_device (std::vector<double> const & host, amrex::Gpu::DeviceVector<amrex::Real> & device)
    {
        amrex::Gpu::HostVector<amrex::Real> buffer(host.size());
        std::transform(host.begin(), host.end(), buffer.begin(),
                       [](double v) { return static_cast<amrex::Real>(v); });
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, buffer.begin(), buffer.end(), device.begin());
    }
} // namespace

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

    Gyration::Gyration (std::array<amrex::ParticleReal, 3> const & magnetic_field, double step)
    {
        namespace SI = ablastr::constant::SI;

        double const b[3] = {
            static_cast<double>(magnetic_field[0]),
            static_cast<double>(magnetic_field[1]),
            static_cast<double>(magnetic_field[2])
        };
        double const norm = std::hypot(b[0], b[1], b[2]);
        if (norm == 0.0) { return; }

        double const omega = SI::q_e * norm / (static_cast<double>(SI::m_e) * SI::c);
        double const half = 0.5 * omega * step;
        // the mean of the kicks during a step, as seen from its middle, is sin(half) / half
        double const filter = half > 0.0 ? std::sin(half) / half : 1.0;
        // 1 - sin(half) / half without a rounding error
        double const rest = half < 1.0e-2 ? half * half / 6.0 : 1.0 - filter;

        m_omega = static_cast<amrex::Real>(omega);
        for (int l = 0; l < 3; ++l) { m_direction[l] = static_cast<amrex::Real>(b[l] / norm); }
        m_sin_half = static_cast<amrex::Real>(std::sin(half));
        m_cos_half = static_cast<amrex::Real>(std::cos(half));
        m_filter = static_cast<amrex::Real>(filter);
        m_shift = static_cast<amrex::Real>(rest / omega);
    }

    CloudElectrons::CloudElectrons (
        PipeMesh const & mesh,
        spacecharge::BeamPipe const & pipe,
        SecondaryEmission const & wall,
        Gyration const & gyration,
        int num_pairs,
        int max_new
    )
    : m_num_pairs(num_pairs), m_max_new(max_new)
    {
        namespace SI = ablastr::constant::SI;

        m_view.m_mesh = mesh;
        m_view.m_pipe = pipe;
        m_view.m_wall = wall;
        m_view.m_gyration = gyration;
        m_view.m_half_mc2 = static_cast<amrex::Real>(
            0.5 * static_cast<double>(SI::m_e) * SI::c * SI::c / SI::q_e);

        m_number.resize(mesh.size() + num_wall_sums);
#ifndef AMREX_USE_GPU
        m_number_threads.resize(amrex::OpenMP::get_max_threads());
        for (auto & number : m_number_threads) { number.resize(m_number.size()); }
#endif
        allocate(target());
    }

    long
    CloudElectrons::target () const
    {
        // the pairs of the uniform cloud on this rank
        int const num_ranks = amrex::ParallelContext::NProcsSub();
        int const rank = amrex::ParallelContext::MyProcSub();
        return 2L * std::max((m_num_pairs - rank + num_ranks - 1) / num_ranks, 1);
    }

    void
    CloudElectrons::allocate (long num)
    {
        // room for new electrons until control_population() reduces their number
        long const capacity = m_max_new > 0 ? std::max(num, 2 * target()) + m_max_new : num;
        for (auto & component : m_data) { component.resize(capacity); }
        m_view.m_x = m_data[0].data();
        m_view.m_y = m_data[1].data();
        m_view.m_ux = m_data[2].data();
        m_view.m_uy = m_data[3].data();
        m_view.m_uz = m_data[4].data();
        m_view.m_w = m_data[5].data();
    }

    void
    CloudElectrons::fill (double size_x, double size_y, double line_density)
    {
        using ablastr::constant::math::pi;

        ElectronState electrons;
        if (line_density > 0.0)
        {
            constexpr double g = 1.32471795724474602596; // solution of g^3 = g + 1
            // rounding errors must not move electrons next to the wall out of the beam pipe
            constexpr double inside = 1.0 - 4.0 * std::numeric_limits<amrex::Real>::epsilon();
            int const num_ranks = amrex::ParallelContext::NProcsSub();
            int const rank = amrex::ParallelContext::MyProcSub();
            for (int pair = rank; pair < m_num_pairs; pair += num_ranks)
            {
                double u = 0.5 + (pair + 1.0) / g;
                double v = 0.5 + (pair + 1.0) / (g * g);
                u -= std::floor(u);
                v -= std::floor(v);
                double px = 2.0 * u - 1.0;
                double py = 2.0 * v - 1.0;
                if (m_view.m_pipe.m_shape == BeamPipeShape::elliptical) {
                    double const r = std::sqrt(u);
                    px = r * std::cos(2.0 * pi * v);
                    py = r * std::sin(2.0 * pi * v);
                }
                for (int sign : {1, -1}) {
                    electrons.m_data[0].push_back(sign * inside * px * size_x);
                    electrons.m_data[1].push_back(sign * inside * py * size_y);
                }
            }
            std::size_t const num = electrons.m_data[0].size();
            for (int l = 2; l < 5; ++l) { electrons.m_data[l].resize(num, 0.0); }
            electrons.m_data[5].resize(num, line_density / (2.0 * m_num_pairs));
        }
        load(electrons);
    }

    void
    CloudElectrons::load (ElectronState const & state)
    {
        m_num = static_cast<long>(state.m_data[0].size());
        allocate(std::max(m_num, target()));
        for (std::size_t l = 0; l < m_data.size(); ++l) { to_device(state.m_data[l], m_data[l]); }
    }

    ElectronState
    CloudElectrons::state () const
    {
        std::vector<double> const w = to_host(m_data[5], m_num);
        ElectronState result;
        for (std::size_t l = 0; l < m_data.size(); ++l)
        {
            std::vector<double> const all = to_host(m_data[l], m_num);
            auto & values = result.m_data[l];
            for (std::size_t i = 0; i < all.size(); ++i) {
                if (w[i] > 0.0) { values.push_back(all[i]); }
            }
        }
        return result;
    }

    void
    CloudElectrons::push_and_deposit (
        amrex::Real const * phi, amrex::Real step, Sources const & sources)
    {
        using namespace amrex::literals;

        long const num_old = m_num;
        long const num_wall = num_old + sources.m_num_wall;
        long const num_all = num_wall + sources.m_num_gas;
        m_num = num_all;

        auto const num_nodes = static_cast<long>(m_number.size());
        long const wall_sums = num_nodes - num_wall_sums;
        amrex::Real * const number = m_number.data();
        View const view = m_view;
#ifdef AMREX_USE_GPU
        amrex::ParallelFor(num_nodes, [=] AMREX_GPU_DEVICE (long i) { number[i] = 0.0_rt; });
        amrex::ParallelForRNG(num_all,
            [=] AMREX_GPU_DEVICE (long i, amrex::RandomEngine const & engine)
        {
            if (i >= num_wall) {
                view.create_from_gas(i, sources, phi, step, engine);
            } else if (i >= num_old) {
                view.create_at_wall(i, sources.m_wall_weight, phi, step, engine);
            } else if (phi) {
                view.push<true>(i, phi, step, &number[wall_sums], engine);
            }
            view.deposit<true>(i, number);
        });
        amrex::Gpu::streamSynchronize();
#else
        // each thread has its own copy of the nodes: atomic operations are slow on CPUs
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(static_cast<int>(m_number_threads.size()))
#endif
        {
            amrex::RandomEngine const engine = amrex::getInvalidRandomEngine();  // unused on CPUs
            auto & own_vector = m_number_threads[amrex::OpenMP::get_thread_num()];
            amrex::Real * const own = own_vector.data();
            std::fill(own_vector.begin(), own_vector.end(), 0.0_rt);
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
            for (long i = 0; i < num_all; ++i) {
                if (i >= num_wall) {
                    view.create_from_gas(i, sources, phi, step, engine);
                } else if (i >= num_old) {
                    view.create_at_wall(i, sources.m_wall_weight, phi, step, engine);
                } else if (phi) {
                    view.push<false>(i, phi, step, &own[wall_sums], engine);
                }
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

    void
    CloudElectrons::control_population ()
    {
        constexpr int interval = 10;  // steps between two checks of the weights
        bool const is_full = m_num + m_max_new > 2 * target();
        if (!is_full && ++m_steps % interval != 0) { return; }

        BL_PROFILE("impactx::electroncloud::control_population");

        if (!is_full)
        {
            // This is the number of macro-electrons with equal weights that has the same noise.
            amrex::Real const * const w = m_data[5].data();
            auto const sum = amrex::Reduce::Sum<amrex::Real>(
                m_num, [=] AMREX_GPU_DEVICE (long i) { return w[i]; });
            if (!(sum > amrex::Real(0))) { return; }
            auto const inv_sum_squares = amrex::Real(1) / amrex::Reduce::Sum<amrex::Real>(
                m_num, [=] AMREX_GPU_DEVICE (long i) { return (w[i] / sum) * (w[i] / sum); });
            if (inv_sum_squares > static_cast<amrex::Real>(0.5 * static_cast<double>(target()))) {
                return;
            }
        }

        // Points with the same distance on the sum of the weights, with a random start: a
        // macro-electron gets a copy for each point in its weight.
        ElectronState const old = state();
        std::vector<double> const & w = old.m_data[5];
        double sum = 0.0;
        for (double const v : w) { sum += v; }
        ElectronState selected;
        if (sum > 0.0)
        {
            long const num = target();
            double const weight = sum / static_cast<double>(num);
            double const first = static_cast<double>(amrex::Random());
            std::size_t i = 0;
            double upper = w[0];
            for (long k = 0; k < num; ++k)
            {
                double const point = (static_cast<double>(k) + first) * weight;
                while (upper <= point && i + 1 < w.size()) { upper += w[++i]; }
                for (std::size_t l = 0; l < 5; ++l) {
                    selected.m_data[l].push_back(old.m_data[l][i]);
                }
            }
            selected.m_data[5].resize(num, weight);
        }
        load(selected);
    }

} // namespace impactx::particles::electroncloud
