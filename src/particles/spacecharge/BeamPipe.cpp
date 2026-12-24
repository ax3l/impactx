/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "BeamPipe.H"

#include <ablastr/constant.H>
#include <ablastr/warn_manager/WarnManager.H>

#include <AMReX_Algorithm.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>


namespace impactx::particles::spacecharge
{
namespace
{
    //! highest order of the harmonic polynomials
    constexpr int max_order = 32;
    //! number of functions u: 1, Re q_1, Im q_1, Re q_2, Im q_2, ...
    constexpr int num_modes = 2 * max_order + 1;

    /** The harmonic polynomials and their matrix M for a beam pipe */
    struct WallModes
    {
        double length = 1.0;  //! length to normalize the position
        double ellipticity = 0.0;  //! ellipticity g of the polynomials, 0 for z^n
        std::vector<double> matrix;  //! symmetric matrix M
    };

    /** Harmonic polynomials for a position
     *
     * The complex polynomials for z = x + iy, normalized to a length, are q_1 = z, q_2 = z^2 - 2g,
     * and q_n+1 = z q_n - g q_n-1. For an ellipse, they are Chebyshev polynomials: with
     * z = w + g / w, they are q_n = w^n + (g / w)^n, and an ellipse is a circle for w.
     *
     * @param[in] x,y normalized position
     * @param[in] g ellipticity
     * @param[out] u values of 1, Re q_1, Im q_1, Re q_2, Im q_2, ...
     */
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void harmonic_polynomials (T x, T y, T g, T * AMREX_RESTRICT u)
    {
        T re_last = T(2), im_last = T(0);
        T re = x, im = y;
        u[0] = T(1);
        for (int n = 1; n <= max_order; ++n)
        {
            u[2 * n - 1] = re;
            u[2 * n] = im;

            T const re_next = x * re - y * im - g * re_last;
            T const im_next = x * im + y * re - g * im_last;
            re_last = re;
            im_last = im;
            re = re_next;
            im = im_next;
        }
    }

    /** Solve a linear least squares problem for several right hand sides
     *
     * This uses a QR decomposition (modified Gram-Schmidt).
     *
     * @param[in] a matrix with full rank, stored by column
     * @param[in] b right hand sides, stored by column
     * @param[in] num_rows number of rows of a and b
     * @return the solutions, stored by column
     */
    std::vector<double>
    least_squares (std::vector<double> a, std::vector<double> b, std::size_t num_rows)
    {
        std::size_t const num_cols = a.size() / num_rows;
        std::size_t const num_rhs = b.size() / num_rows;
        std::vector<double> r(num_cols * num_cols, 0.0);
        std::vector<double> x(num_cols * num_rhs, 0.0);

        // remove the component along a column of a from another column
        auto const project = [num_rows](double const * unit, double * column) {
            double overlap = 0.0;
            for (std::size_t i = 0; i < num_rows; ++i) { overlap += unit[i] * column[i]; }
            for (std::size_t i = 0; i < num_rows; ++i) { column[i] -= overlap * unit[i]; }
            return overlap;
        };

        for (std::size_t j = 0; j < num_cols; ++j)
        {
            double * const unit = &a[j * num_rows];
            double norm = 0.0;
            for (std::size_t i = 0; i < num_rows; ++i) { norm += unit[i] * unit[i]; }
            norm = std::sqrt(norm);
            for (std::size_t i = 0; i < num_rows; ++i) { unit[i] /= norm; }

            r[j * num_cols + j] = norm;
            for (std::size_t l = j + 1; l < num_cols; ++l) {
                r[l * num_cols + j] = project(unit, &a[l * num_rows]);
            }
            for (std::size_t l = 0; l < num_rhs; ++l) {
                x[l * num_cols + j] = project(unit, &b[l * num_rows]);
            }
        }

        // back substitution
        for (std::size_t l = 0; l < num_rhs; ++l) {
            for (std::size_t j = num_cols; j-- > 0;) {
                double & value = x[l * num_cols + j];
                for (std::size_t i = j + 1; i < num_cols; ++i) {
                    value -= r[i * num_cols + j] * x[l * num_cols + i];
                }
                value /= r[j * num_cols + j];
            }
        }
        return x;
    }

    /** Matrix for an elliptical pipe, which is diagonal
     *
     * For z = w + g / w, the logarithm in the potential of a line charge at z' is
     *   log(z - z') = log(w) - sum_n q_n(z') / (n w^n),
     * and the wall is the circle |w| = 1.
     */
    WallModes
    elliptical_modes (double a, double b)
    {
        WallModes modes;
        modes.length = 0.5 * (a + b);
        modes.ellipticity = (a - b) / (a + b);
        modes.matrix.resize(num_modes * num_modes, 0.0);

        modes.matrix[0] = std::log(modes.length);
        double g_n = 1.0;  // g^n
        for (int n = 1; n <= max_order; ++n)
        {
            g_n *= modes.ellipticity;
            int const re = 2 * n - 1;
            int const im = 2 * n;
            modes.matrix[re * num_modes + re] = -1.0 / (n * (1.0 + g_n));
            modes.matrix[im * num_modes + im] = -1.0 / (n * (1.0 - g_n));
        }
        return modes;
    }

    /** Matrix for a rectangular pipe
     *
     * This is a least squares fit of H(z, z') = log|z - z'| for z on the wall, and of the
     * coefficients of this fit for z' on a rectangle inside of the pipe.
     */
    WallModes
    rectangular_modes (double a, double b)
    {
        WallModes modes;
        // values of order one for all polynomials on the wall, for all aspect ratios
        modes.length = 1.18 * 0.5 * (a + b);
        a /= modes.length;
        b /= modes.length;
        modes.ellipticity = 0.25 * (a * a - b * b);

        // points on the four sides, more dense in the corners
        int const num_side = 2 * max_order;
        std::vector<std::complex<double>> wall;
        for (int i = 0; i < num_side; ++i)
        {
            double const c = std::cos(ablastr::constant::math::pi * (i + 0.5) / num_side);
            wall.emplace_back(a * c, b);
            wall.emplace_back(a * c, -b);
            wall.emplace_back(a, b * c);
            wall.emplace_back(-a, b * c);
        }
        std::size_t const num_points = wall.size();

        // size of the inner rectangle relative to the pipe
        double const inner = 0.8;

        // values of the polynomials on the wall and on the inner rectangle, stored by polynomial
        std::vector<double> u_wall(num_points * num_modes);
        std::vector<double> u_inner(num_points * num_modes);
        double u[num_modes];
        for (std::size_t i = 0; i < num_points; ++i)
        {
            harmonic_polynomials(wall[i].real(), wall[i].imag(), modes.ellipticity, u);
            for (int m = 0; m < num_modes; ++m) { u_wall[m * num_points + i] = u[m]; }
            harmonic_polynomials(
                inner * wall[i].real(), inner * wall[i].imag(), modes.ellipticity, u);
            for (int m = 0; m < num_modes; ++m) { u_inner[m * num_points + i] = u[m]; }
        }

        // fit in z for every z'
        std::vector<double> h(num_points * num_points);
        for (std::size_t j = 0; j < num_points; ++j) {
            for (std::size_t i = 0; i < num_points; ++i) {
                h[j * num_points + i] = std::log(std::abs(wall[i] - inner * wall[j]));
            }
        }
        std::vector<double> const fit = least_squares(u_wall, h, num_points);

        // fit in z' for every coefficient
        std::vector<double> coefficients(num_points * num_modes);
        for (int m = 0; m < num_modes; ++m) {
            for (std::size_t j = 0; j < num_points; ++j) {
                coefficients[m * num_points + j] = fit[j * num_modes + m];
            }
        }
        std::vector<double> const m_fit = least_squares(u_inner, coefficients, num_points);

        // H(z, z') = H(z', z)
        modes.matrix.resize(num_modes * num_modes);
        for (int i = 0; i < num_modes; ++i) {
            for (int j = 0; j < num_modes; ++j) {
                modes.matrix[i * num_modes + j] =
                    0.5 * (m_fit[i * num_modes + j] + m_fit[j * num_modes + i]);
            }
        }
        // the distance in the potential of a line charge is in units of m
        modes.matrix[0] += std::log(modes.length);
        return modes;
    }

    /** Harmonic polynomials and their matrix for a beam pipe */
    WallModes const &
    get_wall_modes (BeamPipe const & pipe)
    {
        // keep the result: usually, the pipe is the same for all space charge kicks
        static BeamPipe last_pipe;
        static WallModes modes;

        if (pipe.m_shape != last_pipe.m_shape ||
            pipe.m_aperture_x != last_pipe.m_aperture_x ||
            pipe.m_aperture_y != last_pipe.m_aperture_y)
        {
            modes = pipe.m_shape == BeamPipeShape::elliptical ?
                elliptical_modes(pipe.m_aperture_x, pipe.m_aperture_y) :
                rectangular_modes(pipe.m_aperture_x, pipe.m_aperture_y);
            last_pipe = pipe;
        }
        return modes;
    }
} // namespace

    BeamPipe
    get_beam_pipe ()
    {
        using namespace amrex::literals;

        amrex::ParmParse pp_algo("algo.space_charge");
        std::string shape = "none";
        pp_algo.query("pipe_shape", shape);

        BeamPipe pipe;
        if (shape == "none") { return pipe; }

        if (shape == "elliptical") {
            pipe.m_shape = BeamPipeShape::elliptical;
        } else if (shape == "rectangular") {
            pipe.m_shape = BeamPipeShape::rectangular;
        } else {
            throw std::runtime_error(
                "algo.space_charge.pipe_shape must be none, elliptical or rectangular but is: "
                + shape);
        }

        pp_algo.queryWithParser("pipe_aperture_x", pipe.m_aperture_x);
        pp_algo.queryWithParser("pipe_aperture_y", pipe.m_aperture_y);
        if (!(pipe.m_aperture_x > 0.0_rt) || !(pipe.m_aperture_y > 0.0_rt)) {
            throw std::runtime_error(
                "algo.space_charge.pipe_aperture_x and algo.space_charge.pipe_aperture_y must be "
                "set and strictly positive");
        }
        return pipe;
    }

    void
    add_wall_potential (
        amrex::MultiFab & phi,
        amrex::MultiFab const & rho,
        amrex::Geometry const & geom,
        BeamPipe const & pipe
    )
    {
        BL_PROFILE("impactx::spacecharge::add_wall_potential");

        using namespace amrex::literals;
        using ablastr::constant::math::pi;
        using ablastr::constant::SI::epsilon_0;

        WallModes const & modes = get_wall_modes(pipe);
        auto const inv_length = static_cast<amrex::Real>(1.0 / modes.length);
        auto const g = static_cast<amrex::Real>(modes.ellipticity);

        auto const dx = geom.CellSizeArray();
        auto const prob_lo = geom.ProbLoArray();
        amrex::IntVect const domain_lo = geom.Domain().smallEnd();
        int const i_lo = domain_lo[0];
        int const j_lo = domain_lo[1];

        amrex::Box const slices = rho.boxArray().minimalBox();
        int const k_lo = slices.smallEnd(2);
        int const num_slices = slices.length(2);

        // Moments of the charge density of each slice for the polynomials, and the charge outside
        // of the pipe. Nodes that are shared between boxes are counted only once.
        constexpr int num_values = num_modes + 1;
        amrex::Gpu::DeviceVector<amrex::Real> moments_d(num_slices * num_values, 0.0_rt);
        amrex::Real * const moments_ptr = moments_d.data();
        auto const owner_mask = amrex::OwnerMask(rho, amrex::Periodicity::NonPeriodic());
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(rho, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            amrex::Box const bx = mfi.tilebox();
            int const i_begin = bx.smallEnd(0);
            int const i_end = bx.bigEnd(0);
            auto const rho_arr = rho.const_array(mfi);
            auto const mask_arr = owner_mask->const_array(mfi);

            // sum over a row, then add the row to the slice, which is shared with other rows
            amrex::For(amrex::makeSlab(bx, 0, i_begin),
                [=] AMREX_GPU_DEVICE (int, int j, int k) noexcept
            {
                amrex::Real u[num_modes];
                amrex::Real row[num_values] = {};
                amrex::Real const y = prob_lo[1] + (j - j_lo) * dx[1];
                for (int i = i_begin; i <= i_end; ++i)
                {
                    amrex::Real const value = mask_arr(i, j, k) ? rho_arr(i, j, k) : 0.0_rt;
                    if (value == 0.0_rt) { continue; }

                    amrex::Real const x = prob_lo[0] + (i - i_lo) * dx[0];
                    if (pipe.is_inside(x, y)) {
                        harmonic_polynomials(x * inv_length, y * inv_length, g, u);
                        for (int m = 0; m < num_modes; ++m) { row[m] += value * u[m]; }
                    } else {
                        row[num_modes] += value;
                    }
                }
                for (int m = 0; m < num_values; ++m) {
                    amrex::HostDevice::Atomic::Add(
                        &moments_ptr[(k - k_lo) * num_values + m], row[m]);
                }
            });
        }

        amrex::Gpu::HostVector<amrex::Real> moments(moments_d.size());
        amrex::Gpu::copy(
            amrex::Gpu::deviceToHost, moments_d.begin(), moments_d.end(), moments.begin());
        amrex::ParallelAllReduce::Sum(
            moments.data(), static_cast<int>(moments.size()),
            amrex::ParallelContext::CommunicatorSub());

        // coefficients of the polynomials for the potential of each slice
        double const factor = dx[0] * dx[1] / (2.0 * pi * epsilon_0);
        amrex::Gpu::HostVector<amrex::Real> coefficients(num_slices * num_modes);
        double charge_inside = 0.0;
        double charge_outside = 0.0;
        for (int k = 0; k < num_slices; ++k)
        {
            amrex::Real const * const moments_k = &moments[k * num_values];
            charge_inside += moments_k[0];
            charge_outside += moments_k[num_modes];
            for (int m = 0; m < num_modes; ++m)
            {
                double sum = 0.0;
                for (int n = 0; n < num_modes; ++n) {
                    sum += modes.matrix[m * num_modes + n] * moments_k[n];
                }
                coefficients[k * num_modes + m] = static_cast<amrex::Real>(factor * sum);
            }
        }
        amrex::Gpu::DeviceVector<amrex::Real> coefficients_d(coefficients.size());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice,
            coefficients.begin(), coefficients.end(), coefficients_d.begin());

        // charge is also deposited behind the wall by particles next to the wall
        if (std::abs(charge_outside) > 0.01 * std::abs(charge_inside)) {
            ablastr::warn_manager::WMRecordWarning(
                "algo.space_charge.pipe_shape",
                "More than 1% of the beam is outside of the beam pipe of the space charge model. "
                "Use elements with an aperture to remove these particles.",
                ablastr::warn_manager::WarnPriority::high
            );
        }

        // The force on particles next to the wall needs the potential at up to two nodes behind it.
        // Farther behind the wall, polynomials of high order have large values.
        BeamPipe continued = pipe;
        continued.m_aperture_x += amrex::min(2.0_rt * dx[0], 0.15_rt * pipe.m_aperture_x);
        continued.m_aperture_y += amrex::min(2.0_rt * dx[1], 0.15_rt * pipe.m_aperture_y);

        amrex::Real const * const coefficients_ptr = coefficients_d.data();
        auto const & phi_arr = phi.arrays();
        amrex::ParallelFor(phi, amrex::IntVect(AMREX_D_DECL(1, 1, 0)),
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            amrex::Real const x = prob_lo[0] + (i - i_lo) * dx[0];
            amrex::Real const y = prob_lo[1] + (j - j_lo) * dx[1];
            if (!continued.is_inside(x, y)) {
                phi_arr[b](i, j, k) = 0.0_rt;
                return;
            }

            amrex::Real u[num_modes];
            harmonic_polynomials(x * inv_length, y * inv_length, g, u);
            amrex::Real const * const c = &coefficients_ptr[(k - k_lo) * num_modes];
            amrex::Real sum = 0.0_rt;
            for (int m = 0; m < num_modes; ++m) { sum += c[m] * u[m]; }
            phi_arr[b](i, j, k) += sum;
        });
        amrex::Gpu::streamSynchronize();
    }

} // namespace impactx::particles::spacecharge
