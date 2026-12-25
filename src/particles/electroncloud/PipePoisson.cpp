/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "PipePoisson.H"

#include <ablastr/constant.H>

#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>


namespace impactx::particles::electroncloud
{
namespace
{
    /** Copy an array on the host to the device */
    template <typename T_Device, typename T_Host>
    amrex::Gpu::DeviceVector<T_Device>
    to_device (std::vector<T_Host> const & host)
    {
        amrex::Gpu::HostVector<T_Device> buffer(host.size());
        std::transform(host.begin(), host.end(), buffer.begin(),
                       [](T_Host v) { return static_cast<T_Device>(v); });
        amrex::Gpu::DeviceVector<T_Device> device(host.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, buffer.begin(), buffer.end(), device.begin());
        return device;
    }

    /** Run a function for each row of matrices, in parallel */
    template <typename T_Function>
    void
    for_each_row (int num_rows, T_Function const & f)
    {
#ifdef AMREX_USE_GPU
        amrex::ParallelFor(num_rows, f);
#else
#ifdef AMREX_USE_OMP
#pragma omp parallel for
#endif
        for (int row = 0; row < num_rows; ++row) { f(row); }
#endif
    }

    /** result += factor * values */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void
    add_scaled (
        amrex::Real * AMREX_RESTRICT result,
        amrex::Real factor,
        amrex::Real const * AMREX_RESTRICT values,
        int size
    )
    {
        AMREX_PRAGMA_SIMD
        for (int i = 0; i < size; ++i) { result[i] += factor * values[i]; }
    }

    /** Sum over the products of the values of two arrays */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real
    dot (amrex::Real const * AMREX_RESTRICT a, amrex::Real const * AMREX_RESTRICT b, long size)
    {
        // independent sums for the vector units of CPUs
        constexpr int width = 8;
        amrex::Real sums[width] = {};
        long i = 0;
        for (; i + width <= size; i += width) {
            for (int l = 0; l < width; ++l) { sums[l] += a[i + l] * b[i + l]; }
        }
        for (; i < size; ++i) { sums[0] += a[i] * b[i]; }
        for (int l = 1; l < width; ++l) { sums[0] += sums[l]; }
        return sums[0];
    }

    /** Solve A X = B for a symmetric and positive definite matrix A
     *
     * This uses a Cholesky decomposition.
     *
     * @param[in] a matrix A with n rows, stored by row
     * @param[in,out] b right hand sides B with n rows, stored by row: replaced by X
     * @param[in] n number of rows
     */
    void
    solve_symmetric (std::vector<double> a, std::vector<double> & b, std::size_t n)
    {
        std::size_t const num_rhs = b.size() / n;

        // subtract a multiple of a row of B from another row
        auto const subtract = [&b, num_rhs](double factor, std::size_t from, std::size_t row) {
            for (std::size_t l = 0; l < num_rhs; ++l) {
                b[row * num_rhs + l] -= factor * b[from * num_rhs + l];
            }
        };
        auto const divide = [&b, num_rhs](double value, std::size_t row) {
            for (std::size_t l = 0; l < num_rhs; ++l) { b[row * num_rhs + l] /= value; }
        };

        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t k = 0; k < j; ++k) {
                for (std::size_t i = j; i < n; ++i) {
                    a[i * n + j] -= a[i * n + k] * a[j * n + k];
                }
            }
            double const diagonal = std::sqrt(a[j * n + j]);
            for (std::size_t i = j; i < n; ++i) { a[i * n + j] /= diagonal; }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < i; ++k) { subtract(a[i * n + k], k, i); }
            divide(a[i * n + i], i);
        }
        for (std::size_t i = n; i-- > 0;) {
            for (std::size_t k = i + 1; k < n; ++k) { subtract(a[k * n + i], k, i); }
            divide(a[i * n + i], i);
        }
    }
} // namespace

    PipePoisson::PipePoisson (spacecharge::BeamPipe const & pipe, int num_cells)
    : m_pipe(pipe)
    {
        using ablastr::constant::math::pi;
        using ablastr::constant::SI::epsilon_0;

        if (!pipe.has_walls()) { throw std::runtime_error("PipePoisson needs a beam pipe."); }

        // An elliptical pipe is at least one cell away from the sides of the mesh, where the
        // potential is zero without charges on the wall.
        int const margin = pipe.m_shape == spacecharge::BeamPipeShape::elliptical ? 1 : 0;
        if (num_cells < 8 || num_cells % 2 != 0) {
            throw std::runtime_error("PipePoisson needs an even number of at least 8 cells.");
        }
        double const hx = 2.0 * static_cast<double>(pipe.m_aperture_x) / (num_cells - 2 * margin);
        double const hy = 2.0 * static_cast<double>(pipe.m_aperture_y) / (num_cells - 2 * margin);

        m_mesh.m_num_cells = num_cells;
        m_mesh.m_x_lo = static_cast<amrex::Real>(-0.5 * num_cells * hx);
        m_mesh.m_y_lo = static_cast<amrex::Real>(-0.5 * num_cells * hy);
        m_mesh.m_inv_hx = static_cast<amrex::Real>(1.0 / hx);
        m_mesh.m_inv_hy = static_cast<amrex::Real>(1.0 / hy);

        // The mode k is even (k = 0, 2, ...) or odd (k = 1, 3, ...) in the quadrant around the node
        // in the center. The last odd mode is zero at all nodes.
        int const h = num_quadrant();
        auto const num_modes = static_cast<std::size_t>(h);
        m_sine.resize(2 * num_modes * num_modes);
        for (int part = 0; part <= 1; ++part) {
            for (int i = 0; i < h; ++i) {
                for (int l = 0; l < h; ++l) {
                    int const k = 2 * l + part;
                    m_sine[(part * h + i) * h + l] = k == num_cells - 1 ? 0.0 :
                        std::sqrt(2.0 / num_cells) *
                        std::sin(pi * (h + i) * (k + 1.0) / num_cells);
                }
            }
        }
        auto const eigenvalue = [num_cells](int k) {
            double const s = std::sin(0.5 * pi * (k + 1.0) / num_cells);
            return 4.0 * s * s;
        };
        m_inverse.resize(4 * num_modes * num_modes);
        for (int part = 0; part < 4; ++part) {
            for (int j = 0; j < h; ++j) {
                for (int i = 0; i < h; ++i) {
                    double const lambda_x = eigenvalue(2 * i + part % 2);
                    double const lambda_y = eigenvalue(2 * j + part / 2);
                    m_inverse[(part * h + j) * h + i] = 1.0 /
                        (epsilon_0 * (lambda_x * hy / hx + lambda_y * hx / hy));
                }
            }
        }

        if (pipe.m_shape == spacecharge::BeamPipeShape::elliptical) {
            init_wall();
            init_outer_nodes();
        }
    }

    bool
    PipePoisson::is_for (spacecharge::BeamPipe const & pipe, int num_cells) const
    {
        return pipe.m_shape == m_pipe.m_shape &&
            pipe.m_aperture_x == m_pipe.m_aperture_x &&
            pipe.m_aperture_y == m_pipe.m_aperture_y &&
            num_cells == m_mesh.m_num_cells;
    }

    void
    PipePoisson::init_wall ()
    {
        using ablastr::constant::math::pi;

        int const h = num_quadrant();
        auto const num_nodes = static_cast<std::size_t>(h) * h;
        // The wall is a circle in units of cells. A charge on the wall is spread over the next
        // nodes, and its field already ends there. For a potential that vanishes on the wall if it
        // is extrapolated from the inside, the points are shifted to the outside. This distance
        // does not depend on the number of cells and on the ratio of the apertures.
        double const shift = 0.195;
        double const radius = 0.5 * m_mesh.m_num_cells - 1.0 + shift;

        // With less than one point per cell, the potential of the charges at different points is
        // clearly different.
        double const distance = 1.5;  // in cells
        m_num_wall = static_cast<int>(0.5 * pi * radius / distance);
        auto const num_wall = static_cast<std::size_t>(m_num_wall);
        m_wall_node.resize(4 * num_wall);
        m_wall_weight.resize(4 * num_wall);
        for (std::size_t p = 0; p < num_wall; ++p)
        {
            double const angle = 0.5 * pi * (static_cast<double>(p) + 0.5) / m_num_wall;
            double const u = radius * std::cos(angle);
            double const v = radius * std::sin(angle);
            int const i = static_cast<int>(u);
            int const j = static_cast<int>(v);
            double const wx = u - i;
            double const wy = v - j;
            for (int l = 0; l < 4; ++l) {
                int const di = l % 2;
                int const dj = l / 2;
                // the potential is zero at the nodes on the sides of the mesh
                bool const is_side = i + di == h || j + dj == h;
                m_wall_node[4 * p + l] = is_side ? 0 : (j + dj) * h + i + di;
                m_wall_weight[4 * p + l] = is_side ? 0.0 :
                    (di == 0 ? 1.0 - wx : wx) * (dj == 0 ? 1.0 - wy : wy);
            }
        }

        m_wall_charge.assign(4 * num_wall * num_nodes, 0.0);
#ifdef AMREX_USE_OMP
#pragma omp parallel for
#endif
        for (int part = 0; part < 4; ++part)
        {
            double const * const sine_x = &m_sine[(part % 2) * num_nodes];
            double const * const sine_y = &m_sine[(part / 2) * num_nodes];
            double const * const inverse = &m_inverse[part * num_nodes];

            // Potential at all nodes of the charge 1 C/m at each point on the wall. This is also
            // the potential at the points on the wall for a charge at each node.
            std::vector<double> phi_wall(num_wall * num_nodes, 0.0);
            for (std::size_t p = 0; p < num_wall; ++p)
            {
                // sine transform, which is a product in x and y for each node
                std::vector<double> hat(num_nodes, 0.0);
                for (int node = 0; node < 4; ++node) {
                    double const w = m_wall_weight[4 * p + node];
                    double const * const row_x = &sine_x[m_wall_node[4 * p + node] % h * h];
                    double const * const row_y = &sine_y[m_wall_node[4 * p + node] / h * h];
                    for (int l = 0; l < h; ++l) {
                        for (int k = 0; k < h; ++k) { hat[l * h + k] += w * row_y[l] * row_x[k]; }
                    }
                }
                for (std::size_t k = 0; k < num_nodes; ++k) { hat[k] *= inverse[k]; }

                double * const phi = &phi_wall[p * num_nodes];
                std::vector<double> tmp(h);
                for (int jj = 0; jj < h; ++jj) {
                    std::fill(tmp.begin(), tmp.end(), 0.0);
                    for (int l = 0; l < h; ++l) {
                        double const factor = sine_y[jj * h + l];
                        for (int k = 0; k < h; ++k) { tmp[k] += factor * hat[l * h + k]; }
                    }
                    for (int ii = 0; ii < h; ++ii) {
                        double const * const row_x = &sine_x[ii * h];
                        for (int k = 0; k < h; ++k) { phi[jj * h + ii] += tmp[k] * row_x[k]; }
                    }
                }
            }

            // potential at the points on the wall for the charge 1 C/m at each point
            std::vector<double> matrix(num_wall * num_wall);
            for (std::size_t p = 0; p < num_wall; ++p) {
                double const * const phi = &phi_wall[p * num_nodes];
                for (std::size_t q = 0; q < num_wall; ++q) {
                    double sum = 0.0;
                    for (std::size_t l = 4 * q; l < 4 * q + 4; ++l) {
                        sum += m_wall_weight[l] * phi[m_wall_node[l]];
                    }
                    matrix[p * num_wall + q] = sum;
                }
            }

            // charges at the points on the wall that have the same potential there as a unit
            // charge at each node
            solve_symmetric(std::move(matrix), phi_wall, num_wall);
            std::copy(phi_wall.begin(), phi_wall.end(),
                      m_wall_charge.begin() + static_cast<std::ptrdiff_t>(part * phi_wall.size()));
        }
    }

    void
    PipePoisson::init_outer_nodes ()
    {
        double const center = 0.5 * m_mesh.m_num_cells;
        double const radius = center - 1.0;  // of the wall, in cells

        // Along a radius, the potential is a parabola that vanishes on the wall and has the values
        // at these distances from the wall, which are interpolated from 9 nodes each.
        double const distances[num_outer_points] = {3.0, 5.0};
        auto const quadratic = [](double u, double (&w)[3]) {
            w[0] = 0.5 * u * (u - 1.0);
            w[1] = 1.0 - u * u;
            w[2] = 0.5 * u * (u + 1.0);
        };

        for (int j = 0; j < m_mesh.num_nodes(); ++j) {
            for (int i = 0; i < m_mesh.num_nodes(); ++i)
            {
                // The charges on the wall change the potential in the next two cells. The
                // differences for the cells in the pipe need nodes up to 1 + sqrt(2) behind the
                // wall.
                double const r = std::hypot(i - center, j - center);
                if (r <= radius - 2.0 || r >= radius + 2.5) { continue; }

                m_outer_node.push_back(static_cast<int>(m_mesh.index(i, j)));
                double const distance = radius - r;
                for (int p = 0; p < num_outer_points; ++p)
                {
                    double const d = distances[p];
                    double const other = distances[1 - p];
                    double const w = distance * (distance - other) / (d * (d - other));
                    double const u = center + (i - center) * (radius - d) / r;
                    double const v = center + (j - center) * (radius - d) / r;
                    int const iu = static_cast<int>(std::lround(u));
                    int const jv = static_cast<int>(std::lround(v));
                    double wx[3], wy[3];
                    quadratic(u - iu, wx);
                    quadratic(v - jv, wy);
                    for (int dj = 0; dj < 3; ++dj) {
                        for (int di = 0; di < 3; ++di) {
                            m_outer_source.push_back(
                                static_cast<int>(m_mesh.index(iu + di - 1, jv + dj - 1)));
                            m_outer_weight.push_back(w * wx[di] * wy[dj]);
                        }
                    }
                }
            }
        }
    }

    PipePoisson::Workspace::Workspace (PipePoisson const & solver, int num_rhs)
    : m_mesh(solver.m_mesh),
      m_num_rhs(num_rhs),
      m_num_wall(solver.m_num_wall),
      m_sine(to_device<amrex::Real>(solver.m_sine)),
      m_inverse(to_device<amrex::Real>(solver.m_inverse)),
      m_wall_charge(to_device<amrex::Real>(solver.m_wall_charge)),
      m_wall_node(to_device<int>(solver.m_wall_node)),
      m_wall_weight(to_device<amrex::Real>(solver.m_wall_weight)),
      m_wall_solution(4 * static_cast<std::size_t>(solver.m_num_wall) * num_rhs),
      m_outer_node(to_device<int>(solver.m_outer_node)),
      m_outer_source(to_device<int>(solver.m_outer_source)),
      m_outer_weight(to_device<amrex::Real>(solver.m_outer_weight)),
      m_outer_phi(solver.m_outer_node.size() * num_rhs),
      m_part(solver.m_inverse.size() * num_rhs),
      m_tmp(solver.m_inverse.size() * num_rhs)
    {
        int const h = solver.num_quadrant();
        std::vector<double> transposed(solver.m_sine.size());
        for (int part = 0; part <= 1; ++part) {
            for (int i = 0; i < h; ++i) {
                for (int k = 0; k < h; ++k) {
                    transposed[(part * h + k) * h + i] = solver.m_sine[(part * h + i) * h + k];
                }
            }
        }
        m_sine_transposed = to_device<amrex::Real>(transposed);
    }

    void
    PipePoisson::Workspace::solve (amrex::Real const * charge, amrex::Real * phi)
    {
        using namespace amrex::literals;

        PipeMesh const mesh = m_mesh;
        long const size = mesh.size();
        int const h = mesh.m_num_cells / 2;  // also the index of the node in the center
        long const num_nodes = static_cast<long>(h) * h;
        amrex::Real const * const sine = m_sine.data();
        amrex::Real const * const sine_transposed = m_sine_transposed.data();
        amrex::Real const * const inverse = m_inverse.data();
        amrex::Real * const parts = m_part.data();
        amrex::Real * const tmp = m_tmp.data();

        // The four parts for each charge density: even or odd in x (number % 2), and even or odd in
        // y (number / 2 % 2). A row is a value of y for one of the parts.
        int const num_parts = 4 * m_num_rhs;
        int const num_rows = num_parts * h;

        for_each_row(num_rows, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const j = row % h;
            int const part = row / h;
            amrex::Real const sign_x = part % 2 == 0 ? 1.0_rt : -1.0_rt;
            amrex::Real const sign_y = part / 2 % 2 == 0 ? 1.0_rt : -1.0_rt;
            amrex::Real const * const values = &charge[part / 4 * size];
            amrex::Real const * const above = &values[mesh.index(h, h + j)];
            amrex::Real const * const below = &values[mesh.index(h, h - j)];
            amrex::Real * const result = &parts[static_cast<long>(row) * h];

            // the nodes in the center are their own mirror image
            amrex::Real const weight_y = j > 0 ? sign_y : 0.0_rt;
            result[0] = above[0] + weight_y * below[0];
            for (int i = 1; i < h; ++i) {
                result[i] = above[i] + sign_x * above[-i] +
                    weight_y * (below[i] + sign_x * below[-i]);
            }
        });

        // charges on the wall
        int const num_wall = m_num_wall;
        if (num_wall > 0)
        {
            amrex::Real const * const wall_charge = m_wall_charge.data();
            int const * const wall_node = m_wall_node.data();
            amrex::Real const * const wall_weight = m_wall_weight.data();
            amrex::Real * const solution = m_wall_solution.data();
            for_each_row(num_wall * num_parts, [=] AMREX_GPU_DEVICE (int row) noexcept
            {
                int const part = row / num_wall;
                long const matrix_row = static_cast<long>(part % 4) * num_wall + row % num_wall;
                solution[row] = dot(
                    &wall_charge[matrix_row * num_nodes], &parts[part * num_nodes], num_nodes);
            });
            // amrex::For: different points on the wall add to the same nodes
            amrex::For(num_wall * num_parts, [=] AMREX_GPU_DEVICE (int row) noexcept
            {
                amrex::Real * const part = &parts[row / num_wall * num_nodes];
                int const p = row % num_wall;
                for (int l = 4 * p; l < 4 * p + 4; ++l) {
                    amrex::Gpu::Atomic::AddNoRet(
                        &part[wall_node[l]], -wall_weight[l] * solution[row]);
                }
            });
        }

        // sine transform in x
        for_each_row(num_rows, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const part = row / h;
            amrex::Real const * const matrix = &sine[part % 2 * num_nodes];
            amrex::Real const * const values = &parts[static_cast<long>(row) * h];
            amrex::Real * const result = &tmp[static_cast<long>(row) * h];
            for (int k = 0; k < h; ++k) { result[k] = 0.0_rt; }
            for (int i = 0; i < h; ++i) {
                if (values[i] != 0.0_rt) { add_scaled(result, values[i], &matrix[i * h], h); }
            }
        });
        // sine transform in y and solution
        for_each_row(num_rows, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const l = row % h;
            int const part = row / h;
            amrex::Real const * const factors =
                &sine_transposed[part / 2 % 2 * num_nodes + static_cast<long>(l) * h];
            amrex::Real const * const eigen =
                &inverse[part % 4 * num_nodes + static_cast<long>(l) * h];
            amrex::Real * const result = &parts[static_cast<long>(row) * h];
            for (int k = 0; k < h; ++k) { result[k] = 0.0_rt; }
            for (int j = 0; j < h; ++j) {
                add_scaled(
                    result, factors[j], &tmp[part * num_nodes + static_cast<long>(j) * h], h);
            }
            for (int k = 0; k < h; ++k) { result[k] *= eigen[k]; }
        });
        // inverse sine transform in y
        for_each_row(num_rows, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const j = row % h;
            int const part = row / h;
            amrex::Real const * const factors =
                &sine[part / 2 % 2 * num_nodes + static_cast<long>(j) * h];
            amrex::Real * const result = &tmp[static_cast<long>(row) * h];
            for (int k = 0; k < h; ++k) { result[k] = 0.0_rt; }
            for (int l = 0; l < h; ++l) {
                add_scaled(
                    result, factors[l], &parts[part * num_nodes + static_cast<long>(l) * h], h);
            }
        });
        // inverse sine transform in x
        for_each_row(num_rows, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const part = row / h;
            amrex::Real const * const matrix = &sine_transposed[part % 2 * num_nodes];
            amrex::Real const * const values = &tmp[static_cast<long>(row) * h];
            amrex::Real * const result = &parts[static_cast<long>(row) * h];
            for (int i = 0; i < h; ++i) { result[i] = 0.0_rt; }
            for (int k = 0; k < h; ++k) { add_scaled(result, values[k], &matrix[k * h], h); }
        });

        // sum over the parts, with the potential zero on the sides
        int const n = mesh.num_nodes();
        for_each_row(n * m_num_rhs, [=] AMREX_GPU_DEVICE (int row) noexcept
        {
            int const j = row % n - h;
            int const abs_j = amrex::Math::abs(j);
            amrex::Real * const result = &phi[static_cast<long>(row) * n + h];
            if (abs_j == h) {
                for (int i = -h; i <= h; ++i) { result[i] = 0.0_rt; }
                return;
            }
            result[-h] = 0.0_rt;
            result[h] = 0.0_rt;

            amrex::Real const sign_y = j >= 0 ? 1.0_rt : -1.0_rt;
            amrex::Real const * const first =
                &parts[4 * (row / n) * num_nodes + static_cast<long>(abs_j) * h];
            for (int i = 0; i < h; ++i) {
                amrex::Real const even = first[i] + sign_y * first[2 * num_nodes + i];
                amrex::Real const odd =
                    first[num_nodes + i] + sign_y * first[3 * num_nodes + i];
                result[-i] = even - odd;
                result[i] = even + odd;
            }
        });

        // extrapolation to the nodes next to the wall of an elliptical pipe
        auto const num_outer = static_cast<int>(m_outer_node.size());
        if (num_outer > 0)
        {
            int const * const outer_node = m_outer_node.data();
            int const * const outer_source = m_outer_source.data();
            amrex::Real const * const outer_weight = m_outer_weight.data();
            amrex::Real * const outer_phi = m_outer_phi.data();
            amrex::ParallelFor(num_outer * m_num_rhs, [=] AMREX_GPU_DEVICE (int k) noexcept
            {
                amrex::Real const * const values = &phi[k / num_outer * size];
                long const first = static_cast<long>(k % num_outer) * num_outer_sources;
                amrex::Real sum = 0;
                for (int l = 0; l < num_outer_sources; ++l) {
                    sum += outer_weight[first + l] * values[outer_source[first + l]];
                }
                outer_phi[k] = sum;
            });
            amrex::ParallelFor(num_outer * m_num_rhs, [=] AMREX_GPU_DEVICE (int k) noexcept
            {
                phi[k / num_outer * size + outer_node[k % num_outer]] = outer_phi[k];
            });
        }
        amrex::Gpu::streamSynchronize();
    }

} // namespace impactx::particles::electroncloud
