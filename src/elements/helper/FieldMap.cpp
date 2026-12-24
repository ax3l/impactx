/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "FieldMap.H"

#include <ablastr/constant.H>

#ifdef ImpactX_USE_OPENPMD
#   include <openPMD/openPMD.hpp>
namespace io = openPMD;
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>


namespace impactx::elements
{
namespace
{
    /** A cubic spline through a line of samples at the positions 0, 1, ..., n-1
     *
     * The spline has continuous first and second derivatives. Its ends are not-a-knot, so that
     * a field that is cut by the boundary of the grid is not forced to a vanishing curvature.
     */
    class LineSpline
    {
    public:
        /** Allocate for a number of samples, which must be >= 4 */
        explicit LineSpline (int n)
          : m_n(n), m_f(n), m_m(n), m_c(n, 0.0), m_int(n)
        {
            // factors for the elimination in the tridiagonal system, for the rows 2 to n - 3
            for (int i = 2; i <= n - 3; ++i) {
                m_c[i] = 1.0 / (4.0 - (i == 2 ? 0.0 : m_c[i-1]));
            }
        }

        /** The samples; call @see update after a change */
        std::vector<double> & samples () { return m_f; }

        /** Find the second derivatives m at the samples: m[i-1] + 4 m[i] + m[i+1] = r[i] */
        void update ()
        {
            auto & m = m_m;
            int const n = m_n;
            auto const r = [this] (int i) {
                return 6.0 * ((m_f[i-1] - m_f[i]) + (m_f[i+1] - m_f[i]));
            };
            // not-a-knot: m[0] = 2 m[1] - m[2], so that 6 m[1] = r[1]; likewise at the end
            m[1] = r(1) / 6.0;
            m[n-2] = r(n-2) / 6.0;
            for (int i = 2; i <= n - 3; ++i) {
                double rhs = r(i) - m[i-1];
                if (i == n - 3) { rhs -= m[n-2]; }
                m[i] = rhs * m_c[i];
            }
            for (int i = n - 4; i >= 2; --i) {
                m[i] -= m_c[i] * m[i+1];
            }
            m[0] = 2.0 * m[1] - m[2];
            m[n-1] = 2.0 * m[n-2] - m[n-3];
        }

        /** Value at a position */
        [[nodiscard]] double value (double u) const
        {
            int const i = std::clamp(static_cast<int>(u), 0, m_n - 2);
            double const v = u - i;
            double const w = 1.0 - v;
            return w * m_f[i] + v * m_f[i+1] +
                ((w*w*w - w) * m_m[i] + (v*v*v - v) * m_m[i+1]) / 6.0;
        }

        /** Integral from a position to all samples */
        std::vector<double> const & integral_from (double u0)
        {
            m_int[0] = 0.0;
            for (int i = 1; i < m_n; ++i) {
                m_int[i] = m_int[i-1] + 0.5 * (m_f[i-1] + m_f[i]) - (m_m[i-1] + m_m[i]) / 24.0;
            }
            // from the sample before u0 to u0
            int const i = std::clamp(static_cast<int>(u0), 0, m_n - 2);
            double const v = u0 - i;
            double const w = 1.0 - v;
            double const start = m_int[i] +
                0.5 * (1.0 - w*w) * m_f[i] + 0.5 * v*v * m_f[i+1] +
                ((0.25 * (1.0 - w*w*w*w) - 0.5 * (1.0 - w*w)) * m_m[i] +
                 (0.25 * v*v*v*v - 0.5 * v*v) * m_m[i+1]) / 6.0;
            for (auto & value : m_int) { value -= start; }
            return m_int;
        }

        /** Coefficients of the cubic B-splines, which are centered at -1, 0, ..., n
         *
         * @param[out] c first of the n + 2 coefficients
         * @param stride distance of the coefficients in memory
         */
        void coefficients (double * c, std::size_t stride) const
        {
            auto const inner = [this] (int i) { return m_f[i] - m_m[i] / 6.0; };
            c[0] = 2.0 * inner(0) - inner(1) + m_m[0];
            for (int i = 0; i < m_n; ++i) {
                c[(i + 1) * stride] = inner(i);
            }
            c[(m_n + 1) * stride] = 2.0 * inner(m_n - 1) - inner(m_n - 2) + m_m[m_n - 1];
        }

    private:
        int m_n; //!< number of samples
        std::vector<double> m_f; //!< samples
        std::vector<double> m_m; //!< second derivatives at the samples
        std::vector<double> m_c; //!< elimination factors
        std::vector<double> m_int; //!< integrals to the samples
    };

    /** Position of the axis on the grid, in units of the distance of samples */
    double
    axis_position (amrex::ParticleReal first, amrex::ParticleReal last, int n)
    {
        return -double(first) / (double(last) - double(first)) * (n - 1);
    }

    /** Validate the components of a field
     *
     * @return is there any sample?
     */
    bool
    check_samples (FieldMap::Samples const & samples, std::size_t num, std::string const & what)
    {
        bool any = false;
        for (auto const & component : samples) {
            if (component.empty()) { continue; }
            any = true;
            if (component.size() != num) {
                throw std::invalid_argument(
                    "FieldMap: a component of " + what + " has " +
                    std::to_string(component.size()) + " samples, expected nx * ny * nz = " +
                    std::to_string(num) + "!");
            }
            if (!std::all_of(component.begin(), component.end(),
                             [] (amrex::ParticleReal f) { return std::isfinite(f); })) {
                throw std::invalid_argument(
                    "FieldMap: " + what + " has samples that are not finite!");
            }
        }
        return any;
    }
} // namespace

    FieldMap::FieldMap (
        std::array<int, 3> shape,
        std::array<amrex::ParticleReal, 4> extent,
        Samples b,
        Samples e,
        Samples cb
    )
      : m_shape(shape), m_extent(extent),
        m_b(std::move(b)), m_e(std::move(e)), m_cb(std::move(cb))
    {
        auto const [nx, ny, nz] = m_shape;
        if (std::min({nx, ny, nz}) < min_samples) {
            throw std::invalid_argument(
                "FieldMap: needs at least " + std::to_string(min_samples) +
                " samples in each direction!");
        }
        for (int d = 0; d < 2; ++d) {
            auto const first = m_extent[2*d];
            auto const last = m_extent[2*d + 1];
            if (!(first < last) || !(first <= 0) || !(last >= 0)) {
                throw std::invalid_argument(
                    "FieldMap: the grid must be ascending and contain the axis x = y = 0!");
            }
        }

        std::size_t const num = std::size_t(nx) * std::size_t(ny) * std::size_t(nz);
        m_has_b = check_samples(m_b, num, "the magnetic field");
        m_has_e = check_samples(m_e, num, "the electric field");
        m_has_cb = check_samples(m_cb, num, "the magnetic field of the RF field");
        if (m_has_cb && !m_has_e) {
            throw std::invalid_argument(
                "FieldMap: the magnetic field of an RF field needs its electric field!");
        }
        int const nf = num_stored();
        if (nf == 0) { return; }

        // B-splines in x and y in each plane of samples
        std::size_t const size = std::size_t(plane_points()) * nf;
        m_coefficients.assign(size * std::size_t(nz + 2), 0.0);
        LineSpline line_x(nx);
        LineSpline line_y(ny);
        std::vector<double> in_y(std::size_t(nx) * std::size_t(ny + 2));
        std::array<std::vector<double>, 4> f;
        for (auto & function : f) { function.resize(std::size_t(nx) * std::size_t(ny)); }

        for (int iz = 0; iz < nz; ++iz)
        {
            // add functions, starting from the function with the index first
            auto const add = [&] (int first, int num_added)
            {
                for (int c = 0; c < num_added; ++c)
                {
                    for (int ix = 0; ix < nx; ++ix) {
                        std::copy_n(&f[c][std::size_t(ix) * ny], ny, line_y.samples().begin());
                        line_y.update();
                        line_y.coefficients(&in_y[std::size_t(ix) * (ny + 2)], 1);
                    }
                    for (int j = 0; j < ny + 2; ++j) {
                        for (int ix = 0; ix < nx; ++ix) {
                            line_x.samples()[ix] = in_y[std::size_t(ix) * (ny + 2) + j];
                        }
                        line_x.update();
                        line_x.coefficients(
                            &m_coefficients[
                                std::size_t(iz) * size + std::size_t(j) * nf + first + c],
                            std::size_t(ny + 2) * nf);
                    }
                }
            };

            if (m_has_b) {
                vector_potential(m_b, iz, f);
                add(0, num_components);
            }
            if (m_has_e) {
                if (m_has_cb) {
                    vector_potential(m_cb, iz, f);
                } else {
                    for (int c = 0; c < num_components; ++c) {
                        for (std::size_t i = 0; i < f[c].size(); ++i) {
                            f[c][i] = m_e[c].empty() ? 0.0 : m_e[c][i * nz + iz];
                        }
                    }
                }
                scalar_potential(iz, f[num_components]);
                add(m_has_b ? num_components : 0, num_components + 1);
            }
        }

        // B-splines in z
        LineSpline line_z(nz);
        for (std::size_t i = 0; i < size; ++i) {
            for (int iz = 0; iz < nz; ++iz) {
                line_z.samples()[iz] = m_coefficients[std::size_t(iz) * size + i];
            }
            line_z.update();
            line_z.coefficients(m_coefficients.data() + i, size);
        }

        // Ez on the axis, and its integral
        if (m_has_e) {
            m_axis_ez.assign(std::size_t(nz + 2), 0.0);
            m_axis_potential.assign(std::size_t(nz + 2), 0.0);
            if (m_e[2].empty()) { return; }
            double const x0 = axis_position(m_extent[0], m_extent[1], nx);
            double const y0 = axis_position(m_extent[2], m_extent[3], ny);
            for (int iz = 0; iz < nz; ++iz) {
                for (int ix = 0; ix < nx; ++ix) {
                    for (int iy = 0; iy < ny; ++iy) {
                        line_y.samples()[iy] = m_e[2][(std::size_t(ix) * ny + iy) * nz + iz];
                    }
                    line_y.update();
                    line_x.samples()[ix] = line_y.value(y0);
                }
                line_x.update();
                line_z.samples()[iz] = line_x.value(x0);
            }
            line_z.update();
            line_z.coefficients(m_axis_ez.data(), 1);

            auto const & integral = line_z.integral_from(0.0);
            for (int iz = 0; iz < nz; ++iz) {
                line_z.samples()[iz] = -integral[iz] / (nz - 1);
            }
            line_z.update();
            line_z.coefficients(m_axis_potential.data(), 1);
        }
    }

    std::vector<double>
    FieldMap::line_integral (
        std::vector<amrex::ParticleReal> const & b,
        bool along_x,
        int iz
    ) const
    {
        int const nx = m_shape[0];
        int const ny = m_shape[1];
        int const nz = m_shape[2];

        // the direction of the integral, and the other one
        int const n = along_x ? nx : ny;
        int const num_lines = along_x ? ny : nx;
        std::size_t const stride = along_x ? ny : 1;
        std::size_t const line_stride = along_x ? 1 : ny;
        amrex::ParticleReal const first = m_extent[along_x ? 0 : 2];
        amrex::ParticleReal const last = m_extent[along_x ? 1 : 3];
        double const axis = axis_position(first, last, n);
        double const h = (double(last) - double(first)) / (n - 1);

        LineSpline line(n);
        std::vector<double> integral(std::size_t(nx) * ny);
        for (int l = 0; l < num_lines; ++l) {
            for (int i = 0; i < n; ++i) {
                line.samples()[i] = b[(l * line_stride + i * stride) * nz + iz];
            }
            line.update();
            auto const & values = line.integral_from(axis);
            for (int i = 0; i < n; ++i) {
                integral[l * line_stride + i * stride] = h * values[i];
            }
        }
        return integral;
    }

    void
    FieldMap::path_integral (
        std::vector<amrex::ParticleReal> const & fx,
        std::vector<amrex::ParticleReal> const & fy,
        double sign_x,
        double sign_y,
        int iz,
        std::vector<double> & f
    ) const
    {
        int const nx = m_shape[0];
        int const ny = m_shape[1];
        std::fill(f.begin(), f.end(), 0.0);
        if (!fx.empty()) {
            // along x at y, and along x on the axis
            auto const integral = line_integral(fx, true, iz);
            double const y0 = axis_position(m_extent[2], m_extent[3], ny);
            LineSpline line(ny);
            for (int ix = 0; ix < nx; ++ix) {
                std::size_t const i = std::size_t(ix) * ny;
                std::copy_n(&integral[i], ny, line.samples().begin());
                line.update();
                double const on_axis = line.value(y0);
                for (int iy = 0; iy < ny; ++iy) {
                    f[i + iy] += 0.5 * sign_x * (integral[i + iy] + on_axis);
                }
            }
        }
        if (!fy.empty()) {
            // along y at x, and along y on the axis
            auto const integral = line_integral(fy, false, iz);
            double const x0 = axis_position(m_extent[0], m_extent[1], nx);
            LineSpline line(nx);
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    line.samples()[ix] = integral[std::size_t(ix) * ny + iy];
                }
                line.update();
                double const on_axis = line.value(x0);
                for (int ix = 0; ix < nx; ++ix) {
                    std::size_t const i = std::size_t(ix) * ny + iy;
                    f[i] += 0.5 * sign_y * (integral[i] + on_axis);
                }
            }
        }
    }

    void
    FieldMap::vector_potential (
        Samples const & b,
        int iz,
        std::array<std::vector<double>, 4> & a
    ) const
    {
        auto const & [bx, by, bz] = b;
        std::fill(a[0].begin(), a[0].end(), 0.0);
        std::fill(a[1].begin(), a[1].end(), 0.0);
        if (!bz.empty()) {
            auto const along_y = line_integral(bz, false, iz);
            auto const along_x = line_integral(bz, true, iz);
            for (std::size_t i = 0; i < along_x.size(); ++i) {
                a[0][i] = -0.5 * along_y[i];
                a[1][i] = 0.5 * along_x[i];
            }
        }
        path_integral(by, bx, -1.0, 1.0, iz, a[2]);
    }

    void
    FieldMap::scalar_potential (int iz, std::vector<double> & phi) const
    {
        path_integral(m_e[0], m_e[1], -1.0, -1.0, iz, phi);
    }

    FieldMap::PlaneWeights
    FieldMap::plane_weights (double u, bool derivative) const
    {
        int const n = m_shape[2] - 1;
        double const w = std::clamp(u, 0.0, 1.0) * n;
        int const iz = std::min(static_cast<int>(w), n - 1);
        double const v = w - iz;
        if (derivative) {
            return {iz, {
                -0.5 * n * (1.0 - v) * (1.0 - v),
                0.5 * n * (3.0 * v - 4.0) * v,
                0.5 * n * ((-3.0 * v + 2.0) * v + 1.0),
                0.5 * n * v * v
            }};
        }
        return {iz, {
            (1.0 - v) * (1.0 - v) * (1.0 - v) / 6.0,
            ((3.0 * v - 6.0) * v * v + 4.0) / 6.0,
            (((-3.0 * v + 3.0) * v + 3.0) * v + 1.0) / 6.0,
            v * v * v / 6.0
        }};
    }

    void
    FieldMap::add_planes (
        PlaneWeights const & w,
        double k,
        double potential,
        amrex::ParticleReal * values
    ) const
    {
        int const num_points = plane_points();
        std::size_t const nf = num_functions(k);
        std::size_t const stored = num_stored();
        std::size_t const size = std::size_t(num_points) * stored;
        double const * const c = m_coefficients.data() + std::size_t(w.first) * size;

        // values of a stored function in the plane, times a factor and plus a constant
        auto const add = [&] (std::size_t to, std::size_t from, double factor, double constant) {
            double const w0 = factor * w.weight[0];
            double const w1 = factor * w.weight[1];
            double const w2 = factor * w.weight[2];
            double const w3 = factor * w.weight[3];
            for (int i = 0; i < num_points; ++i) {
                double const * const f = c + std::size_t(i) * stored + from;
                values[std::size_t(i) * nf + to] = static_cast<amrex::ParticleReal>(
                    w0 * f[0] + w1 * f[size] + w2 * f[2 * size] + w3 * f[3 * size] + constant);
            }
        };

        std::size_t const electric = m_has_b ? num_components : 0;
        if (m_has_b) {
            for (std::size_t i = 0; i < num_components; ++i) { add(i, i, 1.0, 0.0); }
        }
        if (!m_has_e) { return; }
        if (k > 0)
        {
            // the RF vector potential: from A to -w A, plus the part from Ez on the axis
            double const factor = m_has_cb ? -k : 1.0;
            double ez = 0.0;
            for (int i = 0; m_has_cb && i < 4; ++i) {
                ez += w.weight[i] * m_axis_ez[w.first + i];
            }
            add(electric, electric, factor, 0.0);
            add(electric + 1, electric + 1, factor, 0.0);
            add(electric + 2, electric + 2, factor, ez);
        }
        if (has_scalar(k)) {
            add(nf - 1, electric + num_components, 1.0, potential);
        }
    }

    void
    FieldMap::plane (double u, double k, amrex::ParticleReal * values) const
    {
        add_planes(plane_weights(u, false), k, 0.0, values);
    }

    void
    FieldMap::plane_derivative (
        double u,
        double length,
        double k,
        amrex::ParticleReal * values
    ) const
    {
        PlaneWeights w = plane_weights(u, true);
        // the potential on the axis is proportional to the length: its derivative is not
        double potential = 0.0;
        for (int i = 0; m_has_e && !(k > 0) && i < 4; ++i) {
            potential += w.weight[i] * m_axis_potential[w.first + i];
        }
        for (auto & weight : w.weight) { weight /= length; }
        add_planes(w, k, potential, values);
    }

    double
    FieldMap::axis_potential (double u, double length) const
    {
        PlaneWeights const w = plane_weights(u, false);
        double potential = 0.0;
        for (int i = 0; m_has_e && i < 4; ++i) {
            potential += w.weight[i] * m_axis_potential[w.first + i];
        }
        return length * potential;
    }

    // The layout of the file is the one of WarpX, "Source/Initialization/ExternalField.cpp": the
    // same field map can be used in both codes.
    FieldMapFile
    read_field_map ([[maybe_unused]] std::string const & openpmd_path)
    {
#ifdef ImpactX_USE_OPENPMD
        auto const error = [&openpmd_path] (std::string const & message) {
            return std::runtime_error("Field map in " + openpmd_path + ": " + message);
        };

        // every MPI rank reads the file on its own, which also works before AMReX is initialized
        auto series = io::Series(openpmd_path, io::Access::READ_ONLY);
        if (series.iterations.empty()) { throw error("no iteration found"); }
        io::Iteration iteration = series.iterations.begin()->second;

        // position of x, y and z in the axis labels, and the grid along x, y and z
        std::array<int, 3> shape = {0, 0, 0};
        std::array<double, 3> first{};
        std::array<double, 3> spacing{};
        bool found = false;

        auto const read = [&] (std::string const & name) {
            FieldMap::Samples samples;
            if (!iteration.meshes.contains(name)) { return samples; }
            io::Mesh mesh = iteration.meshes[name];
            if (mesh.geometry() != io::Mesh::Geometry::cartesian) {
                throw error("the mesh " + name + " is not Cartesian");
            }

            // the grid, sorted from the order in the file to x, y, z
            std::vector<std::string> const labels = mesh.axisLabels();
            std::vector<double> const mesh_spacing = mesh.gridSpacing<double>();
            std::vector<double> const offset = mesh.gridGlobalOffset();
            std::array<int, 3> axis{};
            std::array<double, 3> mesh_first{};
            std::array<double, 3> mesh_dx{};
            for (int d = 0; d < 3; ++d) {
                auto const it = std::find(labels.begin(), labels.end(), std::string(1, "xyz"[d]));
                if (labels.size() != 3 || it == labels.end()) {
                    throw error("the mesh " + name + " does not have the axes x, y and z");
                }
                int const label = static_cast<int>(it - labels.begin());
                mesh_dx[d] = mesh_spacing.at(label) * mesh.gridUnitSI();
                mesh_first[d] = offset.at(label) * mesh.gridUnitSI();
                // files of Fortran codes list the attributes of the axes in inverse order
                bool const inverse = mesh.dataOrder() == io::Mesh::DataOrder::F;
                axis[d] = inverse ? 2 - label : label;
            }

            for (int c = 0; c < 3; ++c)
            {
                std::string const component_name(1, "xyz"[c]);
                if (!mesh.contains(component_name)) { continue; }
                auto component = mesh[component_name];
                for (auto const position : component.position<double>()) {
                    if (position != 0.0) {
                        throw error("the components of " + name + " must be on the grid points");
                    }
                }

                io::Extent const extent = component.getExtent();
                std::array<int, 3> n{};
                for (int d = 0; d < 3; ++d) { n[d] = static_cast<int>(extent.at(axis[d])); }
                if (!found) {
                    found = true;
                    shape = n;
                    first = mesh_first;
                    spacing = mesh_dx;
                }
                for (int d = 0; d < 3; ++d) {
                    double const tolerance = 1.0e-6 * spacing[d];
                    if (n[d] != shape[d] || std::abs(mesh_dx[d] - spacing[d]) > tolerance ||
                        std::abs(mesh_first[d] - first[d]) > tolerance) {
                        throw error("all fields must be on the same grid");
                    }
                }

                std::vector<double> data;
                auto const load = [&] (auto value) {
                    auto const chunk = component.loadChunk<decltype(value)>();
                    series.flush();
                    data.assign(chunk.get(), chunk.get() + extent[0] * extent[1] * extent[2]);
                };
                if (component.getDatatype() == io::Datatype::FLOAT) {
                    load(float(0));
                } else {
                    load(double(0));
                }

                // files can have a mesh for a field that is zero, such as E for a magnet
                if (std::all_of(data.begin(), data.end(), [] (double f) { return f == 0.0; })) {
                    continue;
                }

                // sort from the order in the file to z running fastest
                std::array<std::size_t, 3> const file_stride =
                    {extent[1] * extent[2], extent[2], 1};
                double const unit = component.unitSI();
                samples[c].resize(data.size());
                std::size_t i = 0;
                for (std::size_t ix = 0; ix < std::size_t(n[0]); ++ix) {
                    for (std::size_t iy = 0; iy < std::size_t(n[1]); ++iy) {
                        for (std::size_t iz = 0; iz < std::size_t(n[2]); ++iz, ++i) {
                            samples[c][i] = static_cast<amrex::ParticleReal>(unit * data[
                                ix * file_stride[axis[0]] +
                                iy * file_stride[axis[1]] +
                                iz * file_stride[axis[2]]]);
                        }
                    }
                }
            }
            return samples;
        };

        FieldMap::Samples b = read("B");
        FieldMap::Samples e = read("E");
        FieldMap::Samples cb = read("B_rf");
        for (auto & component : cb) {
            for (auto & value : component) {
                value *= static_cast<amrex::ParticleReal>(ablastr::constant::SI::c);
            }
        }
        if (!found) { throw error("neither a mesh B nor a mesh E found"); }

        auto const last = [&] (int d) { return first[d] + (shape[d] - 1) * spacing[d]; };
        return {
            static_cast<amrex::ParticleReal>((shape[2] - 1) * spacing[2]),
            FieldMap(
                shape,
                {
                    static_cast<amrex::ParticleReal>(first[0]),
                    static_cast<amrex::ParticleReal>(last(0)),
                    static_cast<amrex::ParticleReal>(first[1]),
                    static_cast<amrex::ParticleReal>(last(1))
                },
                std::move(b),
                std::move(e),
                std::move(cb))
        };
#else
        throw std::runtime_error("read_field_map: ImpactX was compiled without openPMD support");
#endif
    }

} // namespace impactx::elements
