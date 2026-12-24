/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "FieldMap3D.H"

#include <ablastr/constant.H>

#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>


namespace impactx::elements
{
namespace
{
    using Matrix3 = std::array<std::array<double, 3>, 3>;

    /** Second derivatives of the Hamiltonian of @see FieldMap3DPusher::step */
    struct Hessian
    {
        Matrix3 qq{}; //!< in q = (x, y, t)
        Matrix3 qp{}; //!< in q and p = (px, py, pt)
        Matrix3 pp{}; //!< in p
    };

    /** Evaluate the second derivatives of the Hamiltonian
     *
     * @param pusher a pusher with host views of the field
     * @param j index of the plane
     * @param c coordinates, inside of the map
     */
    Hessian
    hessian (FieldMap3DPusher const & pusher, int j, FieldMap3DCoordinates const & c)
    {
        // B-splines with their first and second derivatives
        auto const splines = [] (double f, int n, double inv_h) {
            int const i = std::clamp(static_cast<int>(f), 0, n - 2);
            double const u = f - i;
            double const v = 1.0 - u;
            double const h2 = inv_h * inv_h;
            return std::make_pair(i, std::array<std::array<double, 4>, 3>{{
                {v*v*v / 6.0, ((3.0*u - 6.0)*u*u + 4.0) / 6.0,
                 ((3.0*v - 6.0)*v*v + 4.0) / 6.0, u*u*u / 6.0},
                {-0.5*inv_h*v*v, 0.5*inv_h*(3.0*u - 4.0)*u,
                 -0.5*inv_h*(3.0*v - 4.0)*v, 0.5*inv_h*u*u},
                {h2*v, h2*(3.0*u - 2.0), h2*(3.0*v - 2.0), h2*u}
            }});
        };
        auto const [ix, wx] = splines(
            (double(c.x) - pusher.m_xmin) * pusher.m_inv_dx, pusher.m_nx, pusher.m_inv_dx);
        auto const [iy, wy] = splines(
            (double(c.y) - pusher.m_ymin) * pusher.m_inv_dy, pusher.m_ny, pusher.m_inv_dy);

        int const nf = pusher.m_num_functions;
        auto const * const plane =
            pusher.m_coefficients + static_cast<std::ptrdiff_t>(j) * pusher.m_plane_size;
        auto const sum = [&, ix = ix, iy = iy, &wx = wx, &wy = wy] (int i, int ox, int oy) {
            double value = 0.0;
            for (int kx = 0; kx < 4; ++kx) {
                for (int ky = 0; ky < 4; ++ky) {
                    value += wx[ox][kx] * wy[oy][ky] *
                        plane[((ix + kx) * (pusher.m_ny + 2) + iy + ky) * nf + i];
                }
            }
            return value;
        };

        // Value, first and second derivatives in q of the three components of the vector
        // potential and of the scalar potential
        std::array<double, 4> a{};
        std::array<std::array<double, 3>, 4> da{};
        std::array<Matrix3, 4> dda{};
        auto const add = [&] (int i, int function, double s, double ds, double dds) {
            double const f = sum(function, 0, 0);
            double const fx = sum(function, 1, 0);
            double const fy = sum(function, 0, 1);
            double const fxy = sum(function, 1, 1);
            a[i] += s * f;
            da[i][0] += s * fx;
            da[i][1] += s * fy;
            da[i][2] += ds * f;
            dda[i][0][0] += s * sum(function, 2, 0);
            dda[i][1][1] += s * sum(function, 0, 2);
            dda[i][2][2] += dds * f;
            dda[i][0][1] += s * fxy;
            dda[i][1][0] += s * fxy;
            dda[i][0][2] += ds * fx;
            dda[i][2][0] += ds * fx;
            dda[i][1][2] += ds * fy;
            dda[i][2][1] += ds * fy;
        };
        if (pusher.m_static_factor != 0) {
            for (int i = 0; i < 3; ++i) { add(i, i, pusher.m_static_factor, 0.0, 0.0); }
        }
        if (pusher.m_k > 0) {
            double const k = pusher.m_k;
            double const psi = k * double(c.t) + double(pusher.m_planes[j].phase);
            double const s = pusher.m_electric_factor * std::sin(psi);
            double const co = pusher.m_electric_factor * std::cos(psi);
            int const first = nf - (pusher.m_has_scalar ? 4 : 3);
            for (int i = 0; i < 3; ++i) { add(i, first + i, -s / k, -co, k * s); }
            if (pusher.m_has_scalar) { add(3, first + 3, co, -k * s, -k * k * co); }
        } else if (pusher.m_has_scalar) {
            double const s = pusher.m_electric_factor;
            a[3] = s * double(pusher.m_planes[j].potential);
            add(3, nf - 1, s, 0.0, 0.0);
        }

        // H = -w - az - pt/beta, with the energy e = 1/beta - pt - phi, u = p - a, and
        //   w^2 = e^2 - 1/(beta gamma)^2 - ux^2 - uy^2
        double const ib = pusher.m_inv_beta;
        double const energy = ib - double(c.pt) - a[3];
        std::array<double, 2> const u = {double(c.px) - a[0], double(c.py) - a[1]};
        double const w = std::sqrt(energy * energy - (ib * ib - 1.0) - u[0] * u[0] - u[1] * u[1]);

        // first derivatives of the energy and of u, and of w^2/2: q first, then p
        std::array<double, 6> const de = {-da[3][0], -da[3][1], -da[3][2], 0.0, 0.0, -1.0};
        std::array<std::array<double, 6>, 2> du{};
        std::array<double, 6> dw2{};
        for (int i = 0; i < 2; ++i) {
            for (int q = 0; q < 3; ++q) { du[i][q] = -da[i][q]; }
            du[i][3 + i] = 1.0;
        }
        for (int v = 0; v < 6; ++v) {
            dw2[v] = energy * de[v] - u[0] * du[0][v] - u[1] * du[1][v];
        }
        auto const second = [&] (int v1, int v2) {
            bool const positions = v1 < 3 && v2 < 3;
            double ddw2 = de[v1] * de[v2];
            if (positions) { ddw2 -= energy * dda[3][v1][v2]; }
            for (int i = 0; i < 2; ++i) {
                ddw2 -= du[i][v1] * du[i][v2];
                if (positions) { ddw2 += u[i] * dda[i][v1][v2]; }
            }
            double value = -ddw2 / w + dw2[v1] * dw2[v2] / (w * w * w);
            if (positions) { value -= dda[2][v1][v2]; }
            return value;
        };
        Hessian h;
        for (int v1 = 0; v1 < 3; ++v1) {
            for (int v2 = 0; v2 < 3; ++v2) {
                h.qq[v1][v2] = second(v1, v2);
                h.qp[v1][v2] = second(v1, v2 + 3);
                h.pp[v1][v2] = second(v1 + 3, v2 + 3);
            }
        }
        return h;
    }

    /** Solve (1 + s m) x = b, or with the transposed matrix m, for a small s m */
    std::array<double, 3>
    solve_linear (Matrix3 const & m, bool transposed, double s, std::array<double, 3> const & b)
    {
        Matrix3 a{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a[i][j] = (i == j ? 1.0 : 0.0) + s * (transposed ? m[j][i] : m[i][j]);
            }
        }
        auto const det = [] (Matrix3 const & d) {
            return d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1])
                - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0])
                + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
        };
        double const d = det(a);
        std::array<double, 3> x{};
        for (int k = 0; k < 3; ++k) {
            Matrix3 ak = a;
            for (int i = 0; i < 3; ++i) { ak[i][k] = b[i]; }
            x[k] = det(ak) / d;
        }
        return x;
    }

    /** The linear map of a rotation of the coordinate plane, @see PRotGPU::transport_map */
    void
    linear_rotation (
        std::array<std::array<double, 6>, 6> & m,
        double angle0,
        double angle1,
        double inv_beta
    )
    {
        double const cos0 = std::cos(angle0);
        double const cos1 = std::cos(angle1);
        double const s = std::sin(angle1 - angle0) * inv_beta;
        for (int c = 0; c < 6; ++c) {
            double const x = m[0][c];
            m[0][c] = cos0 / cos1 * x;
            m[2][c] += s / cos1 * x;
            m[3][c] = cos1 / cos0 * m[3][c] - s / cos0 * m[5][c];
        }
    }
} // namespace

    FieldMap3DGPU::FieldMap3DGPU (
        amrex::ParticleReal ds,
        std::shared_ptr<FieldMap const> map,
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
      : FieldMap3DPusher(ds, bscale, escale, freq, phase, follow_orbit, x_in, phi_in, dx, dy,
                         rotation_degree, aperture_x, aperture_y, int_order, mapsteps, nslice),
        m_field(std::move(map))
    {
        if (!m_field) {
            throw std::invalid_argument("FieldMap3D: needs a field map!");
        }
        auto const [nx, ny, nz] = m_field->shape();
        auto const [xmin, xmax, ymin, ymax] = m_field->extent();
        m_nx = nx;
        m_ny = ny;
        m_xmin = xmin;
        m_ymin = ymin;
        m_inv_dx = static_cast<amrex::ParticleReal>((nx - 1) / (double(xmax) - double(xmin)));
        m_inv_dy = static_cast<amrex::ParticleReal>((ny - 1) / (double(ymax) - double(ymin)));
        check();
    }

    void
    FieldMap3DGPU::check () const
    {
        if (m_int_order != 2 && m_int_order != 4) {
            throw std::invalid_argument("FieldMap3D: int_order must be 2 or 4!");
        }
        if (m_mapsteps <= 0) {
            throw std::invalid_argument("FieldMap3D: mapsteps must be > 0!");
        }
        if (!(m_freq >= 0)) {
            throw std::invalid_argument("FieldMap3D: freq must be >= 0!");
        }
        if (m_field->has_cb() && m_freq == 0) {
            throw std::invalid_argument(
                "FieldMap3D: the magnetic field of an RF field requires a freq > 0!");
        }
        if (m_field->has_e() && m_freq == 0 && m_phase != 0) {
            throw std::invalid_argument(
                "FieldMap3D: a phase requires a freq > 0! Without, the electric field is static.");
        }
        if (!m_follow_orbit && (m_x_in != 0 || m_phi_in != 0)) {
            throw std::invalid_argument("FieldMap3D: x_in and phi_in require follow_orbit!");
        }
        if (!(std::abs(m_phi_in) < 90)) {
            throw std::invalid_argument("FieldMap3D: phi_in must be between -90 and 90 degrees!");
        }
    }

    FieldMap3DPusher
    FieldMap3DGPU::prepare_planes (
        amrex::ParticleReal z0,
        amrex::ParticleReal length,
        double t
    ) const
    {
        using ablastr::constant::math::pi;

        // Lengths of the integration steps. The method of fourth order is the composition of
        // five steps by M. Suzuki, Phys. Lett. A 146, 319 (1990), which does not leave the
        // interval between the start and the end of the composed step.
        std::vector<double> steps = {1.0};
        if (m_int_order == 4) {
            double const g = 1.0 / (4.0 - std::cbrt(4.0));
            steps = {g, g, 1.0 - 4.0 * g, g, g};
        }
        int const num_steps = m_mapsteps * static_cast<int>(steps.size());
        double const h = double(length) / m_mapsteps;

        auto & planes = m_plane_data.host();
        auto & coefficients = m_coefficient_data.host();
        planes.assign(std::size_t(num_steps) + 1u, FieldMap3DPlane{});
        coefficients.resize((std::size_t(num_steps) + 1u) * std::size_t(m_plane_size));
        m_plane_positions.resize(std::size_t(num_steps) + 1u);

        // static electric potential on the axis, relative to the first plane
        double const map_length = std::abs(double(m_ds));
        bool const is_static = m_has_scalar && !(m_k > 0);
        double const potential0 =
            is_static ? m_field->axis_potential(double(z0) / map_length, map_length) : 0.0;

        double const phase = double(m_phase) * pi / 180.0 + double(m_k) * t;
        int j = 0;
        auto const add_plane = [&] (double dz, double step) {
            planes[j].step = static_cast<amrex::ParticleReal>(step);
            planes[j].phase = static_cast<amrex::ParticleReal>(
                std::fmod(phase + double(m_k) * double(m_inv_beta) * dz, 2.0 * pi));
            double const u = (double(z0) + dz) / map_length;
            if (is_static) {
                planes[j].potential = static_cast<amrex::ParticleReal>(
                    m_field->axis_potential(u, map_length) - potential0);
            }
            m_plane_positions[j] = u;
            m_field->plane(
                u, m_k, coefficients.data() + std::size_t(j) * std::size_t(m_plane_size));
            ++j;
        };
        for (int i = 0; i < m_mapsteps; ++i) {
            double dz = i * h;
            for (double const step : steps) {
                add_plane(dz, step * h);
                dz += step * h;
            }
        }
        add_plane(length, 0.0);

        m_num_steps = num_steps;
        FieldMap3DPusher pusher = *this;
        pusher.m_planes = planes.data();
        pusher.m_coefficients = coefficients.data();
        return pusher;
    }

    void
    FieldMap3DGPU::track_orbit (
        FieldMap3DPusher const & pusher,
        FieldMap3DCoordinates & ref,
        LinearMap * linear
    ) const
    {
        using namespace amrex::literals; // for _rt and _prt

        FieldMap3DPotential a;
        bool valid = pusher.potential<true>(0, ref, a);
        for (int j = 0; valid && j < m_num_steps; ++j)
        {
            FieldMap3DCoordinates const start = ref;
            FieldMap3DCoordinates half = ref;
            amrex::ParticleReal const h = pusher.m_planes[j].step;
            amrex::ParticleReal const hh = 0.5_prt * h;
            if (m_follow_orbit)
            {
                // the momenta between the kicks
                for (int i = 0; linear && i < 20; ++i) {
                    amrex::ParticleReal const ux = half.px - a.ax;
                    amrex::ParticleReal const ut = half.pt + a.phi;
                    amrex::ParticleReal const g =
                        hh * kinematic_terms(ux, 0_prt, ut, m_inv_beta).inv_pz;
                    amrex::ParticleReal const ge = g * (m_inv_beta - ut);
                    half.px = start.px + g * ux * a.dax_dx - ge * a.dphi_dx + hh * a.daz_dx;
                    half.pt = start.pt + g * ux * a.dax_dt - ge * a.dphi_dt + hh * a.daz_dt;
                }
                valid = pusher.step<true>(j, ref, a);
            }
            else
            {
                // stay on the axis, where the scalar potential of an RF field is zero
                ref.pt += hh * a.daz_dt;
                half = ref;
                auto const dt_ds = [&] () {
                    amrex::ParticleReal const phi = m_k > 0 ? 0_prt : a.phi;
                    return kinematic_terms(0_prt, 0_prt, ref.pt + phi, m_inv_beta).dt_ds;
                };
                amrex::ParticleReal const v0 = dt_ds();
                ref.t += h * v0;
                valid = pusher.potential<true>(j + 1, ref, a);
                ref.t += hh * (dt_ds() - v0);
                ref.pt += hh * a.daz_dt;
                if (!std::isfinite(ref.t)) {
                    throw std::runtime_error(
                        "FieldMap3D: the reference particle is decelerated to rest!");
                }
            }
            if (!valid || !linear) { continue; }

            // The Jacobian of FieldMap3DPusher::step, with H0 (H1) before (after) the drift:
            //   (1 + h/2 H0qp) dp' = dp - h/2 H0qq dq
            //   (1 - h/2 H1pq) dq1 = (1 + h/2 H0pq) dq + h/2 (H0pp + H1pp) dp'
            //   dp1 = dp' - h/2 (H1qq dq1 + H1qp dp')
            FieldMap3DCoordinates c0 = half;
            c0.x = start.x; c0.y = start.y; c0.t = start.t;
            FieldMap3DCoordinates c1 = half;
            c1.x = ref.x; c1.y = ref.y; c1.t = ref.t;
            Hessian const h0 = hessian(pusher, j, c0);
            Hessian const h1 = hessian(pusher, j + 1, c1);
            double const s = hh;
            for (int c = 0; c < 6; ++c)
            {
                std::array<double, 3> dq{}, dp{}, rhs{};
                for (int i = 0; i < 3; ++i) {
                    dq[i] = (*linear)[i][c];
                    dp[i] = (*linear)[i + 3][c];
                }
                for (int i = 0; i < 3; ++i) {
                    rhs[i] = dp[i];
                    for (int k = 0; k < 3; ++k) { rhs[i] -= s * h0.qq[i][k] * dq[k]; }
                }
                dp = solve_linear(h0.qp, false, s, rhs);
                for (int i = 0; i < 3; ++i) {
                    rhs[i] = dq[i];
                    for (int k = 0; k < 3; ++k) {
                        rhs[i] += s * (h0.qp[k][i] * dq[k] + (h0.pp[i][k] + h1.pp[i][k]) * dp[k]);
                    }
                }
                dq = solve_linear(h1.qp, true, -s, rhs);
                for (int i = 0; i < 3; ++i) {
                    rhs[i] = dp[i];
                    for (int k = 0; k < 3; ++k) {
                        rhs[i] -= s * (h1.qq[i][k] * dq[k] + h1.qp[i][k] * dp[k]);
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    (*linear)[i][c] = dq[i];
                    (*linear)[i + 3][c] = rhs[i];
                }
            }
        }
        if (!valid) {
            throw std::runtime_error(
                "FieldMap3D: the reference particle leaves the field map, or is decelerated to "
                "rest!");
        }
    }

    void
    FieldMap3DGPU::set_momentum (
        amrex::ParticleReal gamma,
        amrex::ParticleReal beta_gamma,
        amrex::ParticleReal qm_ratio
    ) const
    {
        using namespace amrex::literals; // for _rt and _prt
        using ablastr::constant::SI::c;

        m_gamma = gamma;
        m_beta_gamma = beta_gamma;
        m_inv_beta = gamma / beta_gamma;
        // the field is given relative to the momentum of the reference particle
        m_static_factor = m_field->has_b() ? m_bscale * qm_ratio / c / beta_gamma : 0_prt;
        m_electric_factor = m_field->has_e() ? m_escale / beta_gamma : 0_prt;
    }

    FieldMap3DCoordinates
    FieldMap3DGPU::static_orbit (amrex::ParticleReal z, RefPart const & refpart) const
    {
        if (m_k > 0) {
            throw std::runtime_error(
                "FieldMap3D: with follow_orbit and an RF field, the slices of the element must "
                "be tracked in order, from its entrance to its exit!");
        }

        // energy at the entrance
        amrex::ParticleReal const gamma = refpart.gamma();
        amrex::ParticleReal const beta_gamma = refpart.beta_gamma();
        if (m_field->has_e()) {
            double const length = std::abs(double(m_ds));
            double const gamma_in = double(gamma) +
                double(m_escale) * m_field->axis_potential(double(z) / length, length);
            if (!(gamma_in > 1.0)) {
                throw std::runtime_error(
                    "FieldMap3D: the reference particle is decelerated to rest!");
            }
            set_momentum(
                static_cast<amrex::ParticleReal>(gamma_in),
                static_cast<amrex::ParticleReal>(std::sqrt((gamma_in - 1.0) * (gamma_in + 1.0))),
                refpart.qm_ratio_SI());
        }

        FieldMap3DCoordinates orbit;
        orbit.x = m_x_in;
        orbit.px = std::sin(m_phi_in * degree2rad);
        amrex::ParticleReal const slice_ds = std::abs(m_ds) / nslice();
        int const num_slices = static_cast<int>(std::lround(z / slice_ds));
        for (int i = 0; i < num_slices; ++i) {
            auto const pusher = prepare_planes(i * slice_ds, slice_ds, 0.0);
            track_orbit(pusher, orbit, nullptr);
            orbit.t = 0;
            // the static potential on the axis is zero at the start of each slice
            orbit.pt += m_electric_factor * pusher.m_planes[m_num_steps].potential;
        }

        // relative to the momentum at this position
        orbit.px *= m_beta_gamma / beta_gamma;
        orbit.pt = 0;
        set_momentum(gamma, beta_gamma, refpart.qm_ratio_SI());
        return orbit;
    }

    void
    FieldMap3DGPU::operator() (RefPart & AMREX_RESTRICT refpart) const
    {
        using namespace amrex::literals; // for _rt and _prt
        using ablastr::constant::math::pi;
        using ablastr::constant::SI::c;

        check();

        amrex::ParticleReal const gamma = refpart.gamma();
        amrex::ParticleReal const bg = refpart.beta_gamma();
        set_momentum(gamma, bg, refpart.qm_ratio_SI());
        m_inv_beta_out = m_inv_beta;
        m_momentum_ratio = 1;
        m_ref_in = FieldMap3DCoordinates{};
        m_ref_out = FieldMap3DCoordinates{};
        m_rotate_in = false;
        m_rotate_out = false;
        m_num_steps = 0;
        m_map = Map6x6::Identity();

        // an element without length has no effect
        if (m_ds == 0) { return; }

        m_k = m_field->has_e() ? 2_prt * pi / c * m_freq : 0_prt;
        m_num_functions = m_field->num_functions(m_k);
        m_plane_size = m_field->plane_size(m_k);
        m_has_scalar = m_field->has_scalar(m_k);

        // location in the map, which a reversed element traverses backwards
        amrex::ParticleReal const length = std::abs(m_ds);
        amrex::ParticleReal const slice_ds = m_ds / nslice();
        amrex::ParticleReal const half_slice = 0.5_prt * std::abs(slice_ds);
        amrex::ParticleReal zin = refpart.s - refpart.sedge;
        if (m_ds < 0 && zin <= half_slice) { zin += length; }
        amrex::ParticleReal const zout = zin + slice_ds;
        bool const starts_at_entrance = std::abs(zin) < half_slice;
        bool const starts_at_end = m_ds > 0 ? starts_at_entrance : length - zin < half_slice;
        bool const stops_at_end = m_ds > 0 ? length - zout < half_slice : zout < half_slice;

        // the reference particle in the map
        if (m_follow_orbit) {
            if (starts_at_entrance) {
                m_ref_in.x = m_x_in;
                m_ref_in.px = std::sin(m_phi_in * degree2rad);
            } else if (!starts_at_end && std::abs(m_orbit_z - zin) < half_slice) {
                m_ref_in = m_orbit;
            } else {
                m_ref_in = static_orbit(zin, refpart);
            }
            m_rotate_in = starts_at_end;
            m_rotate_out = stops_at_end;
            m_angle_in = std::asin(m_ref_in.px);
        }
        LinearMap linear{};
        for (int i = 0; i < 6; ++i) { linear[i][i] = 1.0; }
        if (m_rotate_in) { linear_rotation(linear, 0.0, m_angle_in, m_inv_beta); }

        auto const pusher = prepare_planes(zin, slice_ds, refpart.t);
        m_ref_out = m_ref_in;
        track_orbit(pusher, m_ref_out, &linear);

        // Energy after the slice. The static potential on the axis is zero at the start of each
        // slice: this changes the momentum pt of all particles by the same amount.
        amrex::ParticleReal bg_out = bg;
        amrex::ParticleReal const pt_out =
            m_ref_out.pt + m_electric_factor * pusher.m_planes[m_num_steps].potential;
        if (pt_out != 0) {
            amrex::ParticleReal const gamma_out = gamma - pt_out * bg;
            if (!(gamma_out > 1_prt)) {
                throw std::runtime_error(
                    "FieldMap3D: the reference particle is decelerated to rest!");
            }
            bg_out = std::sqrt((gamma_out - 1_prt) * (gamma_out + 1_prt));
            m_inv_beta_out = gamma_out / bg_out;
            m_momentum_ratio = bg / bg_out;
            refpart.pt = -gamma_out;
        }

        // advance position (x,y,z) and momentum (px,py,pz)
        amrex::ParticleReal dir_x = refpart.px / bg;
        amrex::ParticleReal const dir_y = refpart.py / bg;
        amrex::ParticleReal dir_z = refpart.pz / bg;
        if (m_follow_orbit)
        {
            m_angle_out = std::asin(m_ref_out.px * m_momentum_ratio);
            m_orbit_z = zout;
            m_orbit = FieldMap3DCoordinates{};
            m_orbit.x = m_ref_out.x;
            m_orbit.px = m_ref_out.px * m_momentum_ratio;

            // axes of the map (ex, ez) in the x-z plane, from the angle of the reference orbit
            amrex::ParticleReal const dir_xz = std::hypot(dir_x, dir_z);
            auto const [sin_in, cos_in] = amrex::Math::sincos(m_angle_in);
            amrex::ParticleReal const s = (dir_x * cos_in - dir_z * sin_in) / dir_xz;
            amrex::ParticleReal const co = (dir_z * cos_in + dir_x * sin_in) / dir_xz;
            amrex::ParticleReal const delta_x = m_ref_out.x - m_ref_in.x;
            refpart.x += co * delta_x + s * slice_ds;
            refpart.y += dir_y * std::copysign(std::hypot(delta_x, slice_ds), slice_ds);
            refpart.z += co * slice_ds - s * delta_x;
            auto const [sin_out, cos_out] = amrex::Math::sincos(m_angle_out);
            dir_x = dir_xz * (co * sin_out + s * cos_out);
            dir_z = dir_xz * (co * cos_out - s * sin_out);
        }
        else
        {
            refpart.x += slice_ds * dir_x;
            refpart.y += slice_ds * dir_y;
            refpart.z += slice_ds * dir_z;
        }
        refpart.px = bg_out * dir_x;
        refpart.py = bg_out * dir_y;
        refpart.pz = bg_out * dir_z;

        // advance time and integrated path length
        refpart.t += slice_ds * m_inv_beta + m_ref_out.t;
        refpart.s += slice_ds;

        // the linear map, relative to the momentum after the slice
        for (int i = 3; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) { linear[i][j] *= m_momentum_ratio; }
        }
        if (m_rotate_out) { linear_rotation(linear, m_angle_out, 0.0, m_inv_beta_out); }
        constexpr std::array<int, 6> position = {1, 3, 5, 2, 4, 6};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                m_map(position[i], position[j]) = static_cast<amrex::ParticleReal>(linear[i][j]);
            }
        }
    }

    FieldMap3DPusher
    FieldMap3DGPU::make_particle_pusher (RefPart const & refpart, bool spin) const
    {
        if (spin && m_num_steps > 0)
        {
            // derivatives in z of the coefficients
            std::size_t const size = m_plane_size;
            double const map_length = std::abs(double(m_ds));
            auto & derivatives = m_derivative_data.host();
            derivatives.resize(m_plane_positions.size() * size);
            for (std::size_t j = 0; j < m_plane_positions.size(); ++j) {
                m_field->plane_derivative(
                    m_plane_positions[j], map_length, m_k, derivatives.data() + j * size);
            }
        }

        FieldMap3DPusher pusher = *this;
        pusher.Alignment::compute_constants(refpart);
        pusher.m_planes = m_plane_data.device_const().data();
        pusher.m_coefficients = m_coefficient_data.device_const().data();
        if (spin) { pusher.m_derivatives = m_derivative_data.device_const().data(); }
        return pusher;
    }

} // namespace impactx::elements

IMPACTX_PUSH_INSTANTIATE(impactx::elements::FieldMap3DGPU)
