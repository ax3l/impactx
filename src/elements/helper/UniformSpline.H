/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELEMENTS_HELPER_UNIFORMSPLINE_H
#define IMPACTX_ELEMENTS_HELPER_UNIFORMSPLINE_H

#include <AMReX_REAL.H>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>


namespace impactx::elements
{
    /** A cubic spline through samples on a uniform grid that spans 0 <= u <= 1 (host only)
     *
     * The spline has continuous first and second derivatives. Its ends are not-a-knot, so
     * that a profile that is cut within a field is not forced to a vanishing curvature.
     * Two samples are connected by a line, three by a natural spline.
     */
    class UniformSpline
    {
    public:
        /** Values of the spline at a location */
        struct Values
        {
            amrex::ParticleReal f = 0; //!< value
            amrex::ParticleReal df = 0; //!< first derivative
            amrex::ParticleReal ddf = 0; //!< second derivative
            amrex::ParticleReal integral = 0; //!< integral from 0
        };

        UniformSpline () = default;

        /** Create from samples
         *
         * @param samples values on the uniform grid, either none (zero everywhere) or >= 2
         */
        explicit UniformSpline (std::vector<amrex::ParticleReal> samples)
          : m_f(std::move(samples)), m_m(m_f.size(), 0), m_int(m_f.size(), 0)
        {
            int const n = static_cast<int>(m_f.size());
            if (n < 2) { return; }
            double const h = 1.0 / (n - 1);

            // second derivatives m at the grid points:
            //   m[i-1] + 4 m[i] + m[i+1] = r[i]
            auto const r = [&](int i) {
                return 6.0 / (h * h) * (double(m_f[i-1]) - 2.0 * m_f[i] + double(m_f[i+1]));
            };
            std::vector<double> m(n, 0.0);
            if (n == 3) {
                m[1] = r(1) / 4.0;
            } else if (n >= 4) {
                // not-a-knot: m[0] = 2 m[1] - m[2], so that 6 m[1] = r[1]; likewise at the end
                m[1] = r(1) / 6.0;
                m[n-2] = r(n-2) / 6.0;
                std::vector<double> c(n, 0.0);
                for (int i = 2; i <= n - 3; ++i) {
                    double const lower = (i == 2) ? 0.0 : 1.0;
                    double rhs = r(i);
                    if (i == 2) { rhs -= m[1]; }
                    if (i == n - 3) { rhs -= m[n-2]; }
                    double const denominator = 4.0 - lower * c[i-1];
                    c[i] = 1.0 / denominator;
                    m[i] = (rhs - lower * m[i-1]) / denominator;
                }
                for (int i = n - 4; i >= 2; --i) {
                    m[i] -= c[i] * m[i+1];
                }
                m[0] = 2.0 * m[1] - m[2];
                m[n-1] = 2.0 * m[n-2] - m[n-3];
            }

            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                m_m[i] = static_cast<amrex::ParticleReal>(m[i]);
                if (i > 0) {
                    sum += 0.5 * h * (double(m_f[i-1]) + double(m_f[i]))
                        - h * h * h / 24.0 * (m[i-1] + m[i]);
                    m_int[i] = static_cast<amrex::ParticleReal>(sum);
                }
            }
        }

        /** No samples, i.e., zero everywhere? */
        [[nodiscard]] bool empty () const { return m_f.empty(); }

        /** The samples */
        [[nodiscard]] std::vector<amrex::ParticleReal> const & samples () const { return m_f; }

        /** Evaluate the spline
         *
         * @param u location, limited to 0 <= u <= 1
         * @return the value, its derivatives and its integral
         */
        [[nodiscard]] Values operator() (amrex::ParticleReal u) const
        {
            using namespace amrex::literals; // for _rt and _prt

            if (m_f.empty()) { return {}; }

            int const n = static_cast<int>(m_f.size());
            amrex::ParticleReal const h = 1_prt / static_cast<amrex::ParticleReal>(n - 1);
            u = std::clamp(u, 0_prt, 1_prt);
            int const i = std::min(static_cast<int>(u / h), n - 2);
            amrex::ParticleReal const x = u - static_cast<amrex::ParticleReal>(i) * h;

            // f = a + b x + c x^2 + d x^3 in the interval
            amrex::ParticleReal const a = m_f[i];
            amrex::ParticleReal const b =
                (m_f[i+1] - m_f[i]) / h - h * (2_prt * m_m[i] + m_m[i+1]) / 6_prt;
            amrex::ParticleReal const c = 0.5_prt * m_m[i];
            amrex::ParticleReal const d = (m_m[i+1] - m_m[i]) / (6_prt * h);

            Values v;
            v.f = a + x * (b + x * (c + x * d));
            v.df = b + x * (2_prt * c + x * 3_prt * d);
            v.ddf = 2_prt * c + x * 6_prt * d;
            v.integral = m_int[i] +
                x * (a + x * (b / 2_prt + x * (c / 3_prt + x * d / 4_prt)));
            return v;
        }

    private:
        std::vector<amrex::ParticleReal> m_f; //!< samples
        std::vector<amrex::ParticleReal> m_m; //!< second derivatives at the samples
        std::vector<amrex::ParticleReal> m_int; //!< integral from 0 to the samples
    };

} // namespace impactx::elements

#endif // IMPACTX_ELEMENTS_HELPER_UNIFORMSPLINE_H
