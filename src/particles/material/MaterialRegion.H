/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_MATERIAL_MATERIALREGION_H
#define IMPACTX_PARTICLES_MATERIAL_MATERIALREGION_H

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <limits>


namespace impactx::particles::material
{
    /** The transverse region that is filled with material
     *
     * The boundary is a rectangle or an ellipse, centered on the origin. The material is
     * either outside of the boundary (a collimator with an opening) or inside of it (a foil
     * or a jaw). A half-size of zero or less removes the boundary in that plane.
     */
    struct MaterialRegion
    {
        /** A length that is larger than every element */
        static constexpr amrex::ParticleReal never =
            std::numeric_limits<amrex::ParticleReal>::max();

        /** Shorter passes across the corner of the boundary are ignored, in m */
        static constexpr amrex::ParticleReal min_chord = amrex::ParticleReal(1.e-5);

        bool elliptical = false; //!< shape of the boundary: ellipse or rectangle
        bool filled_inside = false; //!< is the material inside or outside of the boundary?
        amrex::ParticleReal half_x = 0; //!< horizontal half-size of the boundary in m
        amrex::ParticleReal half_y = 0; //!< vertical half-size of the boundary in m

        /** Is a position inside of the boundary?
         *
         * @param x horizontal position in m
         * @param y vertical position in m
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool inside_boundary (amrex::ParticleReal x, amrex::ParticleReal y) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const u = half_x > 0_prt ? x / half_x : 0_prt;
            amrex::ParticleReal const v = half_y > 0_prt ? y / half_y : 0_prt;
            return elliptical ? u*u + v*v <= 1_prt
                              : (std::abs(u) <= 1_prt && std::abs(v) <= 1_prt);
        }

        /** Is a position in the material?
         *
         * @param x horizontal position in m
         * @param y vertical position in m
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool in_material (amrex::ParticleReal x, amrex::ParticleReal y) const
        {
            return inside_boundary(x, y) == filled_inside;
        }

        /** Path length of a straight line to the next surface of the material
         *
         * The side is not found from the position, because the position is on the surface
         * after a particle was moved to it.
         *
         * @param x horizontal position in m
         * @param y vertical position in m
         * @param ux horizontal component of the unit vector along the line
         * @param uy vertical component of the unit vector along the line
         * @param in_mat start in the material?
         * @return path length in m, MaterialRegion::never if the line does not cross a surface
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal to_surface (
            amrex::ParticleReal x,
            amrex::ParticleReal y,
            amrex::ParticleReal ux,
            amrex::ParticleReal uy,
            bool in_mat
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // part of the line that is inside of the boundary: s1 < s < s2
            amrex::ParticleReal s1 = -never;
            amrex::ParticleReal s2 = never;

            amrex::ParticleReal const ihx = half_x > 0_prt ? 1_prt / half_x : 0_prt;
            amrex::ParticleReal const ihy = half_y > 0_prt ? 1_prt / half_y : 0_prt;
            amrex::ParticleReal const u = x * ihx;
            amrex::ParticleReal const v = y * ihy;
            amrex::ParticleReal const du = ux * ihx;
            amrex::ParticleReal const dv = uy * ihy;

            if (elliptical)
            {
                // a s^2 + 2 b s + c = 0
                amrex::ParticleReal const a = du*du + dv*dv;
                if (!(a > 0_prt)) { return never; }
                amrex::ParticleReal const b = u*du + v*dv;
                amrex::ParticleReal const c = u*u + v*v - 1_prt;
                amrex::ParticleReal const d = b*b - a*c;
                if (!(d > 0_prt)) { return never; }
                // no cancellation for the root next to the start
                amrex::ParticleReal const q = -(b + std::copysign(std::sqrt(d), b));
                amrex::ParticleReal const r1 = q / a;
                amrex::ParticleReal const r2 = c / q;
                s1 = amrex::min(r1, r2);
                s2 = amrex::max(r1, r2);
            }
            else
            {
                if (!cut_slab(ihx > 0_prt, u, du, s1, s2)) { return never; }
                if (!cut_slab(ihy > 0_prt, v, dv, s1, s2)) { return never; }
            }

            if (in_mat == filled_inside) // start inside of the boundary
            {
                return s2 < never ? amrex::max(s2, 0_prt) : never;
            }
            // start outside of the boundary: enter it, if it is ahead
            if (s2 - s1 < min_chord || s1 + s2 <= 0_prt) { return never; }
            return amrex::max(s1, 0_prt);
        }

        /** Lower limit of the distance from a position in the material to its surface
         *
         * @param x horizontal position in m
         * @param y vertical position in m
         * @return distance in m, zero on the surface
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal depth (amrex::ParticleReal x, amrex::ParticleReal y) const
        {
            using namespace amrex::literals; // for _rt and _prt

            bool const has_x = half_x > 0_prt;
            bool const has_y = half_y > 0_prt;
            if (!has_x && !has_y) { return never; }

            amrex::ParticleReal dist; // positive inside of the boundary
            if (elliptical)
            {
                amrex::ParticleReal const u = has_x ? x / half_x : 0_prt;
                amrex::ParticleReal const v = has_y ? y / half_y : 0_prt;
                amrex::ParticleReal const half_min = has_x && has_y
                    ? amrex::min(half_x, half_y) : (has_x ? half_x : half_y);
                dist = (1_prt - std::sqrt(u*u + v*v)) * half_min;
            }
            else
            {
                amrex::ParticleReal const dx = has_x ? half_x - std::abs(x) : never;
                amrex::ParticleReal const dy = has_y ? half_y - std::abs(y) : never;
                dist = amrex::min(dx, dy);
            }
            return amrex::max(filled_inside ? dist : -dist, 0_prt);
        }

    private:
        /** Cut a line with the slab |u| < 1
         *
         * @param bounded is there a boundary in this plane?
         * @param u position in units of the half-size
         * @param du change of the position per path length
         * @param[inout] s1 start of the part of the line that is inside
         * @param[inout] s2 end of the part of the line that is inside
         * @return false if no part of the line is inside
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static bool cut_slab (
            bool bounded,
            amrex::ParticleReal u,
            amrex::ParticleReal du,
            amrex::ParticleReal & s1,
            amrex::ParticleReal & s2
        )
        {
            using namespace amrex::literals; // for _rt and _prt

            if (!bounded) { return true; }
            // the surface is out of reach
            if (std::abs(du) < std::numeric_limits<amrex::ParticleReal>::min() * 4_prt)
            {
                return std::abs(u) <= 1_prt;
            }
            amrex::ParticleReal const a = (-1_prt - u) / du;
            amrex::ParticleReal const b = (1_prt - u) / du;
            s1 = amrex::max(s1, amrex::min(a, b));
            s2 = amrex::min(s2, amrex::max(a, b));
            return s1 < s2;
        }
    };

} // namespace impactx::particles::material

#endif // IMPACTX_PARTICLES_MATERIAL_MATERIALREGION_H
