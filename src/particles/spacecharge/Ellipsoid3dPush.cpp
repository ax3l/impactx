/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Ellipsoid3dPush.H"

#include "diagnostics/ReducedBeamCharacteristics.H"

#include <ablastr/constant.H>

#include <AMReX_Algorithm.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>


namespace impactx::particles::spacecharge
{
namespace
{
    /** Carlson's elliptic integral of the second kind
     *
     *   R_D(x,y,z) = 3/2 int_0^infinity dt / ((t+z) sqrt((t+x) (t+y) (t+z)))
     *
     * Calculated with the duplication theorem, NIST Digital Library of Mathematical Functions,
     * https://dlmf.nist.gov/19.36 (Release 1.2.4).
     *
     * @param x first argument, positive
     * @param y second argument, positive
     * @param z third argument, positive
     * @return the value of the integral
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal
    carlson_rd (amrex::ParticleReal x, amrex::ParticleReal y, amrex::ParticleReal z)
    {
        using namespace amrex::literals; // for _rt and _prt

        // The truncated series below has a relative error of the order of the 6th power of the
        // deviations, which shrink by a factor of 4 in every iteration.
        constexpr amrex::ParticleReal max_deviation =
            std::numeric_limits<amrex::ParticleReal>::digits > 24 ? 2.0e-3_prt : 5.0e-2_prt;
        constexpr int max_iterations = 40;

        amrex::ParticleReal sum = 0_prt;
        amrex::ParticleReal fac = 1_prt;
        amrex::ParticleReal a = 0_prt, dx = 0_prt, dy = 0_prt, dz = 0_prt;
        for (int i = 0; i < max_iterations; ++i) {
            a = (x + y + 3_prt * z) / 5_prt;
            dx = (a - x) / a;
            dy = (a - y) / a;
            dz = (a - z) / a;
            if (amrex::max(std::abs(dx), std::abs(dy), std::abs(dz)) < max_deviation) { break; }

            amrex::ParticleReal const sx = std::sqrt(x);
            amrex::ParticleReal const sy = std::sqrt(y);
            amrex::ParticleReal const sz = std::sqrt(z);
            amrex::ParticleReal const lambda = sx * sy + sy * sz + sz * sx;
            sum += fac / (sz * (z + lambda));
            fac *= 0.25_prt;
            x = 0.25_prt * (x + lambda);
            y = 0.25_prt * (y + lambda);
            z = 0.25_prt * (z + lambda);
        }

        amrex::ParticleReal const xy = dx * dy;
        amrex::ParticleReal const z2 = dz * dz;
        amrex::ParticleReal const e2 = xy - 6_prt * z2;
        amrex::ParticleReal const e3 = (3_prt * xy - 8_prt * z2) * dz;
        amrex::ParticleReal const e4 = 3_prt * (xy - z2) * z2;
        amrex::ParticleReal const e5 = xy * z2 * dz;
        amrex::ParticleReal const series = 1_prt
            - 3_prt / 14_prt * e2
            + e3 / 6_prt
            + 9_prt / 88_prt * e2 * e2
            - 3_prt / 22_prt * e4
            - 9_prt / 52_prt * e2 * e3
            + 3_prt / 26_prt * e5;
        return 3_prt * sum + fac * series / (a * std::sqrt(a));
    }

    /** Confocal coordinate of a position outside of an ellipsoid
     *
     * @param x2 square of the first coordinate
     * @param y2 square of the second coordinate
     * @param z2 square of the third coordinate
     * @param a2 square of the first semi-axis
     * @param b2 square of the second semi-axis
     * @param c2 square of the third semi-axis
     * @return the largest solution lambda of x2/(a2+lambda) + y2/(b2+lambda) + z2/(c2+lambda) = 1
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal
    confocal_lambda (
        amrex::ParticleReal x2, amrex::ParticleReal y2, amrex::ParticleReal z2,
        amrex::ParticleReal a2, amrex::ParticleReal b2, amrex::ParticleReal c2
    )
    {
        using namespace amrex::literals; // for _rt and _prt

        // Newton's method from a lower bound of the solution: the function decreases and is
        // convex, thus the iteration increases monotonically and cannot overshoot.
        amrex::ParticleReal lambda = amrex::max(0_prt, x2 + y2 + z2 - amrex::max(a2, b2, c2));
        amrex::ParticleReal const tol = 4_prt * std::numeric_limits<amrex::ParticleReal>::epsilon();
        constexpr int max_iterations = 50;
        for (int i = 0; i < max_iterations; ++i) {
            amrex::ParticleReal const ia = 1_prt / (a2 + lambda);
            amrex::ParticleReal const ib = 1_prt / (b2 + lambda);
            amrex::ParticleReal const ic = 1_prt / (c2 + lambda);
            amrex::ParticleReal const f = x2 * ia + y2 * ib + z2 * ic - 1_prt;
            amrex::ParticleReal const df = x2 * ia * ia + y2 * ib * ib + z2 * ic * ic;
            amrex::ParticleReal const step = f / df;
            lambda += step;
            if (!(step > tol * (a2 + lambda))) { break; }
        }
        return amrex::max(0_prt, lambda);
    }
} // namespace

    void Ellipsoid3dPush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal const slice_ds
    )
    {
        BL_PROFILE("impactx::spacecharge::Ellipsoid3dPush");

        using namespace amrex::literals; // for _rt and _prt
        using ablastr::constant::math::pi;
        using ablastr::constant::SI::c;
        using ablastr::constant::SI::epsilon_0;

        // beam moments
        std::unordered_map<std::string, amrex::ParticleReal> const rbc =
            diagnostics::reduced_beam_characteristics(pc);

        // a beam without charge, e.g., of test particles, has no fields (and no beam moments)
        if (rbc.at("charge_C") == 0_prt) { return; }

        amrex::ParticleReal const mean_x = rbc.at("mean_x");
        amrex::ParticleReal const mean_y = rbc.at("mean_y");
        amrex::ParticleReal const mean_z = rbc.at("mean_t"); // note: currently for a fixed t
        amrex::ParticleReal const sig_x = rbc.at("sig_x");
        amrex::ParticleReal const sig_y = rbc.at("sig_y");
        amrex::ParticleReal const sig_z = rbc.at("sig_t"); // note: currently for a fixed t
        if (!(sig_x > 0_prt && sig_y > 0_prt && sig_z > 0_prt)) {
            throw std::runtime_error(
                "Ellipsoid3D space charge: the beam must have a finite rms size in x, y and t!");
        }

        // squares of the semi-axes in the rest frame of the beam: the rms size of a uniformly
        // charged ellipsoid is 1/sqrt(5) of its semi-axis
        amrex::ParticleReal const gamma = pc.GetRefParticle().gamma();
        amrex::ParticleReal const a2 = 5_prt * sig_x * sig_x;
        amrex::ParticleReal const b2 = 5_prt * sig_y * sig_y;
        amrex::ParticleReal const c2 = 5_prt * sig_z * sig_z * gamma * gamma;

        // The field in the rest frame is Ex = q/(4 pi eps0) x R_D(b2+lambda, c2+lambda, a2+lambda),
        // likewise for y and z, with the confocal coordinate lambda, which is zero inside.
        amrex::ParticleReal const inside_x = carlson_rd(b2, c2, a2);
        amrex::ParticleReal const inside_y = carlson_rd(c2, a2, b2);
        amrex::ParticleReal const inside_z = carlson_rd(a2, b2, c2);

        // time step, and the kick relative to the momentum of the reference particle: in the lab
        // frame, the transverse force is reduced by 1/gamma, and the longitudinal one is unchanged
        amrex::ParticleReal const dt = slice_ds / pc.GetRefParticle().beta() / c;
        amrex::ParticleReal const pz_ref_SI =
            pc.GetRefParticle().beta_gamma() * pc.GetRefParticle().mass * c;
        amrex::ParticleReal const push_z =
            dt * pc.GetRefParticle().charge * rbc.at("charge_C") /
            (4_prt * pi * epsilon_0 * pz_ref_SI);
        amrex::ParticleReal const push_xy = push_z / gamma;

        // loop over refinement levels
        int const nLevel = pc.finestLevel();
        for (int lev = 0; lev <= nLevel; ++lev)
        {
            // loop over all particle boxes
            using ParIt = ImpactXParticleContainer::iterator;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIt pti(pc, lev); pti.isValid(); ++pti) {
                int const np = pti.numParticles();

                // preparing access to particle data: SoA of Reals
                auto& soa_real = pti.GetStructOfArrays().GetRealData();
                amrex::ParticleReal const * const AMREX_RESTRICT part_x = soa_real[RealSoA::x].dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_y = soa_real[RealSoA::y].dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_z = soa_real[RealSoA::z].dataPtr(); // note: currently for a fixed t
                amrex::ParticleReal* const AMREX_RESTRICT part_px = soa_real[RealSoA::px].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT part_py = soa_real[RealSoA::py].dataPtr();
                amrex::ParticleReal* const AMREX_RESTRICT part_pz = soa_real[RealSoA::pz].dataPtr(); // note: currently for a fixed t

                // calculate the field at each particle and push momentum
                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    // positions in the rest frame, relative to the bunch centroid
                    amrex::ParticleReal const x = part_x[i] - mean_x;
                    amrex::ParticleReal const y = part_y[i] - mean_y;
                    amrex::ParticleReal const z = (part_z[i] - mean_z) * gamma;

                    amrex::ParticleReal rx = inside_x;
                    amrex::ParticleReal ry = inside_y;
                    amrex::ParticleReal rz = inside_z;
                    if (x*x/a2 + y*y/b2 + z*z/c2 > 1_prt) {
                        amrex::ParticleReal const lambda =
                            confocal_lambda(x*x, y*y, z*z, a2, b2, c2);
                        rx = carlson_rd(b2 + lambda, c2 + lambda, a2 + lambda);
                        ry = carlson_rd(c2 + lambda, a2 + lambda, b2 + lambda);
                        rz = carlson_rd(a2 + lambda, b2 + lambda, c2 + lambda);
                    }

                    // push momentum
                    part_px[i] += push_xy * x * rx;
                    part_py[i] += push_xy * y * ry;
                    part_pz[i] += push_z * z * rz;

                    // push position is done in the lattice elements
                });
            } // end loop over all particle boxes
        } // end mesh-refinement level loop
    }

}  // namespace impactx::particles::spacecharge
