/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "SecondaryEmission.H"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>


namespace impactx::particles::electroncloud
{
namespace
{
    /** Copper
     *
     * M. A. Furman and M. T. F. Pivi, Phys. Rev. ST Accel. Beams 5, 124404 (2002), Tables I and II
     */
    SecondaryEmission
    copper ()
    {
        using namespace amrex::literals;

        SecondaryEmission wall;
        wall.m_emits = true;
        wall.m_backscattered_high = 0.02_rt;
        wall.m_backscattered_low = 0.496_rt;
        wall.m_backscattered_width = 60.86_rt;
        wall.m_backscattered_power = 1.0_rt;
        wall.m_backscattered_sigma = 2.0_rt;
        wall.m_rediffused_high = 0.2_rt;
        wall.m_rediffused_energy = 0.041_rt;
        wall.m_rediffused_power = 0.104_rt;
        wall.m_rediffused_q = 0.5_rt;
        wall.m_true_peak = 1.8848_rt;
        wall.m_true_energy = 276.8_rt;
        wall.m_true_s = 1.54_rt;
        amrex::Real const p[SecondaryEmission::max_true] = {
            2.5_rt, 3.3_rt, 2.5_rt, 2.5_rt, 2.8_rt, 1.3_rt, 1.5_rt, 1.5_rt, 1.5_rt, 1.5_rt
        };
        amrex::Real const epsilon[SecondaryEmission::max_true] = {
            1.5_rt, 1.75_rt, 1.0_rt, 3.75_rt, 8.5_rt, 11.5_rt, 2.5_rt, 3.0_rt, 2.5_rt, 3.0_rt
        };
        std::copy(std::begin(p), std::end(p), std::begin(wall.m_true_p));
        std::copy(std::begin(epsilon), std::end(epsilon), std::begin(wall.m_true_epsilon));

        // from data for aluminum with and without a coating of titanium nitride
        wall.m_scattered_angle = 0.26_rt;
        wall.m_true_angle_1 = 0.66_rt;
        wall.m_true_angle_2 = 0.8_rt;
        wall.m_true_angle_3 = 0.7_rt;
        return wall;
    }

    /** Stainless steel
     *
     * M. A. Furman and M. T. F. Pivi, Phys. Rev. ST Accel. Beams 5, 124404 (2002), Tables I and II
     */
    SecondaryEmission
    stainless_steel ()
    {
        using namespace amrex::literals;

        // the parameters for the dependence on the incident angle are the same
        SecondaryEmission wall = copper();
        wall.m_backscattered_high = 0.07_rt;
        wall.m_backscattered_low = 0.5_rt;
        wall.m_backscattered_width = 100.0_rt;
        wall.m_backscattered_power = 0.9_rt;
        wall.m_backscattered_sigma = 1.9_rt;
        wall.m_rediffused_high = 0.74_rt;
        wall.m_rediffused_energy = 40.0_rt;
        wall.m_rediffused_power = 1.0_rt;
        wall.m_rediffused_q = 0.4_rt;
        wall.m_true_peak = 1.22_rt;
        wall.m_true_energy = 310.0_rt;
        wall.m_true_s = 1.813_rt;
        amrex::Real const p[SecondaryEmission::max_true] = {
            1.6_rt, 2.0_rt, 1.8_rt, 4.7_rt, 1.8_rt, 2.4_rt, 1.8_rt, 1.8_rt, 2.3_rt, 1.8_rt
        };
        amrex::Real const epsilon[SecondaryEmission::max_true] = {
            3.9_rt, 6.2_rt, 13.0_rt, 8.8_rt, 6.25_rt, 2.25_rt, 9.2_rt, 5.3_rt, 17.8_rt, 10.0_rt
        };
        std::copy(std::begin(p), std::end(p), std::begin(wall.m_true_p));
        std::copy(std::begin(epsilon), std::end(epsilon), std::begin(wall.m_true_epsilon));
        return wall;
    }

    /** Stainless steel with a coating of titanium nitride
     *
     * M. T. F. Pivi and M. A. Furman, Phys. Rev. ST Accel. Beams 6, 034201 (2003), Table II. The
     * yields are close to the ones of copper. The parameters that are not in this table, i.e., the
     * ones for the energies of the emitted electrons and for the incident angle, are from copper.
     */
    SecondaryEmission
    titanium_nitride ()
    {
        using namespace amrex::literals;

        SecondaryEmission wall = copper();
        wall.m_backscattered_high = 0.02_rt;
        wall.m_backscattered_low = 0.5_rt;
        wall.m_backscattered_width = 60.0_rt;
        wall.m_backscattered_power = 1.0_rt;
        wall.m_rediffused_high = 0.19_rt;
        wall.m_rediffused_energy = 0.04_rt;
        wall.m_rediffused_power = 0.1_rt;
        wall.m_true_peak = 1.8_rt;
        wall.m_true_energy = 246.0_rt;
        wall.m_true_s = 1.54_rt;
        return wall;
    }

    /** Scale the yield of the true secondary electrons for a maximum of the total yield */
    void
    set_peak_yield (SecondaryEmission & wall, amrex::Real peak_yield)
    {
        using namespace amrex::literals;

        // The total yield has the maximum if it reaches this value at one of the energies, and
        // does not exceed it at all others.
        amrex::Real scale = std::numeric_limits<amrex::Real>::max();
        wall.m_true_peak = 0.0_rt;
        for (amrex::Real energy = 0.1_rt; energy < 1.0e4_rt; energy *= 1.001_rt) {
            amrex::Real const rest = peak_yield - wall.yields(energy, 1.0_rt).total();
            scale = std::min(scale, rest / wall.true_shape(energy / wall.m_true_energy));
        }
        if (!(scale >= 0.0_rt)) {
            throw std::invalid_argument(
                "ElectronCloud: peak_yield must be larger than the yield of the backscattered and "
                "rediffused electrons of the wall.");
        }
        wall.m_true_peak = scale;
    }
} // namespace

    SecondaryEmission
    get_secondary_emission (WallMaterial material, std::optional<amrex::ParticleReal> peak_yield)
    {
        SecondaryEmission wall;
        switch (material)
        {
            case WallMaterial::absorbing: break;
            case WallMaterial::copper: wall = copper(); break;
            case WallMaterial::stainless_steel: wall = stainless_steel(); break;
            case WallMaterial::titanium_nitride: wall = titanium_nitride(); break;
        }
        if (peak_yield)
        {
            if (!wall.m_emits) {
                throw std::invalid_argument(
                    "ElectronCloud: peak_yield needs a wall that emits electrons.");
            }
            set_peak_yield(wall, static_cast<amrex::Real>(*peak_yield));
        }
        return wall;
    }

} // namespace impactx::particles::electroncloud
