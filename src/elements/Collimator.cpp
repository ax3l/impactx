/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Collimator.H"

#include "particles/material/MaterialPush.H"

#include <AMReX_BLProfiler.H>


namespace impactx::elements
{
    void
    CollimatorGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    ) const
    {
        BL_PROFILE("impactx::push::Collimator");

        if (m_ds < amrex::ParticleReal(0)) {
            throw std::runtime_error("Collimator: ds must not be negative.");
        }

        // push reference particle
        (*this)(pc.GetRefParticle());

        particles::material::MaterialRegion region;
        region.elliptical = m_shape == Shape::elliptical;
        region.filled_inside = m_action == Action::absorb;
        region.half_x = m_aperture_x;
        region.half_y = m_aperture_y;

        amrex::ParticleReal const density = m_density > amrex::ParticleReal(0)
            ? m_density : particles::material::get_properties(m_material).density;

        particles::material::MaterialPush(
            pc, m_material, region, *this, m_ds / nslice(), density, false);
    }

} // namespace impactx::elements
