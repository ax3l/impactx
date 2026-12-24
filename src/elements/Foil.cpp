/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Foil.H"

#include "particles/material/MaterialPush.H"
#include "particles/material/MaterialRegion.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>


namespace impactx::elements
{
    void
    FoilGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    )
    {
        BL_PROFILE("impactx::push::Foil");

        particles::material::MaterialRegion region;
        region.filled_inside = true;
        region.half_x = m_half_size_x;
        region.half_y = m_half_size_y;

        m_hits += particles::material::WeightInMaterial(pc, region, *this);

        // only the product of length and density matters
        particles::material::MaterialPush(
            pc, m_material, region, *this, m_areal_density, 1, true);
    }

    double
    FoilGPU::hits (bool only_local) const
    {
        double hits = m_hits;
        if (!only_local) { amrex::ParallelDescriptor::ReduceRealSum(hits); }
        return hits;
    }

} // namespace impactx::elements
