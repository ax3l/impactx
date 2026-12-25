/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "TransverseResonator.H"

#include <AMReX_BLProfiler.H>


namespace impactx::elements
{
    void
    TransverseResonatorGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    )
    {
        BL_PROFILE("impactx::push::TransverseResonator");

        particles::wakefields::TransverseResonatorPush(
            pc, m_plane == Plane::x, m_circumference, m_resonator, m_num_harmonics, m_voltage);
    }

} // namespace impactx::elements
