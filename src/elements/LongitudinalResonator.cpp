/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "LongitudinalResonator.H"

#include <AMReX_BLProfiler.H>


namespace impactx::elements
{
    void
    LongitudinalResonatorGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    )
    {
        BL_PROFILE("impactx::push::LongitudinalResonator");

        particles::wakefields::LongitudinalResonatorPush(
            pc, m_circumference, m_resonator, m_num_harmonics, m_steady_state, m_voltage);
    }

} // namespace impactx::elements
