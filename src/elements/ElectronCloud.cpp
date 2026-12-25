/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "ElectronCloud.H"

#include <AMReX_BLProfiler.H>


namespace impactx::elements
{
    void
    ElectronCloudGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    )
    {
        BL_PROFILE("impactx::push::ElectronCloud");

        if (m_model.m_cloud_size_x.value_or(0) > m_model.m_pipe.m_aperture_x ||
            m_model.m_cloud_size_y.value_or(0) > m_model.m_pipe.m_aperture_y)
        {
            throw std::runtime_error("ElectronCloud: the cloud must be inside of the beam pipe.");
        }

        m_history = particles::electroncloud::ElectronCloudPush(
            pc, m_model, m_solver, m_electrons);
    }

} // namespace impactx::elements
