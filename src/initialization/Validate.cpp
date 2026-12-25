/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl, Chad Mitchell, Ji Qiang
 * License: BSD-3-Clause-LBNL
 */
#include "ImpactX.H"

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_INT.H>

#include <stdexcept>
#include <variant>


namespace impactx
{
    void ImpactX::validate ()
    {
        BL_PROFILE("ImpactX::validate");

        // elements
        if (m_lattice->empty())
            throw std::runtime_error("Beamline lattice has zero elements. Not yet initialized?");

        // does a source element at the beginning of the beamline load the reference particle, by
        // default together with the beam, during tracking?
        bool source_loads_ref = false;
        if (auto const * source = elements::get_if<elements::Source>(m_lattice->front())) {
            source_loads_ref = source->m_load_ref_particle;
        }

        // reference particle initialized?
        auto const & ref = amr_data->track_particles.m_particle_container->GetRefParticle();
        if (ref.kin_energy_MeV() == 0.0 && !source_loads_ref)
            throw std::runtime_error("The reference particle energy is zero. Not yet initialized?");

        // particles in the beam bunch: a user-defined function can add the first ones, e.g., for
        // injection into a ring, then this is checked after its first call
        auto const hook = m_hook.find("before_period");
        if (hook == m_hook.end() || hook->second == nullptr) { validate_beam(); }
    }

    void ImpactX::validate_beam ()
    {
        BL_PROFILE("ImpactX::validate_beam");

        // a source element at the beginning of the beamline loads the beam during tracking
        if (elements::get_if<elements::Source>(m_lattice->front())) { return; }

        // count particles - if no particles are found in our particle container, then a lot of
        // AMReX routines over ParIter won't work, and we have nothing to do here anyway
        auto const & pc = *amr_data->track_particles.m_particle_container;
        int const nLevelPC = amr_data->finestLevel();
        amrex::Long nParticles = 0;
        for (int lev = 0; lev <= nLevelPC; ++lev) {
            nParticles += pc.NumberOfParticlesAtLevel(lev);
        }
        if (nParticles == 0)
        {
            throw std::runtime_error(
                "No particles found. "
                "Cannot track particles without an initialized beam. "
                "Did you forget to call sim.add_particles ?"
            );
        }
    }
} // namespace impactx
