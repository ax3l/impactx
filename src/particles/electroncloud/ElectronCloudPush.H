/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_ELECTRONCLOUD_PUSH_H
#define IMPACTX_PARTICLES_ELECTRONCLOUD_PUSH_H

#include "PipePoisson.H"
#include "particles/ImpactXParticleContainer.H"
#include "particles/spacecharge/BeamPipe.H"

#include <AMReX_REAL.H>

#include <memory>
#include <optional>
#include <vector>


namespace impactx::particles::electroncloud
{
    /** An electron cloud in a beam pipe, and the numerical parameters of its simulation */
    struct ElectronCloudModel
    {
        amrex::ParticleReal m_length; //! length of the cloud along the beam pipe in m
        amrex::ParticleReal m_density; //! density of the electrons in 1/m^3 before the passage
        spacecharge::BeamPipe m_pipe; //! beam pipe

        /** Half size of the cloud before the passage in m, which has the shape of the beam pipe.
         *  The cloud fills the beam pipe without a value. */
        std::optional<amrex::ParticleReal> m_cloud_size_x;
        std::optional<amrex::ParticleReal> m_cloud_size_y;

        int m_num_cells; //! number of cells over the beam pipe in x, and in y
        int m_num_steps; //! number of time steps over the length of the beam
        int m_num_electrons; //! number of macro-electrons
    };

    /** Line densities and centers of the beam and of the cloud during a passage */
    struct ElectronCloudHistory
    {
        std::vector<double> m_t; //! coordinate t of the beam in m
        std::vector<double> m_beam_line_density; //! beam particles in 1/m
        std::vector<double> m_beam_mean_x; //! horizontal center of the beam in m
        std::vector<double> m_beam_mean_y; //! vertical center of the beam in m
        std::vector<double> m_line_density; //! electrons in 1/m
        std::vector<double> m_mean_x; //! horizontal center of the cloud in m
        std::vector<double> m_mean_y; //! vertical center of the cloud in m
    };

    /** Deflect the particles in an electron cloud, which moves in the field of the beam
     *
     * Every passage starts with a new cloud of electrons at rest. The electrons move only
     * transversely, in the 2D electric fields of the beam and of the cloud in the beam pipe, and
     * are lost at its walls. The beam particles keep their positions during the passage: the cloud
     * is short compared to the wavelength of the betatron oscillation.
     *
     * The time steps are the same for beam and cloud. The beam is deposited on 2D meshes at each
     * step, with linear weights in time. The electrons get the momentum of each step at once and
     * then drift to the next one (leapfrog). The beam particles get the field of the cloud at the
     * same steps, with the same weights.
     *
     * @param[in,out] pc particle container to push
     * @param[in] model the electron cloud
     * @param[in,out] solver Poisson solver from the last passage, which is replaced if needed
     * @return line densities and centers during the passage, empty without particles in the beam
     */
    ElectronCloudHistory
    ElectronCloudPush (
        ImpactXParticleContainer & pc,
        ElectronCloudModel const & model,
        std::shared_ptr<PipePoisson const> & solver
    );

} // namespace impactx::particles::electroncloud

#endif // IMPACTX_PARTICLES_ELECTRONCLOUD_PUSH_H
