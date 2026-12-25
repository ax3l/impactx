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

#include "CloudElectrons.H"
#include "PipePoisson.H"
#include "SecondaryEmission.H"
#include "particles/ImpactXParticleContainer.H"
#include "particles/spacecharge/BeamPipe.H"

#include <AMReX_REAL.H>

#include <array>
#include <memory>
#include <optional>
#include <vector>


namespace impactx::particles::electroncloud
{
    /** An electron cloud in a beam pipe, and the numerical parameters of its simulation */
    struct ElectronCloudModel
    {
        amrex::ParticleReal m_length; //! length of the cloud along the beam pipe in m
        amrex::ParticleReal m_density; //! density of the electrons in 1/m^3 in a new cloud
        spacecharge::BeamPipe m_pipe; //! beam pipe

        /** Half size of a new cloud in m, which has the shape of the beam pipe. The cloud fills the
         *  beam pipe without a value. */
        std::optional<amrex::ParticleReal> m_cloud_size_x;
        std::optional<amrex::ParticleReal> m_cloud_size_y;

        /** Distance of two passages of the beam in m. Without a value, every passage has a new
         *  cloud and ends with the last particle of the beam. */
        std::optional<amrex::ParticleReal> m_circumference;

        WallMaterial m_wall = WallMaterial::absorbing; //! surface of the wall of the beam pipe
        std::optional<amrex::ParticleReal> m_peak_yield; //! maximum yield, or the one of the wall
        amrex::ParticleReal m_wall_source = 0; //! electrons from the wall per beam particle and m
        amrex::ParticleReal m_gas_source = 0; //! electrons from gas per beam particle and m
        std::array<amrex::ParticleReal, 3> m_magnetic_field = {}; //! uniform magnetic field in T

        /** The electrons get the field of the beam as an average over this rms length in t in m.
         *  This reduces the noise from the number of macro-particles in the beam. */
        amrex::ParticleReal m_beam_smoothing = 0;

        int m_num_cells; //! number of cells over the beam pipe in x, and in y
        int m_num_steps; //! number of time steps over the beam, or over the circumference
        int m_num_electrons; //! number of macro-electrons

        /** Are there new electrons during a passage? This needs random numbers. */
        [[nodiscard]] bool has_new_electrons () const
        {
            return m_wall != WallMaterial::absorbing ||
                m_wall_source > amrex::ParticleReal(0) || m_gas_source > amrex::ParticleReal(0);
        }

        /** Does a passage depend only on the beam, and not on random numbers or on the past? */
        [[nodiscard]] bool is_reproducible () const
        {
            return !m_circumference && !has_new_electrons();
        }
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
        std::vector<double> m_center_density; //! density of the electrons in the beam in 1/m^3
        //! electrons in 1/m that hit the wall in the last time step
        std::vector<double> m_wall_electrons;
        std::vector<double> m_wall_energy; //! energy that they left in the wall in J/m
    };

    /** Deflect the particles in an electron cloud, which moves in the field of the beam
     *
     * The electrons move only transversely, in the 2D electric fields of the beam and of the cloud
     * in the beam pipe, and in a uniform magnetic field. They are absorbed at the walls, or create
     * secondary electrons there. The beam particles keep their positions during the passage: the
     * cloud is short compared to the wavelength of the betatron oscillation.
     *
     * The time steps are the same for beam and cloud. The beam is deposited on 2D meshes at each
     * step, with linear weights in time. The electrons get the momentum of each step at once and
     * then drift to the next one (leapfrog). The beam particles get the field of the cloud at the
     * same steps, with the same weights.
     *
     * A passage starts with a new cloud of electrons at rest, or with the electrons from the last
     * passage. The time then covers the whole distance to the next passage of the beam.
     *
     * @param[in,out] pc particle container to push
     * @param[in] model the electron cloud
     * @param[in,out] solver Poisson solver from the last passage, which is replaced if needed
     * @param[in,out] electrons electrons at the end of the last passage, which are replaced by the
     *                          ones after this passage
     * @return line densities and centers during the passage, empty without particles in the beam
     */
    ElectronCloudHistory
    ElectronCloudPush (
        ImpactXParticleContainer & pc,
        ElectronCloudModel const & model,
        std::shared_ptr<PipePoisson const> & solver,
        std::optional<ElectronState> & electrons
    );

} // namespace impactx::particles::electroncloud

#endif // IMPACTX_PARTICLES_ELECTRONCLOUD_PUSH_H
