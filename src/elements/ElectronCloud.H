/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELECTRON_CLOUD_H
#define IMPACTX_ELECTRON_CLOUD_H

#include "particles/ImpactXParticleContainer.H"
#include "particles/electroncloud/ElectronCloudPush.H"
#include "particles/spacecharge/BeamPipe.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/nofinalize.H"
#include "mixin/noparticleloss.H"
#include "mixin/thin.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <memory>
#include <optional>
#include <stdexcept>


namespace impactx::elements
{
    /** An electron cloud in a beam pipe, which acts on the beam at one position
     *
     * Host-only: it deposits the beam on meshes and launches its own kernels, @see
     * particles::electroncloud::ElectronCloudPush, and is never turned into a pusher.
     */
    struct ElectronCloudGPU
    : public mixin::LinearTransport<ElectronCloudGPU>,
      public mixin::Thin,
      public mixin::NoFinalize,
      public mixin::HostOnly,
      public mixin::NoParticleLoss
    {
        static constexpr auto type = "ElectronCloud";
        using PType = ImpactXParticleContainer::ParticleType;

        using Pipe = particles::spacecharge::BeamPipe;
        using Shape = particles::spacecharge::BeamPipeShape;

        static constexpr auto DEFAULT_pipe_shape = "elliptical";
        static constexpr int DEFAULT_num_cells = 64;
        static constexpr int DEFAULT_num_steps = 1000;
        static constexpr int DEFAULT_num_electrons = 20000;

        /** An electron cloud in a beam pipe, which acts on the beam at one position
         *
         * @param length length of the cloud along the beam pipe in m
         * @param density density of the electrons in 1/m^3 before each passage of the beam
         * @param pipe beam pipe with conducting walls
         * @param cloud_size_x horizontal half size of the cloud in m, or the one of the pipe
         * @param cloud_size_y vertical half size of the cloud in m, or the one of the pipe
         * @param num_cells number of cells over the beam pipe in x, and in y: an even number
         * @param num_steps number of time steps over the length of the beam
         * @param num_electrons number of macro-electrons
         */
        ElectronCloudGPU (
            amrex::ParticleReal length,
            amrex::ParticleReal density,
            Pipe pipe,
            std::optional<amrex::ParticleReal> cloud_size_x = std::nullopt,
            std::optional<amrex::ParticleReal> cloud_size_y = std::nullopt,
            int num_cells = DEFAULT_num_cells,
            int num_steps = DEFAULT_num_steps,
            int num_electrons = DEFAULT_num_electrons
        )
        {
            m_model.m_length = length;
            set_density(density);
            set_pipe(pipe);
            set_cloud_size(cloud_size_x, cloud_size_y);
            set_num_cells(num_cells);
            set_num_steps(num_steps);
            set_num_electrons(num_electrons);
        }

        /** Reverse the element (negate the length)
         *
         * The deflection depends only on the position and the time coordinate of the particles,
         * which this element does not change.
         */
        void reverse () { m_model.m_length = -m_model.m_length; }

        /** Push all particles
         *
         * @param[in,out] pc particle container to push
         * @param[in] step global step for diagnostics
         * @param[in] period for periodic lattices, this is the current period (turn or cycle)
         */
        void operator() (
            ImpactXParticleContainer & pc,
            int step,
            int period
        );

        /** This pushes the reference particle, which is not deflected. */
        using Thin::operator();

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map, which is the identity.
         *
         * The effect of the electrons on the beam is not part of the map.
         *
         * @param[in] refpart reference particle (unused)
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map ([[maybe_unused]] RefPart const & AMREX_RESTRICT refpart) const
        {
            return Map6x6::Identity();
        }

        /** Set the density of the electrons before each passage of the beam
         *
         * @param density density in 1/m^3
         */
        void set_density (amrex::ParticleReal density)
        {
            if (!(density >= amrex::ParticleReal(0))) {
                throw std::invalid_argument("ElectronCloud: density must not be negative.");
            }
            m_model.m_density = density;
        }

        /** Set the beam pipe
         *
         * @param pipe beam pipe
         */
        void set_pipe (Pipe const & pipe)
        {
            if (pipe.m_shape == Shape::none) {
                throw std::invalid_argument(
                    "ElectronCloud: pipe_shape must be elliptical or rectangular.");
            }
            if (!(pipe.m_aperture_x > amrex::Real(0)) || !(pipe.m_aperture_y > amrex::Real(0))) {
                throw std::invalid_argument(
                    "ElectronCloud: pipe_aperture_x and pipe_aperture_y must be positive.");
            }
            m_model.m_pipe = pipe;
        }

        /** Set the half size of the cloud before each passage of the beam
         *
         * @param size_x horizontal half size in m, or the one of the pipe
         * @param size_y vertical half size in m, or the one of the pipe
         */
        void set_cloud_size (
            std::optional<amrex::ParticleReal> size_x,
            std::optional<amrex::ParticleReal> size_y
        )
        {
            for (auto const & size : {size_x, size_y}) {
                if (size && !(*size > amrex::ParticleReal(0))) {
                    throw std::invalid_argument(
                        "ElectronCloud: cloud_size_x and cloud_size_y must be positive.");
                }
            }
            m_model.m_cloud_size_x = size_x;
            m_model.m_cloud_size_y = size_y;
        }

        /** Set the number of cells
         *
         * @param num_cells number of cells over the beam pipe in x, and in y: an even number
         */
        void set_num_cells (int num_cells)
        {
            if (num_cells < 8 || num_cells % 2 != 0) {
                throw std::invalid_argument(
                    "ElectronCloud: num_cells must be an even number of at least 8.");
            }
            m_model.m_num_cells = num_cells;
        }

        /** Set the number of time steps
         *
         * @param num_steps number of time steps over the length of the beam
         */
        void set_num_steps (int num_steps)
        {
            if (num_steps < 1) {
                throw std::invalid_argument("ElectronCloud: num_steps must be at least 1.");
            }
            m_model.m_num_steps = num_steps;
        }

        /** Set the number of macro-electrons
         *
         * @param num_electrons number of macro-electrons, an even number
         */
        void set_num_electrons (int num_electrons)
        {
            if (num_electrons < 2 || num_electrons % 2 != 0) {
                throw std::invalid_argument(
                    "ElectronCloud: num_electrons must be a positive and even number.");
            }
            m_model.m_num_electrons = num_electrons;
        }

        particles::electroncloud::ElectronCloudModel m_model{}; //! the cloud and its simulation

        //! line densities and centers of the beam and of the cloud during the last passage
        particles::electroncloud::ElectronCloudHistory m_history;

        //! Poisson solver of the last passage
        std::shared_ptr<particles::electroncloud::PipePoisson const> m_solver;
    };

    /** ElectronCloud: element state plus common host-only metadata */
    using ElectronCloud = Element<ElectronCloudGPU>;

} // namespace impactx

#endif // IMPACTX_ELECTRON_CLOUD_H
