/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_LASERSTRIPPING_H
#define IMPACTX_LASERSTRIPPING_H

#include "FieldMap3D.H"
#include "helper/FieldMap.H"
#include "mixin/alignment.H"
#include "mixin/gpuelement.H"
#include "mixin/hostonly.H"
#include "mixin/lineartransport.H"
#include "mixin/notsliceable.H"
#include "mixin/thick.H"
#include "particles/ImpactXParticleContainer.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_SmallMatrix.H>

#include <memory>
#include <stdexcept>
#include <vector>


namespace impactx::elements
{
    /** Laser pulses that excite hydrogen atoms, with one value per pulse in each list
     *
     * The pulses act one after the other: the first one excites atoms from their ground state,
     * the second one from the level of the first one, and so on.
     */
    struct StrippingLasers
    {
        std::vector<amrex::ParticleReal> z; //!< position of the crossing in the element in m
        std::vector<amrex::ParticleReal> wavelength; //!< wavelength in m
        std::vector<int> level; //!< principal quantum number of the excited level
        std::vector<amrex::ParticleReal> power; //!< peak power in W
        //! rms size of the power density in the plane of the crossing in m
        std::vector<amrex::ParticleReal> sigma_x;
        std::vector<amrex::ParticleReal> sigma_y; //!< vertical rms size of the power density in m
        std::vector<amrex::ParticleReal> sigma_t; //!< rms length of the pulse times c in m
        //! curvature of the wavefront in the plane of the crossing in 1/m
        std::vector<amrex::ParticleReal> curvature_x;
        std::vector<amrex::ParticleReal> curvature_y; //!< vertical curvature in 1/m
        //! angle in the horizontal plane in degree, zero for a head-on collision;
        //! empty for the angles that excite atoms that move like the reference particle
        std::vector<amrex::ParticleReal> angle;
    };

    /** Laser-assisted stripping of negative hydrogen ions to protons
     *
     * A first magnet removes one electron, laser pulses excite the hydrogen atoms, and a second
     * magnet removes the excited electron. One field map covers both magnets and the space
     * between them.
     *
     * Host-only: it launches its own kernel with the pusher of a @see FieldMap3D and is never
     * turned into a pusher.
     */
    struct LaserStrippingGPU
    : public mixin::LinearTransport<LaserStrippingGPU>,
      public mixin::Thick,
      public mixin::Alignment,
      public mixin::NotSliceable,
      public mixin::HostOnly
    {
        static constexpr auto type = "LaserStripping";
        using PType = ImpactXParticleContainer::ParticleType;

        static constexpr amrex::ParticleReal DEFAULT_scale = 1;
        static constexpr int DEFAULT_mapsteps = 500;

        /** Largest number of laser pulses: every pulse excites the atoms to a higher level */
        static constexpr int max_lasers = 3;

        /** Particles at the exit of the element, by their charge state */
        struct Counts
        {
            double ions = 0; //!< negative ions
            double atoms = 0; //!< hydrogen atoms
            double protons = 0; //!< protons
        };

        /** Laser-assisted stripping of negative hydrogen ions to protons
         *
         * @param ds length of the element and of the field map in m
         * @param map samples of the magnetic field, shared with copies of this element
         * @param lasers the laser pulses
         * @param bscale scaling factor of the magnetic field; the scaled field is in T
         * @param dx horizontal translation error in m
         * @param dy vertical translation error in m
         * @param rotation_degree rotation error in the transverse plane [degrees]
         * @param mapsteps number of integration steps
         */
        LaserStrippingGPU (
            amrex::ParticleReal ds,
            std::shared_ptr<FieldMap const> map,
            StrippingLasers lasers,
            amrex::ParticleReal bscale = DEFAULT_scale,
            amrex::ParticleReal dx = DEFAULT_dx,
            amrex::ParticleReal dy = DEFAULT_dy,
            amrex::ParticleReal rotation_degree = DEFAULT_rotation_degree,
            int mapsteps = DEFAULT_mapsteps
        );

        /** Reject options that the element cannot run with */
        void check () const;

        /** Reverse the element (not supported: stripping is random) */
        void reverse ()
        {
            throw std::runtime_error("LaserStripping: reverse() is not supported.");
        }

        /** Push the reference particle and all particles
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

        /** This pushes the reference particle, which moves on a straight line.
         *
         * It is a negative hydrogen ion before, and a proton after the element.
         *
         * @param[in,out] refpart reference particle
         */
        AMREX_GPU_HOST
        void operator() (RefPart & AMREX_RESTRICT refpart) const;

        /** This pushes the covariance matrix. */
        using LinearTransport::operator();

        /** This function returns the linear transport map of a drift.
         *
         * The magnets, the stripping and the losses are not part of the map.
         *
         * @param[in] refpart reference particle
         * @returns 6x6 transport matrix
         */
        AMREX_GPU_HOST AMREX_FORCE_INLINE
        Map6x6
        transport_map (RefPart const & AMREX_RESTRICT refpart) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using amrex::Math::powi;

            Map6x6 R = Map6x6::Identity();
            R(1,2) = m_ds;
            R(3,4) = m_ds;
            R(5,6) = m_ds / (powi<2>(refpart.pt) - 1_prt);

            // apply the transverse rotation (roll) alignment error
            return rotate_aligned_map(R);
        }

        /** Angles of the laser pulses in degree
         *
         * @param refpart reference particle, for angles that are not set: then, the pulses
         *        excite atoms that move like the reference particle
         */
        [[nodiscard]] std::vector<amrex::ParticleReal>
        angles (RefPart const & refpart) const;

        /** Number of real particles at the exit of the element since the last reset
         *
         * Particles that leave the field map are not counted.
         *
         * @param only_local count only the particles of this MPI rank
         */
        [[nodiscard]] Counts counts (bool only_local = false) const;

        /** Set the number of particles to zero */
        void reset_counts () { m_counts = Counts{}; }

        /** The samples of the magnetic field */
        [[nodiscard]] FieldMap const & field () const { return m_magnets.field(); }

        /** Release device storage; host configuration survives for reuse */
        void finalize () { m_magnets.finalize(); }

        StrippingLasers m_lasers; //! the laser pulses
        amrex::ParticleReal m_bscale; //! scaling factor for the magnetic field
        int m_mapsteps; //! number of integration steps

      private:
        FieldMap3DGPU m_magnets; //! the magnets
        Counts m_counts; //! particles at the exit on this MPI rank
    };

    /** LaserStripping: element state plus common host-only metadata */
    using LaserStripping = Element<LaserStrippingGPU>;

} // namespace impactx

#endif // IMPACTX_LASERSTRIPPING_H
