/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl, Remi Lehe
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_GATHER_AND_PUSH_H
#define IMPACTX_GATHER_AND_PUSH_H

#include "particles/ImpactXParticleContainer.H"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <unordered_map>
#include <string>


namespace impactx::particles::spacecharge
{
    /** Options for the longitudinal kick of the 2.5D models */
    struct LongitudinalKick
    {
        bool apply = true;  //! apply the longitudinal kick
        /** distance to the beam (m) at which the 2D potential of a slice is zero, e.g., the radius
         *  of the beam pipe */
        amrex::Real scale = 1.0;
    };

    /** Read the options for the longitudinal kick of the 2.5D models
     *
     * Without a user-defined length scale, the scale is set from the length of the beam.
     *
     * @param[in] pc container of the beam particles, at a fixed s
     * @return the options
     */
    LongitudinalKick
    get_longitudinal_kick (ImpactXParticleContainer const & pc);

    /** Gather force fields and push particles in x,y,z
     *
     * This gathers the space charge field with respect to particle position
     * and shape. The momentum of all particles is then pushed using a common
     * time step given by the reference particle speed and ds slice. The
     * position push is done in the lattice elements and not here.
     *
     * @param[inout] pc container of the particles that deposited rho
     * @param[in] space_charge_field space charge force component in x,y,z per level
     * @param[in] space_charge_potential space charge potential in x,y,z per level
     * @param[in] geom geometry object
     * @param[in] slice_ds segment length in meters
     */
    void GatherAndPush (
        ImpactXParticleContainer & pc,
        std::unordered_map<int, std::unordered_map<std::string, amrex::MultiFab> > const & space_charge_field,
        std::unordered_map<int, amrex::MultiFab> const & space_charge_potential,
        const amrex::Vector<amrex::Geometry>& geom,
        amrex::ParticleReal slice_ds
    );

}  // namespace impactx::particles::spacecharge

#endif // IMPACTX_GATHER_AND_PUSH_H
