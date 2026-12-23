/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACT_ELLIPSOID3D_PUSH_H
#define IMPACT_ELLIPSOID3D_PUSH_H

#include "particles/ImpactXParticleContainer.H"

#include <AMReX_REAL.H>


namespace impactx::particles::spacecharge
{
    /** Apply a space charge kick according to a uniformly charged 3D ellipsoid
     *
     * This calculates the space charge fields of the rms-equivalent ellipsoid, i.e., of a
     * uniformly charged, upright ellipsoid with the same charge, centroid and rms sizes as the
     * beam. The fields are linear inside of the ellipsoid, and exact outside of it. They depend
     * on the particles only through these moments, which makes the model suitable for a small
     * number of particles, e.g., in online models.
     *
     * The momentum of all particles is then pushed using a common time step given by the
     * reference particle speed and ds slice. The position push is done in the lattice elements
     * and not here.
     *
     * @param[inout] pc container of the particles, at a fixed time t
     * @param[in] slice_ds segment length in meters
     */
    void Ellipsoid3dPush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal slice_ds
    );

}  // namespace impactx::particles::spacecharge

#endif // IMPACT_ELLIPSOID3D_PUSH_H
