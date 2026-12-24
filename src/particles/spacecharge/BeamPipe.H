/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_BEAM_PIPE_H
#define IMPACTX_BEAM_PIPE_H

#include <AMReX_Enum.H>
#include <AMReX_Extension.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>


namespace impactx::particles::spacecharge
{
    /** Cross section of a beam pipe */
    AMREX_ENUM(BeamPipeShape,
        none,        /**< no walls: open boundaries */
        elliptical,  /**< ellipse, or circle */
        rectangular  /**< rectangle */
    );

    /** A beam pipe with conducting walls, centered on the reference trajectory */
    struct BeamPipe
    {
        BeamPipeShape m_shape = BeamPipeShape::none;  //! cross section
        amrex::Real m_aperture_x = 0.0;  //! horizontal half aperture in m
        amrex::Real m_aperture_y = 0.0;  //! vertical half aperture in m

        /** Is there a pipe? */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool has_walls () const { return m_shape != BeamPipeShape::none; }

        /** Is a position inside of the pipe?
         *
         * @param x horizontal position in m
         * @param y vertical position in m
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool is_inside (amrex::Real x, amrex::Real y) const
        {
            using namespace amrex::literals;

            amrex::Real const u = x / m_aperture_x;
            amrex::Real const v = y / m_aperture_y;
            return m_shape == BeamPipeShape::elliptical ?
                u * u + v * v < 1.0_rt :
                amrex::Math::abs(u) < 1.0_rt && amrex::Math::abs(v) < 1.0_rt;
        }
    };

    /** Read the beam pipe from the user input
     *
     * This throws for an invalid pipe.
     */
    BeamPipe
    get_beam_pipe ();

    /** Add the potential of the charges on the walls of a beam pipe to 2D potentials
     *
     * With these charges, the potential is zero on the walls. Behind the walls, the potential is
     * continued for the first nodes, and is zero for all others.
     *
     * The potential in the pipe is the one of the beam in free space and a harmonic function H.
     * For a line charge at z', with z = x + iy, H(z, z') is symmetric and harmonic in z and z', and
     * thus a sum over products of harmonic polynomials u(z) with a symmetric matrix M:
     *   H(z, z') = sum_ij u_i(z) M_ij u_j(z')
     * This needs only the moments of the charge density for u_j. The mesh covers the beam, and
     * does not need to cover the pipe.
     *
     * @param[inout] phi potential for open boundaries, with 2D slices for each index in the third
     *                   direction, or with a single slice
     * @param[in] rho charge density of the same slices
     * @param[in] geom geometry
     * @param[in] pipe the beam pipe
     */
    void
    add_wall_potential (
        amrex::MultiFab & phi,
        amrex::MultiFab const & rho,
        amrex::Geometry const & geom,
        BeamPipe const & pipe
    );

} // namespace impactx::particles::spacecharge

#endif // IMPACTX_BEAM_PIPE_H
