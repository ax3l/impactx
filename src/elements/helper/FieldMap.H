/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELEMENTS_HELPER_FIELDMAP_H
#define IMPACTX_ELEMENTS_HELPER_FIELDMAP_H

#include <AMReX_REAL.H>

#include <array>
#include <string>
#include <vector>


namespace impactx::elements
{
    /** A static magnetic field and an RF electric field on a uniform 3D grid (host only)
     *
     * The grid includes its boundaries. In z, it spans an element from its entrance to its exit.
     * In x and y, it is relative to the axis of the element, which it must contain.
     *
     * The class provides the vector potential that a symplectic integrator needs, as a cubic
     * B-spline in all directions:
     *
     * - The static vector potential A follows from integrals of B along the grid lines,
     *   @see static_potential. It depends on z only through B in the same plane, and its
     *   transverse components vanish where Bz vanishes: outside of the field, canonical and
     *   kinetic momenta are the same.
     * - The electric field E of an RF field E(x,y,z) cos(w t + phase) is, up to a factor and a
     *   phase, its own vector potential in the gauge without a scalar potential:
     *   A = -E(x,y,z) sin(w t + phase) / w. The magnetic field is curl A, it fulfills Faraday's
     *   law exactly.
     *
     * For any samples, the magnetic field that acts on the particles is the curl of a smooth
     * function, and thus free of divergence.
     *
     * An object does not change after its construction, so that elements can share it.
     */
    class FieldMap
    {
    public:
        /** The three components of a field
         *
         * Each component is empty (zero everywhere), or has nx * ny * nz values, where the index
         * in z runs fastest.
         */
        using Samples = std::array<std::vector<amrex::ParticleReal>, 3>;

        /** Number of components of a field */
        static constexpr int num_components = 3;

        /** Samples per direction that the splines need at least */
        static constexpr int min_samples = 4;

        /** Create from samples
         *
         * @param shape number of samples (nx, ny, nz)
         * @param extent first and last position in x and in y, in m: (xmin, xmax, ymin, ymax)
         * @param b static magnetic field (Bx, By, Bz)
         * @param e electric field of the RF field (Ex, Ey, Ez)
         */
        FieldMap (
            std::array<int, 3> shape,
            std::array<amrex::ParticleReal, 4> extent,
            Samples b,
            Samples e
        );

        /** Number of samples (nx, ny, nz) */
        [[nodiscard]] std::array<int, 3> const & shape () const { return m_shape; }
        /** First and last position in x and in y, in m: (xmin, xmax, ymin, ymax) */
        [[nodiscard]] std::array<amrex::ParticleReal, 4> const & extent () const { return m_extent; }
        /** Samples of the static magnetic field */
        [[nodiscard]] Samples const & b () const { return m_b; }
        /** Samples of the electric field of the RF field */
        [[nodiscard]] Samples const & e () const { return m_e; }

        /** Is there a static magnetic field? */
        [[nodiscard]] bool has_b () const { return m_has_b; }
        /** Is there an RF field? */
        [[nodiscard]] bool has_e () const { return m_has_e; }

        /** Number of functions per plane, @see plane */
        [[nodiscard]] int num_functions () const
        {
            return num_components * (int(m_has_b) + int(m_has_e));
        }

        /** Number of values per plane, @see plane */
        [[nodiscard]] int plane_size () const
        {
            return (m_shape[0] + 2) * (m_shape[1] + 2) * num_functions();
        }

        /** Coefficients of the cubic B-splines in x and y in a plane of constant z
         *
         * For each direction, a spline through n samples has n + 2 coefficients. The functions
         * are the components of the static vector potential in T m, if there is a static field,
         * followed by the components of the RF electric field, if there is one.
         * The index of the function runs fastest, followed by the one in y.
         *
         * @param u position of the plane, from 0 at the first to 1 at the last sample in z
         * @param[out] values the coefficients, @see plane_size
         */
        void plane (double u, amrex::ParticleReal * values) const;

    private:
        /** Integrate the static magnetic field in one plane of samples to a vector potential
         *
         * This is the average of the two vector potentials that follow from paths along x, then
         * y, and along y, then x, starting on the axis:
         *
         *   Ax = -1/2 int_0^y Bz(x,y') dy',  Ay = 1/2 int_0^x Bz(x',y) dx',
         *   Az = 1/2 [int_0^y (Bx(x,y') + Bx(0,y')) dy' - int_0^x (By(x',y) + By(x',0)) dx']
         *
         * Its curl is B, if the divergence of B is zero. For a uniform Bz, it is the potential
         * (-y, x, 0) Bz/2 of the solenoid elements.
         *
         * @param iz index of the plane
         * @param[out] a the components of the vector potential at the samples (nx, ny)
         */
        void static_potential (int iz, std::array<std::vector<double>, 3> & a) const;

        std::array<int, 3> m_shape; //!< number of samples
        std::array<amrex::ParticleReal, 4> m_extent; //!< transverse extent in m
        Samples m_b; //!< static magnetic field
        Samples m_e; //!< electric field of the RF field
        bool m_has_b = false; //!< is there a static magnetic field?
        bool m_has_e = false; //!< is there an RF field?

        /** B-spline coefficients, with nz + 2 planes as described in @see plane */
        std::vector<double> m_coefficients;
    };

    /** A field map from a file, @see read_field_map */
    struct FieldMapFile
    {
        amrex::ParticleReal length; //!< distance of the first and last sample in z, in m
        FieldMap map; //!< the field map
    };

    /** Read a field map from an openPMD file
     *
     * Reads the first iteration in the file, with a static magnetic field from the mesh "B" and
     * the electric field of an RF field from the mesh "E", both on the same Cartesian grid. One
     * of them can be missing or zero. WarpX reads external fields from the same files.
     *
     * @param openpmd_path path to openPMD series as accepted by openPMD::Series
     * @return the field map in SI units
     */
    FieldMapFile read_field_map (std::string const & openpmd_path);

} // namespace impactx::elements

#endif // IMPACTX_ELEMENTS_HELPER_FIELDMAP_H
