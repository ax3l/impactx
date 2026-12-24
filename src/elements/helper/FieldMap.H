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
    /** A static magnetic field and an electric or RF field on a uniform 3D grid (host only)
     *
     * The grid includes its boundaries. In z, it spans an element from its entrance to its exit.
     * In x and y, it is relative to the axis of the element, which it must contain.
     *
     * The class provides the potentials that a symplectic integrator needs, as cubic B-splines
     * in all directions:
     *
     * - The static vector potential A follows from integrals of B along the grid lines,
     *   @see vector_potential. It depends on z only through B in the same plane, and its
     *   transverse components vanish where Bz vanishes: outside of the field, canonical and
     *   kinetic momenta are the same.
     * - An RF field consists of the electric field E(x,y,z) cos(w t + phase) and the magnetic
     *   field B(x,y,z) sin(w t + phase), with B = -curl(E) / w from Faraday's law.
     *   With samples of both, the vector potential follows from B as for a static field, plus
     *   the part -Ez(0,0,z) / w of its component in z. A scalar potential follows from integrals
     *   of the transverse components of E, @see scalar_potential. Integrals do not amplify the
     *   errors of the samples close to the axis.
     * - With samples of E only, E is up to a factor and a phase its own vector potential in the
     *   gauge without a scalar potential, A = -E(x,y,z) sin(w t + phase) / w. The magnetic field
     *   is curl(A). It contains derivatives of the samples: errors of E are amplified by
     *   c / (w h) for samples at a distance h.
     * - A static electric field, w = 0, only has a scalar potential: the integral of Ez along the
     *   axis, @see axis_potential, plus the integrals of the transverse components of E in the
     *   plane. The total energy of a particle does not change.
     *
     * For any samples, the fields that act on the particles are derivatives of smooth
     * potentials, and thus fulfill Faraday's law and div(B) = 0.
     *
     * The user of the field map selects a static or an RF electric field with the wavenumber
     * k = w/c that is passed to the methods.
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
         * @param e static electric field, or electric field of the RF field (Ex, Ey, Ez)
         * @param cb magnetic field of the RF field times c (cBx, cBy, cBz), in the unit of e
         */
        FieldMap (
            std::array<int, 3> shape,
            std::array<amrex::ParticleReal, 4> extent,
            Samples b,
            Samples e,
            Samples cb = {}
        );

        /** Number of samples (nx, ny, nz) */
        [[nodiscard]] std::array<int, 3> const & shape () const { return m_shape; }
        /** First and last position in x and in y, in m: (xmin, xmax, ymin, ymax) */
        [[nodiscard]] std::array<amrex::ParticleReal, 4> const &
        extent () const { return m_extent; }
        /** Samples of the static magnetic field */
        [[nodiscard]] Samples const & b () const { return m_b; }
        /** Samples of the static electric field, or of the electric field of the RF field */
        [[nodiscard]] Samples const & e () const { return m_e; }
        /** Samples of the magnetic field of the RF field times c */
        [[nodiscard]] Samples const & cb () const { return m_cb; }

        /** Is there a static magnetic field? */
        [[nodiscard]] bool has_b () const { return m_has_b; }
        /** Is there an electric field? */
        [[nodiscard]] bool has_e () const { return m_has_e; }
        /** Are there samples of the magnetic field of an RF field? */
        [[nodiscard]] bool has_cb () const { return m_has_cb; }

        /** Is there a scalar potential?
         *
         * @param k wavenumber w/c of the RF field, or zero for a static electric field
         */
        [[nodiscard]] bool has_scalar (double k) const
        {
            return m_has_e && (m_has_cb || !(k > 0));
        }

        /** Number of functions per plane, @see plane
         *
         * @param k wavenumber w/c of the RF field, or zero for a static electric field
         */
        [[nodiscard]] int num_functions (double k) const
        {
            bool const has_rf = m_has_e && k > 0;
            return num_components * (int(m_has_b) + int(has_rf)) + int(has_scalar(k));
        }

        /** Number of values per plane, @see plane
         *
         * @param k wavenumber w/c of the RF field, or zero for a static electric field
         */
        [[nodiscard]] int plane_size (double k) const
        {
            return plane_points() * num_functions(k);
        }

        /** Coefficients of the cubic B-splines in x and y in a plane of constant z
         *
         * For each direction, a spline through n samples has n + 2 coefficients. The functions
         * are the components of the static vector potential in T m, if there is a static
         * magnetic field. If there is an RF field, they are followed by the three components of
         * -w A, the part of the electric field from the vector potential. The last one is the
         * scalar potential, if there is one, relative to the one on the axis. The index of the
         * function runs fastest, followed by the one in y.
         *
         * @param u position of the plane, from 0 at the first to 1 at the last sample in z
         * @param k wavenumber w/c of the RF field in 1/m, or zero for a static electric field
         * @param[out] values the coefficients, @see plane_size
         */
        void plane (double u, double k, amrex::ParticleReal * values) const;

        /** Derivatives in z of the functions in @see plane
         *
         * The one of a static scalar potential includes the potential on the axis.
         *
         * @param u position of the plane, from 0 at the first to 1 at the last sample in z
         * @param length distance of the first and the last sample in z, in m
         * @param k wavenumber w/c of the RF field in 1/m, or zero for a static electric field
         * @param[out] values the coefficients, @see plane_size
         */
        void
        plane_derivative (double u, double length, double k, amrex::ParticleReal * values) const;

        /** Potential of the static electric field on the axis
         *
         * @param u position from 0 at the first to 1 at the last sample in z
         * @param length distance of the first and the last sample in z, in m
         * @return the integral of -Ez along the axis from the first sample to the position
         */
        [[nodiscard]] double axis_potential (double u, double length) const;

    private:
        /** Weights of four consecutive planes of coefficients in z */
        struct PlaneWeights
        {
            int first; //!< index of the first plane
            std::array<double, 4> weight;
        };

        /** The weights for the value or the derivative in u at a position, @see plane */
        [[nodiscard]] PlaneWeights plane_weights (double u, bool derivative) const;

        /** Sum of planes of coefficients
         *
         * @param w the planes
         * @param k wavenumber w/c of the RF field in 1/m, or zero for a static electric field
         * @param potential constant that is added to a static scalar potential
         * @param[out] values the coefficients, @see plane
         */
        void add_planes (
            PlaneWeights const & w,
            double k,
            double potential,
            amrex::ParticleReal * values
        ) const;

        /** Number of coefficients per plane and function */
        [[nodiscard]] int plane_points () const { return (m_shape[0] + 2) * (m_shape[1] + 2); }

        /** Number of stored functions, @see m_coefficients */
        [[nodiscard]] int num_stored () const
        {
            return num_components * int(m_has_b) + (num_components + 1) * int(m_has_e);
        }

        /** Integrate a magnetic field in one plane of samples to a vector potential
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
         * @param b samples of the magnetic field
         * @param iz index of the plane
         * @param[out] a the components of the vector potential at the samples (nx, ny)
         */
        void vector_potential (
            Samples const & b,
            int iz,
            std::array<std::vector<double>, 4> & a
        ) const;

        /** Integrate the electric field in one plane of samples to a scalar potential
         *
         * This is the average for the same paths as in @see vector_potential, for which the
         * contributions of Ax and Ay cancel:
         *
         *   phi = -1/2 [int_0^x (Ex(x',y) + Ex(x',0)) dx' + int_0^y (Ey(x,y') + Ey(0,y')) dy']
         *
         * @param iz index of the plane
         * @param[out] phi the scalar potential at the samples (nx, ny)
         */
        void scalar_potential (int iz, std::vector<double> & phi) const;

        /** Average of the integrals of a transverse vector field over both paths from the axis
         *
         * @param fx samples of the component that is integrated along x, can be empty
         * @param fy samples of the component that is integrated along y, can be empty
         * @param sign_x factor for the integral of fx
         * @param sign_y factor for the integral of fy
         * @param iz index of the plane
         * @param[out] f the integral at the samples (nx, ny)
         */
        void path_integral (
            std::vector<amrex::ParticleReal> const & fx,
            std::vector<amrex::ParticleReal> const & fy,
            double sign_x,
            double sign_y,
            int iz,
            std::vector<double> & f
        ) const;

        /** Integral of a component from the axis along x or y, at the samples (nx, ny)
         *
         * @param b the samples
         * @param along_x integrate in x, or in y?
         * @param iz index of the plane
         * @return the integral
         */
        [[nodiscard]] std::vector<double> line_integral (
            std::vector<amrex::ParticleReal> const & b,
            bool along_x,
            int iz
        ) const;

        std::array<int, 3> m_shape; //!< number of samples
        std::array<amrex::ParticleReal, 4> m_extent; //!< transverse extent in m
        Samples m_b; //!< static magnetic field
        Samples m_e; //!< electric field, static or of the RF field
        Samples m_cb; //!< magnetic field of the RF field times c
        bool m_has_b = false; //!< is there a static magnetic field?
        bool m_has_e = false; //!< is there an electric field?
        bool m_has_cb = false; //!< is there a magnetic field of the RF field?

        /** B-spline coefficients
         *
         * There are nz + 2 planes, in the order described in @see plane. The functions are the
         * components of the static vector potential, if there is a static magnetic field, and if
         * there is an electric field, the vector potential from the magnetic field of the RF
         * field, or otherwise the electric field, and the scalar potential.
         */
        std::vector<double> m_coefficients;

        /** B-spline coefficients of Ez on the axis */
        std::vector<double> m_axis_ez;

        /** B-spline coefficients of @see axis_potential, for a length of 1 m */
        std::vector<double> m_axis_potential;
    };

    /** A field map from a file, @see read_field_map */
    struct FieldMapFile
    {
        amrex::ParticleReal length; //!< distance of the first and last sample in z, in m
        FieldMap map; //!< the field map
    };

    /** Read a field map from an openPMD file
     *
     * Reads the first iteration in the file, with a static magnetic field from the mesh "B", a
     * static electric field or the one of an RF field from the mesh "E", and the magnetic field
     * of the RF field from the mesh "B_rf", all on the same Cartesian grid. Fields can be missing
     * or zero. WarpX reads external fields from the same files, from the meshes "B" and "E".
     *
     * @param openpmd_path path to openPMD series as accepted by openPMD::Series
     * @return the field map in SI units
     */
    FieldMapFile read_field_map (std::string const & openpmd_path);

} // namespace impactx::elements

#endif // IMPACTX_ELEMENTS_HELPER_FIELDMAP_H
