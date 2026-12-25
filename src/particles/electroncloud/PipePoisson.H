/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_ELECTRONCLOUD_PIPE_POISSON_H
#define IMPACTX_PARTICLES_ELECTRONCLOUD_PIPE_POISSON_H

#include "particles/spacecharge/BeamPipe.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <vector>


namespace impactx::particles::electroncloud
{
    /** A nodal 2D mesh that covers the cross section of a beam pipe */
    struct PipeMesh
    {
        int m_num_cells = 0; //! number of cells in x, and in y
        amrex::Real m_x_lo = 0; //! position of the first node in x in m
        amrex::Real m_y_lo = 0; //! position of the first node in y in m
        amrex::Real m_inv_hx = 0; //! inverse cell size in x in 1/m
        amrex::Real m_inv_hy = 0; //! inverse cell size in y in 1/m

        /** Number of nodes in x, and in y */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        int num_nodes () const { return m_num_cells + 1; }

        /** Number of nodes in the mesh */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        long size () const { return static_cast<long>(num_nodes()) * num_nodes(); }

        /** Index of a node */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        long index (int i, int j) const { return static_cast<long>(j) * num_nodes() + i; }

        /** Linear weights: the position lies between the nodes i, i + 1 and j, j + 1
         *
         * @param[in] x,y position in m, inside of the pipe
         * @param[out] i,j node below the position
         * @param[out] wx,wy weights of the nodes i + 1 and j + 1
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void weights (
            amrex::Real x, amrex::Real y, int & i, int & j, amrex::Real & wx, amrex::Real & wy
        ) const
        {
            amrex::Real const u = (x - m_x_lo) * m_inv_hx;
            amrex::Real const v = (y - m_y_lo) * m_inv_hy;
            i = amrex::Clamp(static_cast<int>(u), 0, m_num_cells - 1);
            j = amrex::Clamp(static_cast<int>(v), 0, m_num_cells - 1);
            wx = u - static_cast<amrex::Real>(i);
            wy = v - static_cast<amrex::Real>(j);
        }

        /** Electric field at a position: linear interpolation of the field at the nodes
         *
         * The field at the nodes is from central differences, or from differences of the same
         * order on the sides of the mesh.
         *
         * @param[in] phi potential at the nodes in V
         * @param[in] x,y position in m, inside of the pipe
         * @param[out] ex,ey electric field in V/m
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void electric_field (
            amrex::Real const * AMREX_RESTRICT phi,
            amrex::Real x, amrex::Real y, amrex::Real & ex, amrex::Real & ey
        ) const
        {
            using namespace amrex::literals;

            // difference of the potential, in the direction with the distance of the nodes
            auto const difference = [this](amrex::Real const * node, int k, long distance) {
                if (k == 0) {
                    return 1.5_rt * node[0] - 2.0_rt * node[distance] + 0.5_rt * node[2 * distance];
                }
                if (k == m_num_cells) {
                    return 2.0_rt * node[-distance] - 1.5_rt * node[0]
                        - 0.5_rt * node[-2 * distance];
                }
                return 0.5_rt * (node[-distance] - node[distance]);
            };

            int i = 0, j = 0;
            amrex::Real wx = 0, wy = 0;
            weights(x, y, i, j, wx, wy);

            ex = 0;
            ey = 0;
            for (int dj = 0; dj <= 1; ++dj) {
                for (int di = 0; di <= 1; ++di) {
                    amrex::Real const * const node = &phi[index(i + di, j + dj)];
                    amrex::Real const w =
                        (di == 0 ? 1.0_rt - wx : wx) * (dj == 0 ? 1.0_rt - wy : wy);
                    ex += w * difference(node, i + di, 1);
                    ey += w * difference(node, j + dj, num_nodes());
                }
            }
            ex *= m_inv_hx;
            ey *= m_inv_hy;
        }
    };

    /** Direct solver for the 2D Poisson equation in a beam pipe with conducting walls
     *
     * The mesh covers a rectangle with the potential zero on all sides. There, the sine
     * transforms in x and y diagonalize the finite differences of second order. The meshes are
     * small, and the transforms are products with matrices, which need no library for FFTs.
     *
     * A rectangular pipe is this rectangle. An elliptical pipe lies inside of it. Charges at points
     * on the wall make the potential zero at these points (capacity matrix method). The potential
     * at the nodes next to the wall, on both sides, is then extrapolated from the inside of the
     * pipe: its differences are the electric field up to the wall.
     *
     * The pipe is symmetric in x and y. Charges are split into parts that are even or odd in x, and
     * even or odd in y. Each part needs only the nodes in the quadrant x, y >= 0, and the solution
     * for it is independent of the other three parts.
     */
    class PipePoisson
    {
    public:
        /** Direct solver for a beam pipe
         *
         * @param pipe cross section of the beam pipe
         * @param num_cells number of cells in x, and in y: an even number
         */
        PipePoisson (spacecharge::BeamPipe const & pipe, int num_cells);

        /** Is this the solver for a beam pipe and a number of cells? */
        [[nodiscard]] bool
        is_for (spacecharge::BeamPipe const & pipe, int num_cells) const;

        /** The mesh of the solver */
        [[nodiscard]] PipeMesh const & mesh () const { return m_mesh; }

        /** Copies of the matrices and temporary memory for the solution on the device */
        class Workspace
        {
        public:
            /** Prepare solutions
             *
             * @param solver matrices of the solver
             * @param num_rhs number of charge densities to solve for at once
             */
            Workspace (PipePoisson const & solver, int num_rhs);

            /** Calculate the potentials for several charge densities
             *
             * Behind the wall of an elliptical pipe, the potential is only defined for the nodes
             * that are needed for the electric field in the pipe.
             *
             * @param[in] charge charge at the nodes in C/m for each density
             * @param[out] phi potential at the nodes in V for each density
             */
            void solve (amrex::Real const * charge, amrex::Real * phi);

        private:
            PipeMesh m_mesh;
            int m_num_rhs;
            int m_num_wall;
            amrex::Gpu::DeviceVector<amrex::Real> m_sine;
            amrex::Gpu::DeviceVector<amrex::Real> m_sine_transposed;
            amrex::Gpu::DeviceVector<amrex::Real> m_inverse;
            amrex::Gpu::DeviceVector<amrex::Real> m_wall_charge;
            amrex::Gpu::DeviceVector<int> m_wall_node;
            amrex::Gpu::DeviceVector<amrex::Real> m_wall_weight;
            amrex::Gpu::DeviceVector<amrex::Real> m_wall_solution;
            amrex::Gpu::DeviceVector<int> m_outer_node;
            amrex::Gpu::DeviceVector<int> m_outer_source;
            amrex::Gpu::DeviceVector<amrex::Real> m_outer_weight;
            amrex::Gpu::DeviceVector<amrex::Real> m_outer_phi;
            amrex::Gpu::DeviceVector<amrex::Real> m_part;
            amrex::Gpu::DeviceVector<amrex::Real> m_tmp;
        };

    private:
        /** Number of nodes in the quadrant in x, and in y, without the sides of the mesh */
        [[nodiscard]] int num_quadrant () const { return m_mesh.m_num_cells / 2; }

        /** Set up the points on the wall of an elliptical pipe and their charges */
        void init_wall ();

        /** Set up the extrapolation of the potential to the nodes next to the wall */
        void init_outer_nodes ();

        static constexpr int num_outer_points = 2; //! positions with a potential to extrapolate
        static constexpr int num_outer_sources = 9 * num_outer_points; //! nodes to extrapolate

        spacecharge::BeamPipe m_pipe; //! cross section of the beam pipe
        PipeMesh m_mesh; //! mesh

        // All matrices are on the host, so that this object can exist longer than AMReX.

        //! sine transforms of the even and of the odd part: part, node, and mode
        std::vector<double> m_sine;
        //! inverse eigenvalues in V/(C/m): part in y, part in x, mode in y, and mode in x
        std::vector<double> m_inverse;

        int m_num_wall = 0; //! number of points on the wall in the quadrant
        //! charges at the points on the wall: part in y, part in x, point, and node of unit charge
        std::vector<double> m_wall_charge;
        std::vector<int> m_wall_node; //! the four nodes next to each point on the wall
        std::vector<double> m_wall_weight; //! weights of these nodes

        std::vector<int> m_outer_node; //! nodes next to the wall, on both sides
        std::vector<int> m_outer_source; //! nodes from which the potential there is extrapolated
        std::vector<double> m_outer_weight; //! weights of these nodes
    };

} // namespace impactx::particles::electroncloud

#endif // IMPACTX_PARTICLES_ELECTRONCLOUD_PIPE_POISSON_H
