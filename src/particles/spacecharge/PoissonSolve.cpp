/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "PoissonSolve.H"

#include "initialization/Algorithms.H"
#include "particles/ChargeDeposition.H"
#include "particles/spacecharge/BeamPipe.H"
#include "particles/spacecharge/GatherAndPush.H"

#include <ablastr/constant.H>
#include <ablastr/fields/MLMGOptions.H>
#include <ablastr/fields/PoissonSolver.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>       // for ParticleReal

#include <cmath>


namespace impactx::particles::spacecharge
{
namespace detail
{
    /** Set the distance to the charge at which the 2D potential of every slice is zero
     *
     * The 2D Green's function is zero at a distance of 1 m. A different distance adds a constant to
     * the potential of a slice, proportional to its line density. This has no influence on the
     * transverse force, but on the slope of the potential along the beam.
     *
     * @param[inout] phi potential
     * @param[in] rho charge density
     * @param[in] geom geometry
     * @param[in] distance distance to the charge with zero potential, in m
     */
    void shift_potential_of_slices (
        amrex::MultiFab & phi,
        amrex::MultiFab const & rho,
        amrex::Geometry const & geom,
        amrex::Real distance
    )
    {
        using namespace amrex::literals;
        using ablastr::constant::math::pi;
        using ablastr::constant::SI::epsilon_0;

        // charge per length of each slice: count the nodes that are shared between boxes only once
        amrex::MultiFab unique_rho(rho.boxArray(), rho.DistributionMap(), 1, 0);
        auto const owner_mask = amrex::OwnerMask(rho, amrex::Periodicity::NonPeriodic());
        auto const & unique_rho_arr = unique_rho.arrays();
        auto const & rho_arr = rho.const_arrays();
        auto const & mask_arr = owner_mask->const_arrays();
        amrex::ParallelFor(unique_rho, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            unique_rho_arr[b](i, j, k) = mask_arr[b](i, j, k) ? rho_arr[b](i, j, k) : 0.0_rt;
        });
        amrex::Gpu::streamSynchronize();

        amrex::Gpu::HostVector<amrex::Real> const line_density =
            amrex::sumToLine(unique_rho, 0, 1, geom.Domain(), 2);
        amrex::Gpu::DeviceVector<amrex::Real> line_density_d(line_density.size());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice,
            line_density.begin(), line_density.end(), line_density_d.begin());

        amrex::Real const * const line_density_ptr = line_density_d.data();
        amrex::Real const factor =
            geom.CellSize(0) * geom.CellSize(1) * std::log(distance) / (2.0_rt * pi * epsilon_0);
        int const k_lo = geom.Domain().smallEnd(2);

        auto const & phi_arr = phi.arrays();
        amrex::ParallelFor(phi, amrex::IntVect(AMREX_D_DECL(1, 1, 0)),
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            phi_arr[b](i, j, k) += factor * line_density_ptr[k - k_lo];
        });
        amrex::Gpu::streamSynchronize();
    }
} // namespace detail

    void PoissonSolve (
        ImpactXParticleContainer const & pc,
        std::unordered_map<int, amrex::MultiFab> & rho,
        std::unordered_map<int, amrex::MultiFab> & rho_2d_out,
        std::unordered_map<int, amrex::MultiFab> & phi,
        amrex::Vector<amrex::IntVect> rel_ref_ratio
    )
    {
        BL_PROFILE("impactx::spacecharge::PoissonSolve");

        using namespace amrex::literals;
        using amrex::Math::powi;

        auto space_charge = get_space_charge_algo();

        // set space charge field to zero
        //   loop over refinement levels
        int const finest_level = phi.size() - 1u;
        for (int lev = 0; lev <= finest_level; ++lev) {
            amrex::MultiFab &phi_at_level = phi.at(lev);
            // reset the values in phi to zero
            phi_at_level.setVal(0.);
        }

        // prepare parameters of the MLMG Poisson Solver
        //   relativistic beta=v/c of the reference particle
        amrex::ParticleReal const pt_ref = pc.GetRefParticle().pt;
        amrex::ParticleReal const beta_s = std::sqrt(1.0_prt - 1.0_prt/powi<2>(pt_ref));
        // The beam particles and the corresponding box are all given in local coordinates
        // in which z is the direction of motion - this coincides with the direction of the momentum
        // of the reference particle.
        // After every T-to-Z transformation, Z aligns with the tangential vector of our reference
        // particle.
        std::array<amrex::Real, 3> const beta_xyz = {0.0, 0.0, beta_s};

        amrex::ParmParse pp_algo("algo");
        std::string poisson_solver = "multigrid";
        pp_algo.queryAdd("poisson_solver", poisson_solver);
        const bool is_solver_igf_on_lev0 = poisson_solver == "fft";
        if (poisson_solver != "multigrid" && poisson_solver != "fft") {
            throw std::runtime_error("algo.poisson_solver must be multigrid or fft but is: " + poisson_solver);
        }
        if (space_charge == SpaceChargeAlgo::True_2D && poisson_solver != "fft") {
            throw std::runtime_error("algo.poisson_solver must be fft for SpaceChargeAlgo::True_2D");
        }
        if (space_charge == SpaceChargeAlgo::True_2p5D && poisson_solver != "fft") {
            throw std::runtime_error("algo.poisson_solver must be fft for SpaceChargeAlgo::True_2p5D");
        }
        if (space_charge == SpaceChargeAlgo::Sliced2D && poisson_solver != "fft") {
            throw std::runtime_error(
                "algo.poisson_solver must be fft for SpaceChargeAlgo::Sliced2D");
        }
        if (space_charge == SpaceChargeAlgo::Sliced2D && finest_level > 0) {
            throw std::runtime_error("SpaceChargeAlgo::Sliced2D does not support mesh refinement");
        }

        // MLMG options
        ablastr::fields::MLMGOptions mlmg_options;
        //   Single precision: achievable relative residual is limited by float32
        //   round-off (machine epsilon ~1.2e-7).
#ifdef AMREX_USE_FLOAT
        mlmg_options.relative_tolerance = 1.e-4_rt; // relative (single precision)
#else
        mlmg_options.relative_tolerance = 1.e-7_rt; // relative (double precision)
#endif
        mlmg_options.absolute_tolerance = 0.0;   // ignored
        mlmg_options.max_iters = 100;
        mlmg_options.verbosity = 1;

        pp_algo.queryAddWithParser("mlmg_relative_tolerance", mlmg_options.relative_tolerance);
        pp_algo.queryAddWithParser("mlmg_absolute_tolerance", mlmg_options.absolute_tolerance);
        pp_algo.queryAddWithParser("mlmg_max_iters", mlmg_options.max_iters);
        pp_algo.queryAddWithParser("mlmg_verbosity", mlmg_options.verbosity);

        // flatten rho to 2D; store it in the output so it can be accessed after
        // the solve (e.g. via sim.rho), like the solved potential phi
        if (space_charge == SpaceChargeAlgo::True_2D || space_charge == SpaceChargeAlgo::True_2p5D) {
            auto geom_3d = pc.GetParGDB()->Geom();
            amrex::Box domain_3d = geom_3d[0].Domain();  // whole simulation index space (level 0)
            rho_2d_out = project_charge_to_2D(rho, domain_3d);
        }

        // create a vector to our fields, sorted by level
        amrex::Vector<amrex::MultiFab*> sorted_rho;
        amrex::Vector<amrex::MultiFab*> sorted_phi;

        amrex::Vector<amrex::MultiFab> phi_2d(finest_level+1);

        // Sliced2D: solve on the charge density and potential, but with shifted indices in t.
        //   ABLASTR keeps its FFT solver for the next solve in the same index space. A solver for
        //   2D slices must not be used for a 3D solve on the same mesh, e.g., in another
        //   simulation of the same process, and vice versa.
        amrex::MultiFab rho_slices, phi_slices;
        if (space_charge == SpaceChargeAlgo::Sliced2D) {
            amrex::IntVect const shift(AMREX_D_DECL(0, 0, 1));
            rho_slices = amrex::MultiFab(rho.at(0), amrex::make_alias, 0, 1);
            phi_slices = amrex::MultiFab(phi.at(0), amrex::make_alias, 0, 1);
            rho_slices.shift(shift);
            phi_slices.shift(shift);
        }

        // create phi_2d and sort rho/phi pointers
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (space_charge == SpaceChargeAlgo::True_2D || space_charge == SpaceChargeAlgo::True_2p5D) {
                int nz = pc.GetParGDB()->Geom(lev).Domain().length(2);
                if (nz == 1) {
                    sorted_phi.emplace_back(&phi[lev]);
                } else {
                    // 2D phi
                    auto & r2d = rho_2d_out[lev];
                    auto nGrow = phi[lev].nGrowVect();
                    nGrow[2] = 0;
                    phi_2d[lev].define(r2d.boxArray(), r2d.DistributionMap(), r2d.nComp(), nGrow);
                    sorted_phi.emplace_back(&phi_2d[lev]);
                }

                sorted_rho.emplace_back(&rho_2d_out[lev]);
            }
            else if (space_charge == SpaceChargeAlgo::True_3D) {
                sorted_rho.emplace_back(&rho[lev]);
                sorted_phi.emplace_back(&phi[lev]);
            }
            else if (space_charge == SpaceChargeAlgo::Sliced2D) {
                sorted_rho.emplace_back(&rho_slices);
                sorted_phi.emplace_back(&phi_slices);
            }
        }

        // Sliced2D: one 2D solve for every slice in t
        const bool is_igf_2d =
            (space_charge == SpaceChargeAlgo::True_2D ||
             space_charge == SpaceChargeAlgo::True_2p5D ||
             space_charge == SpaceChargeAlgo::Sliced2D);
        const bool do_single_precision_comms = false;
        const bool eb_enabled = false;
        ablastr::fields::computePhi(
            sorted_rho,
            sorted_phi,
            beta_xyz,
            mlmg_options,
            pc.GetParGDB()->Geom(),
            pc.GetParGDB()->DistributionMap(),
            pc.GetParGDB()->boxArray(),
            ablastr::utils::enums::GridType::Collocated,
            is_solver_igf_on_lev0,
            is_igf_2d,
            eb_enabled,
            do_single_precision_comms,
            rel_ref_ratio
            /*
            post_phi_calculation,
            poisson_boundary_handler
            gett_new(0),
            eb_farray_box_factory
            */
        );

        // walls of a beam pipe: only for the 2D and 2.5D models
        BeamPipe const pipe = get_beam_pipe();
        if (pipe.has_walls()) {
            add_wall_potential(*sorted_phi[0], *sorted_rho[0], pc.GetParGDB()->Geom(0), pipe);
        }

        // We may need to copy phi from phi_2d
        if (space_charge == SpaceChargeAlgo::True_2D || space_charge == SpaceChargeAlgo::True_2p5D) {
            for (int lev=0; lev<=finest_level; lev++) {
                if (&(phi[lev]) != sorted_phi[lev]) {
                    phi[lev].ParallelCopy(*sorted_phi[lev]);
                }
            }
        }

        if (space_charge == SpaceChargeAlgo::Sliced2D && !pipe.has_walls()) {
            auto const kick = get_longitudinal_kick(pc);
            if (kick.apply) {
                detail::shift_potential_of_slices(
                    phi.at(0), rho.at(0), pc.GetParGDB()->Geom(0), kick.scale);
            }
        }

        // fill boundary
        for (int lev=0; lev<=finest_level; lev++)
        {
            amrex::MultiFab & phi_at_level = phi.at(lev);
            phi_at_level.FillBoundary(pc.GetParGDB()->Geom()[lev].periodicity());
        }
    }
}  // impactx::particles::spacecharge
