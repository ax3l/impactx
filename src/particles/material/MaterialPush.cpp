/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "MaterialPush.H"

#include "elements/helper/Kinematics.H"
#include "ProtonScattering.H"

#include <AMReX_Algorithm.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Particle.H>
#include <AMReX_Random.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>


namespace impactx::particles::material
{
namespace
{
    /** Push one particle through a slab that is partly filled with material */
    struct PushParticle
    {
        // particle data
        amrex::ParticleReal * AMREX_RESTRICT m_x;
        amrex::ParticleReal * AMREX_RESTRICT m_y;
        amrex::ParticleReal * AMREX_RESTRICT m_t;
        amrex::ParticleReal * AMREX_RESTRICT m_px;
        amrex::ParticleReal * AMREX_RESTRICT m_py;
        amrex::ParticleReal * AMREX_RESTRICT m_pt;
        uint64_t * AMREX_RESTRICT m_idcpu;

        // the slab
        MaterialRegion m_region;
        elements::mixin::Alignment m_alignment;
        amrex::ParticleReal m_length; //!< length of the slab in m
        amrex::ParticleReal m_density; //!< density in kg/m^3
        bool m_thin; //!< keep the position and time of the particles
        bool m_black; //!< absorb all particles
        ProtonScattering m_scattering;

        // the reference particle
        amrex::ParticleReal m_ibeta; //!< 1/beta
        amrex::ParticleReal m_kin_energy; //!< kinetic energy in MeV
        amrex::ParticleReal m_pc; //!< mass*beta*gamma in MeV

        /** Push a particle
         *
         * @param i index of the particle
         * @param engine the random number engine
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        void operator() (int i, amrex::RandomEngine const & engine) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleIDWrapper<uint64_t> id{m_idcpu[i]};
            if (!id.is_valid()) { return; }

            amrex::ParticleReal & AMREX_RESTRICT x = m_x[i];
            amrex::ParticleReal & AMREX_RESTRICT y = m_y[i];
            amrex::ParticleReal & AMREX_RESTRICT px = m_px[i];
            amrex::ParticleReal & AMREX_RESTRICT py = m_py[i];

            m_alignment.shift_in(x, y);
            m_alignment.rotate_in(px, py);
            if (!push(x, y, m_t[i], px, py, m_pt[i], engine)) { id.make_invalid(); }
            m_alignment.shift_out(x, y);
            m_alignment.rotate_out(px, py);
        }

    private:
        /** Push a particle in the frame of the slab
         *
         * @param[inout] x horizontal position
         * @param[inout] y vertical position
         * @param[inout] t time
         * @param[inout] px horizontal momentum
         * @param[inout] py vertical momentum
         * @param[inout] pt energy
         * @param engine the random number engine
         * @return false if the particle is lost
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool push (
            amrex::ParticleReal & AMREX_RESTRICT x,
            amrex::ParticleReal & AMREX_RESTRICT y,
            amrex::ParticleReal & AMREX_RESTRICT t,
            amrex::ParticleReal & AMREX_RESTRICT px,
            amrex::ParticleReal & AMREX_RESTRICT py,
            amrex::ParticleReal & AMREX_RESTRICT pt,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            bool in_mat = m_region.in_material(x, y);
            if (m_thin && !in_mat) { return true; }
            if (m_black && in_mat) { return false; }

            // direction of the particle
            ProtonState proton{};
            amrex::ParticleReal p = total_momentum(pt); // relative to the reference particle
            proton.ux = px / p;
            proton.uy = py / p;
            amrex::ParticleReal const uz2 =
                1_prt - proton.ux * proton.ux - proton.uy * proton.uy;
            if (!(uz2 > 0_prt)) { return false; }
            proton.uz = std::sqrt(uz2);

            // move the particle along a straight line, d is the path length
            amrex::ParticleReal rest = m_length;
            auto to_surface = [&] ()
            {
                return m_thin ? MaterialRegion::never
                              : m_region.to_surface(x, y, proton.ux, proton.uy, in_mat);
            };
            auto move = [&] (amrex::ParticleReal d)
            {
                amrex::ParticleReal const dz = d * proton.uz;
                rest -= dz;
                if (m_thin) { return; }
                x += d * proton.ux;
                y += d * proton.uy;
                t += dz * elements::kinematic_terms(px, py, pt, m_ibeta).dt_ds;
            };

            // Steps in the material: all interactions are at a random position in the step.
            // A step ends at the surface if the way to it is nearly straight. Otherwise, the
            // step can cross the surface and the random position makes sure that the mean
            // path length in the material does not depend on the step size.
            amrex::ParticleReal const end = 1.e-6_prt * m_length;
            while (rest > end)
            {
                amrex::ParticleReal const to_end = rest / proton.uz;
                amrex::ParticleReal const surface = to_surface();

                if (!in_mat)
                {
                    if (surface >= to_end) { move(to_end); break; }
                    move(surface);
                    in_mat = true;
                    continue;
                }

                if (m_black) { return false; }
                if (surface <= end) { move(surface); in_mat = false; continue; }

                amrex::ParticleReal const depth = m_thin
                    ? MaterialRegion::never
                    : amrex::min(m_region.depth(x, y), 1.e3_prt) * m_density;
                proton.kin_energy = m_kin_energy - m_pc * pt;
                if (!(proton.kin_energy > ProtonScattering::min_kin_energy)) { return false; }
                amrex::ParticleReal step = amrex::min(
                    m_scattering.max_step(proton.kin_energy, depth) / m_density,
                    to_end);
                if (surface < to_end)
                {
                    amrex::ParticleReal const half = 0.5_prt * surface;
                    amrex::ParticleReal const depth_half = m_density
                        * m_region.depth(x + half * proton.ux, y + half * proton.uy);
                    if (surface * m_density < amrex::min(
                        m_scattering.max_step(proton.kin_energy),
                        m_scattering.displacement_step(proton.kin_energy, 0.25_prt * depth_half)))
                    {
                        step = surface;
                    }
                }

                // a first part of the step, up to the interactions
                amrex::ParticleReal const first =
                    step * static_cast<amrex::ParticleReal>(amrex::Random(engine));
                if (surface < first)
                {
                    move(surface);
                    in_mat = false;
                    continue;
                }
                move(first);

                proton.lost_energy = 0_prt;
                bool const alive = m_scattering.interact(proton, step * m_density, engine);
                pt += proton.lost_energy / m_pc;
                p = total_momentum(pt);
                px = p * proton.ux;
                py = p * proton.uy;
                if (!alive) { return false; }

                // second part of the step, up to the next surface
                amrex::ParticleReal second = amrex::min(step - first, rest / proton.uz);
                amrex::ParticleReal const next_surface = to_surface();
                if (next_surface < second)
                {
                    second = next_surface;
                    in_mat = false;
                }
                move(second);
            }
            return true;
        }

        /** Total momentum of a particle, relative to the reference particle
         *
         * @param pt energy of the particle
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal total_momentum (amrex::ParticleReal pt) const
        {
            using namespace amrex::literals; // for _rt and _prt
            return std::sqrt(amrex::max(1_prt - (2_prt * m_ibeta - pt) * pt, 0_prt));
        }
    };

    /** Check that the material model is valid for the particles
     *
     * @param ref the reference particle
     */
    void check_species (RefPart const & ref)
    {
        amrex::ParticleReal const mass = ref.mass_MeV();
        if (std::abs(std::abs(ref.charge_qe()) - amrex::ParticleReal(1)) > 1.e-3 ||
            mass < 930 || mass > 950)
        {
            throw std::runtime_error(
                "Scattering in material is only implemented for protons, not for particles "
                "with a charge of " + std::to_string(ref.charge_qe()) + " qe and a rest "
                "energy of " + std::to_string(mass) + " MeV. "
                "Use the material 'black' to absorb other particles.");
        }
    }
} // namespace

    void MaterialPush (
        ImpactXParticleContainer & pc,
        Material material,
        MaterialRegion const & region,
        elements::mixin::Alignment alignment,
        amrex::ParticleReal length,
        amrex::ParticleReal density,
        bool thin
    )
    {
        BL_PROFILE("impactx::particles::material::MaterialPush");

        RefPart const & ref = pc.GetRefParticle();
        bool const black = material == Material::black;
        if (!black) { check_species(ref); }

        alignment.compute_constants(ref);
        ProtonScattering const scattering(get_properties(material), ref.mass_MeV());

        int const nLevel = pc.finestLevel();
        for (int lev = 0; lev <= nLevel; ++lev)
        {
            using ParIt = ImpactXParticleContainer::iterator;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIt pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                auto & soa_real = soa.GetRealData();

                amrex::ParallelForRNG(pti.numParticles(), PushParticle{
                    soa_real[RealSoA::x].dataPtr(),
                    soa_real[RealSoA::y].dataPtr(),
                    soa_real[RealSoA::t].dataPtr(),
                    soa_real[RealSoA::px].dataPtr(),
                    soa_real[RealSoA::py].dataPtr(),
                    soa_real[RealSoA::pt].dataPtr(),
                    soa.GetIdCPUData().dataPtr(),
                    region,
                    alignment,
                    length,
                    density,
                    thin,
                    black,
                    scattering,
                    1 / ref.beta(),
                    ref.kin_energy_MeV(),
                    ref.mass_MeV() * ref.beta_gamma()
                });
            }
        }

        pc.set_may_have_lost_particles(true);
    }

    double
    WeightInMaterial (
        ImpactXParticleContainer const & pc,
        MaterialRegion const & region,
        elements::mixin::Alignment alignment
    )
    {
        BL_PROFILE("impactx::particles::material::WeightInMaterial");

        alignment.compute_constants(pc.GetRefParticle());

        double weight = 0;
        int const nLevel = pc.finestLevel();
        for (int lev = 0; lev <= nLevel; ++lev)
        {
            using ParIt = ImpactXParticleContainer::const_iterator;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion()) reduction(+:weight)
#endif
            for (ParIt pti(pc, lev); pti.isValid(); ++pti)
            {
                auto const & soa = pti.GetStructOfArrays();
                auto const & soa_real = soa.GetRealData();
                amrex::ParticleReal const * const AMREX_RESTRICT part_x =
                    soa_real[RealSoA::x].dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_y =
                    soa_real[RealSoA::y].dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_w =
                    soa_real[RealSoA::w].dataPtr();
                uint64_t const * const AMREX_RESTRICT part_idcpu =
                    soa.GetIdCPUData().dataPtr();

                weight += amrex::Reduce::Sum<amrex::ParticleReal>(
                    pti.numParticles(),
                    [=] AMREX_GPU_DEVICE (int i) -> amrex::ParticleReal
                    {
                        amrex::ParticleReal x = part_x[i];
                        amrex::ParticleReal y = part_y[i];
                        alignment.shift_in(x, y);
                        bool const hit =
                            amrex::ConstParticleIDWrapper{part_idcpu[i]}.is_valid() &&
                            region.in_material(x, y);
                        return hit ? part_w[i] : amrex::ParticleReal(0);
                    });
            }
        }
        return weight;
    }

} // namespace impactx::particles::material
