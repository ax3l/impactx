/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_ELECTRONCLOUD_SECONDARY_EMISSION_H
#define IMPACTX_PARTICLES_ELECTRONCLOUD_SECONDARY_EMISSION_H

#include <AMReX_Algorithm.H>
#include <AMReX_Enum.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_Random.H>

#include <cmath>
#include <optional>


namespace impactx::particles::electroncloud
{
    /** Surface of the wall of a beam pipe */
    AMREX_ENUM(WallMaterial,
        absorbing,        /**< no electrons are emitted */
        copper,           /**< chemically cleaned copper, not baked in vacuum */
        stainless_steel,  /**< etched and passivated stainless steel, not conditioned */
        titanium_nitride  /**< stainless steel with a coating of titanium nitride */
    );

    /** Emission of secondary electrons from a wall that is hit by an electron
     *
     * This is the probabilistic model of
     *   M. A. Furman and M. T. F. Pivi, Phys. Rev. ST Accel. Beams 5, 124404 (2002).
     * The equation numbers in this file are from this paper. An electron with the energy E0 is
     * either scattered back at the surface, or diffuses back out of the material, or penetrates it
     * and creates n = 0, 1, ... true secondary electrons with a total energy of up to E0.
     *
     * All energies are kinetic energies in eV.
     */
    struct SecondaryEmission
    {
        static constexpr int max_true = 10; //! maximum number n of true secondary electrons

        /** Mean number of emitted electrons for one electron that hits the wall */
        struct Yields
        {
            amrex::Real m_backscattered = 0;
            amrex::Real m_rediffused = 0;
            amrex::Real m_true = 0;

            /** Total yield */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            amrex::Real total () const { return m_backscattered + m_rediffused + m_true; }
        };

        bool m_emits = false; //! does the wall emit electrons?

        // backscattered electrons
        amrex::Real m_backscattered_high = 0; //! yield for high energies
        amrex::Real m_backscattered_low = 0; //! yield for the energy zero
        amrex::Real m_backscattered_width = 1; //! W in eV
        amrex::Real m_backscattered_power = 1; //! p
        amrex::Real m_backscattered_sigma = 1; //! width of the energy distribution in eV

        // rediffused electrons
        amrex::Real m_rediffused_high = 0; //! yield for high energies
        amrex::Real m_rediffused_energy = 1; //! E_r in eV
        amrex::Real m_rediffused_power = 1; //! r
        amrex::Real m_rediffused_q = 0; //! power of the energy distribution

        // true secondary electrons
        amrex::Real m_true_peak = 0; //! maximum of the yield
        amrex::Real m_true_energy = 1; //! energy at the maximum in eV
        amrex::Real m_true_s = 2; //! s
        amrex::Real m_true_p[max_true] = {}; //! powers p_n of the energy distributions
        amrex::Real m_true_epsilon[max_true] = {}; //! epsilon_n of the energy distributions in eV

        // dependence on the incident angle
        amrex::Real m_scattered_angle = 0; //! e1 = r1, with e2 = r2 = 2
        amrex::Real m_true_angle_1 = 0; //! t1
        amrex::Real m_true_angle_2 = 1; //! t2
        amrex::Real m_true_angle_3 = 0; //! t3, with t4 = 1

        /** Yield of the true secondary electrons relative to its maximum, Eq. (32)
         *
         * @param x energy relative to the one at the maximum
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real true_shape (amrex::Real x) const
        {
            return m_true_s * x / (m_true_s - amrex::Real(1) + std::pow(x, m_true_s));
        }

        /** Mean number of emitted electrons
         *
         * @param energy energy of the electron that hits the wall in eV
         * @param cos_angle cosine of the angle between its direction and the normal of the wall
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        Yields yields (amrex::Real energy, amrex::Real cos_angle) const
        {
            using namespace amrex::literals;

            Yields result;
            if (!m_emits) { return result; }

            // Eqs. (25), (28), (31), (47) and (48)
            amrex::Real const scattered = 1.0_rt +
                m_scattered_angle * (1.0_rt - cos_angle * cos_angle);
            result.m_backscattered = scattered * (m_backscattered_high +
                (m_backscattered_low - m_backscattered_high) *
                std::exp(-std::pow(energy / m_backscattered_width, m_backscattered_power) /
                         m_backscattered_power));
            result.m_rediffused = scattered * m_rediffused_high *
                (1.0_rt - std::exp(-std::pow(energy / m_rediffused_energy, m_rediffused_power)));
            amrex::Real const peak = m_true_peak *
                (1.0_rt + m_true_angle_1 * (1.0_rt - std::pow(cos_angle, m_true_angle_2)));
            amrex::Real const peak_energy = m_true_energy *
                (1.0_rt + m_true_angle_3 * (1.0_rt - cos_angle));
            result.m_true = peak * true_shape(energy / peak_energy);
            return result;
        }

        /** Random energy of one of the emitted electrons in eV
         *
         * The mean over many events is the spectrum of all emitted electrons, Eqs. (49) - (52),
         * divided by the total yield.
         *
         * @param energy energy of the electron that hits the wall in eV, not zero
         * @param yields mean numbers of emitted electrons for this energy, not zero in total
         * @param engine random number generator
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        random_energy (
            amrex::Real energy,
            Yields const & yields,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals;

            amrex::Real const type = amrex::Random(engine) * yields.total();
            if (type < yields.m_backscattered) {
                return random_backscattered_energy(energy, engine);
            }
            if (type < yields.m_backscattered + yields.m_rediffused) {
                // Eq. (29)
                return energy * std::pow(amrex::Random(engine), 1.0_rt / (1.0_rt + m_rediffused_q));
            }

            // Number of electrons in this event. An event with n electrons is n times as likely
            // for one of the emitted electrons as for one that hits the wall, Eq. (46): the number
            // of the others has a binomial distribution for one electron less.
            amrex::Real const penetrates =
                1.0_rt - yields.m_backscattered - yields.m_rediffused;
            amrex::Real const probability = yields.m_true < penetrates * max_true ?
                yields.m_true / (penetrates * max_true) : 1.0_rt;
            int others = 0;
            for (int i = 1; i < max_true; ++i) {
                if (amrex::Random(engine) < probability) { ++others; }
            }

            // The total energy of the electrons has a gamma distribution up to the energy of the
            // electron that hits the wall. The part of one of them has a beta distribution.
            amrex::Real const p = m_true_p[others];
            amrex::Real const epsilon = m_true_epsilon[others];
            amrex::Real const total = epsilon * random_gamma(
                static_cast<amrex::Real>(others + 1) * p, energy / epsilon, engine);
            if (others == 0) { return total; }
            amrex::Real const own = amrex::RandomGamma(p, 1.0_rt, engine);
            amrex::Real const rest =
                amrex::RandomGamma(static_cast<amrex::Real>(others) * p, 1.0_rt, engine);
            return own > 0.0_rt ? total * own / (own + rest) : 0.0_rt;
        }

        /** Random energy of an electron from a lost beam particle in eV
         *
         * This is the distribution for a single true secondary electron of copper at high energies,
         * with a mean of 3.75 eV.
         *
         * @param engine random number generator
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static amrex::Real
        random_primary_energy (amrex::RandomEngine const & engine)
        {
            return amrex::RandomGamma(amrex::Real(2.5), amrex::Real(1.5), engine);
        }

        /** Random energy of a backscattered electron in eV, Eq. (26)
         *
         * This is the lower half of a normal distribution, without negative energies.
         *
         * @param energy energy of the electron that hits the wall in eV
         * @param engine random number generator
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        random_backscattered_energy (amrex::Real energy, amrex::RandomEngine const & engine) const
        {
            using namespace amrex::literals;

            for (int trial = 0; trial < max_trials; ++trial)
            {
                if (energy > m_backscattered_sigma) {
                    amrex::Real const loss = m_backscattered_sigma *
                        std::abs(amrex::RandomNormal(0.0_rt, 1.0_rt, engine));
                    if (loss < energy) { return energy - loss; }
                } else {
                    amrex::Real const loss = energy * amrex::Random(engine);
                    amrex::Real const u = loss / m_backscattered_sigma;
                    if (amrex::Random(engine) < std::exp(-0.5_rt * u * u)) { return energy - loss; }
                }
            }
            return energy;
        }

        /** Random number with the distribution x^(a-1) e^(-x) for 0 < x < limit
         *
         * @param a power, a > 0
         * @param limit maximum, larger than zero
         * @param engine random number generator
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static amrex::Real
        random_gamma (amrex::Real a, amrex::Real limit, amrex::RandomEngine const & engine)
        {
            using namespace amrex::literals;

            // Every trial succeeds with a probability of more than about 1/4. For a low limit, a
            // trial has the distribution x^(a-c-1), and is accepted with the remaining factor
            // x^c e^(-x), which has its maximum at c.
            amrex::Real const c = amrex::min(limit, a - amrex::min(1.0_rt, 0.5_rt * a));
            amrex::Real x = limit;
            for (int trial = 0; trial < max_trials; ++trial)
            {
                if (limit > a) {
                    x = amrex::RandomGamma(a, 1.0_rt, engine);
                    if (x < limit) { return x; }
                } else {
                    x = limit * std::pow(amrex::Random(engine), 1.0_rt / (a - c));
                    if (x > 0.0_rt &&
                        amrex::Random(engine) < std::exp(c * std::log(x / c) + c - x))
                    {
                        return x;
                    }
                }
            }
            return amrex::min(x, limit);
        }

        static constexpr int max_trials = 100; //! for random numbers from a rejection method
    };

    /** Parameters for the emission from the wall of a beam pipe
     *
     * This throws for an invalid yield.
     *
     * @param material surface of the wall
     * @param peak_yield maximum of the total yield for normal incidence, or no value for the one of
     *                   the material. The yield of the true secondary electrons is scaled for this.
     */
    SecondaryEmission
    get_secondary_emission (WallMaterial material, std::optional<amrex::ParticleReal> peak_yield);

} // namespace impactx::particles::electroncloud

#endif // IMPACTX_PARTICLES_ELECTRONCLOUD_SECONDARY_EMISSION_H
