/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_MATERIAL_PROTONSCATTERING_H
#define IMPACTX_PARTICLES_MATERIAL_PROTONSCATTERING_H

#include "Material.H"

#include <ablastr/constant.H>

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_Random.H>
#include <AMReX_REAL.H>

#include <cmath>


namespace impactx::particles::material
{
    /** A proton on its way through material */
    struct ProtonState
    {
        amrex::ParticleReal ux; //!< horizontal component of the direction
        amrex::ParticleReal uy; //!< vertical component of the direction
        amrex::ParticleReal uz; //!< longitudinal component of the direction
        amrex::ParticleReal kin_energy; //!< kinetic energy in MeV
        amrex::ParticleReal lost_energy = 0; //!< sum of the energy losses in MeV

        /** Lose kinetic energy
         *
         * @param loss energy loss in MeV
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void lose_energy (amrex::ParticleReal loss)
        {
            kin_energy -= loss;
            lost_energy += loss; // more accurate than the difference of kinetic energies
        }

        /** Change the direction by a polar and an azimuthal angle
         *
         * @param w 2 (1 - cos(theta)) of the polar angle theta, theta^2 for small angles
         * @param phi azimuthal angle
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void rotate (amrex::ParticleReal w, amrex::ParticleReal phi)
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const cos_theta = 1_prt - 0.5_prt * w;
            amrex::ParticleReal const sin_theta =
                std::sqrt(amrex::max(w * (1_prt - 0.25_prt * w), 0_prt));
            auto const [sin_phi, cos_phi] = amrex::Math::sincos(phi);

            // two unit vectors that are perpendicular to the direction
            amrex::ParticleReal const n = std::sqrt(ux*ux + uz*uz);
            amrex::ParticleReal const e1x = uz / n;
            amrex::ParticleReal const e1z = -ux / n;
            amrex::ParticleReal const e2x = uy * e1z;
            amrex::ParticleReal const e2z = -uy * e1x;

            ux = cos_theta * ux + sin_theta * (cos_phi * e1x + sin_phi * e2x);
            uy = cos_theta * uy + sin_theta * sin_phi * n;
            uz = cos_theta * uz + sin_theta * (cos_phi * e1z + sin_phi * e2z);
        }
    };

    /** Interactions of protons with a material
     *
     * All processes are sampled for a step along a straight line. The effects of soft
     * collisions are summed up, hard collisions are sampled one by one. Which collisions are
     * hard is found for every step, such that only few of them are expected. This is accurate
     * for foils, in which a particle scatters a few times, and for thick collimators.
     *
     * - Coulomb scattering: Rutherford cross section with the screening angle of Moliere and
     *   the form factor of the nucleus,
     *   G. R. Lynch and O. I. Dahl, Nucl. Instrum. Methods Phys. Res. B 58, 6-10 (1991)
     * - Energy loss: Bethe equation with density effect, delta electrons are sampled one by one,
     *   S. Navas et al. (Particle Data Group), Phys. Rev. D 110, 030001 (2024), Sec. 34
     * - Elastic scattering with nuclei: exponential distribution of the squared momentum
     *   transfer
     * - Inelastic scattering with nuclei: the proton is lost
     *
     * The secondary particles are not tracked.
     */
    struct ProtonScattering
    {
        /** Protons with less kinetic energy are stopped, in MeV */
        static constexpr amrex::ParticleReal min_kin_energy = 1;
        /** Expected number of hard Coulomb collisions per step */
        static constexpr amrex::ParticleReal num_hard_coulomb = 4;
        /** Expected number of delta electrons per step */
        static constexpr amrex::ParticleReal num_delta_electrons = 2;
        /** Maximum energy loss per step, relative to the kinetic energy */
        static constexpr amrex::ParticleReal max_step_energy_loss = amrex::ParticleReal(0.05);
        /** Maximum step in radiation lengths */
        static constexpr amrex::ParticleReal max_step_X0 = amrex::ParticleReal(0.5);
        /** Minimum step next to a surface in radiation lengths */
        static constexpr amrex::ParticleReal min_step_X0 = amrex::ParticleReal(0.02);

        /** Prepare the interactions with a material
         *
         * @param material the properties of the material
         * @param mass_MeV rest energy of the particles in MeV
         */
        ProtonScattering (MaterialProperties const & material, amrex::ParticleReal mass_MeV)
          : m_mat(material), m_mass(mass_MeV)
        {
            using namespace ablastr::constant;
            using amrex::Math::powi;

            // all of this in double precision
            constexpr double N_A = 6.02214076e23; // 1/mol
            constexpr double alpha = SI::alpha_v<double>;
            constexpr double hbar_c = SI::hbar_v<double> * SI::c_v<double>
                / (1.e6 * SI::q_e_v<double>); // MeV m
            constexpr double a_Bohr = 5.29177210544e-11; // m
            constexpr double u_MeV = 931.49410372; // MeV

            if (material.Z == amrex::ParticleReal(0)) { return; } // black absorber

            double const Z = material.Z;
            double const A = material.A;
            double const nuclei_per_kg = N_A / (1.e-3 * A);

            m_mass_nucleus = static_cast<amrex::ParticleReal>(A * u_MeV);

            // Moliere: chi_c^2 (p beta)^2 / thickness, chi_a^2 p^2
            m_chi_c2 = static_cast<amrex::ParticleReal>(
                4. * math::pi_v<double> * powi<2>(alpha * hbar_c)
                * nuclei_per_kg * Z * (Z + 1.));
            m_chi_a2 = static_cast<amrex::ParticleReal>(
                1.13 * powi<2>(hbar_c / (0.885 * a_Bohr)) * std::pow(Z, 2./3.));
            m_chi_a2_coulomb = static_cast<amrex::ParticleReal>(3.34 * powi<2>(Z * alpha));

            // Gaussian form factor exp(-q^2 <r^2> / 3) of the nucleus
            double const r_rms = 0.94e-15 * std::cbrt(A); // m
            m_form_factor = static_cast<amrex::ParticleReal>(powi<2>(r_rms / hbar_c) / 3.);

            // Bethe: 0.153 MeV cm^2/g Z/A
            m_xi = static_cast<amrex::ParticleReal>(
                2. * math::pi_v<double> * powi<2>(alpha * hbar_c) / m_mass_e
                * nuclei_per_kg * Z);

            m_nuclei_barn = static_cast<amrex::ParticleReal>(nuclei_per_kg * 1.e-28);

            // slope of the elastic scattering in (GeV/c)^-2
            m_slope = static_cast<amrex::ParticleReal>(
                1.e-6 * (A <= 62. ? 14.5 * std::pow(A, 2./3.) : 60. * std::cbrt(A)));
        }

        /** Limit of a step far away from the surface of the material
         *
         * @param kin_energy kinetic energy in MeV
         * @return thickness in kg/m^2
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal max_step (amrex::ParticleReal kin_energy) const
        {
            return amrex::min(
                max_step_X0 * m_mat.X0,
                max_step_energy_loss * kin_energy / stopping_power(kin_energy)
            );
        }

        /** Step in which multiple scattering displaces a proton by a distance
         *
         * The rms transverse displacement is 13.6 MeV/(p beta) sqrt(step/X0) step/sqrt(3).
         *
         * @param kin_energy kinetic energy in MeV
         * @param distance transverse displacement, times the density, in kg/m^2
         * @return thickness in kg/m^2
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal
        displacement_step (amrex::ParticleReal kin_energy, amrex::ParticleReal distance) const
        {
            using namespace amrex::literals; // for _rt and _prt

            Kinematics const k(kin_energy, m_mass);
            amrex::ParticleReal const s =
                0.1274_prt * k.p_beta * std::sqrt(m_mat.X0) * distance;
            return std::cbrt(s * s);
        }

        /** Limit of a step
         *
         * @param kin_energy kinetic energy in MeV
         * @param depth distance to the surface of the material, times the density, in kg/m^2
         * @return thickness in kg/m^2
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal
        max_step (amrex::ParticleReal kin_energy, amrex::ParticleReal depth) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const step = max_step(kin_energy);
            if (depth >= step) { return step; }
            return amrex::min(step, amrex::max(
                min_step_X0 * m_mat.X0,
                displacement_step(kin_energy, 0.5_prt * depth)
            ));
        }

        /** Mean energy loss per thickness
         *
         * @param kin_energy kinetic energy in MeV
         * @return stopping power in MeV m^2/kg
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal stopping_power (amrex::ParticleReal kin_energy) const
        {
            Kinematics const k(kin_energy, m_mass);
            return m_xi / k.beta2 * bethe(k, k.max_transfer);
        }

        /** Sample all interactions in a step
         *
         * @param[inout] proton the direction and the kinetic energy
         * @param step thickness in kg/m^2
         * @param engine the random number engine
         * @return false if the proton is lost
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool interact (
            ProtonState & proton,
            amrex::ParticleReal step,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // use the mean energy in the step
            amrex::ParticleReal const mean_loss = step * stopping_power(proton.kin_energy);
            Kinematics const k(
                amrex::max(proton.kin_energy - 0.5_prt * mean_loss, 0.5_prt * min_kin_energy),
                m_mass);

            proton.lose_energy(energy_loss(k, step, engine));
            if (!(proton.kin_energy > min_kin_energy)) { return false; }

            coulomb_scattering(proton, k, step, engine);
            if (!nuclear_scattering(proton, k, step, engine)) { return false; }

            // particles that turn around do not come back
            return proton.uz > 0.01_prt;
        }

    private:
        static constexpr double m_mass_e = 0.51099895069; //!< rest energy of electrons in MeV
        static constexpr amrex::ParticleReal m_two_pi =
            2 * ablastr::constant::math::pi_v<amrex::ParticleReal>;

        MaterialProperties m_mat; //!< the material
        amrex::ParticleReal m_mass = 0; //!< rest energy of the protons in MeV
        amrex::ParticleReal m_mass_nucleus = 0; //!< rest energy of the nuclei in MeV
        amrex::ParticleReal m_chi_c2 = 0; //!< chi_c^2 (p beta)^2 / thickness in MeV^2 m^2/kg
        amrex::ParticleReal m_chi_a2 = 0; //!< chi_a^2 p^2 for alpha Z / beta = 0 in MeV^2
        amrex::ParticleReal m_chi_a2_coulomb = 0; //!< correction of chi_a^2, times beta^2
        amrex::ParticleReal m_form_factor = 0; //!< <r^2>/(3 hbar^2) of the nuclei in MeV^-2
        amrex::ParticleReal m_xi = 0; //!< xi beta^2 / thickness in MeV m^2/kg
        amrex::ParticleReal m_nuclei_barn = 0; //!< nuclei per mass, times barn, in m^2/kg
        amrex::ParticleReal m_slope = 0; //!< slope of the elastic scattering in MeV^-2

        /** Kinematics of a proton */
        struct Kinematics
        {
            amrex::ParticleReal kin_energy; //!< kinetic energy in MeV
            amrex::ParticleReal bg2; //!< (beta*gamma)^2
            amrex::ParticleReal beta2; //!< beta^2
            amrex::ParticleReal p2; //!< momentum squared in MeV^2
            amrex::ParticleReal p_beta; //!< momentum times beta in MeV
            amrex::ParticleReal max_transfer; //!< maximum energy of a delta electron in MeV

            /** @param T kinetic energy in MeV
             *  @param mass rest energy in MeV */
            AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
            Kinematics (amrex::ParticleReal T, amrex::ParticleReal mass)
              : kin_energy(T)
            {
                using namespace amrex::literals; // for _rt and _prt

                amrex::ParticleReal const tau = T / mass;
                amrex::ParticleReal const gamma = 1_prt + tau;
                bg2 = tau * (tau + 2_prt);
                beta2 = bg2 / (gamma * gamma);
                p2 = bg2 * mass * mass;
                p_beta = std::sqrt(p2 * beta2);
                constexpr auto m_e = static_cast<amrex::ParticleReal>(m_mass_e);
                amrex::ParticleReal const r = m_e / mass;
                max_transfer = 2_prt * m_e * bg2 / (1_prt + 2_prt * gamma * r + r * r);
            }
        };

        /** Bethe equation, restricted to a maximum energy transfer
         *
         * @param k kinematics of the proton
         * @param T_cut maximum energy transfer in MeV
         * @return mean energy loss, relative to xi
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal bethe (Kinematics const & k, amrex::ParticleReal T_cut) const
        {
            using namespace amrex::literals; // for _rt and _prt

            constexpr auto m_e = static_cast<amrex::ParticleReal>(m_mass_e);
            amrex::ParticleReal const I = m_mat.I * 1.e-6_prt; // MeV
            amrex::ParticleReal const L = std::log(
                (2_prt * m_e * k.bg2 / I) * (T_cut / I));

            // density effect
            amrex::ParticleReal const x = 0.5_prt * std::log10(k.bg2);
            amrex::ParticleReal delta;
            constexpr amrex::ParticleReal two_ln10 = 4.605170185988092_prt;
            if (x < m_mat.dens_x0)
            {
                delta = m_mat.dens_delta0 * std::exp(two_ln10 * (x - m_mat.dens_x0));
            }
            else
            {
                delta = two_ln10 * x - m_mat.dens_C;
                if (x < m_mat.dens_x1)
                {
                    delta += m_mat.dens_a * std::pow(m_mat.dens_x1 - x, m_mat.dens_k);
                }
            }

            // the shell corrections are not included: do not gain energy at low energies
            return amrex::max(
                L - k.beta2 * (1_prt + T_cut / k.max_transfer) - delta,
                0.1_prt
            );
        }

        /** Sample the energy loss by collisions with electrons
         *
         * @param k kinematics of the proton
         * @param step thickness in kg/m^2
         * @param engine the random number engine
         * @return energy loss in MeV
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal energy_loss (
            Kinematics const & k,
            amrex::ParticleReal step,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            amrex::ParticleReal const xi = m_xi * step / k.beta2;

            // soft collisions: electrons are free above 10 I
            amrex::ParticleReal const T_cut = amrex::min(
                amrex::max(1.e-5_prt * m_mat.I, xi / num_delta_electrons),
                k.max_transfer
            );
            amrex::ParticleReal const mean = xi * bethe(k, T_cut);
            amrex::ParticleReal const variance =
                xi * T_cut * (1_prt - 0.5_prt * k.beta2 * T_cut / k.max_transfer);
            // the energy loss is positive with this mean and variance
            amrex::ParticleReal const scale = variance / mean;
            auto loss = static_cast<amrex::ParticleReal>(
                amrex::RandomGamma(static_cast<amrex::Real>(mean / scale),
                                   static_cast<amrex::Real>(scale), engine));

            // hard collisions: dn/dT = xi/T^2 (1 - beta^2 T/T_max)
            amrex::ParticleReal const inv_cut = 1_prt / T_cut;
            amrex::ParticleReal const range = inv_cut - 1_prt / k.max_transfer;
            if (range > 0_prt)
            {
                unsigned int const n = amrex::RandomPoisson(
                    static_cast<amrex::Real>(xi * range), engine);
                for (unsigned int i = 0; i < n; ++i)
                {
                    amrex::ParticleReal const T =
                        1_prt / (inv_cut - range * uniform(engine));
                    if (uniform(engine) > k.beta2 * T / k.max_transfer) { loss += T; }
                }
            }
            return loss;
        }

        /** Sample the scattering angle by Coulomb collisions with nuclei and electrons
         *
         * @param[inout] proton the direction changes
         * @param k kinematics of the proton
         * @param step thickness in kg/m^2
         * @param engine the random number engine
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void coulomb_scattering (
            ProtonState & proton,
            Kinematics const & k,
            amrex::ParticleReal step,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // dn/dw = chi_c^2 / (w + chi_a^2)^2 with w = 2 (1 - cos(theta))
            amrex::ParticleReal const chi_c2 = m_chi_c2 * step / (k.p_beta * k.p_beta);
            amrex::ParticleReal const chi_a2 =
                m_chi_a2 * (1_prt + m_chi_a2_coulomb / k.beta2) / k.p2;

            // soft collisions: a Gaussian with their mean squared angle
            amrex::ParticleReal const c = amrex::max(chi_c2 / num_hard_coulomb, chi_a2);
            amrex::ParticleReal const w_cut = c - chi_a2;
            if (w_cut > 0_prt)
            {
                amrex::ParticleReal const w_mean =
                    chi_c2 * (std::log(c / chi_a2) - w_cut / c);
                amrex::ParticleReal const w =
                    -w_mean * std::log(1_prt - uniform(engine));
                proton.rotate(amrex::min(w, 4_prt), m_two_pi * uniform(engine));
            }

            // hard collisions
            amrex::ParticleReal const inv_c = 1_prt / c;
            amrex::ParticleReal const range = inv_c - 1_prt / (4_prt + chi_a2);
            if (range > 0_prt)
            {
                unsigned int const n = amrex::RandomPoisson(
                    static_cast<amrex::Real>(chi_c2 * range), engine);
                for (unsigned int i = 0; i < n; ++i)
                {
                    amrex::ParticleReal const w = amrex::max(
                        1_prt / (inv_c - range * uniform(engine)) - chi_a2, 0_prt);
                    // form factor of the nucleus
                    amrex::ParticleReal const q2 = w * k.p2;
                    if (uniform(engine) < std::exp(-m_form_factor * q2))
                    {
                        proton.rotate(w, m_two_pi * uniform(engine));
                    }
                }
            }
        }

        /** Sample the nuclear interactions
         *
         * @param[inout] proton the direction and the kinetic energy
         * @param k kinematics of the proton
         * @param step thickness in kg/m^2
         * @param engine the random number engine
         * @return false if the proton is lost
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool nuclear_scattering (
            ProtonState & proton,
            Kinematics const & k,
            amrex::ParticleReal step,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            // interpolate the cross sections
            int lo = 0;
            int hi = num_cross_section_energies - 1;
            while (hi - lo > 1)
            {
                int const mid = (lo + hi) / 2;
                if (m_mat.energy[mid] <= k.kin_energy) { lo = mid; }
                else { hi = mid; }
            }
            amrex::ParticleReal const f = amrex::Clamp(
                (k.kin_energy - m_mat.energy[lo]) / (m_mat.energy[hi] - m_mat.energy[lo]),
                0_prt, 1_prt);
            amrex::ParticleReal const elastic =
                (1_prt - f) * m_mat.sigma_elastic[lo] + f * m_mat.sigma_elastic[hi];
            amrex::ParticleReal const inelastic =
                (1_prt - f) * m_mat.sigma_inelastic[lo] + f * m_mat.sigma_inelastic[hi];

            // both are independent of each other: more than one elastic interaction in a step
            // is unlikely
            amrex::ParticleReal const nuclei = step * m_nuclei_barn;
            if (uniform(engine) < -std::expm1(-nuclei * inelastic)) { return false; }
            if (uniform(engine) >= -std::expm1(-nuclei * elastic)) { return true; }

            // elastic: dn/dt = exp(-slope t) for the squared momentum transfer t
            amrex::ParticleReal const M = m_mass_nucleus;
            amrex::ParticleReal const energy = k.kin_energy + m_mass;
            amrex::ParticleReal const s = m_mass * m_mass + M * M + 2_prt * energy * M;
            amrex::ParticleReal const t_max = 4_prt * k.p2 * M * M / s;
            amrex::ParticleReal const t = amrex::min(
                -std::log1p(uniform(engine) * std::expm1(-m_slope * t_max)) / m_slope,
                t_max);

            // the nucleus takes over energy and momentum
            amrex::ParticleReal const recoil = t / (2_prt * M);
            amrex::ParticleReal const p = std::sqrt(k.p2);
            Kinematics const kf(amrex::max(k.kin_energy - recoil, 0_prt), m_mass);
            amrex::ParticleReal const pf = std::sqrt(kf.p2);
            if (!(pf > 0_prt)) { return false; }

            proton.lose_energy(recoil);
            amrex::ParticleReal const dp = recoil * (energy + kf.kin_energy + m_mass) / (p + pf);
            amrex::ParticleReal const w = (t + recoil * recoil - dp * dp) / (p * pf);
            proton.rotate(amrex::Clamp(w, 0_prt, 4_prt), m_two_pi * uniform(engine));

            return proton.kin_energy > min_kin_energy;
        }

        /** A random number between 0 (included) and 1 (excluded) */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        static amrex::ParticleReal uniform (amrex::RandomEngine const & engine)
        {
            return static_cast<amrex::ParticleReal>(amrex::Random(engine));
        }
    };

} // namespace impactx::particles::material

#endif // IMPACTX_PARTICLES_MATERIAL_PROTONSCATTERING_H
