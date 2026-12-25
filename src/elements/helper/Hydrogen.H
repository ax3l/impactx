/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELEMENTS_HELPER_HYDROGEN_H
#define IMPACTX_ELEMENTS_HELPER_HYDROGEN_H

#include <AMReX_Algorithm.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <vector>


/** Negative hydrogen ions and hydrogen atoms in fields, in their rest frame */
namespace impactx::elements::hydrogen
{
    /** Largest principal quantum number of an excited atom */
    static constexpr int max_level = 4;

    /** Atomic unit of the electric field in V/m */
    static constexpr double atomic_field = 5.14220675112e11;
    /** Atomic unit of time in s */
    static constexpr double atomic_time = 2.4188843265864e-17;
    /** Bohr radius in m */
    static constexpr double bohr_radius = 5.29177210544e-11;
    /** Fine-structure constant */
    static constexpr double alpha = 7.2973525643e-3;

    /** Rate at which a negative hydrogen ion loses its outer electron in an electric field
     *
     * The lifetime is A/E exp(C/E), with the constants from P. B. Keating et al., Phys. Rev. A
     * 52, 4547 (1995).
     *
     * @param field electric field in V/m
     * @return the rate in 1/s
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal detachment_rate (amrex::ParticleReal field)
    {
        using namespace amrex::literals; // for _rt and _prt

        constexpr amrex::ParticleReal inv_a = static_cast<amrex::ParticleReal>(1.0 / 3.073e-6);
        constexpr amrex::ParticleReal c = 4.414e9_prt;

        // negligible
        if (80_prt * field <= c) { return 0_prt; }
        return field * inv_a * std::exp(-c / field);
    }

    /** Rate at which an electric field ionizes a hydrogen atom
     *
     * R. J. Damburg and V. V. Kolosov, J. Phys. B 12, 2637 (1979), for a state in parabolic
     * coordinates with the principal quantum number n = n1 + n2 + m + 1. The energy of the
     * state in the field is from perturbation theory of fourth order.
     *
     * @param n1 parabolic quantum number; larger than n2 for a state with a higher energy
     * @param n2 parabolic quantum number
     * @param m magnetic quantum number, zero or positive
     * @param field electric field in V/m
     * @return the rate in 1/s
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    amrex::ParticleReal
    ionization_rate (int n1, int n2, int m, amrex::ParticleReal field)
    {
        using namespace amrex::literals; // for _rt and _prt

        // atomic units
        amrex::ParticleReal const f =
            amrex::Math::abs(field) * static_cast<amrex::ParticleReal>(1.0 / atomic_field);
        auto const n = static_cast<amrex::ParticleReal>(n1 + n2 + m + 1);
        auto const k = static_cast<amrex::ParticleReal>(n1 - n2);
        auto const q2 = static_cast<amrex::ParticleReal>(n2);
        auto const mm = static_cast<amrex::ParticleReal>(m);
        amrex::ParticleReal const nn = n * n;
        amrex::ParticleReal const kk = k * k;
        amrex::ParticleReal const m2 = mm * mm;

        // energy in the field; the expansion is not used beyond the classical limit, where the
        // electron is not bound
        amrex::ParticleReal const g = amrex::min(f * nn * nn, 0.25_prt);
        amrex::ParticleReal const energy = (-0.5_prt + g * (1.5_prt * k / n + g * (
            -(17_prt * nn - 3_prt * kk - 9_prt * m2 + 19_prt) / (16_prt * nn) + g * (
            3_prt / 32_prt * k * (23_prt * nn - kk + 11_prt * m2 + 39_prt) / (nn * n) - g * (
            5487_prt * nn * nn + 35182_prt * nn - 1134_prt * m2 * kk + 1806_prt * nn * kk
            - 3402_prt * nn * m2 + 147_prt * kk * kk - 549_prt * m2 * m2 + 5754_prt * kk
            - 8622_prt * m2 + 16211_prt) / (1024_prt * nn * nn))))) / nn;

        amrex::ParticleReal const binding = amrex::max(-2_prt * energy, 0.1_prt / nn);
        amrex::ParticleReal const r3 = binding * std::sqrt(binding);
        // negligible
        if (r3 >= 120_prt * f) { return 0_prt; }
        amrex::ParticleReal const r = r3 / f;

        amrex::ParticleReal factor = 1_prt / (nn * n);
        for (int i = 1; i <= n2; ++i) { factor /= static_cast<amrex::ParticleReal>(i); }
        for (int i = 1; i <= n2 + m; ++i) { factor /= static_cast<amrex::ParticleReal>(i); }
        for (int i = 0; i < 2 * n2 + m + 1; ++i) { factor *= 4_prt * r; }
        amrex::ParticleReal const exponent = 2_prt / 3_prt * r + 0.25_prt * nn * n * f * (
            34_prt * q2 * q2 + 34_prt * q2 * mm + 46_prt * q2 + 7_prt * m2 + 23_prt * mm
            + 53_prt / 3_prt);
        return factor * std::exp(-exponent) *
            static_cast<amrex::ParticleReal>(1.0 / atomic_time);
    }

    /** Probability that a pulse with a Gaussian amplitude excites a two-level system
     *
     * Solves the optical Bloch equations for the Rabi frequency a exp(-s^2/4) and the detuning
     * d + b s, for -infinity < s < infinity. Without a detuning, this is
     * sin^2(sqrt(pi) a).
     *
     * The Bloch vector is rotated by steps of the Magnus expansion of fourth order: S. Blanes et
     * al., Physics Reports 470, 151 (2009). Its length does not change.
     *
     * @param a Rabi frequency at the peak
     * @param d detuning at the peak
     * @param b change of the detuning (chirp)
     * @return probability of the upper level, starting in the lower level
     */
    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    amrex::ParticleReal
    excitation (amrex::ParticleReal a, amrex::ParticleReal d, amrex::ParticleReal b)
    {
        using namespace amrex::literals; // for _rt and _prt

        // no effect of the amplitude at the ends and beyond
        constexpr amrex::ParticleReal range = 7;
        constexpr int min_steps = 56;
        constexpr int max_steps = 20000;

        // no excitation far off resonance, where the state follows the field
        if (amrex::Math::abs(d) > amrex::Math::abs(b) * range + 2_prt * a + 20_prt) {
            return 0_prt;
        }

        // rotate by about 1 rad or less per step
        amrex::ParticleReal const detuning =
            amrex::Math::abs(d) + amrex::Math::abs(b) * range;
        amrex::ParticleReal const frequency = std::sqrt(a * a + detuning * detuning);
        amrex::ParticleReal const wanted = 2_prt * range * frequency;
        int const steps = wanted < static_cast<amrex::ParticleReal>(max_steps) ?
            amrex::max(static_cast<int>(wanted) + 1, min_steps) : max_steps;
        amrex::ParticleReal const h = 2_prt * range / static_cast<amrex::ParticleReal>(steps);
        amrex::ParticleReal const gauss = h * 0.288675134594812882_prt; // sqrt(3)/6

        amrex::ParticleReal rx = 0_prt, ry = 0_prt, rz = -1_prt;
        for (int i = 0; i < steps; ++i)
        {
            // two points of the Gauss-Legendre quadrature
            amrex::ParticleReal const s =
                (static_cast<amrex::ParticleReal>(i) + 0.5_prt) * h - range;
            amrex::ParticleReal const s1 = s - gauss;
            amrex::ParticleReal const s2 = s + gauss;
            amrex::ParticleReal const a1 = a * std::exp(-0.25_prt * s1 * s1);
            amrex::ParticleReal const a2 = a * std::exp(-0.25_prt * s2 * s2);
            amrex::ParticleReal const d1 = d + b * s1;
            amrex::ParticleReal const d2 = d + b * s2;

            // rotation vector, with the commutator of the two rotations
            amrex::ParticleReal const wx = 0.5_prt * h * (a1 + a2);
            amrex::ParticleReal const wy = 0.5_prt * h * gauss * (d2 * a1 - d1 * a2);
            amrex::ParticleReal const wz = 0.5_prt * h * (d1 + d2);

            // rotate, with half of the angle: r + 2 v x (v x r + c r)
            amrex::ParticleReal const angle = std::sqrt(wx * wx + wy * wy + wz * wz);
            if (angle == 0_prt) { continue; }
            auto const [sin_half, c] = amrex::Math::sincos(0.5_prt * angle);
            amrex::ParticleReal const f = sin_half / angle;
            amrex::ParticleReal const vx = f * wx;
            amrex::ParticleReal const vy = f * wy;
            amrex::ParticleReal const vz = f * wz;
            amrex::ParticleReal const ux = vy * rz - vz * ry + c * rx;
            amrex::ParticleReal const uy = vz * rx - vx * rz + c * ry;
            amrex::ParticleReal const uz = vx * ry - vy * rx + c * rz;
            rx += 2_prt * (vy * uz - vz * uy);
            ry += 2_prt * (vz * ux - vx * uz);
            rz += 2_prt * (vx * uy - vy * ux);
        }
        return amrex::min(amrex::max(0.5_prt * (1_prt + rz), 0_prt), 1_prt);
    }

    /** The state to which linearly polarized light excites an atom
     *
     * This is a superposition of the states with different orbital quantum numbers, and the
     * magnetic quantum number m = 0 along the polarization.
     */
    struct ExcitedState
    {
        int level = 1; //!< principal quantum number n
        std::vector<double> amplitudes = {1.0}; //!< amplitudes of the states l = 0, ..., n-1
        double wavelength = 0; //!< wavelength of the transition in m
        double dipole = 0; //!< matrix element of the transition in e a0

        /** Rate of the spontaneous decay to all lower levels without a field in 1/s */
        [[nodiscard]] double decay_rate () const;

        /** Probabilities of the parabolic states with n2 = 0, ..., n-1, and m = 0 */
        [[nodiscard]] std::vector<double> parabolic_weights () const;

        /** Electric field at which the Stark effect is as large as the fine structure
         *
         * In much larger fields, the atom is in a mixture of parabolic states.
         *
         * @return the field in V/m
         */
        [[nodiscard]] double mixing_field () const;
    };

    /** Excite an atom to a higher level
     *
     * @param lower the state before
     * @param level principal quantum number of the higher level
     * @return the state after
     */
    ExcitedState excite (ExcitedState const & lower, int level);

    /** Rate of the spontaneous decay of a parabolic state with m = 0 to all lower levels
     *
     * @param level principal quantum number n
     * @param n2 parabolic quantum number, 0, ..., n-1
     * @return the rate in 1/s
     */
    double parabolic_decay_rate (int level, int n2);

} // namespace impactx::elements::hydrogen

#endif // IMPACTX_ELEMENTS_HELPER_HYDROGEN_H
