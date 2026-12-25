/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Hydrogen.H"

#include <ablastr/constant.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>


namespace impactx::elements::hydrogen
{
namespace
{
    double factorial (int n) { return std::tgamma(n + 1.0); }

    /** Coefficients c_i of the radial wave function r^l exp(-r/n) sum_i c_i r^i
     *
     * @param n principal quantum number
     * @param l orbital quantum number
     */
    std::vector<double> radial_function (int n, int l)
    {
        double const s = 2.0 / n;
        double const norm = std::pow(s, l) *
            std::sqrt(s * s * s * factorial(n - l - 1) * factorial(n + l) / (2.0 * n));
        std::vector<double> c;
        for (int i = 0; i < n - l; ++i) {
            c.push_back(norm * std::pow(-s, i) /
                (factorial(n - l - 1 - i) * factorial(2 * l + 1 + i) * factorial(i)));
        }
        return c;
    }

    /** Matrix element of the radius r between two states */
    double radial_element (int n1, int l1, int n2, int l2)
    {
        std::vector<double> const c1 = radial_function(n1, l1);
        std::vector<double> const c2 = radial_function(n2, l2);
        double const a = 1.0 / n1 + 1.0 / n2;
        double sum = 0.0;
        for (std::size_t i = 0; i < c1.size(); ++i) {
            for (std::size_t j = 0; j < c2.size(); ++j) {
                int const p = l1 + l2 + static_cast<int>(i + j) + 3;
                sum += c1[i] * c2[j] * factorial(p) / std::pow(a, p + 1);
            }
        }
        return sum;
    }

    /** Matrix element of the position z between two states with m = 0 */
    double z_element (int n1, int l1, int n2, int l2)
    {
        if (std::abs(l1 - l2) != 1) { return 0.0; }
        int const l = std::min(l1, l2);
        return radial_element(n1, l1, n2, l2) *
            (l + 1) / std::sqrt((2.0 * l + 1.0) * (2.0 * l + 3.0));
    }

    /** Rate of the spontaneous decay of a state to all lower levels in 1/s */
    double state_decay_rate (int n, int l)
    {
        double rate = 0.0;
        for (int n2 = 1; n2 < n; ++n2) {
            double const energy = 0.5 / (n2 * n2) - 0.5 / (n * n);
            for (int const l2 : {l - 1, l + 1}) {
                if (l2 < 0 || l2 >= n2) { continue; }
                double const r = radial_element(n, l, n2, l2);
                rate += std::pow(energy, 3) * std::max(l, l2) / (2.0 * l + 1.0) * r * r;
            }
        }
        return 4.0 / 3.0 * std::pow(alpha, 3) * rate / atomic_time;
    }

    /** Amplitudes of the states l = 0, ..., n-1 of a parabolic state with m = 0
     *
     * It is an eigenvector of the position z in the level, with the eigenvalue 3/2 n (n1 - n2).
     */
    std::vector<double> parabolic_state (int n, int n2)
    {
        double const z = 1.5 * n * (n - 1 - 2 * n2);
        std::vector<double> v = {1.0};
        double sum = 1.0;
        for (int l = 0; l < n - 1; ++l) {
            double next = z * v[l];
            if (l > 0) { next -= z_element(n, l, n, l - 1) * v[l - 1]; }
            next /= z_element(n, l, n, l + 1);
            v.push_back(next);
            sum += next * next;
        }
        for (double & a : v) { a /= std::sqrt(sum); }
        return v;
    }
} // namespace

    double
    ExcitedState::decay_rate () const
    {
        double rate = 0.0;
        for (int l = 0; l < level; ++l) {
            rate += amplitudes[l] * amplitudes[l] * state_decay_rate(level, l);
        }
        return rate;
    }

    std::vector<double>
    ExcitedState::parabolic_weights () const
    {
        std::vector<double> weights;
        for (int n2 = 0; n2 < level; ++n2) {
            std::vector<double> const v = parabolic_state(level, n2);
            double sum = 0.0;
            for (int l = 0; l < level; ++l) { sum += v[l] * amplitudes[l]; }
            weights.push_back(sum * sum);
        }
        return weights;
    }

    double
    ExcitedState::mixing_field () const
    {
        // fine structure alpha^2 (1 - 1/n) / (2 n^3) = linear Stark effect 3 n (n - 1) E
        return alpha * alpha / (6.0 * std::pow(level, 5)) * atomic_field;
    }

    ExcitedState
    excite (ExcitedState const & lower, int level)
    {
        using namespace ablastr::constant;

        if (level <= lower.level || level > max_level) {
            throw std::invalid_argument(
                "Hydrogen atoms can be excited from level " + std::to_string(lower.level) +
                " to a higher level up to " + std::to_string(max_level) + ", not to level " +
                std::to_string(level) + "!");
        }

        ExcitedState upper;
        upper.level = level;
        upper.amplitudes.assign(level, 0.0);
        double sum = 0.0;
        for (int l = 0; l < level; ++l) {
            for (int k = 0; k < lower.level; ++k) {
                upper.amplitudes[l] += z_element(lower.level, k, level, l) * lower.amplitudes[k];
            }
            sum += upper.amplitudes[l] * upper.amplitudes[l];
        }
        upper.dipole = std::sqrt(sum);
        for (double & a : upper.amplitudes) { a /= upper.dipole; }

        // with the reduced mass of the electron
        double const energy = 0.5 / (lower.level * lower.level) - 0.5 / (level * level);
        upper.wavelength = 2.0 * math::pi * bohr_radius / (alpha * energy) *
            (1.0 + SI::m_e_v<double> / SI::m_p_v<double>);
        return upper;
    }

    double
    parabolic_decay_rate (int level, int n2)
    {
        ExcitedState state;
        state.level = level;
        state.amplitudes = parabolic_state(level, n2);
        return state.decay_rate();
    }

} // namespace impactx::elements::hydrogen
