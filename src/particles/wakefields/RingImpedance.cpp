/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "RingImpedance.H"

#include "InterpolateLinear1D.H"

#include <ablastr/constant.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>


namespace impactx::particles::wakefields
{
namespace
{
    using Complex = std::complex<double>;

    /** Grid points per harmonic: the shortest wavelength is resolved with this many points */
    constexpr int points_per_harmonic = 8;

    /** Copy an array on the host to the device */
    amrex::Gpu::DeviceVector<amrex::Real>
    to_device (std::vector<double> const & host)
    {
        amrex::Gpu::HostVector<amrex::Real> buffer(host.size());
        std::transform(host.begin(), host.end(), buffer.begin(),
                       [](double v) { return static_cast<amrex::Real>(v); });
        amrex::Gpu::DeviceVector<amrex::Real> device(host.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, buffer.begin(), buffer.end(), device.begin());
        return device;
    }

    /** Copy an array on the device to the host and sum it over all MPI ranks */
    std::vector<double>
    sum_to_host (amrex::Gpu::DeviceVector<amrex::Real> const & device)
    {
        amrex::Gpu::HostVector<amrex::Real> buffer(device.size());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(), buffer.begin());
        std::vector<double> host(buffer.begin(), buffer.end());
        amrex::ParallelDescriptor::ReduceRealSum(host.data(), static_cast<int>(host.size()));
        return host;
    }

    /** Discrete Fourier sums between the grid and the harmonics of the revolution frequency
     *
     * A few hundred harmonics resolve the beam. The direct sums over them take less time than the
     * push of the particles.
     */
    struct Harmonics
    {
        explicit Harmonics (int num_harmonics)
        : m_num_points(points_per_harmonic * num_harmonics),
          m_phase_factors(m_num_points)
        {
            constexpr double pi = ablastr::constant::math::pi_v<double>;

            for (int j = 0; j < m_num_points; ++j) {
                m_phase_factors[j] = std::polar(1.0, 2.0 * pi * j / m_num_points);
            }
        }

        /** exp(i n theta_j) at the grid point j */
        [[nodiscard]] Complex phase_factor (int n, int j) const
        {
            auto const k = (static_cast<long>(n) * j) % m_num_points;
            return m_phase_factors[k < 0 ? k + m_num_points : k];
        }

        /** Correction of a harmonic for the linear weights in deposition and gather
         *
         * Each of the two multiplies the harmonic n with sinc(pi n / num_points)^2.
         */
        [[nodiscard]] double weight_correction (int n) const
        {
            using amrex::Math::powi;

            if (n == 0) { return 1.0; }
            double const arg = ablastr::constant::math::pi_v<double> * n / m_num_points;
            return powi<4>(arg / std::sin(arg));
        }

        int m_num_points; //! number of grid points in a revolution period
        std::vector<Complex> m_phase_factors; //! exp(i theta_j)
    };

    /** The coordinate t = c times the time in units of the revolution period */
    double
    inverse_period (RefPart const & ref, amrex::ParticleReal circumference)
    {
        return static_cast<double>(ref.beta()) / circumference;
    }

    /** Revolution frequency in Hz */
    double
    revolution_frequency (RefPart const & ref, amrex::ParticleReal circumference)
    {
        return inverse_period(ref, circumference) * ablastr::constant::SI::c_v<double>;
    }

    /** Deposit the particles in time on a grid over one revolution period
     *
     * @param pc particle container
     * @param inv_period inverse of the revolution period, for the coordinate t
     * @param num_points number of grid points
     * @return number of real particles at the grid points, summed over all MPI ranks
     */
    std::vector<double>
    deposit_number (ImpactXParticleContainer & pc, amrex::Real inv_period, int num_points)
    {
        using namespace amrex::literals;

        amrex::Gpu::DeviceVector<amrex::Real> d_number(num_points, 0.0_rt);
        amrex::Real * const number_ptr = d_number.data();
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                amrex::ParticleReal const * const AMREX_RESTRICT part_t =
                    soa.GetRealData(RealSoA::t).dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_w =
                    soa.GetRealData(RealSoA::w).dataPtr();

                // amrex::For: different particles add to the same grid points
                amrex::For(pti.numParticles(), [=] AMREX_GPU_DEVICE (long i)
                {
                    int k = 0;
                    int k_next = 0;
                    amrex::Real w = 0.0_rt;
                    PeriodicLinearWeights1D(part_t[i] * inv_period, num_points, k, k_next, w);

                    amrex::Real const number = part_w[i];
                    amrex::HostDevice::Atomic::Add(&number_ptr[k], (1.0_rt - w) * number);
                    amrex::HostDevice::Atomic::Add(&number_ptr[k_next], w * number);
                });
            }
        }
        return sum_to_host(d_number);
    }

    /** Correct periodic values on the grid for the linear weights in deposition and gather
     *
     * This is the correction of @see Harmonics::weight_correction for all harmonics, as a series
     * in the second difference d of the values: 1 - d / 6 + 7 d^2 / 240.
     */
    std::vector<double>
    compensate_weights (std::vector<double> const & values)
    {
        std::size_t const n = values.size();
        auto const second_difference = [n](std::vector<double> const & v) {
            std::vector<double> d(n);
            for (std::size_t j = 0; j < n; ++j) {
                d[j] = (v[(j + 1) % n] - v[j]) - (v[j] - v[(j + n - 1) % n]);
            }
            return d;
        };
        std::vector<double> const d2 = second_difference(values);
        std::vector<double> const d4 = second_difference(d2);

        std::vector<double> result(n);
        for (std::size_t j = 0; j < n; ++j) {
            result[j] = values[j] - d2[j] / 6.0 + 7.0 / 240.0 * d4[j];
        }
        return result;
    }

    /** Change the energy of the particles
     *
     * @param[in,out] pc particle container
     * @param[in] inv_period inverse of the revolution period, for the coordinate t
     * @param[in] voltage voltage in V at the points of a grid over one revolution period
     */
    void
    apply_voltage (
        ImpactXParticleContainer & pc,
        amrex::Real inv_period,
        std::vector<double> const & voltage
    )
    {
        RefPart const & ref = pc.GetRefParticle();
        double const mc2_eV = 1.0e6 * static_cast<double>(ref.mass_MeV());
        double const pt_per_volt = -static_cast<double>(ref.charge_qe()) /
            (mc2_eV * static_cast<double>(ref.beta_gamma()));
        std::vector<double> dpt(voltage.size());
        std::transform(voltage.begin(), voltage.end(), dpt.begin(),
                       [pt_per_volt](double v) { return v * pt_per_volt; });

        int const num_points = static_cast<int>(dpt.size());
        auto const d_dpt = to_device(dpt);
        amrex::Real const * const dpt_ptr = d_dpt.data();
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                amrex::ParticleReal const * const AMREX_RESTRICT part_t =
                    soa.GetRealData(RealSoA::t).dataPtr();
                amrex::ParticleReal * const AMREX_RESTRICT part_pt =
                    soa.GetRealData(RealSoA::pt).dataPtr();

                amrex::ParallelFor(pti.numParticles(), [=] AMREX_GPU_DEVICE (long i)
                {
                    part_pt[i] += static_cast<amrex::ParticleReal>(
                        InterpolatePeriodicLinear1D(part_t[i] * inv_period, dpt_ptr, num_points));
                });
            }
        }
        // the voltage must exist until the kernels on the device are done
        amrex::Gpu::streamSynchronize();
    }
} // namespace

    ImpedanceTable::ImpedanceTable (
        std::vector<amrex::ParticleReal> frequency,
        std::vector<amrex::ParticleReal> real,
        std::vector<amrex::ParticleReal> imag
    )
    : m_frequency(std::move(frequency)), m_real(std::move(real)), m_imag(std::move(imag))
    {
        if (m_frequency.size() != m_real.size() || m_frequency.size() != m_imag.size()) {
            throw std::invalid_argument(
                "Impedance: frequency, real, and imag must have the same length!");
        }
        if (!m_frequency.empty() && !(m_frequency.front() >= amrex::ParticleReal(0))) {
            throw std::invalid_argument("Impedance: frequencies must not be negative!");
        }
        for (std::size_t i = 1; i < m_frequency.size(); ++i) {
            if (!(m_frequency[i] > m_frequency[i - 1])) {
                throw std::invalid_argument("Impedance: frequencies must increase!");
            }
        }
    }

    Complex
    ImpedanceTable::operator() (double frequency) const
    {
        // rounding: the last frequency can be meant as a harmonic of the revolution frequency
        constexpr double tolerance = 1.0e-6;
        if (m_frequency.empty() || frequency > (1.0 + tolerance) * m_frequency.back()) {
            return {0.0, 0.0};
        }

        // first frequency of the table that is not below the frequency
        auto const upper = std::lower_bound(m_frequency.begin(), m_frequency.end(), frequency,
            [](amrex::ParticleReal f, double value) { return static_cast<double>(f) < value; });
        auto const i = static_cast<std::size_t>(upper - m_frequency.begin());
        if (i == 0) { return {m_real[0], m_imag[0]}; }
        if (i == m_frequency.size()) { return {m_real.back(), m_imag.back()}; }

        double const f0 = m_frequency[i - 1];
        double const f1 = m_frequency[i];
        double const w = (frequency - f0) / (f1 - f0);
        return {
            (1.0 - w) * m_real[i - 1] + w * m_real[i],
            (1.0 - w) * m_imag[i - 1] + w * m_imag[i]
        };
    }

    void
    LongitudinalImpedancePush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal circumference,
        ImpedanceTable const & impedance,
        amrex::ParticleReal geometry_factor,
        int num_harmonics
    )
    {
        BL_PROFILE("impactx::particles::wakefields::LongitudinalImpedancePush");

        using namespace amrex::literals;
        using amrex::Math::powi;

        if (impedance.m_frequency.empty() && geometry_factor == 0.0_prt) { return; }

        RefPart const & ref = pc.GetRefParticle();
        Harmonics const harmonics(num_harmonics);
        int const num_points = harmonics.m_num_points;
        auto const inv_period = static_cast<amrex::Real>(inverse_period(ref, circumference));

        std::vector<double> const number = deposit_number(pc, inv_period, num_points);

        // Impedance of the harmonics, including the longitudinal space charge, times the current.
        // The current is I(t) = sum_n I_n exp(-i n omega_0 t), with one term per n > 0 and its
        // complex conjugate for -n.
        double const f0 = revolution_frequency(ref, circumference);
        double const beta = ref.beta();
        double const gamma = ref.gamma();
        constexpr double Z0 =
            ablastr::constant::SI::mu0_v<double> * ablastr::constant::SI::c_v<double>;
        double const space_charge = Z0 * geometry_factor / (2.0 * beta * powi<2>(gamma));

        std::vector<Complex> voltage_n(num_harmonics + 1, 0.0);
        for (int n = 1; n <= num_harmonics; ++n)
        {
            Complex number_n = 0.0;
            for (int j = 0; j < num_points; ++j) {
                number_n += number[j] * harmonics.phase_factor(n, j);
            }
            Complex const current_n = static_cast<double>(ref.charge) * f0 * number_n;
            Complex const Z = impedance(n * f0) + Complex(0.0, n * space_charge);
            voltage_n[n] = -Z * current_n * harmonics.weight_correction(n);
        }

        // induced voltage at the grid points
        std::vector<double> voltage(num_points, 0.0);
        for (int j = 0; j < num_points; ++j) {
            for (int n = 1; n <= num_harmonics; ++n) {
                voltage[j] +=
                    2.0 * (voltage_n[n] * std::conj(harmonics.phase_factor(n, j))).real();
            }
        }
        apply_voltage(pc, inv_period, voltage);
    }

    void
    LongitudinalResonatorPush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal circumference,
        Resonator const & resonator,
        int num_harmonics,
        bool steady_state,
        std::optional<std::complex<double>> & voltage
    )
    {
        BL_PROFILE("impactx::particles::wakefields::LongitudinalResonatorPush");

        using amrex::Math::powi;

        RefPart const & ref = pc.GetRefParticle();
        double const f0 = revolution_frequency(ref, circumference);
        double const resonance = resonator.m_resonance;

        // rounding: the resonance can be meant as a harmonic of the revolution frequency
        constexpr double tolerance = 1.0e-6;
        if (resonance > (1.0 + tolerance) * num_harmonics * f0) {
            throw std::runtime_error(
                "LongitudinalResonator: num_harmonics is too small for the resonance, which is the "
                "harmonic " + std::to_string(resonance / f0) + " of the revolution frequency!");
        }

        // Wake function of a unit charge: the real part of 2 alpha R (1 - i alpha / omega)
        // exp(rate t), with half of its value at t = 0.
        constexpr double pi = ablastr::constant::math::pi_v<double>;
        double const omega_r = 2.0 * pi * resonance;
        double const alpha = omega_r / (2.0 * static_cast<double>(resonator.m_quality_factor));
        double const omega = std::sqrt((omega_r - alpha) * (omega_r + alpha));
        Complex const rate(-alpha, -omega);

        // the numbers exp(alpha / f0) and their inverse must be finite
        if (alpha > 500.0 * f0) {
            throw std::runtime_error(
                "LongitudinalResonator: the voltage decays in a small part of a turn. Use "
                "LongitudinalImpedance for a resonator with this quality factor!");
        }

        int const num_points = points_per_harmonic * num_harmonics;
        auto const inv_period = static_cast<amrex::Real>(inverse_period(ref, circumference));
        std::vector<double> const number =
            compensate_weights(deposit_number(pc, inv_period, num_points));

        double const dt = 1.0 / (f0 * num_points);
        Complex const half_step = 0.5 * rate * dt;
        Complex const step = std::exp(rate * dt);
        Complex const half_turn = std::exp(0.5 * rate / f0);
        // change of the amplitude of the voltage in the linear interpolation to the particles
        Complex const interpolation = powi<2>(std::sinh(half_step) / half_step);
        // voltage of one real particle
        Complex const amplitude = Complex(1.0, -alpha / omega) *
            (-2.0 * alpha * resonator.m_shunt_impedance * static_cast<double>(ref.charge));

        // The turn starts half a period before the passage of the reference particle.
        auto const index = [num_points](int j) {
            return (j + num_points + num_points / 2) % num_points;
        };

        // voltage at the start of the turn
        Complex v = 0.0;
        if (voltage) {
            v = *voltage / (half_turn * interpolation);
        } else if (steady_state) {
            for (int j = 0; j < num_points; ++j) {
                v = (v + amplitude * number[index(j)]) * step;
            }
            v /= 1.0 - powi<2>(half_turn);
        }

        std::vector<double> voltage_j(num_points);
        for (int j = 0; j < num_points; ++j)
        {
            double const n = number[index(j)];
            // Integral up to this time: trapezoidal rule and its first correction for the
            // derivative of the integrand at the end (Euler-Maclaurin formula).
            Complex const self = n * (0.5 + half_step / 6.0) -
                (number[index(j + 1)] - number[index(j - 1)]) / 24.0;
            voltage_j[index(j)] = (v + amplitude * self).real();
            v = (v + amplitude * n) * step;
        }
        voltage = v * half_turn * interpolation;

        apply_voltage(pc, inv_period, voltage_j);
    }

    void
    TransverseImpedancePush (
        ImpactXParticleContainer & pc,
        bool is_horizontal,
        amrex::ParticleReal circumference,
        amrex::ParticleReal tune,
        amrex::ParticleReal beta,
        amrex::ParticleReal alpha,
        ImpedanceTable const & impedance,
        int num_harmonics
    )
    {
        BL_PROFILE("impactx::particles::wakefields::TransverseImpedancePush");

        using namespace amrex::literals;
        using amrex::Math::powi;

        if (impedance.m_frequency.empty()) { return; }

        RefPart const & ref = pc.GetRefParticle();
        Harmonics const harmonics(num_harmonics);
        int const num_points = harmonics.m_num_points;
        auto const inv_period = static_cast<amrex::Real>(inverse_period(ref, circumference));

        int const comp_q = is_horizontal ? RealSoA::x : RealSoA::y;
        int const comp_p = is_horizontal ? RealSoA::px : RealSoA::py;

        // The integer part of the tune only shifts the number of a harmonic.
        double const fractional_tune = static_cast<double>(tune) - std::round(tune);
        auto const phase_per_period = static_cast<amrex::Real>(
            2.0 * ablastr::constant::math::pi_v<double> * fractional_tune);

        // Betatron oscillation as a complex number: x + i (beta p + alpha x) is proportional to
        // exp(-2 pi i tune) from turn to turn, and x is its real part. Without the phase advance
        // since t = 0, its line density is periodic with the revolution period.
        amrex::Gpu::DeviceVector<amrex::Real> d_dipole(2 * num_points, 0.0_rt);
        amrex::Real * const re_ptr = d_dipole.data();
        amrex::Real * const im_ptr = re_ptr + num_points;
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                amrex::ParticleReal const * const AMREX_RESTRICT part_q =
                    soa.GetRealData(comp_q).dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_p =
                    soa.GetRealData(comp_p).dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_t =
                    soa.GetRealData(RealSoA::t).dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_w =
                    soa.GetRealData(RealSoA::w).dataPtr();

                // amrex::For: different particles add to the same grid points
                amrex::For(pti.numParticles(), [=] AMREX_GPU_DEVICE (long i)
                {
                    amrex::Real const time = part_t[i] * inv_period;
                    int k = 0;
                    int k_next = 0;
                    amrex::Real w = 0.0_rt;
                    PeriodicLinearWeights1D(time, num_points, k, k_next, w);

                    amrex::Real const a = part_q[i];
                    amrex::Real const b = beta * part_p[i] + alpha * part_q[i];
                    auto const [sin_phase, cos_phase] =
                        amrex::Math::sincos(phase_per_period * time);
                    amrex::Real const re = part_w[i] * (a * cos_phase - b * sin_phase);
                    amrex::Real const im = part_w[i] * (a * sin_phase + b * cos_phase);

                    amrex::HostDevice::Atomic::Add(&re_ptr[k], (1.0_rt - w) * re);
                    amrex::HostDevice::Atomic::Add(&re_ptr[k_next], w * re);
                    amrex::HostDevice::Atomic::Add(&im_ptr[k], (1.0_rt - w) * im);
                    amrex::HostDevice::Atomic::Add(&im_ptr[k_next], w * im);
                });
            }
        }
        std::vector<double> const dipole = sum_to_host(d_dipole);

        // deflecting voltage: i times the impedance times the dipole moment of the current
        double const f0 = revolution_frequency(ref, circumference);
        std::vector<Complex> voltage_n(2 * num_harmonics + 1);
        for (int n = -num_harmonics; n <= num_harmonics; ++n)
        {
            Complex dipole_n = 0.0;
            for (int j = 0; j < num_points; ++j) {
                Complex const dipole_j(dipole[j], dipole[num_points + j]);
                dipole_n += dipole_j * harmonics.phase_factor(n, j);
            }
            Complex const current_n = static_cast<double>(ref.charge) * f0 * dipole_n;

            // the wake is real: Z(-omega) = -conj(Z(omega))
            double const frequency = (n + fractional_tune) * f0;
            Complex Z = impedance(std::abs(frequency));
            if (frequency < 0.0) { Z = -std::conj(Z); }
            if (frequency == 0.0) { Z.real(0.0); }

            voltage_n[n + num_harmonics] =
                Complex(0.0, 1.0) * Z * current_n * harmonics.weight_correction(n);
        }

        // change of the momentum at the grid points, as a complex number like the oscillation
        double const mc2_eV = 1.0e6 * static_cast<double>(ref.mass_MeV());
        double const p_per_volt = static_cast<double>(ref.charge_qe()) /
            (mc2_eV * static_cast<double>(ref.beta()) * static_cast<double>(ref.beta_gamma()));
        std::vector<double> dp(2 * num_points, 0.0);
        for (int j = 0; j < num_points; ++j)
        {
            Complex voltage = 0.0;
            for (int n = -num_harmonics; n <= num_harmonics; ++n) {
                voltage += voltage_n[n + num_harmonics] * std::conj(harmonics.phase_factor(n, j));
            }
            dp[j] = voltage.real() * p_per_volt;
            dp[num_points + j] = voltage.imag() * p_per_volt;
        }

        auto const d_dp = to_device(dp);
        amrex::Real const * const dp_re_ptr = d_dp.data();
        amrex::Real const * const dp_im_ptr = dp_re_ptr + num_points;
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                amrex::ParticleReal const * const AMREX_RESTRICT part_t =
                    soa.GetRealData(RealSoA::t).dataPtr();
                amrex::ParticleReal * const AMREX_RESTRICT part_p =
                    soa.GetRealData(comp_p).dataPtr();

                amrex::ParallelFor(pti.numParticles(), [=] AMREX_GPU_DEVICE (long i)
                {
                    amrex::Real const time = part_t[i] * inv_period;
                    auto const [sin_phase, cos_phase] =
                        amrex::Math::sincos(phase_per_period * time);
                    // real part of the voltage times exp(-i phase)
                    part_p[i] += static_cast<amrex::ParticleReal>(
                        InterpolatePeriodicLinear1D(time, dp_re_ptr, num_points) * cos_phase +
                        InterpolatePeriodicLinear1D(time, dp_im_ptr, num_points) * sin_phase);
                });
            }
        }
        // the voltage must exist until the kernels on the device are done
        amrex::Gpu::streamSynchronize();
    }

    void
    DetuningImpedancePush (
        ImpactXParticleContainer & pc,
        bool is_horizontal,
        amrex::ParticleReal circumference,
        ImpedanceTable const & impedance,
        int num_harmonics
    )
    {
        BL_PROFILE("impactx::particles::wakefields::DetuningImpedancePush");

        if (impedance.m_frequency.empty()) { return; }

        RefPart const & ref = pc.GetRefParticle();
        Harmonics const harmonics(num_harmonics);
        int const num_points = harmonics.m_num_points;
        auto const inv_period = static_cast<amrex::Real>(inverse_period(ref, circumference));

        int const comp_q = is_horizontal ? RealSoA::x : RealSoA::y;
        int const comp_p = is_horizontal ? RealSoA::px : RealSoA::py;

        std::vector<double> const number = deposit_number(pc, inv_period, num_points);

        // Gradient of the deflecting voltage: i times the impedance times the current, with one
        // term per n >= 0 and its complex conjugate for -n.
        double const f0 = revolution_frequency(ref, circumference);
        std::vector<Complex> gradient_n(num_harmonics + 1);
        for (int n = 0; n <= num_harmonics; ++n)
        {
            Complex number_n = 0.0;
            for (int j = 0; j < num_points; ++j) {
                number_n += number[j] * harmonics.phase_factor(n, j);
            }
            Complex const current_n = static_cast<double>(ref.charge) * f0 * number_n;

            // the wake is real: Z(-omega) = -conj(Z(omega)), which is imaginary at zero
            Complex Z = impedance(n * f0);
            if (n == 0) { Z.real(0.0); }

            gradient_n[n] = Complex(0.0, 1.0) * Z * current_n * harmonics.weight_correction(n);
        }

        // focusing strength at the grid points: change of the momentum over the position
        double const mc2_eV = 1.0e6 * static_cast<double>(ref.mass_MeV());
        double const p_per_volt = static_cast<double>(ref.charge_qe()) /
            (mc2_eV * static_cast<double>(ref.beta()) * static_cast<double>(ref.beta_gamma()));
        std::vector<double> strength(num_points, 0.0);
        for (int j = 0; j < num_points; ++j)
        {
            double gradient = gradient_n[0].real();
            for (int n = 1; n <= num_harmonics; ++n) {
                gradient += 2.0 * (gradient_n[n] * std::conj(harmonics.phase_factor(n, j))).real();
            }
            strength[j] = gradient * p_per_volt;
        }

        auto const d_strength = to_device(strength);
        amrex::Real const * const strength_ptr = d_strength.data();
        for (int lev = 0; lev <= pc.finestLevel(); ++lev)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterSoA pti(pc, lev); pti.isValid(); ++pti)
            {
                auto & soa = pti.GetStructOfArrays();
                amrex::ParticleReal const * const AMREX_RESTRICT part_q =
                    soa.GetRealData(comp_q).dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT part_t =
                    soa.GetRealData(RealSoA::t).dataPtr();
                amrex::ParticleReal * const AMREX_RESTRICT part_p =
                    soa.GetRealData(comp_p).dataPtr();

                amrex::ParallelFor(pti.numParticles(), [=] AMREX_GPU_DEVICE (long i)
                {
                    part_p[i] += part_q[i] * static_cast<amrex::ParticleReal>(
                        InterpolatePeriodicLinear1D(
                            part_t[i] * inv_period, strength_ptr, num_points));
                });
            }
        }
        // the voltage must exist until the kernels on the device are done
        amrex::Gpu::streamSynchronize();
    }

} // namespace impactx::particles::wakefields
