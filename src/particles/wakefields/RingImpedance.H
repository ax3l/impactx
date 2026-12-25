/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_PARTICLES_WAKEFIELDS_RING_IMPEDANCE_H
#define IMPACTX_PARTICLES_WAKEFIELDS_RING_IMPEDANCE_H

#include "particles/ImpactXParticleContainer.H"

#include <AMReX_REAL.H>

#include <complex>
#include <optional>
#include <vector>


namespace impactx::particles::wakefields
{
    /** An impedance, tabulated as a function of the frequency
     *
     * Fields are proportional to exp(-i omega t): an inductance L has the impedance -i omega L.
     */
    struct ImpedanceTable
    {
        ImpedanceTable () = default;

        /** An impedance, tabulated as a function of the frequency
         *
         * @param frequency frequencies in Hz, not negative and increasing
         * @param real real part of the impedance
         * @param imag imaginary part of the impedance
         */
        ImpedanceTable (
            std::vector<amrex::ParticleReal> frequency,
            std::vector<amrex::ParticleReal> real,
            std::vector<amrex::ParticleReal> imag
        );

        /** Linear interpolation of the impedance
         *
         * @param frequency frequency in Hz, not negative
         * @return the first value below the first frequency, zero above the last frequency
         */
        [[nodiscard]] std::complex<double> operator() (double frequency) const;

        std::vector<amrex::ParticleReal> m_frequency; //! frequencies in Hz
        std::vector<amrex::ParticleReal> m_real; //! real part of the impedance
        std::vector<amrex::ParticleReal> m_imag; //! imaginary part of the impedance
    };

    /** Change the energy of the particles in the longitudinal impedance of a ring
     *
     * The line density is periodic with the revolution period, i.e., the beam has the same line
     * density in all previous turns. The induced voltage is the sum over the harmonics n > 0 of
     * the revolution frequency.
     *
     * @param[in,out] pc particle container to push
     * @param[in] circumference circumference of the ring in m
     * @param[in] impedance longitudinal impedance in Ohm
     * @param[in] geometry_factor factor g of the longitudinal space charge impedance per turn
     *            Z/n = i Z_0 g / (2 beta gamma^2), zero without space charge
     * @param[in] num_harmonics number of harmonics of the revolution frequency
     */
    void LongitudinalImpedancePush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal circumference,
        ImpedanceTable const & impedance,
        amrex::ParticleReal geometry_factor,
        int num_harmonics
    );

    /** Parameters of a resonator, e.g., of a mode of an RF cavity
     *
     * The longitudinal impedance is R / (1 + i Q (f_r / f - f / f_r)), and the transverse
     * impedance is this times f_r / f.
     */
    struct Resonator
    {
        amrex::ParticleReal m_shunt_impedance; //! shunt impedance R in Ohm or Ohm/m
        amrex::ParticleReal m_quality_factor; //! quality factor Q, larger than 0.5
        amrex::ParticleReal m_resonance; //! resonance frequency f_r in Hz
    };

    /** Change the energy of the particles in a resonator of a ring, which remembers its voltage
     *
     * In contrast to @see LongitudinalImpedancePush, the line density can change from turn to
     * turn. The voltage is the real part of a complex number that rotates with the frequency of
     * the resonator and decays between the passages, and to which each particle adds its wake.
     *
     * @param[in,out] pc particle container to push
     * @param[in] circumference circumference of the ring in m
     * @param[in] resonator parameters of the resonator
     * @param[in] num_harmonics number of harmonics of the revolution frequency, which the grid
     *            in time resolves
     * @param[in] steady_state without a voltage: the beam had the same line density in all
     *            previous turns, otherwise there was no beam
     * @param[in,out] voltage complex voltage in V that the beam induced in all previous turns, at
     *                the passage of the reference particle. This is advanced to its next passage,
     *                one revolution period later. It has no value before the first turn.
     */
    void LongitudinalResonatorPush (
        ImpactXParticleContainer & pc,
        amrex::ParticleReal circumference,
        Resonator const & resonator,
        int num_harmonics,
        bool steady_state,
        std::optional<std::complex<double>> & voltage
    );

    /** Deflect the particles in the transverse (dipole) impedance of a ring
     *
     * Every longitudinal position of the beam oscillated with the betatron tune and with the
     * amplitude of the current turn in all previous turns. The dipole moment of the beam then has
     * the frequencies (n + tune) times the revolution frequency, for all integers n.
     *
     * @param[in,out] pc particle container to push
     * @param[in] is_horizontal deflect in x, otherwise in y
     * @param[in] circumference circumference of the ring in m
     * @param[in] tune betatron tune
     * @param[in] beta Twiss beta function at the impedance in m
     * @param[in] alpha Twiss alpha function at the impedance
     * @param[in] impedance transverse impedance in Ohm/m
     * @param[in] num_harmonics number of harmonics of the revolution frequency
     */
    void TransverseImpedancePush (
        ImpactXParticleContainer & pc,
        bool is_horizontal,
        amrex::ParticleReal circumference,
        amrex::ParticleReal tune,
        amrex::ParticleReal beta,
        amrex::ParticleReal alpha,
        ImpedanceTable const & impedance,
        int num_harmonics
    );

    /** Deflect the particles in a resonator of a ring, which remembers its voltage
     *
     * In contrast to @see TransverseImpedancePush, there is no assumption about the positions of
     * the beam in the previous turns, and the tune and the Twiss functions are not needed. The
     * complex voltage is driven by the dipole moment of the beam, @see LongitudinalResonatorPush.
     *
     * @param[in,out] pc particle container to push
     * @param[in] is_horizontal deflect in x, otherwise in y
     * @param[in] circumference circumference of the ring in m
     * @param[in] resonator parameters of the resonator
     * @param[in] num_harmonics number of harmonics of the revolution frequency, which the grid
     *            in time resolves
     * @param[in,out] voltage complex deflecting voltage in V that the beam induced in all previous
     *                turns, at the passage of the reference particle. This is advanced to its next
     *                passage, one revolution period later. It has no value before the first turn,
     *                which starts without a voltage.
     */
    void TransverseResonatorPush (
        ImpactXParticleContainer & pc,
        bool is_horizontal,
        amrex::ParticleReal circumference,
        Resonator const & resonator,
        int num_harmonics,
        std::optional<std::complex<double>> & voltage
    );

    /** Deflect the particles in the detuning (quadrupolar) impedance of a ring
     *
     * The deflection is proportional to the position of the deflected particle and to the current.
     * The line density is periodic with the revolution period, i.e., the beam has the same line
     * density in all previous turns. In contrast to the longitudinal impedance, the average
     * current (n = 0) also deflects the particles.
     *
     * @param[in,out] pc particle container to push
     * @param[in] is_horizontal deflect in x, otherwise in y
     * @param[in] circumference circumference of the ring in m
     * @param[in] impedance detuning impedance in Ohm/m
     * @param[in] num_harmonics number of harmonics of the revolution frequency
     */
    void DetuningImpedancePush (
        ImpactXParticleContainer & pc,
        bool is_horizontal,
        amrex::ParticleReal circumference,
        ImpedanceTable const & impedance,
        int num_harmonics
    );

} // namespace impactx::particles::wakefields

#endif // IMPACTX_PARTICLES_WAKEFIELDS_RING_IMPEDANCE_H
