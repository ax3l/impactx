/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "LaserStripping.H"

#include "helper/Hydrogen.H"
#include "helper/Kinematics.H"

#include <ablastr/constant.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Particle.H>
#include <AMReX_Random.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>


namespace impactx::elements
{
namespace
{
    /** The charge states of a particle */
    enum struct Charge : int { ion, atom, proton };

    /** Kernel data for one laser pulse, and for the atoms after it excited them */
    struct Pulse
    {
        /** Set the constants
         *
         * @param lasers all laser pulses
         * @param i index of this pulse
         * @param state the excited atom
         * @param step distance of the planes in the field map
         * @param angle angle of the laser in degree
         * @param gamma relativistic gamma of the reference particle
         * @param beta_gamma relativistic beta*gamma of the reference particle
         */
        void set (
            StrippingLasers const & lasers,
            std::size_t i,
            hydrogen::ExcitedState const & state,
            double step,
            double angle,
            double gamma,
            double beta_gamma
        )
        {
            using Real = amrex::ParticleReal;
            using namespace ablastr::constant;
            constexpr double c = SI::c_v<double>;
            constexpr double pi = math::pi_v<double>;

            m_level = state.level;
            m_plane = static_cast<int>(std::lround(lasers.z[i] / step));
            m_dz = static_cast<Real>(lasers.z[i] - m_plane * step);

            double const sin_angle = std::sin(angle * pi / 180.0);
            double const cos_angle = std::cos(angle * pi / 180.0);
            m_sin = static_cast<Real>(sin_angle);
            m_cos = static_cast<Real>(cos_angle);
            double const k = 2.0 * pi / lasers.wavelength[i];
            m_doppler = static_cast<Real>(gamma + beta_gamma * cos_angle);
            m_k = static_cast<Real>(k);
            m_detuning = static_cast<Real>(
                k * (gamma + beta_gamma * cos_angle) - 2.0 * pi / state.wavelength);
            m_curvature_x = lasers.curvature_x[i];
            m_curvature_y = lasers.curvature_y[i];

            // the amplitude is exp(-r^2/(4 sigma^2)) for a rms size sigma of the power density
            auto const inv4sq = [] (double s) { return static_cast<Real>(0.25 / (s * s)); };
            m_inv_x = inv4sq(lasers.sigma_x[i]);
            m_inv_y = inv4sq(lasers.sigma_y[i]);
            m_inv_t = lasers.sigma_t[i] > 0 ? inv4sq(lasers.sigma_t[i]) : Real(0);

            // Rabi frequency / c
            double const field = std::sqrt(double(lasers.power[i]) /
                (pi * c * SI::epsilon_0_v<double> * lasers.sigma_x[i] * lasers.sigma_y[i]));
            m_rabi = static_cast<Real>(
                state.dipole * field / hydrogen::atomic_field / hydrogen::atomic_time / c);

            m_decay_rate = static_cast<Real>(state.decay_rate());
            m_mixing_field = static_cast<Real>(state.mixing_field());
            auto const weights = state.parabolic_weights();
            for (int n2 = 0; n2 < state.level; ++n2) {
                m_weight[n2] = static_cast<Real>(weights[n2]);
                m_parabolic_decay_rate[n2] =
                    static_cast<Real>(hydrogen::parabolic_decay_rate(state.level, n2));
            }
        }

        /** Probability that the pulse excites an atom that moves on a straight line
         *
         * @param x,y,t coordinates of the atom in the plane of the pulse
         * @param px,py,pt momenta of the atom
         * @param kin kinematics of the atom
         * @param gamma relativistic gamma of the reference particle
         * @param beta_gamma relativistic beta*gamma of the reference particle
         * @return the probability
         */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal probability (
            amrex::ParticleReal x, amrex::ParticleReal y, amrex::ParticleReal t,
            amrex::ParticleReal px, amrex::ParticleReal py, amrex::ParticleReal pt,
            KinematicTerms<amrex::ParticleReal> const & kin,
            amrex::ParticleReal gamma,
            amrex::ParticleReal beta_gamma
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt

            if (m_rabi == 0_prt) { return 0_prt; }

            // to the plane of the pulse
            x += m_dz * px * kin.inv_pz;
            y += m_dz * py * kin.inv_pz;
            t += m_dz * kin.dt_ds;

            // The laser moves in the direction n = (-sin, 0, -cos). In its frame (x', y, z'), the
            // atom moves on the line r0 + v ct
            amrex::ParticleReal const inv_gamma = 1_prt / (gamma - pt * beta_gamma);
            amrex::ParticleReal const vx = px * beta_gamma * inv_gamma;
            amrex::ParticleReal const vy = py * beta_gamma * inv_gamma;
            amrex::ParticleReal const vz = kin.pz * beta_gamma * inv_gamma;
            amrex::ParticleReal const x1 = m_cos * vx - m_sin * vz;
            amrex::ParticleReal const x0 = m_cos * x - x1 * t;
            amrex::ParticleReal const y1 = vy;
            amrex::ParticleReal const y0 = y - y1 * t;
            amrex::ParticleReal const z1 = -m_sin * vx - m_cos * vz;
            amrex::ParticleReal const z0 = -m_sin * x - z1 * t;

            // The amplitude is exp(-q0 - q1 ct - q2 (ct)^2) = exp(-(q0 - q2 u^2) - s^2/4), with
            // ct = u + s * width
            amrex::ParticleReal const zt = z1 - 1_prt;
            amrex::ParticleReal const q2 = x1*x1 * m_inv_x + y1*y1 * m_inv_y + zt*zt * m_inv_t;
            amrex::ParticleReal const u = -(
                x0*x1 * m_inv_x + y0*y1 * m_inv_y + z0*zt * m_inv_t) / q2;
            amrex::ParticleReal const width = 0.5_prt / std::sqrt(q2);
            amrex::ParticleReal const xu = x0 + x1 * u;
            amrex::ParticleReal const yu = y0 + y1 * u;
            amrex::ParticleReal const zu = z0 + zt * u;
            amrex::ParticleReal const q0 = xu*xu * m_inv_x + yu*yu * m_inv_y + zu*zu * m_inv_t;

            // Doppler shift, relative to the one of the reference particle
            amrex::ParticleReal const pz_m1 = -kin.inv_pz_m1 * kin.pz;
            amrex::ParticleReal const shift =
                beta_gamma * (m_sin * px + m_cos * pz_m1 - pt);

            // frequencies in the laboratory, times the duration of the crossing
            amrex::ParticleReal const a =
                m_rabi * (m_doppler + shift) * inv_gamma * width * std::exp(-q0);
            amrex::ParticleReal const d = width * ((m_detuning + m_k * shift) * inv_gamma
                - m_k * (xu * x1 * m_curvature_x + yu * y1 * m_curvature_y));
            amrex::ParticleReal const b = -m_k * width * width *
                (x1 * x1 * m_curvature_x + y1 * y1 * m_curvature_y);
            return hydrogen::excitation(a, d, b);
        }

        int m_level = 0; //!< principal quantum number after the excitation
        int m_plane = 0; //!< index of the plane next to the crossing
        amrex::ParticleReal m_dz = 0; //!< distance from this plane in m
        amrex::ParticleReal m_sin = 0, m_cos = 1; //!< angle to a head-on collision
        amrex::ParticleReal m_k = 0; //!< wavenumber in the laboratory in 1/m
        amrex::ParticleReal m_doppler = 1; //!< Doppler shift for the reference particle
        amrex::ParticleReal m_detuning = 0; //!< of the wavenumber for the reference particle
        amrex::ParticleReal m_curvature_x = 0, m_curvature_y = 0; //!< of the wavefront in 1/m
        amrex::ParticleReal m_inv_x = 0, m_inv_y = 0, m_inv_t = 0; //!< 1/(4 sigma^2) in 1/m^2
        amrex::ParticleReal m_rabi = 0; //!< Rabi frequency / c in 1/m without a Doppler shift

        amrex::ParticleReal m_decay_rate = 0; //!< spontaneous decay without a field in 1/s
        amrex::ParticleReal m_mixing_field = 0; //!< @see hydrogen::ExcitedState::mixing_field
        //! probabilities of the parabolic states, and their spontaneous decay in 1/s
        amrex::ParticleReal m_weight[hydrogen::max_level] = {};
        amrex::ParticleReal m_parabolic_decay_rate[hydrogen::max_level] = {};
    };

    /** Push one particle through the magnets and the laser pulses */
    struct StripParticle
    {
        FieldMap3DPusher m_magnets; //!< the magnets, for a negative ion
        mixin::Alignment m_alignment;
        amrex::ParticleReal m_proton_qm; //!< charge/mass of a proton in 1/eV
        amrex::ParticleReal m_proton_factor; //!< charge/mass of a proton relative to the ion

        int m_num_pulses = 0;
        Pulse m_pulses[LaserStrippingGPU::max_lasers] = {};

        // particle data
        amrex::ParticleReal * AMREX_RESTRICT m_x = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_y = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_t = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_px = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_py = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_pt = nullptr;
        amrex::ParticleReal * AMREX_RESTRICT m_qm = nullptr;
        uint64_t * AMREX_RESTRICT m_idcpu = nullptr;
        int * AMREX_RESTRICT m_charge = nullptr; //!< charge state at the exit, or -1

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
            m_charge[i] = -1;
            if (!id.is_valid()) { return; }

            FieldMap3DCoordinates c{m_x[i], m_y[i], m_t[i], m_px[i], m_py[i], m_pt[i]};
            m_alignment.shift_in(c.x, c.y);
            m_alignment.rotate_in(c.px, c.py);

            Charge charge = Charge::ion;
            bool const inside = push(c, charge, engine);

            m_alignment.shift_out(c.x, c.y);
            m_alignment.rotate_out(c.px, c.py);
            m_x[i] = c.x; m_y[i] = c.y; m_t[i] = c.t;
            m_px[i] = c.px; m_py[i] = c.py; m_pt[i] = c.pt;

            if (charge == Charge::atom) { m_qm[i] = 0_prt; }
            if (charge == Charge::proton) { m_qm[i] = m_proton_qm; }
            if (inside) { m_charge[i] = static_cast<int>(charge); }
            if (!inside || charge != Charge::proton) { id.make_invalid(); }
        }

    private:
        /** An electron is removed: the kinetic momentum does not change
         *
         * @param j index of the plane
         * @param factor charge/mass after the change, relative to the one of the ion
         * @param[in,out] magnets the pusher
         * @param[in,out] c coordinates of the particle
         * @param[in,out] a the potential at its position
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        void change_charge (
            int j,
            amrex::ParticleReal factor,
            FieldMap3DPusher & magnets,
            FieldMap3DCoordinates & c,
            FieldMap3DPotential & a
        ) const
        {
            c.px -= a.ax;
            c.py -= a.ay;
            magnets.m_static_factor = factor * m_magnets.m_static_factor;
            magnets.potential(j, c, a);
            c.px += a.ax;
            c.py += a.ay;
        }

        /** Electric field in the rest frame of a particle in V/m
         *
         * @param j index of the plane
         * @param c coordinates of the particle
         * @param ux,uy,uz its kinetic momentum
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        amrex::ParticleReal rest_frame_field (
            int j,
            FieldMap3DCoordinates const & c,
            amrex::ParticleReal ux, amrex::ParticleReal uy, amrex::ParticleReal uz
        ) const
        {
            using ablastr::constant::SI::c_v;
            constexpr auto clight = c_v<amrex::ParticleReal>;

            amrex::ParticleReal bx, by, bz;
            m_magnets.magnetic_field(j, c, bx, by, bz);
            amrex::ParticleReal const ex = uy * bz - uz * by;
            amrex::ParticleReal const ey = uz * bx - ux * bz;
            amrex::ParticleReal const ez = ux * by - uy * bx;
            return clight * m_magnets.m_beta_gamma * std::sqrt(ex * ex + ey * ey + ez * ez);
        }

        /** Push a particle in the frame of the field map
         *
         * All random processes happen in the planes between the integration steps, with the
         * rates over half of the step before and half of the step after a plane.
         *
         * @param[in,out] c coordinates of the particle
         * @param[in,out] charge its charge state
         * @param engine the random number engine
         * @return false if the particle leaves the field map
         */
        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        bool push (
            FieldMap3DCoordinates & c,
            Charge & charge,
            amrex::RandomEngine const & engine
        ) const
        {
            using namespace amrex::literals; // for _rt and _prt
            using ablastr::constant::SI::c_v;

            auto const random = [&engine] () {
                return static_cast<amrex::ParticleReal>(amrex::Random(engine));
            };
            constexpr amrex::ParticleReal inv_c = 1_prt / c_v<amrex::ParticleReal>;

            FieldMap3DPusher magnets = m_magnets;
            FieldMap3DPotential a;
            if (!magnets.potential(0, c, a)) { return false; }

            int excited = -1; // index of the pulse that excited the atom last
            int n2 = 0; // parabolic quantum number of the excited atom
            amrex::ParticleReal depth = -std::log(1_prt - random()); // until the next decay
            int pulse = 0;
            for (int j = 0; ; ++j)
            {
                // loss of an electron, or spontaneous decay
                if (charge == Charge::ion || excited >= 0)
                {
                    amrex::ParticleReal const length = 0.5_prt * (
                        m_magnets.m_planes[j].step +
                        (j > 0 ? m_magnets.m_planes[j - 1].step : 0_prt));
                    amrex::ParticleReal const ux = c.px - a.ax;
                    amrex::ParticleReal const uy = c.py - a.ay;
                    amrex::ParticleReal const uz =
                        kinematic_terms(ux, uy, c.pt, m_magnets.m_inv_beta).pz;
                    amrex::ParticleReal const time =
                        length * inv_c / (m_magnets.m_beta_gamma * uz);
                    amrex::ParticleReal const field = rest_frame_field(j, c, ux, uy, uz);

                    amrex::ParticleReal stripping, decay = 0_prt;
                    if (charge == Charge::ion) {
                        stripping = hydrogen::detachment_rate(field);
                    } else {
                        Pulse const & state = m_pulses[excited];
                        stripping = hydrogen::ionization_rate(
                            state.m_level - 1 - n2, n2, 0, field);
                        decay = field > state.m_mixing_field ?
                            state.m_parabolic_decay_rate[n2] : state.m_decay_rate;
                    }
                    depth -= (stripping + decay) * time;
                    if (depth <= 0_prt)
                    {
                        if (charge == Charge::ion) {
                            charge = Charge::atom;
                            change_charge(j, 0_prt, magnets, c, a);
                        } else if (random() * (stripping + decay) < stripping) {
                            charge = Charge::proton;
                            change_charge(j, m_proton_factor, magnets, c, a);
                        }
                        excited = -1;
                        depth = -std::log(1_prt - random());
                    }
                }

                // excitation
                for (; pulse < m_num_pulses && m_pulses[pulse].m_plane == j; ++pulse)
                {
                    if (charge != Charge::atom || excited != pulse - 1) { continue; }
                    Pulse const & laser = m_pulses[pulse];
                    amrex::ParticleReal const p = laser.probability(
                        c.x, c.y, c.t, c.px, c.py, c.pt,
                        kinematic_terms(c.px, c.py, c.pt, m_magnets.m_inv_beta),
                        m_magnets.m_gamma, m_magnets.m_beta_gamma);
                    if (random() >= p) { continue; }
                    excited = pulse;
                    amrex::ParticleReal rest = random();
                    for (n2 = 0; n2 < laser.m_level - 1; ++n2) {
                        rest -= laser.m_weight[n2];
                        if (rest < 0_prt) { break; }
                    }
                }

                if (j == m_magnets.m_num_steps) { return true; }

                // coordinates of a lost particle are those of its last complete step
                FieldMap3DCoordinates next = c;
                if (!magnets.step(j, next, a)) { return false; }
                c = next;
            }
        }
    };
} // namespace

    LaserStrippingGPU::LaserStrippingGPU (
        amrex::ParticleReal ds,
        std::shared_ptr<FieldMap const> map,
        StrippingLasers lasers,
        amrex::ParticleReal bscale,
        amrex::ParticleReal dx,
        amrex::ParticleReal dy,
        amrex::ParticleReal rotation_degree,
        int mapsteps
    )
      : Thick(ds, 1),
        Alignment(dx, dy, rotation_degree),
        m_lasers(std::move(lasers)),
        m_bscale(bscale),
        m_mapsteps(mapsteps),
        m_magnets(ds, std::move(map), bscale)
    {
        check();
    }

    void
    LaserStrippingGPU::check () const
    {
        auto const fail = [] (std::string const & message) {
            throw std::invalid_argument("LaserStripping: " + message);
        };

        // an element without a length can be stored, but not run
        if (!(m_ds >= 0)) { fail("ds must not be negative!"); }
        if (m_nslice != 1) { fail("nslice must be 1: the element cannot be split!"); }
        if (m_mapsteps <= 0) { fail("mapsteps must be > 0!"); }
        if (field().has_e()) { fail("the field map must only have a magnetic field!"); }

        // laser pulses
        std::size_t const n = m_lasers.z.size();
        if (n > static_cast<std::size_t>(max_lasers)) {
            fail("there can be at most " + std::to_string(max_lasers) + " laser pulses!");
        }
        auto const check_list = [&] (char const * name, auto const & values, auto const & valid) {
            std::string const parameter = std::string("laser_") + name;
            if (values.size() != n) {
                fail(parameter + " must have one value per laser pulse, like laser_z!");
            }
            for (auto const & value : values) {
                if (!std::isfinite(double(value)) || !valid(value)) {
                    fail(parameter + " has an invalid value of " + std::to_string(value) + "!");
                }
            }
        };
        auto const any = [] (auto) { return true; };
        auto const positive = [] (auto value) { return value > 0; };
        auto const not_negative = [] (auto value) { return value >= 0; };
        check_list("z", m_lasers.z, [this] (auto z) {
            return z >= 0 && (z <= m_ds || m_ds == 0);
        });
        check_list("wavelength", m_lasers.wavelength, positive);
        check_list("level", m_lasers.level, [] (int level) {
            return level > 1 && level <= hydrogen::max_level;
        });
        check_list("power", m_lasers.power, not_negative);
        check_list("sigma_x", m_lasers.sigma_x, positive);
        check_list("sigma_y", m_lasers.sigma_y, positive);
        check_list("sigma_t", m_lasers.sigma_t, not_negative);
        check_list("curvature_x", m_lasers.curvature_x, any);
        check_list("curvature_y", m_lasers.curvature_y, any);
        if (!m_lasers.angle.empty()) {
            check_list("angle", m_lasers.angle, [] (auto angle) { return std::abs(angle) < 180; });
        }
        for (std::size_t i = 1; i < n; ++i) {
            if (m_lasers.z[i] < m_lasers.z[i - 1]) {
                fail("the laser pulses must be ordered by laser_z!");
            }
            if (m_lasers.level[i] <= m_lasers.level[i - 1]) {
                fail("each laser pulse must excite the atoms to a higher laser_level!");
            }
        }
    }

    std::vector<amrex::ParticleReal>
    LaserStrippingGPU::angles (RefPart const & refpart) const
    {
        if (!m_lasers.angle.empty()) { return m_lasers.angle; }

        double const gamma = refpart.gamma();
        double const beta = refpart.beta();
        std::vector<amrex::ParticleReal> angles;
        hydrogen::ExcitedState state;
        for (std::size_t i = 0; i < m_lasers.z.size(); ++i)
        {
            state = hydrogen::excite(state, m_lasers.level[i]);
            double const cos_angle =
                (m_lasers.wavelength[i] / (state.wavelength * gamma) - 1.0) / beta;
            if (!(std::abs(cos_angle) < 1.0)) {
                throw std::runtime_error(
                    "LaserStripping: there is no angle at which a laser with a wavelength of " +
                    std::to_string(m_lasers.wavelength[i] * 1.0e9) +
                    " nm excites the atoms to level " + std::to_string(state.level) + "!");
            }
            angles.push_back(static_cast<amrex::ParticleReal>(
                std::acos(cos_angle) * 180.0 / ablastr::constant::math::pi_v<double>));
        }
        return angles;
    }

    void
    LaserStrippingGPU::operator() (RefPart & AMREX_RESTRICT refpart) const
    {
        using namespace amrex::literals; // for _rt and _prt
        using amrex::Math::powi;

        amrex::ParticleReal const mass = refpart.mass_MeV();
        if (std::abs(refpart.charge_qe() + 1_prt) > 1.e-3_prt || mass < 930 || mass > 950) {
            throw std::runtime_error(
                "LaserStripping: the reference particle must be a negative hydrogen ion before "
                "the element, and not a particle with a charge of " +
                std::to_string(refpart.charge_qe()) + " qe and a rest energy of " +
                std::to_string(mass) + " MeV!");
        }

        // assign intermediate parameter
        amrex::ParticleReal const step = m_ds / std::sqrt(powi<2>(refpart.pt) - 1.0_prt);

        // advance position and momentum (drift)
        refpart.x += step * refpart.px;
        refpart.y += step * refpart.py;
        refpart.z += step * refpart.pz;
        refpart.t -= step * refpart.pt;

        // advance integrated path length
        refpart.s += m_ds;

        // the velocity, and with it the normalized momentum, does not change
        refpart.set_species("proton");
    }

    void
    LaserStrippingGPU::operator() (
        ImpactXParticleContainer & pc,
        [[maybe_unused]] int step,
        [[maybe_unused]] int period
    )
    {
        BL_PROFILE("impactx::push::LaserStripping");

        check();
        if (m_ds == 0) { throw std::runtime_error("LaserStripping: ds must be > 0!"); }

        RefPart const ion = pc.GetRefParticle();
        auto const laser_angles = angles(ion);

        // push reference particle
        (*this)(pc.GetRefParticle());
        RefPart const & proton = pc.GetRefParticle();

        // prepare the magnets for a negative ion, with all derivatives of the potentials
        m_magnets.m_ds = m_ds;
        m_magnets.m_bscale = m_bscale;
        m_magnets.m_mapsteps = m_mapsteps;
        RefPart magnet_ref = ion;
        magnet_ref.set_edge();
        m_magnets(magnet_ref);

        mixin::Alignment alignment = *this;
        alignment.compute_constants(ion);
        StripParticle kernel{
            m_magnets.make_particle_pusher(magnet_ref, true),
            alignment,
            proton.charge_qe() / (proton.mass_MeV() * amrex::ParticleReal(1.0e6)),
            proton.qm_ratio_SI() / ion.qm_ratio_SI()
        };

        hydrogen::ExcitedState state;
        double const plane_distance = double(m_ds) / m_mapsteps;
        kernel.m_num_pulses = static_cast<int>(m_lasers.z.size());
        for (std::size_t i = 0; i < m_lasers.z.size(); ++i) {
            if (m_lasers.sigma_t[i] == 0 && std::abs(laser_angles[i]) < 1) {
                throw std::runtime_error(
                    "LaserStripping: a head-on collision needs a pulse, with a laser_sigma_t!");
            }
            state = hydrogen::excite(state, m_lasers.level[i]);
            kernel.m_pulses[i].set(
                m_lasers, i, state, plane_distance, laser_angles[i], ion.gamma(),
                ion.beta_gamma());
        }

        double ions = 0, atoms = 0, protons = 0;
        int const nLevel = pc.finestLevel();
        for (int lev = 0; lev <= nLevel; ++lev)
        {
            using ParIt = ImpactXParticleContainer::iterator;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion()) reduction(+:ions,atoms,protons)
#endif
            for (ParIt pti(pc, lev); pti.isValid(); ++pti)
            {
                auto const np = static_cast<int>(pti.numParticles());
                auto & soa = pti.GetStructOfArrays();
                auto & soa_real = soa.GetRealData();
                amrex::Gpu::DeviceVector<int> charges(np);

                StripParticle strip = kernel;
                strip.m_x = soa_real[RealSoA::x].dataPtr();
                strip.m_y = soa_real[RealSoA::y].dataPtr();
                strip.m_t = soa_real[RealSoA::t].dataPtr();
                strip.m_px = soa_real[RealSoA::px].dataPtr();
                strip.m_py = soa_real[RealSoA::py].dataPtr();
                strip.m_pt = soa_real[RealSoA::pt].dataPtr();
                strip.m_qm = soa_real[RealSoA::qm].dataPtr();
                strip.m_idcpu = soa.GetIdCPUData().dataPtr();
                strip.m_charge = charges.dataPtr();
                amrex::ParallelForRNG(np, strip);

                int const * const AMREX_RESTRICT charge = charges.dataPtr();
                amrex::ParticleReal const * const AMREX_RESTRICT w =
                    soa_real[RealSoA::w].dataPtr();
                auto const weight_of = [=] (Charge state_charge) {
                    int const wanted = static_cast<int>(state_charge);
                    return amrex::Reduce::Sum<double>(np,
                        [=] AMREX_GPU_DEVICE (int i) -> double {
                            return charge[i] == wanted ? w[i] : 0.0;
                        });
                };
                ions += weight_of(Charge::ion);
                atoms += weight_of(Charge::atom);
                protons += weight_of(Charge::proton);
            }
        }
        m_counts.ions += ions;
        m_counts.atoms += atoms;
        m_counts.protons += protons;

        pc.set_may_have_lost_particles(true);
    }

    LaserStrippingGPU::Counts
    LaserStrippingGPU::counts (bool only_local) const
    {
        Counts counts = m_counts;
        if (!only_local) {
            amrex::ParallelDescriptor::ReduceRealSum(counts.ions);
            amrex::ParallelDescriptor::ReduceRealSum(counts.atoms);
            amrex::ParallelDescriptor::ReduceRealSum(counts.protons);
        }
        return counts;
    }

} // namespace impactx::elements
