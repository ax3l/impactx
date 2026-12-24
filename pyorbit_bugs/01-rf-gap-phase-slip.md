# RF gap with transit-time factors: the phase slip in the gap has the wrong sign

- **Where:** `src/linac/rfgap/RfGapTTF.cc:106-108`, and the same lines in
  `RfGapThreePointTTF.cc:113-115`, `RfGapTTF_slow.cc:167-169`, `RfGapThreePointTTF_slow.cc:133-135`
- **Who is affected:** linac lattices that use these gap models (SNS linac examples, virtual
  accelerator), and field-overlapping RF nodes, which use the three-point model
- **Status:** confirmed

## What is wrong

```cpp
double delta_time = delta_phase/(2.0*OrbitConst::PI*frequency);
syncPart->setTime(syncPart->getTime() + delta_time);
...
phase_in = bunch->z(i)*kappa_in;
phase_rf = phase - phase_in;
...
phase_out = phase_in + phase_coeff*(I0*(ttf_tp*sin_phRf + ttf_sp*cos_phRf) +
                         r*kappa_Kr*I1*(ttf_t*sin_phRf + ttf_s*cos_phRf));
phase_out -= delta_phase;
bunch->z(i) = phase_out/kappa_out;
```

## Why it is wrong

`delta_phase` is the phase slip of the synchronous particle in the gap. The code adds it to the
*time* of the synchronous particle, so a positive value means "later". This part is correct (see
the time shift in the output below).

`phase_out` is `z*kappa`, and `z > 0` means "earlier" (`phase_rf = phase - z*kappa`). The slip of a
particle relative to the synchronous particle must therefore be *subtracted* from `z*kappa`:

    phase_out = phase_in - (slip(particle) - delta_phase)

The code adds it.

The longitudinal map must also preserve the area in (time, energy): the determinant of its Jacobian
is 1. For the thin gap this needs the derivative of the slip with respect to the phase *and* the
derivative of the energy gain with respect to the particle energy, which comes from T(kappa) at the
wave number of the particle. `RfGapTTF.cc` and `RfGapThreePointTTF.cc` evaluate T and S for all
particles at the wave number of the synchronous particle. That is a documented approximation and
not a bug in itself, but with it the determinant is not 1 even after the sign is corrected.

## Reproducer

One gap with a Gaussian field on the axis, for which T(kappa) = exp(-(kappa sigma)^2/2). The Jacobian
matrix of the gap is compared with a direct integration of dW/dz = E(z) cos(omega t + phi),
dt/dz = 1/v.

```python
import math

import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.linac import RfGapThreePointTTF, RfGapTTF, RfGapTTF_slow
from orbit.core.orbit_utils import Polynomial

c = 299792458.0
mass, freq = 0.939294, 402.5e6  # GeV, Hz
W0, E0L, phi0 = 7.5e-3, 0.2e-3, math.radians(-45.0)  # GeV, GeV, rad
omega = 2 * math.pi * freq


def beta(W):
    return np.sqrt(1 - 1 / (1 + W / mass) ** 2)


sigma = 0.13 * beta(W0) * c / freq
kappa0 = omega / (beta(W0) * c)


def polynomial(f):
    kappa = np.linspace(0.9, 1.1, 41) * kappa0
    fit = np.polynomial.Polynomial.fit(kappa, f(kappa), 6).convert()
    poly = Polynomial(len(fit.coef) - 1)
    for i, value in enumerate(fit.coef):
        poly.coefficient(i, float(value))
    return poly


T = polynomial(lambda k: np.exp(-((k * sigma) ** 2) / 2))
dT = polynomial(lambda k: -k * sigma**2 * np.exp(-((k * sigma) ** 2) / 2))
S = polynomial(lambda k: 0 * k)
dz = 0.25 * beta(W0) * c / freq
E0 = E0L * 1e9 / (4 / 3 * dz)  # V/m, parabola from -dz to dz with area E0L


def gap(model, tau, w):
    """Arrival time and energy after the gap, for offsets tau, w before the gap."""
    bunch = Bunch()
    bunch.mass(mass)
    bunch.charge(1.0)
    sync = bunch.getSyncParticle()
    sync.kinEnergy(W0)
    for t_i, w_i in zip(tau, w):
        bunch.addParticle(0, 0, 0, 0, -beta(W0) * c * t_i, w_i)
    if isinstance(model, RfGapThreePointTTF):
        model.trackBunch(bunch, dz, 0.0, E0, 0.0, freq, phi0)
    else:
        model.trackBunch(bunch, freq, E0L, phi0, T, S, dT, S)
    n = range(bunch.getSize())
    t = np.array([sync.time() - bunch.z(i) / (sync.beta() * c) for i in n])
    return t, np.array([sync.kinEnergy() + bunch.dE(i) for i in n])


def direct(_, tau, w):
    """The same with a Runge-Kutta integration through the field."""
    L, steps = 8 * sigma, 4000
    h = 2 * L / steps

    def rhs(z, t, W):
        Ez = E0L * math.exp(-((z / sigma) ** 2) / 2) / (sigma * math.sqrt(2 * math.pi))
        return 1 / (beta(W) * c), Ez * np.cos(omega * t + phi0)

    W = W0 + w
    t = tau - L / (beta(W) * c)
    for i in range(steps):
        z = -L + i * h
        t1, W1 = rhs(z, t, W)
        t2, W2 = rhs(z + h / 2, t + h / 2 * t1, W + h / 2 * W1)
        t3, W3 = rhs(z + h / 2, t + h / 2 * t2, W + h / 2 * W2)
        t4, W4 = rhs(z + h, t + h * t3, W + h * W3)
        t = t + h / 6 * (t1 + 2 * t2 + 2 * t3 + t4)
        W = W + h / 6 * (W1 + 2 * W2 + 2 * W3 + W4)
    return t - L / (beta(W) * c), W


ht, hw = 1e-3 / omega, 1e-4 * W0
tau = np.array([ht, -ht, 0, 0, 0])
w = np.array([0, 0, hw, -hw, 0])
print(f"{'':20s} dt/dt0 - 1  dW/dW0 - 1    det - 1  time shift [deg]")
for name, track, model in (
    ("direct integration", direct, None),
    ("RfGapTTF", gap, RfGapTTF()),
    ("RfGapTTF_slow", gap, RfGapTTF_slow()),
    ("RfGapThreePointTTF", gap, RfGapThreePointTTF()),
):
    t, W = track(model, tau, w)
    tt, tw = (t[0] - t[1]) / (2 * ht), (t[2] - t[3]) / (2 * hw)
    wt, ww = (W[0] - W[1]) / (2 * ht), (W[2] - W[3]) / (2 * hw)
    print(
        f"{name:20s} {tt - 1:+10.5f}  {ww - 1:+10.5f} {tt * ww - tw * wt - 1:+10.5f}"
        f"  {math.degrees(omega * t[4]):+.4f}"
    )
```

## Output

Expected: `dt/dt0 - 1` close to the direct integration (-0.0045), and `det - 1` = 0 for a gap that
preserves the phase space area. (The three-point model has a different field shape, so only its
determinant can be compared.)

Actual:

```text
                     dt/dt0 - 1  dW/dW0 - 1    det - 1  time shift [deg]
direct integration     -0.00449    +0.00441   +0.00000  +0.2524
RfGapTTF               +0.00440    -0.00000   +0.00440  +0.2523
RfGapTTF_slow          +0.00444    +0.00445   +0.00881  +0.2494
RfGapThreePointTTF     +0.00379    -0.00000   +0.00379  +0.2172
```

The slip has the opposite sign (+0.0044 instead of -0.0045). The determinant is too large by 0.4 %
for `RfGapTTF`, and by 0.9 % for the `_slow` variant, which has the correct energy dependence.

## Impact

Each gap changes the longitudinal emittance by the factor `det`, here +0.4 %. In a drift tube linac
with many gaps this accumulates. In an earlier comparison of a full SNS DTL tank 1 (not part of
this reproducer), the longitudinal emittance grew by a factor 1.51 with this model, compared with
1.06 in an independent code.

## Suggested fix

In all four files, subtract the slip of the particle and add the one of the synchronous particle:

```cpp
phase_out = phase_in - phase_coeff*(I0*(ttf_tp*sin_phRf + ttf_sp*cos_phRf) +
                         r*kappa_Kr*I1*(ttf_t*sin_phRf + ttf_s*cos_phRf));
phase_out += delta_phase;
```

and, for a map that preserves the area, evaluate T, S, T', S' at the wave number of each particle in
`RfGapTTF.cc` and `RfGapThreePointTTF.cc`, as in the `_slow` variants. With both changes in
`RfGapTTF.cc` only, the script prints:

```text
                     dt/dt0 - 1  dW/dW0 - 1    det - 1  time shift [deg]
direct integration     -0.00449    +0.00441   +0.00000  +0.2524
RfGapTTF               -0.00440    +0.00440   -0.00001  +0.2523
RfGapTTF_slow          +0.00444    +0.00445   +0.00881  +0.2494
RfGapThreePointTTF     +0.00379    -0.00000   +0.00379  +0.2172
```
