# Transverse impedance: the direction of time along the bunch is reversed

- **Where:** `src/orbit/Impedances/TImpedance.cc:306, 331` (phase of the kick), `364-376` (phase in the
  Fourier transform), `438-474` (`_kick`)
- **Who is affected:** all simulations with `TImpedance` and its nodes
- **Status:** confirmed

## What is wrong

```cpp
macrophase = twopi * (part_coord_arr[i][4] - zmin) / _length;   // grows with z
...
Phase = n * dPhase + delta;                                     // n: grid point, grows with z
delta = _Turns * twopi * _q;                                    // grows with time
...
coeff += -std::imag((_FFTResult1[n] - sqrtm1 * _FFTResult2[n]) * _zImped_nplus[n] *
                    (cos(dPhasep + delta) + sqrtm1 * sin(dPhasep + delta)) + ...
```

## Why it is wrong

The betatron phase is written as `delta` (previous turns) plus the phase along the grid. Both must grow
with time. In PyORBIT z > 0 is the head of the bunch, which passes the impedance *first* (see for example
the RF cavities, with `phase = -ZtoPhi * z`). So the time along the bunch grows with -z, but the
code lets the phase grow with +z.

A wake field acts only on later particles. With the reversed direction, the particles in front feel the
wake of those behind.

The convention of the impedance does not remove this. The examples of the repository describe their tables
as "real part positive and imaginary part negative by Chao definition", which means fields proportional to
exp(-i omega t). In this case the kick gets the opposite sign. The code computes with
exp(+i omega t). If the complex conjugate table is given, the sign is right, but the head and the
tail are still exchanged.

## Reproducer

A resonator has the impedance Z(w) = (wR/w) Rs / (1 + i Q (wR/w - w/wR)) (in the exp(-i w t)
convention) and the wake wR^2 Rs / (Q wb) exp(-a t) sin(wb t) for t > 0. The kick of `TImpedance` on a
bunch, with some oscillation amplitude and an asymmetric shape, is compared with the direct sum of the
wake over all earlier particles of this and the previous turns. The last case mirrors the bunch
(z -> -z) before it is given to PyORBIT.

```python
import math

import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.impedances import TImpedance

c, e = 299792458.0, 1.602176634e-19
mass, energy, length, beta_x = 0.93827231, 1.0, 248.0, 10.0
gamma = 1 + energy / mass
beta = math.sqrt(1 - 1 / gamma**2)
w0 = 2 * math.pi * beta * c / length
turn_time = 2 * math.pi / w0
intensity, amplitude, shunt = 1e14, 1e-3, 1e6  # protons, m, Ohm/m
bins, n_particles, sigma, last_turn = 256, 1024, 10.0, 3

# particles with equal weight in a bunch with a steep head and a long tail
z = ((np.arange(n_particles) + 0.5) / n_particles - 0.5) * length
density = np.exp(-((z / sigma) ** 2) / 2) * (1 + 0.5 * np.tanh(z / 5))
z = np.interp(
    (np.arange(n_particles) + 0.5) / n_particles,
    np.cumsum(density) / density.sum(),
    z + length / n_particles / 2,
)


def compare(tune, harmonic, quality, head_tail):
    wr = harmonic * w0
    damping = wr / (2 * quality)
    wb = math.sqrt(wr**2 - damping**2)

    def impedance(w):
        return (wr / w) * shunt / (1 + 1j * quality * (wr / w - w / wr))

    def wake(t):
        decay = np.exp(-damping * np.clip(t, 0, None))
        return np.where(
            t > 0, wr**2 * shunt / (quality * wb) * decay * np.sin(wb * t), 0
        )

    def oscillation(turn):  # x + i beta_x x' of each particle
        phase = -2 * math.pi * tune * turn + head_tail * z / sigma
        return amplitude * np.exp(1j * phase)

    # direct sum; a particle with larger z arrives earlier
    expected = np.zeros(n_particles)
    turns = int(30 / (damping * turn_time)) + 3
    for turn in range(last_turn - turns, last_turn + 1):
        delay = (last_turn - turn) * turn_time + (z[None, :] - z[:, None]) / (beta * c)
        expected += (wake(delay) * oscillation(turn).real[None, :]).mean(axis=1)
    expected *= intensity * e / (beta**2 * gamma * mass * 1e9)

    print(
        f"tune {tune}, resonance {harmonic} f0, Q {quality}, head-tail phase {head_tail}"
    )
    for name, conjugate, direction in (
        ("Chao, as documented", False, 1),
        ("complex conjugate", True, 1),
        ("conjugate, bunch mirrored", True, -1),
    ):
        solver = TImpedance(length, 1, bins, 1, 0)
        solver.assignLatFuncs(tune, 0.0, beta_x, tune, 0.0, beta_x)
        for n in range(bins // 2):
            zp, zm = impedance((n + tune) * w0), impedance((n - tune) * w0)
            if conjugate:
                zp, zm = zp.conjugate(), zm.conjugate()
            solver.assignImpedanceX(n, zp.real, zp.imag, zm.real, zm.imag)
            if n > 0:
                solver.assignImpedanceX(bins - n, -zm.real, zm.imag, -zp.real, zp.imag)
        solver.assignImpedanceX(bins // 2, 0.0, 0.0, 0.0, 0.0)
        for turn in range(last_turn + 1):
            a = oscillation(turn)
            bunch = Bunch()
            bunch.mass(mass)
            bunch.charge(1.0)
            bunch.macroSize(intensity / n_particles)
            bunch.getSyncParticle().kinEnergy(energy)
            for i in range(n_particles):
                bunch.addParticle(
                    a[i].real, a[i].imag / beta_x, 0, 0, direction * z[i], 0
                )
            solver.trackBunch(bunch)
        kick = np.array([bunch.xp(i) for i in range(n_particles)]) - a.imag / beta_x
        factor = (expected @ kick) / (expected @ expected)
        rest = np.linalg.norm(kick - factor * expected) / np.linalg.norm(kick)
        print(f"  {name:26s} kick = {factor:+.3f} * expected, rest {rest:.3f}")


compare(0.2, 12.3, 1, 0.0)
compare(0.2, 12.3, 1, 1.0)
compare(0.2, 3.3, 5, 1.0)
```

## Output

Expected: `kick = +1 * expected` with a small rest for the documented convention.

Actual:

```text
tune 0.2, resonance 12.3 f0, Q 1, head-tail phase 0.0
  Chao, as documented        kick = -0.987 * expected, rest 0.036
  complex conjugate          kick = +0.866 * expected, rest 0.508
  conjugate, bunch mirrored  kick = +1.008 * expected, rest 0.037
tune 0.2, resonance 12.3 f0, Q 1, head-tail phase 1.0
  Chao, as documented        kick = -0.985 * expected, rest 0.051
  complex conjugate          kick = +0.691 * expected, rest 0.707
  conjugate, bunch mirrored  kick = +1.007 * expected, rest 0.052
tune 0.2, resonance 3.3 f0, Q 5, head-tail phase 1.0
  Chao, as documented        kick = -0.798 * expected, rest 0.122
  complex conjugate          kick = +0.142 * expected, rest 0.979
  conjugate, bunch mirrored  kick = +1.025 * expected, rest 0.030
```

`rest` is the relative rms deviation after scaling with the factor. Only the mirrored bunch with the conjugate
impedance agrees with the wake in sign, size and shape. (Its rest of a few percent is a
shift by half a bin: the kick refers to the edge `zmin` of the grid, the density to the centers of the
bins.)

## Impact

- The sign of the coherent force is wrong for the documented convention, so tune shifts have the wrong
  sign, and growth and damping are exchanged for a given wave.
- The head-tail dynamics is reversed: the wake acts from the tail to the head.
- For a coasting beam with a single harmonic, a test showed that the wrong one of the two waves n + Q and
  n - Q grows (not part of this reproducer). Because the two waves are mirror images, thresholds and
  growth rates of one unstable mode can still look right, which could explain why comparisons of growth
  rates did not show the error.

`LImpedance` uses its phase with the other sign and has the right direction. We compared it for an SNS impedance
table with the longitudinal impedance of ImpactX, which is tested against a direct sum of the wake: both
agree within 0.3 % after a shift by half a bin. For this shift, see [09](09-longitudinal-kick-offset.md).

## Suggested fix

Let the phase grow with the arrival time, count the bins from the head, and convert the table from the
documented convention:

```cpp
_Centroid[n]      = _xCentroid[_nBins - 1 - n];
_pCentroid[n]     = _xpCentroid[_nBins - 1 - n];
_zImped_nplus[n]  = std::conj(_zXImped_nplus[n]);
_zImped_nminus[n] = std::conj(_zXImped_nminus[n]);
...
macrophase = twopi * (zGrid->getGridZ(_nBins - 1) - part_coord_arr[i][4]) / _length;
```

and the same for y. With these changes the script prints (only the first line of each case is meaningful
now):

```text
tune 0.2, resonance 12.3 f0, Q 1, head-tail phase 0.0
  Chao, as documented        kick = +0.999 * expected, rest 0.001
  complex conjugate          kick = -0.842 * expected, rest 0.533
  conjugate, bunch mirrored  kick = -0.999 * expected, rest 0.001
tune 0.2, resonance 12.3 f0, Q 1, head-tail phase 1.0
  Chao, as documented        kick = +0.998 * expected, rest 0.002
  complex conjugate          kick = -0.651 * expected, rest 0.737
  conjugate, bunch mirrored  kick = -0.998 * expected, rest 0.002
tune 0.2, resonance 3.3 f0, Q 5, head-tail phase 1.0
  Chao, as documented        kick = +1.000 * expected, rest 0.001
  complex conjugate          kick = -0.017 * expected, rest 1.000
  conjugate, bunch mirrored  kick = -0.822 * expected, rest 0.099
```
