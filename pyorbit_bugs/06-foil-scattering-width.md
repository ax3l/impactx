# Thin foils: the full scattering model gives a core that is too wide

- **Where:** `src/orbit/MaterialInteractions/MaterialInteractions.cc:65-137` (`mcsJackson`), used by
  `Foil.traverseFoilFullScatter` and by the collimator
- **Who is affected:** thin stripper foils with the full scattering model; small for thick material
- **Status:** confirmed as a model used outside its range of validity

## What is wrong

```cpp
double thMin = hbar / (pmom * aMax);
double thMax = hbar / (pmom * aMin);
...
double th2s = 2.0 * log(thMax / thMin) / th2iDiff;   // mean square angle of one collision
...
double nColl = N * T * sigTot;
double th2Tot = nColl * th2s;
...
double angle = sqrt(-th2Tot * log(probrp));          // Gaussian with this mean square
```

## Why it is wrong

The mean square angle of single Coulomb scattering is dominated by rare large angles, up to `thMax`
(the size of the nucleus). A Gaussian with this mean square describes the core only if there are very
many collisions. A foil of 400 ug/cm2 of carbon has about 4 collisions per proton. There, most protons
have much smaller angles, and few have large ones.

In addition, `ruthScattJackson` adds single scattering above twice the rms angle, so these angles are
counted twice.

The other foil model of the code, `traverseFoilSimpleScatter`, samples the collisions one by one and does
not have this problem.

## Reproducer

Median angle at 1 GeV with both models of the code, and with a separate Monte Carlo of single
collisions (screened Rutherford cross section with Moliere's screening angle, Z^2 -> Z(Z+1) for the
electrons).

```python
import math

import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.foil import Foil
from orbit.core.orbit_utils import random

random.seed(7)
rng = np.random.default_rng(1)
mass, energy, n = 0.93827231, 1.0, 50000
gamma = 1 + energy / mass
beta = math.sqrt(1 - 1 / gamma**2)
p = gamma * beta * mass  # GeV/c
Z, A = 6.0, 12.01
alpha, hbarc = 1 / 137.036, 1.9732698e-14  # hbar c in GeV cm


def single_collisions(thickness):
    """Sum of single collisions, thickness in g/cm2."""
    screening = hbarc / (p * 0.885 * 0.529177e-8 * Z ** (-1 / 3))
    screening *= math.sqrt(1.13 + 3.76 * (Z * alpha / beta) ** 2)
    sigma = math.pi * (2 * alpha * hbarc / (p * beta)) ** 2 * Z * (Z + 1) / screening**2
    collisions = rng.poisson(thickness / A * 6.02214e23 * sigma, n)
    x, y = np.zeros(n), np.zeros(n)
    for k in range(collisions.max()):
        hit = collisions > k
        u, phi = rng.random(hit.sum()), 2 * math.pi * rng.random(hit.sum())
        theta = screening * np.sqrt(u / (1 - u))
        x[hit] += theta * np.cos(phi)
        y[hit] += theta * np.sin(phi)
    return np.hypot(x, y), collisions.mean()


def pyorbit(thickness, full):
    bunch, lost = Bunch(), Bunch()
    bunch.mass(mass)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(energy)
    for _ in range(n):
        bunch.addParticle(0, 0, 0, 0, 0, 0)
    foil = Foil(-1.0, 1.0, -1.0, 1.0, thickness * 1e6)
    if full:
        foil.traverseFoilFullScatter(bunch, lost)
    else:
        foil.traverseFoilSimpleScatter(bunch)
    n_left = range(bunch.getSize())
    return np.array([math.hypot(bunch.xp(i), bunch.yp(i)) for i in n_left])


print(
    "ug/cm2 collisions | median angle [urad]: full  simple  reference | full/reference"
)
for thickness in (100e-6, 400e-6, 2000e-6, 40000e-6):
    reference, collisions = single_collisions(thickness)
    angles = pyorbit(thickness, True), pyorbit(thickness, False), reference
    full, simple, ref = [np.median(a) * 1e6 for a in angles]
    print(
        f"{thickness * 1e6:6.0f} {collisions:10.1f} | {full:25.1f} {simple:7.1f}"
        f" {ref:10.1f} | {full / ref:.2f}"
    )
```

## Output

Expected: the median of the full model agrees with the reference.

Actual:

```text
ug/cm2 collisions | median angle [urad]: full  simple  reference | full/reference
   100        1.1 |                      16.8     4.9        3.4 | 4.93
   400        4.3 |                      33.8    14.1       12.7 | 2.67
  2000       21.5 |                      76.2    39.6       38.6 | 1.97
 40000      429.4 |                     338.0   228.5      233.2 | 1.45
```

## Impact

For a typical stripper foil (400 ug/cm2) the core of the angular distribution is more than 2 times too
wide. The far tail agrees with the reference (checked separately at the 99.5 % quantile). Studies of
emittance growth from many foil passages with the full model overestimate the growth of the core.
Losses from single large angles are not much affected.

## Suggested fix

For thin foils use `traverseFoilSimpleScatter` (it has no nuclear reactions and no energy loss), or
split the angles in `mcsJackson` at the same angle as in `ruthScattJackson`: a Gaussian with the mean
square of the collisions *below* this angle, and single collisions above it. Below about 20 collisions,
sample single collisions. We did not implement this change.
