# Energy loss in material changes the direction of flight

- **Where:** `src/orbit/MaterialInteractions/Collimator.cc:721-723` (`takeStep`), and the same lines in
  `Foil.cc:529-531`
- **Who is affected:** collimators and vacuum windows with a noticeable energy loss; negligible for
  stripper foils
- **Status:** confirmed

## What is wrong

```cpp
double dE = MaterialInteractions::ionEnergyLoss(beta, z, a);
dE = -dE * density * stepsize; //Factors for units m->cm and MeV->GeV
coords[5] += dE;
```

## Why it is wrong

`xp` and `yp` are transverse momenta divided by the momentum of the synchronous particle, px/p0. Other
parts of the same file use this: `getPFactor` returns p/p0, and `mcsJackson` converts with
`px / pfac` to an angle.

Ionization acts against the direction of flight. It reduces px and p by the same factor and keeps the
angle px/p. The code reduces p (through `dE`) but not px, so the angle grows by p_before/p_after.

## Reproducer

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.orbit_utils import random

random.seed(3)
mass = 0.93827231
for name, index, length, energy in (
    ("5 cm copper", 3, 0.05, 1.0),
    ("30 cm carbon", 0, 0.30, 1.0),
    ("2 mm carbon", 0, 0.002, 0.0398),
):
    bunch, lost = Bunch(), Bunch()
    bunch.mass(mass)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(energy)
    for _ in range(20000):
        bunch.addParticle(0, 0.1, 0, 0, 0, 0)
    # shape 1 with radius 0: everything hits the material
    Collimator(length, index, 1.0, 1, 0, 0, 0, 0, 0, 0).collimateBunch(bunch, lost)

    p0 = bunch.getSyncParticle().momentum()
    ratio, angle = [], []
    for i in range(bunch.getSize()):
        p = math.sqrt((energy + bunch.dE(i) + mass) ** 2 - mass**2) / p0
        if abs(bunch.xp(i) / p - 0.1) < 0.1:  # without large-angle scattering
            ratio.append(p)
            angle.append(bunch.xp(i) / p)
    m = len(angle)
    mean = sum(angle) / m
    error = math.sqrt(sum((a - mean) ** 2 for a in angle)) / m
    print(
        f"{name:12s} {energy:.4f} GeV: p/p0 = {sum(ratio) / m:.4f},"
        f" mean angle {mean:.5f} +- {error:.5f}"
    )
```

## Output

Expected: the mean angle stays at 0.1, because scattering is symmetric.

Actual:

```text
5 cm copper  1.0000 GeV: p/p0 = 0.9519, mean angle 0.10495 +- 0.00024
30 cm carbon 1.0000 GeV: p/p0 = 0.9046, mean angle 0.11023 +- 0.00036
2 mm carbon  0.0398 GeV: p/p0 = 0.9086, mean angle 0.11022 +- 0.00018
```

## Impact

The angle to the axis, including the one from multiple scattering, grows by the relative momentum loss:
5 % for 5 cm of copper and 10 % for 30 cm of carbon at 1 GeV.

## Suggested fix

Scale both transverse momenta with the momentum of the particle:

```cpp
coords[5] += dE;
double scale = Collimator::getPFactor(coords, syncpart) / pfac;
coords[1] *= scale;
coords[3] *= scale;
```

(with a check for particles that are stopped). With this change the script prints:

```text
5 cm copper  1.0000 GeV: p/p0 = 0.9517, mean angle 0.10037 +- 0.00023
30 cm carbon 1.0000 GeV: p/p0 = 0.9035, mean angle 0.10011 +- 0.00031
2 mm carbon  0.0398 GeV: p/p0 = 0.9103, mean angle 0.10012 +- 0.00016
```
