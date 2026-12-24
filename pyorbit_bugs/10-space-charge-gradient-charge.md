# Longitudinal space charge: the gradient solver has one factor of the charge too much

- **Where:** `src/spacecharge/LSpaceChargeCalc.cc:193`
- **Who is affected:** `setUseGrad(1)` with a charge other than +1, for example H- or heavy ions
- **Status:** confirmed

## What is wrong

```cpp
// Convert grid values to number density [1/m]. Note that bunch->getCharge() returns ...
zGrid->multiply(bunch->getCharge() * bunch->getMacroSize() / bin_size);
...
double factor = length * g * bunch->getClassicalRadius() * bunch->getMass() / (gamma * gamma);
```

## Why it is wrong

The force between particles of the same species is proportional to q^2. The classical radius of the bunch
already contains q^2 (see the output). With the charge in the density the kick is proportional to q^3:
for q = -1 it has the wrong sign, for q = 2 it is twice too large.

## Reproducer

Slope of the kick along a Gaussian bunch, with both solvers.

```python
import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.spacecharge import LSpaceChargeCalc

length, sigma, bins = 248.0, 15.0, 128  # m
half = np.clip(np.random.default_rng(1).normal(0, sigma, 20000), -60, 60)
positions = np.concatenate([half, -half])

print("charge  classical radius [m]  slope [GeV/m]: Fourier  gradient")
for charge in (1.0, -1.0, 2.0):
    slopes = []
    for use_gradient in (0, 1):
        bunch = Bunch()
        bunch.mass(0.93827231)
        bunch.charge(charge)
        bunch.macroSize(1e14 / len(positions))
        bunch.getSyncParticle().kinEnergy(1.0)
        for z in positions:
            bunch.addParticle(0, 0, 0, 0, float(z), 0)
        solver = LSpaceChargeCalc(3.0, length, 1, 1, bins)
        solver.setUseGrad(use_gradient)
        solver.trackBunch(bunch)
        kick = [bunch.dE(i) for i in range(bunch.getSize())]
        slopes.append(np.polyfit(positions, kick, 1)[0])
    radius = bunch.classicalRadius()
    print(f"{charge:+.0f}  {radius:20.3e}  {slopes[0]:+23.3e} {slopes[1]:+.3e}")
```

## Output

Expected: both solvers agree. The slope is the same for +1 and -1, and 4 times larger for +2.

Actual:

```text
charge  classical radius [m]  slope [GeV/m]: Fourier  gradient
+1             1.535e-18               +1.131e-06 +1.134e-06
-1             1.535e-18               +1.131e-06 -1.134e-06
+2             6.139e-18               +4.522e-06 +9.070e-06
```

## Impact

For H- the space charge force of the gradient solver is attractive instead of repulsive.

## Suggested fix

```cpp
zGrid->multiply(bunch->getMacroSize() / bin_size);
```

With this change (and the one of [09](09-longitudinal-kick-offset.md)) the script prints:

```text
charge  classical radius [m]  slope [GeV/m]: Fourier  gradient
+1             1.535e-18               +1.135e-06 +1.134e-06
-1             1.535e-18               +1.135e-06 +1.134e-06
+2             6.139e-18               +4.541e-06 +4.535e-06
```
