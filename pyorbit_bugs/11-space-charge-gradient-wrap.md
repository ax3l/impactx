# Longitudinal space charge: the gradient solver wraps z around the wrong range

- **Where:** `src/spacecharge/LSpaceChargeCalc.cc:207-212`
- **Who is affected:** `setUseGrad(1)` with particles beyond half of the ring length, |z| > L/2
- **Status:** confirmed

## What is wrong

```cpp
if (z < -0.5 * length) {
    z += length;
}
if (z > +0.5 * length) {
    z -= length;
}
...
    zGrid->calcGradient(z, density_gradient);
```

## Why it is wrong

The grid has the length of the ring and is centered on the bunch, from `zmin` to `zmax`, as described in
[09](09-longitudinal-kick-offset.md). All particles are inside this range already. The wrap to
-L/2 ... L/2 moves some of them out of the grid, where `Grid1D::calcGradient` returns 0.

## Reproducer

The same bunch, centered at 0 and at 100 m in a ring of 248 m.

```python
import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.spacecharge import LSpaceChargeCalc

length, sigma, bins = 248.0, 15.0, 128  # m
half = np.clip(np.random.default_rng(1).normal(0, sigma, 20000), -60, 60)
positions = np.concatenate([half, -half])

print("bunch center [m]  mean kick [keV] from -35 to -25 m  and from 25 to 35 m")
for center in (0.0, 100.0):
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.macroSize(1e14 / len(positions))
    bunch.getSyncParticle().kinEnergy(1.0)
    for z in positions:
        bunch.addParticle(0, 0, 0, 0, float(z + center), 0)
    solver = LSpaceChargeCalc(3.0, length, 1, 1, bins)
    solver.setUseGrad(1)
    solver.trackBunch(bunch)
    kick = np.array([bunch.dE(i) for i in range(bunch.getSize())]) * 1e6
    tail = kick[(positions > -35) & (positions < -25)].mean()
    head = kick[(positions > 25) & (positions < 35)].mean()
    print(f"{center:16.0f}  {tail:+32.2f}  {head:+18.2f}")
```

## Output

Expected: the kicks do not depend on the position of the center.

Actual:

```text
bunch center [m]  mean kick [keV] from -35 to -25 m  and from 25 to 35 m
               0                            -14.66              +14.66
             100                            -14.66               +0.00
```

## Impact

Particles beyond L/2 get no space charge kick. `TEAPOT_Ring` wraps z into -L/2 ... L/2 after each element, so
it is not affected. Other lattices (`TEAPOT_Lattice`) and direct calls of the solver are.

## Suggested fix

Remove the two `if` blocks, or wrap to the range of the grid. Without the two blocks the script prints:

```text
bunch center [m]  mean kick [keV] from -35 to -25 m  and from 25 to 35 m
               0                            -14.66              +14.66
             100                            -14.66              +14.66
```
