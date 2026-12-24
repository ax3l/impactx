# Longitudinal space charge and impedance: the kick is shifted along the bunch

- **Where:** `src/spacecharge/LSpaceChargeCalc.cc:115-119, 177, 257` and
  `src/orbit/Impedances/LImpedance.cc:102-106, 163, 206`
- **Who is affected:** rings with longitudinal space charge (default solver) or a longitudinal impedance,
  if the bunch is not centered at z = 0 or has single particles far from the center
- **Status:** confirmed

## What is wrong

```cpp
bunchExtremaCalc->getExtremaZ(bunch, zmin, zmax);
double zextra = (length - (zmax - zmin)) / 2.0;
zmax += zextra;
zmin = zmax - length;
zGrid->setGridZ(zmin, zmax);            // the grid is centered on the bunch
...
philocal = (z / length) * 2 * OrbitConst::PI;
...
cosArg = n * (angle + OrbitConst::PI) + _fftphase[n] + _chi[n];
```

## Why it is wrong

The phases of the Fourier transform refer to the first grid point. The kick must use the phase
`2 pi (z - z_first) / length`. The code uses `2 pi (z + length/2) / length`, so it assumes that the
first grid point is at -length/2.

The grid is centered on (zmin + zmax)/2 of the bunch. If this is not 0, the kick is shifted by this
distance against the density. One particle far away is enough. Also for a symmetric bunch there is a
shift of half a bin, because the grid points are the centers of the bins.

The bunch can only be placed freely if the longitudinal grid wraps around, which the kick does
(it is periodic). So only the reference point is wrong.

## Reproducer

A Gaussian bunch, symmetric around 0, and the same bunch with one more particle at z = 100 m.

```python
import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.impedances import LImpedance
from orbit.core.spacecharge import LSpaceChargeCalc

length, sigma, bins = 248.0, 15.0, 128  # m
half = np.clip(np.random.default_rng(1).normal(0, sigma, 20000), -60, 60)
positions = np.concatenate([half, -half])


def kicks(solver, z):
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.macroSize(1e14 / len(positions))
    bunch.getSyncParticle().kinEnergy(1.0)
    for value in z:
        bunch.addParticle(0, 0, 0, 0, float(value), 0)
    solver.trackBunch(bunch)
    return np.array([bunch.dE(i) for i in range(len(positions))])


def space_charge():
    return LSpaceChargeCalc(3.0, length, 1, 1, bins)


def impedance():
    solver = LImpedance(length, 1, bins)
    for n in range(1, bins // 2):
        solver.assignImpedanceValue(n - 1, 0.0, 100.0)
    return solver


order = np.argsort(positions)
grid = np.linspace(-40, 40, 161)
shifts = np.arange(-60, 60, 0.25)
for name, solver in (("space charge", space_charge), ("impedance", impedance)):
    alone = kicks(solver(), positions)
    extra = kicks(solver(), np.append(positions, 100.0))
    reference = np.interp(grid, positions[order], alone[order])
    difference = [
        np.sum((np.interp(grid + s, positions[order], extra[order]) - reference) ** 2)
        for s in shifts
    ]
    print(name)
    print(
        f"  symmetric bunch: mean kick / rms kick = {alone.mean() / alone.std():+.3f}"
    )
    print(f"  one more particle: mean / rms = {extra.mean() / extra.std():+.3f}")
    print(f"  one more particle: kick moves by {shifts[np.argmin(difference)]:+.2f} m")
```

## Output

Expected: the mean kick is 0, because the total force of the bunch on itself vanishes (space charge, and
an impedance without real part). One additional particle among 40000 changes nothing.

Actual:

```text
space charge
  symmetric bunch: mean kick / rms kick = +0.058
  one more particle: mean / rms = +1.009
  one more particle: kick moves by -20.50 m
impedance
  symmetric bunch: mean kick / rms kick = +0.058
  one more particle: mean / rms = +1.009
  one more particle: kick moves by -20.50 m
```

## Impact

The kick of one particle at 100 m moves by 20 m, more than the rms bunch length. The bunch then gains or
loses energy as a whole. Real bunches in accumulator rings have some particles in the gap, and bunches
that are injected off-center are affected directly. The half-bin shift is always present, but small for
many bins.

The gradient solver (`setUseGrad(1)`) uses the grid directly and has no shift.

## Suggested fix

```cpp
philocal = ((z - zGrid->getGridZ(0)) / length) * 2 * OrbitConst::PI;
...
cosArg = n * angle + _fftphase[n] + _chi[n];
```

The two lines that wrap `philocal` by 2 pi are not needed, because the kick is periodic. With these
changes the script prints:

```text
space charge
  symmetric bunch: mean kick / rms kick = -0.000
  one more particle: mean / rms = -0.000
  one more particle: kick moves by +0.00 m
impedance
  symmetric bunch: mean kick / rms kick = -0.000
  one more particle: mean / rms = -0.000
  one more particle: kick moves by +0.00 m
```
