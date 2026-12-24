# FieldTracker: wrong momentum, sign of the charge and units

- **Where:** `src/orbit/FieldTracker/FieldTracker.cc:177, 649` (momentum), `182, 651` (charge), `186-190` (units),
  `146, 331-333` (longitudinal position)
- **Who is affected:** all users of `FieldTracker`
- **Status:** confirmed

## What is wrong

```cpp
double pMomentum = sqrt(eTotal*eTotal - (syncPart->getMass()*syncPart->getEnergy())*(syncPart->getMass()*syncPart->getEnergy()));
double coeff = 1.e-09 * OrbitConst::c * OrbitConst::charge_electron / pMomentum;
...
mpx  = 1.0e-03 * b->x(j);
...
if(part_coord_arr[j][4] >  OrbitConst::PI) part_coord_arr[j][4] -= OrbitConst::PI*2;
```

## Why it is wrong

- `getEnergy` returns the kinetic energy T. The squared momentum is E^2 - m^2, not E^2 - (m T)^2. Both agree only at
  T = 1 GeV.
- `charge_electron` is -1, so all particles have the charge of an electron or an H- ion, whatever the
  charge of the bunch is.
- The coordinates are used in mm and mrad and the longitudinal position as an angle from -pi to pi, as in the original ORBIT.
  In PyORBIT they are in m and rad, and z is a length. A particle with x = 10 mm is tracked at
  x = 0.01 mm, and z is shifted by 2 pi m when it is outside of -pi to pi.

## Reproducer

The reference particle and one particle with z = 5 m move through 1 m of a uniform field of 0.1 T.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.fieldtracker import FieldTracker

# uniform vertical field of 0.1 T in 20 cm x 20 cm x 100 cm; the file is in cm and Gauss
with open("field.dat", "w") as f:
    f.write("11 11 51 1\n")
    for i, name in enumerate(("X", "Y", "Z", "BX", "BY", "BZ")):
        f.write(f"{i + 1} {name} [unit]\n")
    f.write("0\n")
    for i in range(11):
        for j in range(11):
            for k in range(51):
                f.write(f"{2 * i - 10} {2 * j - 10} {2 * k} 0 1000 0\n")

mass, length, field = 0.93827231, 1.0, 0.1
for charge in (1.0, -1.0):
    for energy in (0.4, 0.8, 1.0, 1.3):
        bunch = Bunch()
        bunch.mass(mass)
        bunch.charge(charge)
        bunch.getSyncParticle().kinEnergy(energy)
        bunch.addParticle(0.0, 0.0, 0.0, 0.0, 5.0, 0.0)
        twiss = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        steps = [length, 0.0, length, 0.001, 10, 1.0e-12]
        reference = [0.0, 0.0, 0.0, 0.0, 0.0]
        tracker = FieldTracker(*twiss, *steps, *reference, bunch, "field.dat")
        tracker.trackBunch(bunch)

        # reference path: s x y z px py pz ...
        with open("RefPath") as f:
            deflection = float(f.readlines()[-1].split()[4])
        momentum = math.sqrt(energy * (energy + 2.0 * mass))
        expected = -charge * 0.299792458 * field * length / momentum
        print(
            f"q = {charge:+.0f}, {energy} GeV: {deflection * 1e3:.2f} mrad, "
            f"expected {expected * 1e3:.2f} mrad; z = {bunch.z(0):.3f} m"
        )
```

## Output

Expected: deflections with the sign of the charge, and z = 5 m minus the small change from the longer path.

Actual:

```text
q = +1, 0.4 GeV: 23.34 mrad, expected -31.42 mrad; z = -1.283 m
q = +1, 0.8 GeV: 19.12 mrad, expected -20.49 mrad; z = -1.283 m
q = +1, 1.0 GeV: 17.68 mrad, expected -17.68 mrad; z = -1.283 m
q = +1, 1.3 GeV: 15.97 mrad, expected -14.75 mrad; z = -1.283 m
q = -1, 0.4 GeV: 23.34 mrad, expected 31.42 mrad; z = -1.283 m
q = -1, 0.8 GeV: 19.12 mrad, expected 20.49 mrad; z = -1.283 m
q = -1, 1.0 GeV: 17.68 mrad, expected 17.68 mrad; z = -1.283 m
q = -1, 1.3 GeV: 15.97 mrad, expected 14.75 mrad; z = -1.283 m
```

## Impact

The deflection has the wrong sign for protons and is wrong by 26% at 0.4 GeV and 7% at 0.8 GeV. In fields that are not
uniform, the particles see the field on the reference orbit instead of the one at their position.

## Suggested fix

Use `syncPart->getMomentum()` and `b->getCharge()`, remove the factors 1e-3 and 1e3 of the particle coordinates, and compute
z in m without a wrap (not tested). `RungeKuttaTracker` with `MagnetFieldSourceGrid3D` does not have these problems.
