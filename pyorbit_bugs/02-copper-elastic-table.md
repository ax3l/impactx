# The elastic cross section table of copper has one value less than the energy table

- **Where:** `src/orbit/MaterialInteractions/cross_sections.cc:45`
- **Who is affected:** collimators, foils and vacuum windows made of copper (`ma = 3`)
- **Status:** confirmed

## What is wrong

```cpp
static double energy[59] = {.0005, .001, .0015, 0.002, .0025, .003, 0.0035, .004, ...};

/*Elastic cross sections for atomic number Z=29 */
static double z29_elastic[59] = {0., 0., 0., 0., 0., 0., .017, .025, .033, .077, ...
                                 .353, .385, .429, .468, .488, .505, .504};
```

The array is declared with 59 elements but only 58 values are given. C++ fills the last one with 0.

## Why it is wrong

The other tables have 59 values. The last energies are 1.0, 1.5, 2.0, 2.5 GeV, and the last values
for iron are .425, .444, .461, .460. For copper they are .488, .505, .504, 0: the values are shifted by
one place towards lower energy. The missing value is probably the one at 3.5 MeV. The next values
rise by .008 per step (.017, .025, .033), so about .009 is expected before .017.

## Reproducer

Iron and copper are neighbours with very similar cross sections. Count the protons that leave 2 cm
of material with a large angle, which mostly comes from elastic nuclear scattering.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.orbit_utils import random

random.seed(3)
limits = (0.02, 0.03, 0.05)
print("protons with an angle above", limits, "rad")
for name, material in (("iron", 2), ("copper", 3)):
    for energy in (1.9, 2.5):
        bunch, lost = Bunch(), Bunch()
        bunch.mass(0.93827231)
        bunch.charge(1.0)
        bunch.getSyncParticle().kinEnergy(energy)
        for _ in range(40000):
            bunch.addParticle(0, 0, 0, 0, 0, 0)
        # shape 1 with radius 0: everything hits the material
        collimator = Collimator(0.02, material, 1.0, 1, 0, 0, 0, 0, 0, 0)
        collimator.collimateBunch(bunch, lost)
        angle = [math.hypot(bunch.xp(i), bunch.yp(i)) for i in range(bunch.getSize())]
        count = [sum(a > limit for a in angle) for limit in limits]
        print(f"{name:7s} {energy} GeV", count)
```

## Output

Expected: similar numbers for iron and copper, and a moderate decrease from 1.9 to 2.5 GeV.

Actual:

```text
protons with an angle above (0.02, 0.03, 0.05) rad
iron    1.9 GeV [2007, 900, 125]
iron    2.5 GeV [1193, 401, 19]
copper  1.9 GeV [2640, 1036, 116]
copper  2.5 GeV [116, 7, 0]
```

At 2.5 GeV elastic nuclear scattering in copper is switched off.

## Impact

Large for copper above 2 GeV, where the cross section falls linearly from .504 b to 0 at 2.5 GeV.
Below, each energy gets the value of the next higher row. This is +4 % at 1 GeV, +11 % at 0.5 GeV and
-20 % at 0.14 GeV.

## Suggested fix

Insert the missing value (`.009` or the original MCNPX value) at 3.5 MeV. With `.009` the script
prints:

```text
protons with an angle above (0.02, 0.03, 0.05) rad
iron    1.9 GeV [3132, 884, 95]
iron    2.5 GeV [1591, 468, 18]
copper  1.9 GeV [4329, 993, 99]
copper  2.5 GeV [1959, 457, 25]
```

Declaring the tables without a size and checking it with `static_assert` would detect such a case at
compile time.
