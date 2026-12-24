# Collimator: the loss rate does not follow the cross sections of the code

- **Where:** `src/orbit/MaterialInteractions/Collimator.cc:135-164`
- **Who is affected:** collimators and vacuum windows, most for thin and for heavy materials
- **Status:** confirmed

## What is wrong

```cpp
double rcross = MaterialInteractions::ruthScattJackson(stepsize, z, a, eff_density, ...);
double totcross = ecross + icross + rcross;
meanfreepath = OrbitUtils::get_a(ma_) / ((nAvogadro * 1000.0) * eff_density * (totcross * 1.0e-28));
stepsize = -meanfreepath * log(Random::ran1());

Collimator::checkStep(rl, radlengthfac, stepsize, part_coord_arr[ip], syncPart);
if(stepsize < smallstep) stepsize = smallstep;

if(stepsize > rl){ //Take the step but no nuclear scattering event
    ...
}
else{ //Take the step and allow nuclear scatter
    Collimator::takeStep(...);
    ...
        rcross = MaterialInteractions::ruthScattJackson(stepsize, z, a, eff_density, ...);
        totcross = ecross + icross + rcross;
```

## Why it is wrong

The distance to the next event must be sampled with the same total cross section that is used
afterwards to select the type of the event, and there must be an event only if the sampled distance
was reached. Then the rate of each process is `n * sigma`, independent of the other processes. Two
points break this:

1. `ruthScattJackson` depends on the step (its minimum angle grows with the step). The mean free path
   uses the *previous* step (for the first particle `stepsize` is not initialized), the selection uses
   the *new* step.
2. `checkStep` can shorten the step, and `smallstep` can lengthen it. In both cases the code still
   makes an event at the end of the step.

## Reproducer

Compare the lost fraction at 1 GeV with 1 - exp(-n sigma L), where sigma is the inelastic cross
section from the tables of the code. The energy loss is small enough to ignore the energy dependence.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.orbit_utils import random

random.seed(3)
n = 20000
# name, index, density [g/cm3], A, inelastic cross section at 1 GeV [barn]
materials = (
    ("carbon", 0, 2.265, 12.01, 0.261),
    ("copper", 3, 8.96, 63.546, 0.794),
    ("lead", 7, 11.35, 207.2, 1.836),
)
print("material  length    lost  expected  ratio of the rates")
for name, index, density, A, sigma in materials:
    for length in (0.001, 0.01, 0.03, 0.10):
        bunch, lost = Bunch(), Bunch()
        bunch.mass(0.93827231)
        bunch.charge(1.0)
        bunch.getSyncParticle().kinEnergy(1.0)
        for _ in range(n):
            bunch.addParticle(0, 0, 0, 0, 0, 0)
        # shape 1 with radius 0: everything hits the material
        Collimator(length, index, 1.0, 1, 0, 0, 0, 0, 0, 0).collimateBunch(bunch, lost)
        fraction = 1 - bunch.getSize() / n
        depth = density * length * 100 / A * 0.6022 * sigma
        print(
            f"{name:8s} {length * 100:4.1f} cm  {fraction:.4f}    {1 - math.exp(-depth):.4f}"
            f"  {-math.log(1 - fraction) / depth:.2f}"
        )
```

## Output

Expected: the ratio of the rates is 1 within the statistical error (a few percent, 10 to 15 %
for 1 mm).

Actual:

```text
material  length    lost  expected  ratio of the rates
carbon    0.1 cm  0.0016    0.0030  0.52
carbon    1.0 cm  0.0219    0.0292  0.75
carbon    3.0 cm  0.0777    0.0851  0.91
carbon   10.0 cm  0.2949    0.2565  1.18
copper    0.1 cm  0.0044    0.0067  0.65
copper    1.0 cm  0.1257    0.0652  1.99
copper    3.0 cm  0.3350    0.1831  2.02
copper   10.0 cm  0.5827    0.4904  1.30
lead      0.1 cm  0.0038    0.0060  0.62
lead      1.0 cm  0.2119    0.0588  3.93
lead      3.0 cm  0.3742    0.1661  2.58
lead     10.0 cm  0.5528    0.4543  1.33
```

## Impact

The loss in one passage is wrong by a factor between about 0.5 and 4, depending on material and
thickness. For 1 cm of lead the rate is about 4 times too high. For thick collimators the error
becomes smaller (2 % for 30 cm of copper, 16 % for 30 cm of carbon). Elastic nuclear scattering has the same error,
because it is selected in the same way.

`Foil.cc:216-239` also evaluates the Rutherford cross section with the previous and then with the new
step, but it has no step limits. We did not quantify the effect for foils.

## Suggested fix

- Use one fixed step (for example `smallstep`) in all calls of `ruthScattJackson`.
- Keep the sampled distance, and allow an event only if the step was not shortened:

```cpp
stepsize = -meanfreepath * log(Random::ran1());
double eventstep = stepsize;
...
if(coll_flag==1 && zrl > 0 && stepsize >= eventstep){
```

With these changes the script prints:

```text
material  length    lost  expected  ratio of the rates
carbon    0.1 cm  0.0030    0.0030  1.01
carbon    1.0 cm  0.0314    0.0292  1.08
carbon    3.0 cm  0.0835    0.0851  0.98
carbon   10.0 cm  0.2546    0.2565  0.99
copper    0.1 cm  0.0067    0.0067  0.99
copper    1.0 cm  0.0657    0.0652  1.01
copper    3.0 cm  0.1867    0.1831  1.02
copper   10.0 cm  0.4929    0.4904  1.01
lead      0.1 cm  0.0067    0.0060  1.11
lead      1.0 cm  0.0616    0.0588  1.05
lead      3.0 cm  0.1687    0.1661  1.02
lead     10.0 cm  0.4474    0.4543  0.98
```
