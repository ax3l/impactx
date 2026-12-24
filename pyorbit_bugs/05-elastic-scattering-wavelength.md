# Elastic nuclear scattering below 0.4 GeV uses h instead of h/(2 pi)

- **Where:** `src/orbit/MaterialInteractions/MaterialInteractions.cc:310` (`elastic_t`)
- **Who is affected:** collimators, foils and vacuum windows for protons up to 0.4 GeV
- **Status:** confirmed

## What is wrong

```cpp
double M_nuc, E_cm, p_cm, m=.938, h=4.135e-15/1e9;
...
lamda = h*c/p_cm;
R = 1.4e-15 * pow(a, 1./3.) + lamda;
...
    x = 2.*R*sin(theta/2.)/lamda;
    f_x=1./2./cnorm*(sqrt(PI)-sqrt(PI)*pow(OrbitUtils::bessj0(x),2)
                     -sqrt(PI)*pow(OrbitUtils::bessj1(x),2))/(sqrt(PI)) - random;
```

## Why it is wrong

This is diffraction on a black disk of radius R. The amplitude is proportional to J1(q R)/q with the
wave number transfer q = 2 k sin(theta/2) and k = p/hbar. The argument must be
`2 R sin(theta/2) / (hbar/p)`, so `lamda` is the *reduced* wavelength. The constant 4.135e-15 eV s is h;
hbar is 6.582e-16 eV s.

With h the wavelength is 2 pi times too large. The diffraction angles are then too large by a factor of
several (R also contains `lamda`, so the factor is not exactly 2 pi).

There is a cross-check inside the code. Above 0.4 GeV it uses exp(-b t) with b = 14.5 A^(2/3) GeV^-2.
The black disk has the slope b = R^2 / (4 hbar^2 c^2). For R = 1.4 fm A^(1/3) this gives
12.6 A^(2/3) GeV^-2 with hbar, which agrees well, and 0.32 A^(2/3) with h.

## Reproducer

Compare the angles just below and just above 0.4 GeV, where the code changes the model.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.orbit_utils import random

random.seed(3)
limits = (0.15, 0.3, 0.6)
print("fraction of protons after 1 cm of carbon with an angle above", limits, "rad")
for energy in (0.2, 0.39, 0.41):
    bunch, lost = Bunch(), Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(energy)
    for _ in range(40000):
        bunch.addParticle(0, 0, 0, 0, 0, 0)
    # shape 1 with radius 0: everything hits the material
    Collimator(0.01, 0, 1.0, 1, 0, 0, 0, 0, 0, 0).collimateBunch(bunch, lost)
    n = bunch.getSize()
    angle = [math.hypot(bunch.xp(i), bunch.yp(i)) for i in range(n)]
    print(
        energy, "GeV", [f"{sum(a > limit for a in angle) / n:.5f}" for limit in limits]
    )
```

## Output

Expected: a similar number of large angles at 0.39 and 0.41 GeV.

Actual:

```text
fraction of protons after 1 cm of carbon with an angle above (0.15, 0.3, 0.6) rad
0.2 GeV ['0.03543', '0.03121', '0.01594']
0.39 GeV ['0.00565', '0.00448', '0.00192']
0.41 GeV ['0.00123', '0.00000', '0.00000']
```

## Impact

Protons that scatter elastically below 0.4 GeV get angles of several 100 mrad instead of about
100 mrad. In a simulation they are lost too close to the material.

## Suggested fix

Use hbar: `h=6.582e-16/1e9` (and rename it). With this change the script prints:

```text
fraction of protons after 1 cm of carbon with an angle above (0.15, 0.3, 0.6) rad
0.2 GeV ['0.00620', '0.00156', '0.00061']
0.39 GeV ['0.00190', '0.00079', '0.00020']
0.41 GeV ['0.00174', '0.00000', '0.00000']
```
