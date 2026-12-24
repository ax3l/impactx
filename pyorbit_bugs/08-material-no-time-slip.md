# Collimator: particles do not slip in time while they are in the material

- **Where:** `src/orbit/MaterialInteractions/Collimator.cc:714-735` (`takeStep`), and `Foil.cc` `takeStep`
- **Who is affected:** long collimators and windows, if the longitudinal position matters
- **Status:** confirmed (small effect)

## What is wrong

`takeStep` updates x, y, xp, yp and dE, but not z (`coords[4]`). The part of the collimator that is
outside of the material uses `driftParticle`, which does update z. At the end, the time of the
synchronous particle is advanced by the full length:

```cpp
double newtime = syncPart->getTime() + length/( syncPart->getBeta()*OrbitConst::c );
syncPart->setTime(newtime);
```

## Why it is wrong

z is the distance ahead of the synchronous particle. A slower particle, or one with an angle, falls back:
dz = dL (1 - (beta_s/beta) sqrt(1 + angle^2)). In the material, z stays constant, as if each particle had
the speed of the synchronous particle.

## Reproducer

Particles with 100 MeV less energy pass 30 cm of carbon, and a drift of the same length.

```python
from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.orbit_utils import random
from orbit.teapot_base import TPB

random.seed(3)


def make_bunch():
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(1.0)
    for _ in range(1000):
        bunch.addParticle(0, 0, 0, 0, 0, -0.1)
    return bunch


def mean_z(bunch):
    return sum(bunch.z(i) for i in range(bunch.getSize())) / bunch.getSize()


length = 0.3
drift = make_bunch()
TPB.drift(drift, length)
print(f"drift                    mean z = {mean_z(drift) * 1e3:.3f} mm")
for name, radius in (("collimator, open", 1.0), ("collimator, in material", 0.0)):
    bunch = make_bunch()
    Collimator(length, 0, 1.0, 1, radius, 0, 0, 0, 0, 0).collimateBunch(bunch, Bunch())
    print(f"{name:24s} mean z = {mean_z(bunch) * 1e3:.3f} mm")
```

## Output

Expected: in the material about -5 mm for the initial energy offset, and more because of the energy loss.

Actual:

```text
drift                    mean z = -5.263 mm
collimator, open         mean z = -5.312 mm
collimator, in material  mean z = 0.000 mm
```

## Impact

Millimeters for collimators of some 10 cm. This is negligible for the long bunches of accumulator
rings. In a linac at low energy it can be a noticeable part of the RF wavelength for thick absorbers,
but not for thin windows.

## Suggested fix

In `takeStep`, after the energy loss:

```cpp
coords[4] += stepsize / getDirection(coords, syncpart) - stepsize * syncpart->getBeta() / beta;
```

With this change the script prints:

```text
drift                    mean z = -5.263 mm
collimator, open         mean z = -5.312 mm
collimator, in material  mean z = -9.725 mm
```
