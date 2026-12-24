# RingRFTEAPOT: the energy gain is counted twice for an accelerating phase

- **Where:** `src/teapot/teapotbase.cc:1570-1584` (`RingRF`)
- **Who is affected:** `RingRFTEAPOT` with a phase other than 0 (or 180 degrees)
- **Status:** confirmed

## What is wrong

```cpp
if(phase_s != 0.)
{
    double kin_e = syncPart->getEnergy();
    kin_e += coeff * voltage * sin(phase_s);
    syncPart->setMomentum(syncPart->energyToMomentum(kin_e));
}
...
deltaV = voltage * ( sin(harmonic_numb*Factor*arr[i][4] + phase_s));
arr[i][5] += coeff * deltaV;
```

## Why it is wrong

`arr[i][5]` is dE, the energy relative to the synchronous particle. When the energy of the synchronous
particle grows by q V sin(phase_s), dE must grow by q V (sin(...) - sin(phase_s)). `Harmonic_Cav` does
this with its parameter `dESync`.

## Reproducer

A particle at z = 0 with dE = 0 is identical to the synchronous particle and has to stay so.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.rfcavities import Harmonic_Cav
from orbit.teapot import RingRFTEAPOT

length, voltage, phase = 248.0, 1e-3, 30.0  # m, GV, degrees


def make_bunch():
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(1.0)
    bunch.addParticle(0, 0, 0, 0, 0, 0)
    return bunch


def report(name, bunch):
    gain = (bunch.getSyncParticle().kinEnergy() - 1.0) * 1e3
    print(
        f"{name}: synchronous particle {gain:+.3f} MeV,"
        f" particle {gain + bunch.dE(0) * 1e3:+.3f} MeV"
    )


bunch = make_bunch()
node = RingRFTEAPOT("rf", [1], [voltage], [math.radians(phase)], length)
node.track({"bunch": bunch})
report("RingRFTEAPOT", bunch)

bunch = make_bunch()
gain = voltage * math.sin(math.radians(phase))
bunch.getSyncParticle().kinEnergy(1.0 + gain)
Harmonic_Cav(2 * math.pi / length, gain, 1, voltage, phase).trackBunch(bunch)
report("Harmonic_Cav", bunch)
```

## Output

Expected: +0.5 MeV for both particles.

Actual:

```text
RingRFTEAPOT: synchronous particle +0.500 MeV, particle +1.000 MeV
Harmonic_Cav: synchronous particle +0.500 MeV, particle +0.500 MeV
```

## Impact

The particles gain twice the energy of the synchronous particle in each turn, so an accelerated bunch is not
captured. With phase 0, the usual case for storage and accumulation, there is no effect.

## Suggested fix

```cpp
deltaV = voltage * (sin(harmonic_numb*Factor*arr[i][4] + phase_s) - sin(phase_s));
```

With this change the script prints:

```text
RingRFTEAPOT: synchronous particle +0.500 MeV, particle +0.500 MeV
Harmonic_Cav: synchronous particle +0.500 MeV, particle +0.500 MeV
```

The docstring of `RingRFTEAPOT` (`py/orbit/teapot/teapot.py:1261`) also says "Voltages are in Volts", but
the unit is GV, as the C++ comment says.
