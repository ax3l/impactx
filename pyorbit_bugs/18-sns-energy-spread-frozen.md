# SNSESpreadDist: the sinusoidal energy variation does not advance in time

- **Where:** `py/orbit/injection/distributions.py:245-246` (`SNSESpreadDist`) and `402-403`
  (`SNSESpreadDistPaint`)
- **Who is affected:** injection with these distributions and a non-zero `esnu`, `esmax`
- **Status:** confirmed

## What is wrong

```python
iphase = esnu * self.sp.time()
phasec = 2.0 * math.pi * (esnu * self.sp.time() - iphase)
```

## Why it is wrong

`iphase` is meant to be the number of complete periods, so that `phasec` is the phase within the current
period. Without truncation to an integer the difference is always 0.

## Reproducer

Energy variation with 100 Hz, amplitude 1 MeV and start phase 90 degrees; the random part is made
negligible.

```python
import math

from orbit.core.bunch import Bunch
from orbit.injection.distributions import SNSESpreadDist

bunch = Bunch()
bunch.mass(0.93827231)
sync = bunch.getSyncParticle()
sync.kinEnergy(1.0)

centroid = (0.0, 1e-12, 0, 0, 0, 0.0, 0.0, 1.0)
frequency, phase, amplitude, null_time = 100.0, math.pi / 2, 1e-3, 1e3
print("time [ms]  dE [MeV]  expected")
for time in (0.0, 2.5e-3, 5e-3):
    sync.time(time)
    distribution = SNSESpreadDist(
        *(248.0, -1e-9, 1e-9, 0.0, sync, 1.0, 1e-12, 0, 0, 0),
        centroid,
        (frequency, phase, amplitude, null_time),
    )
    dE = distribution.getCoordinates()[1]
    expected = amplitude * math.sin(2 * math.pi * frequency * time + phase)
    print(f"{time * 1e3:9.1f}  {dE * 1e3:+8.3f}  {expected * 1e3:+8.3f}")
```

## Output

Expected: the last two columns agree.

Actual:

```text
time [ms]  dE [MeV]  expected
      0.0    +1.000    +1.000
      2.5    +1.000    +0.000
      5.0    +1.000    -1.000
```

## Impact

All turns get the same energy offset instead of an oscillation, so the injected energy distribution has the
wrong mean value and shape. Only the slow variation within a turn (`phasephi`) is present.

## Suggested fix

```python
iphase = int(esnu * self.sp.time())
```

With an integer `iphase` the script prints:

```text
time [ms]  dE [MeV]  expected
      0.0    +1.000    +1.000
      2.5    +0.000    +0.000
      5.0    -1.000    -1.000
```
