# SNSESpreadDist: wrong upper limit when it is below the mean value

- **Where:** `py/orbit/injection/distributions.py:229` (`SNSESpreadDist`) and `386`
  (`SNSESpreadDistPaint`)
- **Who is affected:** these distributions with `ecmax < ecmean`
- **Status:** confirmed

## What is wrong

```python
if ecmax >= ecmean:
    pmax = 0.5 + 0.5 * erf((ecmax - ecmean) / (math.sqrt(2.0) * ecsigma))
else:
    pmax = 0.5 + 0.5 * erf((ecmean - ecmax) / (math.sqrt(2.0) * ecsigma))
```

## Why it is wrong

`pmax` is the cumulative probability at `ecmax`. Below the mean value it is smaller than 0.5, so the second
branch needs a minus sign. `pmin` a few lines before, and the same code in `GULongDist` (line 195), have it.

## Reproducer

Mean value 0, sigma 1 MeV, limits -2 and -1 MeV.

```python
import random

from orbit.core.bunch import Bunch
from orbit.injection.distributions import SNSESpreadDist

random.seed(1)
bunch = Bunch()
bunch.mass(0.93827231)
sync = bunch.getSyncParticle()
sync.kinEnergy(1.0)

low, high = -2e-3, -1e-3  # GeV
distribution = SNSESpreadDist(
    *(248.0, -1.0, 1.0, 0.0, sync, 1.0, 1e-12, 0, 0, 0),
    (0.0, 1e-3, 1, low, high, 0.0, 0.0, 1.0),
    (0.0, 0.0, 0.0, 0.0),
)
values = [distribution.getCoordinates()[1] for _ in range(20000)]
outside = sum(not low - 1e-6 <= v <= high + 1e-6 for v in values) / len(values)
print(f"range of the samples: {min(values) * 1e3:+.3f} to {max(values) * 1e3:+.3f} MeV")
print(f"outside of the limits: {outside * 100:.1f} %")
```

## Output

Expected: all samples between -2 and -1 MeV.

Actual:

```text
range of the samples: -1.999 to +1.000 MeV
outside of the limits: 83.2 %
```

## Impact

The limit is mirrored to the other side of the mean value. Limits on both sides of the mean value, the usual
case, are not affected.

## Suggested fix

`pmax = 0.5 - 0.5 * erf(...)` in the second branch. With this change the script prints:

```text
range of the samples: -2.000 to -1.000 MeV
outside of the limits: 0.0 %
```
