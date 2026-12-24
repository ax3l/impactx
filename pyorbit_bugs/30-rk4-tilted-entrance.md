# Runge-Kutta tracker: wrong time at a tilted entrance plane

- **Where:** `src/trackerrk4/RungeKuttaTracker.cc:367`
- **Who is affected:** `RungeKuttaTracker.trackBunch` with an entrance plane that is not perpendicular to the
  momentum of the synchronous particle
- **Status:** confirmed

## What is wrong

```cpp
enrg_part = syncPart->momentumToEnergy(p_part);
v_vct[0] = c_light*p_start_vct[0]/enrg_part;
```

## Why it is wrong

`momentumToEnergy` returns the kinetic energy, but the velocity is the momentum divided by the total energy. The velocity
is used for the drift to the entrance plane. Its length is right, because the errors of the velocity and the
time cancel, but the time of flight is too short by the factor T / (T + m).

## Reproducer

Protons at 0.8 GeV drift over 1 m without a field. The first is on the axis, the second is 10 mm next to it. Both
move parallel to the axis. The entrance plane is tilted.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.field_sources import DipoleFieldSource
from orbit.core.trackerrk4 import RungeKuttaTracker

no_field = DipoleFieldSource()
no_field.sizesXYZ(10.0, 10.0, 10.0)
no_field.fieldsXYZ(0.0, 0.0, 0.0)

for angle in (0.0, 10.0, 30.0):
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(0.8)
    bunch.addParticle(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    bunch.addParticle(0.01, 0.0, 0.0, 0.0, 0.0, 0.0)

    tracker = RungeKuttaTracker(1.0)
    a = math.radians(angle)
    tracker.entrancePlane(-math.sin(a), 0.0, -math.cos(a), 0.0)
    tracker.exitPlane(0.0, 0.0, 1.0, -1.0)
    tracker.trackBunch(bunch, no_field)
    z = [round(bunch.z(i) * 1e3, 4) + 0.0 for i in range(2)]
    print(f"{angle:4.0f} deg: z = {z[0]:.4f} mm, {z[1]:.4f} mm")
```

## Output

Expected: z = 0 for both particles, since the tilt of a plane in a drift has no effect.

Actual:

```text
   0 deg: z = 0.0000 mm, 0.0000 mm
  10 deg: z = 0.0000 mm, -0.9518 mm
  30 deg: z = 0.0000 mm, -3.1164 mm
```

## Impact

The longitudinal position is wrong by x tan(angle) / gamma. The transverse coordinates are correct in static fields.
In time-dependent fields the particles see the wrong phase.

## Suggested fix

Add the mass to `enrg_part` in line 367, but not in line 450, where the kinetic energy is needed (not tested).
