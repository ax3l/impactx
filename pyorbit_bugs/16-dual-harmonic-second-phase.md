# Dual harmonic cavity: the first phase is used in the second harmonic

- **Where:** `src/orbit/RFCavities/Dual_Harmonic_Cav.cc:128`
- **Who is affected:** `Dual_Harmonic_Cav` with different phases for the two harmonics
- **Status:** confirmed

## What is wrong

```cpp
dERF = bunch->getCharge()* RFVoltage * (sin(phase) - sin(RFPhase)
     - RatioVoltage * ( sin(RFPhase + RatioRFHNum * (phase - RFPhase)) - sin(RFPhase2) ));
```

## Why it is wrong

The energy gain in a dual harmonic system, relative to the synchronous particle, is

    dE = q V [ sin(phi) - sin(phi1) - r ( sin(phi2 + (h2/h1) (phi - phi1)) - sin(phi2) ) ]

(for example S. Y. Lee, *Accelerator Physics*, section on double rf systems). At phi = phi1 it must be 0.
In the code the first sine of the second harmonic contains phi1 (`RFPhase`) instead of phi2
(`RFPhase2`), so at phi = phi1 there is a constant rest -q V r (sin phi1 - sin phi2).

## Reproducer

Kick at the synchronous phase of the first harmonic.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.rfcavities import Dual_Harmonic_Cav

z_to_phi = 2 * math.pi / 248.0
voltage, ratio = 1e-3, 0.5  # GV
print("phase 1  phase 2  dE at the synchronous phase [keV]")
for phase1, phase2 in ((0, 0), (20, 20), (20, -30), (0, -90)):
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(1.0)
    bunch.addParticle(0, 0, 0, 0, -math.radians(phase1) / z_to_phi, 0)
    cavity = Dual_Harmonic_Cav(z_to_phi, 1, 2, voltage, ratio, phase1, phase2)
    cavity.trackBunch(bunch)
    print(f"{phase1:7d}  {phase2:7d}  {bunch.dE(0) * 1e6:+.3f}")
```

## Output

Expected: 0 in all cases.

Actual:

```text
phase 1  phase 2  dE at the synchronous phase [keV]
      0        0  +0.000
     20       20  +0.000
     20      -30  -421.010
      0      -90  -500.000
```

## Impact

With different phases, the second harmonic has the wrong phase, and the bunch gets a constant energy change
per turn that the synchronous particle does not have. With equal phases there is no effect.

## Suggested fix

Replace the first `RFPhase` inside the second harmonic by `RFPhase2`. With this change the script prints:

```text
phase 1  phase 2  dE at the synchronous phase [keV]
      0        0  +0.000
     20       20  +0.000
     20      -30  +0.000
      0      -90  +0.000
```
