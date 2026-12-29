# Barrier cavity: the charge of the bunch is missing

- **Where:** `src/orbit/RFCavities/Barrier_Cav.cc:121, 128`
- **Who is affected:** `Barrier_Cav`, `Barrier_RFNode` and `TimeDep_Barrier_RFNode` with a charge other than +1
- **Status:** confirmed

## What is wrong

```cpp
arg = OrbitConst::PI * (phase - RFPhasep) / (2.0 * dRFPhasep);
dERF = RFVoltage * cos(arg);
...
dERF = -RFVoltage * cos(arg);
```

## Why it is wrong

A particle with the charge q gains the energy q V in the voltage V. The other cavities multiply with the charge, for
example `Harmonic_Cav.cc:109`:

```cpp
dERF  = bunch->getCharge()* RFVoltage * sin(RFHNum * phase + RFPhase);
```

The parameter has the same name and the same description in all of these classes ("RF cavity voltage in GeV"), so
the voltage of the barrier cavity is not an energy gain that already contains the charge.

## Reproducer

Kick at the center of the positive barrier, compared with the peak of a harmonic cavity with the same voltage.

```python
import math

from orbit.core.bunch import Bunch
from orbit.core.rfcavities import Barrier_Cav, Harmonic_Cav

z_to_phi = 2 * math.pi / 248.0
voltage = 1e-5  # GV
z = -math.radians(90) / z_to_phi  # at a phase of 90 degrees
print("charge  Barrier_Cav [keV]  Harmonic_Cav [keV]  q V [keV]")
for charge in (1, -1, 2, 28):
    gain = []
    for cavity in (
        Barrier_Cav(z_to_phi, voltage, 90.0, -90.0, 30.0, 30.0),
        Harmonic_Cav(z_to_phi, 0.0, 1, voltage, 0.0),
    ):
        bunch = Bunch()
        bunch.mass(0.93827231)
        bunch.charge(charge)
        bunch.getSyncParticle().kinEnergy(1.0)
        bunch.addParticle(0, 0, 0, 0, z, 0)
        cavity.trackBunch(bunch)
        gain.append(bunch.dE(0) * 1e6)
    print(f"{charge:6d}  {gain[0]:+17.3f}  {gain[1]:+18.3f}  {charge * voltage * 1e6:+9.3f}")
```

## Output

Expected: all columns agree.

Actual:

```text
charge  Barrier_Cav [keV]  Harmonic_Cav [keV]  q V [keV]
     1            +10.000             +10.000    +10.000
    -1            +10.000             -10.000    -10.000
     2            +10.000             +20.000    +20.000
    28            +10.000            +280.000   +280.000
```

## Impact

For H- the kicks have the wrong sign, so barriers that should keep the particles in the bucket push them out of it. For ions
with a higher charge the kicks are too small by the factor q. Protons are not affected.

## Suggested fix

Multiply both kicks with `bunch->getCharge()`. With this change the script prints:

```text
charge  Barrier_Cav [keV]  Harmonic_Cav [keV]  q V [keV]
     1            +10.000             +10.000    +10.000
    -1            -10.000             -10.000    -10.000
     2            +20.000             +20.000    +20.000
    28           +280.000            +280.000   +280.000
```
