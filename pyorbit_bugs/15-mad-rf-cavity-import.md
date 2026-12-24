# Import of RF cavities from MAD: voltage 1000 times too high, lag with the wrong sign

- **Where:** `py/orbit/teapot/teapot.py:341-350`
- **Who is affected:** lattices with `RFCAVITY` elements that are read with `readMAD`
- **Status:** confirmed

## What is wrong

```python
volt = 0.0
if "volt" in params:
    volt = params["volt"]
...
phase_s = 0.0
if "lag" in params:
    phase_s = (-1.0) * params["lag"] * 2.0 * math.pi
elem.addRF(harmon, volt, phase_s)
```

## Why it is wrong

- **Voltage:** `VOLT` is in MV in MAD-8 and MAD-X. `RingRFTEAPOT` needs GV (comment in
  `src/teapot/teapotbase.cc`). The value is passed without conversion.
- **Lag:** MAD defines the energy gain as VOLT sin(2 pi (LAG - HARMON f0 t)). A particle ahead of the
  synchronous one has t = -z/(beta c), so the gain is VOLT sin(2 pi LAG + 2 pi HARMON z/L). `RingRF`
  computes V sin(2 pi h z/L + phase_s), so phase_s = +2 pi LAG.

Reference: [MAD-X User's Guide, RF Cavity](https://svn.lal.in2p3.fr/projects/PSPA/madxPSPA/doc/usrguide/Introduction/cavity.html).

## Reproducer

```python
import math

from orbit.core.bunch import Bunch
from orbit.teapot import TEAPOT_Lattice

with open("rf.mad", "w") as f:
    f.write("d1: drift, l=1.0\n")
    f.write("rf: rfcavity, l=0.0, volt=0.010, harmon=1, lag=0.1\n")
    f.write("RING: LINE=(d1,rf,d1)\n")

lattice = TEAPOT_Lattice()
lattice.readMAD("rf.mad", "RING")

bunch = Bunch()
bunch.mass(0.93827231)
bunch.charge(1.0)
bunch.getSyncParticle().kinEnergy(1.0)
lattice.trackBunch(bunch)
gain = (bunch.getSyncParticle().kinEnergy() - 1.0) * 1e6  # keV
print(f"energy gain in the lattice: {gain:+.4g} keV")
print(f"MAD: 10 kV * sin(2 pi 0.1) = {10 * math.sin(0.2 * math.pi):+.4g} keV")
```

## Output

Expected: both lines agree.

Actual:

```text
energy gain in the lattice: -5878 keV
MAD: 10 kV * sin(2 pi 0.1) = +5.878 keV
```

## Impact

RF voltages from MAD files are 1000 times too high. The sign of the lag matters for all values other than
0 and 0.5. The SNS ring example read with `readMAD` has `VOLT=0.0`, so it is not affected.

`readMADX` does not reach this code: it replaces all RF cavities by drifts on purpose
(`py/orbit/parsers/madx_parser.py:772-773`, comment "matrix doesnt exist"), but without a message. The cavities of
`examples/Envelope/inputs/sns_ring.lat` (13.3 kV and 20 kV) are therefore not present in the lattice.

## Suggested fix

```python
volt = params["volt"] * 1.0e-3  # MV -> GV
...
phase_s = params["lag"] * 2.0 * math.pi
```

With these changes the script prints:

```text
energy gain in the lattice: +5.878 keV
MAD: 10 kV * sin(2 pi 0.1) = +5.878 keV
```

This is a change for users who already compensate the factor in their input files.
