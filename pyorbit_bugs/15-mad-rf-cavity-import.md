# Import of RF cavities from MAD: voltage 1000 times too high, wrong phase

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
- **Phase:** MAD-X adds VOLT sin(2 pi LAG - omega T / c) to the energy, where T = -c dt is positive for a particle
  that arrives *early*. The manual writes this as VOLT sin(2 pi (LAG - HARMON f0 t)). In PyORBIT, z = -beta c dt is
  also positive for an early particle, so omega T / c = 2 pi HARMON z/L and the gain is
  VOLT sin(2 pi LAG - 2 pi HARMON z/L). `RingRF` computes V sin(2 pi HARMON z/L + phase_s). Both agree for
  phase_s = pi - 2 pi LAG. The code leaves out the pi, which reverses the sign of the kick for all particles.
  This includes cavities without `LAG`, for which phase_s must be pi and not 0.

References: MAD-X User's Guide, [RF Cavity](https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/master/doc/latexuguide/elements.tex)
and [canonical variables](https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/master/doc/latexuguide/conventions.tex);
the kick in the tracking of MAD-X: [`ttrf` in `trrun.f90`](https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/master/src/trrun.f90).

## Reproducer

The energy gain of the synchronous particle, and the energy of other particles relative to it. For the latter, `LAG` is 0
or 0.5, where the synchronous particle gains no energy, so that [14](14-ringrf-double-energy-gain.md) has no effect.

```python
import math

from orbit.core.bunch import Bunch
from orbit.teapot import TEAPOT_Lattice

volt, length = 0.010, 2.0  # MV, m


def track(lag, z):
    """Energy gain of the synchronous particle, and of a particle at z relative to it, in keV"""
    with open("rf.mad", "w") as f:
        f.write("d1: drift, l=1.0\n")
        f.write(f"rf: rfcavity, l=0.0, volt={volt}, harmon=1{lag}\n")
        f.write("RING: LINE=(d1,rf,d1)\n")
    lattice = TEAPOT_Lattice()
    lattice.readMAD("rf.mad", "RING")
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(1.0)
    bunch.addParticle(0, 0, 0, 0, z, 0)
    lattice.trackBunch(bunch)
    return (bunch.getSyncParticle().kinEnergy() - 1.0) * 1e6, bunch.dE(0) * 1e6


def mad(lag, z):
    return 1e3 * volt * math.sin(2 * math.pi * (lag - z / length))


print("synchronous particle    PyORBIT [keV]  MAD [keV]")
for lag in (0.1, 0.25):
    print(f"LAG = {lag:<4}              {track(f', lag={lag}', 0)[0]:+13.3f}  {mad(lag, 0):+9.3f}")
print("particle at z = 0.2 m   PyORBIT [keV]  MAD [keV]")
for name, text, lag in (("no LAG    ", "", 0), ("LAG = 0   ", ", lag=0.0", 0), ("LAG = 0.5 ", ", lag=0.5", 0.5)):
    print(f"{name}              {track(text, 0.2)[1]:+13.3f}  {mad(lag, 0.2):+9.3f}")
```

## Output

Expected: both columns agree.

Actual:

```text
synchronous particle    PyORBIT [keV]  MAD [keV]
LAG = 0.1                   -5877.853     +5.878
LAG = 0.25                 -10000.000    +10.000
particle at z = 0.2 m   PyORBIT [keV]  MAD [keV]
no LAG                      +5877.853     -5.878
LAG = 0                     +5877.853     -5.878
LAG = 0.5                   -5877.853     +5.878
```

## Impact

RF voltages from MAD files are 1000 times too high, and all kicks have the wrong sign. Particles are accelerated instead of
decelerated and vice versa, and a bucket that is stable in MAD is unstable in PyORBIT. In a test with the
correct voltage (not part of this reproducer), a proton at 200 MeV in a ring of 100 m, below transition, with 10 kV and
`LAG=0` that starts at z = 5 m reaches z = 49 m after 300 turns. With phase_s = pi, it stays within 5 m for the tested
3000 turns.

The SNS ring example read with `readMAD` has `VOLT=0.0`, so it is not affected.

`readMADX` does not reach this code: it replaces all RF cavities by drifts on purpose
(`py/orbit/parsers/madx_parser.py:772-773`, comment "matrix doesnt exist"), but without a message. The cavities of
`examples/Envelope/inputs/sns_ring.lat` (13.3 kV and 20 kV) are therefore not present in the lattice.

## Suggested fix

```python
volt = params["volt"] * 1.0e-3  # MV -> GV
...
phase_s = math.pi
if "lag" in params:
    phase_s -= params["lag"] * 2.0 * math.pi
```

With these changes the script prints:

```text
synchronous particle    PyORBIT [keV]  MAD [keV]
LAG = 0.1                      +5.878     +5.878
LAG = 0.25                    +10.000    +10.000
particle at z = 0.2 m   PyORBIT [keV]  MAD [keV]
no LAG                         -5.878     -5.878
LAG = 0                        -5.878     -5.878
LAG = 0.5                      +5.878     +5.878
```

This is a change for users who already compensate the factor or the phase in their input files.
