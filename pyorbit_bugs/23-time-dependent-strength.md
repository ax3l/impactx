# TIME_DEP_Lattice: the factor of a waveform accumulates from turn to turn

- **Where:** `py/orbit/time_dep/time_dep.py:97-107` (`setParam`), `109-121` (`trackBunchTurns`)
- **Who is affected:** all lattices with time-dependent elements
- **Status:** confirmed

## What is wrong

```python
def setParam(self, node, Kparam, strength):
    if node.hasParam(Kparam):
        paramval = node.getParam(Kparam)
        ...
            paramval = paramval * strength
        node.setParam(Kparam, paramval)
```

`setParam` is called once per turn for each time-dependent node.

## Why it is wrong

The waveforms give the strength relative to the start, for example `LinearMagnetWaveform` goes from `s1` at `t1`
to `s2` at `t2`. The code multiplies the *current* parameter, which already contains the factors of all
previous turns, instead of the original one.

Two smaller points in `trackBunchTurns`:

- `for i in range(turns - 1)` tracks one turn less than set with `setTurns`. The test of the repository
  expects this number (9 turns for `setTurns(10)`), so it may be intended.
- The strength is updated after a turn, so the first turn does not see the waveform.

## Reproducer

A quadrupole with kq = 0.4 and a constant waveform of 0.9.

```python
import logging

from orbit.core.bunch import Bunch
from orbit.teapot import DriftTEAPOT, QuadTEAPOT
from orbit.time_dep.time_dep import TIME_DEP_Lattice
from orbit.time_dep.waveform import ConstantMagnetWaveform

logging.disable(logging.CRITICAL)
strengths = []


class Monitor(DriftTEAPOT):
    def track(self, params):
        strengths.append(round(quad.getParam("kq"), 5))


lattice = TIME_DEP_Lattice("lattice")
quad = QuadTEAPOT("quad")
quad.setLength(0.5)
quad.setParam("kq", 0.4)
monitor = Monitor("monitor")
monitor.setLength(100.0)
lattice.addNode(quad)
lattice.addNode(monitor)
lattice.initialize()
lattice.setLatticeOrder()

waveform = ConstantMagnetWaveform("constant")
waveform.initialize(0.9)
lattice.setTimeDepNode("quad_1", waveform)

bunch = Bunch()
bunch.mass(0.93827231)
bunch.getSyncParticle().kinEnergy(1.0)
bunch.addParticle(0, 0, 0, 0, 0, 0)
lattice.setTurns(6)
lattice.trackBunchTurns(bunch)
print("turns:", len(strengths))
print("kq in each turn:", strengths)
```

## Output

Expected: 6 turns with kq = 0.36.

Actual:

```text
turns: 5
kq in each turn: [0.4, 0.36, 0.324, 0.2916, 0.26244]
```

## Impact

The strength is wrong for every waveform that is not exactly 1, and the error grows exponentially with the
number of turns.

## Suggested fix

Store the original parameters in `setTimeDepNode`, and always multiply these. We did not test a changed
version.
