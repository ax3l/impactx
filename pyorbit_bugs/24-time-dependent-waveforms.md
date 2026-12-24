# Waveforms of time_dep: errors at run time and wrong ramps

- **Where:** `py/orbit/time_dep/waveform.py`
- **Who is affected:** users of the classes in the table
- **Status:** confirmed

## What is wrong, and why

| Lines | Class | Problem |
|---|---|---|
| 67 | `SquareRootKickerWaveform` | `sqrt` is not defined (only `math` is imported) |
| 68-69 | `SquareRootKickerWaveform` | `calc` multiplies the *current* kick, so the factors accumulate, as in [23](23-time-dependent-strength.md) |
| 183-184 | `SquareRootWaveformAnti` | the ramp is `sqrt(1 - s) + sf`, it does not contain `si`; correct only for `si - sf = 1` |
| 208-209 | `SquareRootWaveformCorr` | the ramp is `sqrt(s) + sf`: it starts at `sf` and ends at `sf + 1`, and does not contain `si` |
| 251 | `OneTimeKick` | `setturn` is defined inside `__init__`, so the method does not exist |
| 373-376, 393-396 | `JPARC_12`, `JPARC_14` | `syncpart.mass` and `syncpart.gamma` are methods, but are not called |
| 413 | `JPARC_12and14` | `ke0` instead of `self.ke0` |
| 481-483 | `JPARC_21to27` | `map` cannot be indexed in Python 3 |
| 512-597 | `JPARC_21` ... `JPARC_27` | the line that stores the noise value is commented out |

Here `s` is the time from 0 (`ti`) to 1 (`tf`), `si` the initial and `sf` the final strength.

## Reproducer

```python
import math

from orbit.core.bunch import Bunch
from orbit.time_dep import waveform

bunch = Bunch()
bunch.mass(0.93827231)
sync = bunch.getSyncParticle()
sync.kinEnergy(0.4)
with open("noise.dat", "w") as f:
    f.write("0.0 0.0\n1.0 0.1\n")


def square_root_kicker():
    kicker = waveform.SquareRootKickerWaveform()
    kicker.initialize(0.0, 1.0, 1.0, 1.0, 0.0, 0.0)
    values = []
    for _ in range(3):  # three times the same time
        kicker.calc(0.25)
        values.append(kicker.getKx())
    return values


cases = {
    "SquareRootKickerWaveform": square_root_kicker,
    "OneTimeKick": lambda: waveform.OneTimeKick(sync, 1.0, 3, 1.0).setturn(3),
    "JPARC_12": lambda: waveform.JPARC_12(sync, 1.0).getStrength(),
    "JPARC_14": lambda: waveform.JPARC_14(sync, 1.0).getStrength(),
    "JPARC_12and14": lambda: waveform.JPARC_12and14(sync, 1.0, 0.4).getStrength(),
    "JPARC_21to27": lambda: waveform.JPARC_21to27(sync, 1.0, "noise.dat").getStrength(),
    "JPARC_21": lambda: waveform.JPARC_21(sync, 1.0, 0.1).getStrength(),
}
for name, run in cases.items():
    try:
        print(f"{name}: {run()}")
    except (AttributeError, NameError, TypeError) as error:
        print(f"{name}: {type(error).__name__}: {error}")

waveform.sqrt = math.sqrt
print(
    "SquareRootKickerWaveform with sqrt, 3 times at the same time:",
    square_root_kicker(),
)

print("ramps from 5 to 2, at s = <0, 0, 0.25, 0.75, 1, >1")
for name in ("SquareRootWaveformAnti", "SquareRootWaveformCorr", "LinearWaveform"):
    values = []
    for time in (-0.001, 0.0, 0.25, 0.75, 1.0, 1.001):
        sync.time(time)
        ramp = getattr(waveform, name)(sync, 1.0, 0.0, 1.0, 5.0, 2.0)
        values.append(round(ramp.getStrength(), 3))
    print(f"{name}: {values}")
```

## Output

Expected: a number for each class (nothing for `setturn`), three equal values for the kicker, and ramps that
start at 5 and end at 2 without jumps, like `LinearWaveform`.

Actual:

```text
SquareRootKickerWaveform: NameError: name 'sqrt' is not defined
OneTimeKick: AttributeError: 'OneTimeKick' object has no attribute 'setturn'
JPARC_12: TypeError: unsupported operand type(s) for +: 'builtin_function_or_method' and 'float'
JPARC_14: TypeError: unsupported operand type(s) for +: 'builtin_function_or_method' and 'float'
JPARC_12and14: NameError: name 'ke0' is not defined
JPARC_21to27: TypeError: 'map' object is not subscriptable
JPARC_21: AttributeError: 'JPARC_21' object has no attribute 'QFLNoise'
SquareRootKickerWaveform with sqrt, 3 times at the same time: [0.5, 0.25, 0.125]
ramps from 5 to 2, at s = <0, 0, 0.25, 0.75, 1, >1
SquareRootWaveformAnti: [5.0, 3.0, 2.866, 2.5, 2.0, 2.0]
SquareRootWaveformCorr: [5.0, 2.0, 2.5, 2.866, 3.0, 2.0]
LinearWaveform: [5.0, 5.0, 4.25, 2.75, 2.0, 2.0]
```

## Impact

Most cases stop with an exception. The two square root ramps and, once `sqrt` is available, the square root
kicker give wrong values without a warning.

## Suggested fix

- `math.sqrt`; keep the initial kicks in `initialize` and use them in `calc`.
- `strength = (si - sf) * sqrt(1 - s) + sf` (Anti) and `strength = (sf - si) * sqrt(s) + si` (Corr).
- Move `setturn` to the class level, add the missing `()` and `self.`, use `list(map(...))`, and restore the
  commented assignments.

We tested the changes of the kicker only (0.5, 0.5, 0.5 for the three calls).
