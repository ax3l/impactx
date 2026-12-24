# rootTWaveform: a misplaced parenthesis changes the amplitude

- **Where:** `py/orbit/kickernodes/waveforms.py:28`
- **Who is affected:** injection kickers with `rootTWaveform` and a final amplitude other than 0
- **Status:** confirmed

## What is wrong

```python
amp = self.startamp - self.endamp
factor = amp * (1.0 - math.sqrt(time / self.duration) + self.endamp)
if time > self.duration:
    factor = self.endamp
```

## Why it is wrong

The waveform should go from `startamp` at t = 0 to `endamp` at t = `duration`:
`amp * (1 - sqrt(t/duration)) + endamp`. In the code `endamp` is inside the parenthesis and is multiplied by
`amp`.

## Reproducer

```python
import math

from orbit.core.bunch import Bunch
from orbit.kickernodes.waveforms import rootTWaveform

bunch = Bunch()
sync = bunch.getSyncParticle()
duration, start, end = 1e-3, 1.0, 0.5
waveform = rootTWaveform(sync, 248.0, duration, start, end)
print("t/duration  strength  expected")
for fraction in (0.0, 0.25, 0.9999, 1.1):
    sync.time(fraction * duration)
    expected = (start - end) * (1 - math.sqrt(min(fraction, 1.0))) + end
    print(f"{fraction:10.4f}  {waveform.getStrength():8.4f}  {expected:8.4f}")
```

## Output

Expected: the last two columns agree.

Actual:

```text
t/duration  strength  expected
    0.0000    0.7500    1.0000
    0.2500    0.5000    0.7500
    0.9999    0.2500    0.5000
    1.1000    0.5000    0.5000
```

## Impact

The painting bump has the wrong amplitude from the first turn on, and jumps at the end of the ramp. For
`endamp = 0` the formula is correct.

## Suggested fix

```python
factor = amp * (1.0 - math.sqrt(time / self.duration)) + self.endamp
```

With this change the script prints:

```text
t/duration  strength  expected
    0.0000    1.0000    1.0000
    0.2500    0.7500    0.7500
    0.9999    0.5000    0.5000
    1.1000    0.5000    0.5000
```
