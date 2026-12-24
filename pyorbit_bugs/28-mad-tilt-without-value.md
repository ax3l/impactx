# Import from MAD: AttributeError for TILT without a value

- **Where:** `py/orbit/teapot/teapot.py:254, 278, 288, 298`
- **Who is affected:** MAD files with bends, quadrupoles, sextupoles or octupoles that have `TILT` without a value
- **Status:** confirmed

## What is wrong

```python
if tilt:
    if tiltAngle == None:
        tiltAngle = math.math.pi / 4.0
```

## Why it is wrong

The module `math` has no attribute `math`; it must be `math.pi`. In MAD-8, `TILT` without a value means the angle
that makes a skew element, which this code should set.

## Reproducer

```python
import math

from orbit.teapot import TEAPOT_Lattice

for kind, strength, poles in (
    ("quadrupole", "k1", 4),
    ("sextupole", "k2", 6),
    ("octupole", "k3", 8),
):
    with open("tilt.mad", "w") as f:
        f.write("d1: drift, l=1.0\n")
        f.write(f"e1: {kind}, l=0.1, {strength}=1.0, tilt\n")
        f.write("RING: LINE=(d1,e1,d1)\n")
    lattice = TEAPOT_Lattice()
    try:
        lattice.readMAD("tilt.mad", "RING")
        angle = lattice.getNodes()[1].getParam("tilt")
        print(f"{kind}: tilt = {angle:.4f}, expected {math.pi / poles:.4f}")
    except AttributeError as error:
        print(f"{kind}: AttributeError: {error}")
```

## Output

Expected: the tilt angles pi/4, pi/6 and pi/8.

Actual:

```text
quadrupole: AttributeError: module 'math' has no attribute 'math'
sextupole: AttributeError: module 'math' has no attribute 'math'
octupole: AttributeError: module 'math' has no attribute 'math'
```

## Impact

The lattice cannot be read. There are no silent wrong results.

## Suggested fix

Replace `math.math.pi` by `math.pi` in the four lines. With this change the script prints:

```text
quadrupole: tilt = 0.7854, expected 0.7854
sextupole: tilt = 0.5236, expected 0.5236
octupole: tilt = 0.3927, expected 0.3927
```
