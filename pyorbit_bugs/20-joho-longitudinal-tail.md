# JohoLongitudinal: AttributeError with a tail

- **Where:** `py/orbit/injection/joho.py:90-91`
- **Who is affected:** `JohoLongitudinal` with `tailfraction > 0`
- **Status:** confirmed

## What is wrong

```python
self.tailfraction = tailfraction
self.tailfactor = tailfactor
...
if self.tailfraction > 0.0:
    if random.random() < self.tailfraction:
        zinj *= self.ltailfraction
        dEinj *= self.ltailfraction
```

## Why it is wrong

There is no attribute `ltailfraction`. The meaning of the parameters (and the transverse class) shows that
the coordinates should be multiplied by `tailfactor`.

## Reproducer

```python
import random

from orbit.injection.joho import JohoLongitudinal

random.seed(1)
# order, zlim, dElim, nlongbunches, deltazbunch, deltaznotch, tailfraction, tailfactor
distribution = JohoLongitudinal(1, 1.0, 1.0, 0, 0, 0, 0.5, 2.0)
try:
    z = [abs(distribution.getCoordinates()[0]) for _ in range(1000)]
    print(f"largest |z| = {max(z):.2f}")
except AttributeError as error:
    print("AttributeError:", error)
```

## Output

Expected: a largest |z| between 1 (limit without tail) and 2 (limit with tail).

Actual:

```text
AttributeError: 'JohoLongitudinal' object has no attribute 'ltailfraction'
```

## Impact

The option cannot be used. There are no silent wrong results.

## Suggested fix

Replace `self.ltailfraction` by `self.tailfactor`. With this change the script prints:

```text
largest |z| = 1.98
```
