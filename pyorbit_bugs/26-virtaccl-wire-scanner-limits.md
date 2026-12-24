# Virtual accelerator: the wire scanner histogram loses particles of an off-axis beam

- **Where:** virtual-accelerator, `virtaccl/PyORBIT_Model/pyorbit_va_nodes.py:182-184, 188-190` (`WSclass`)
- **Who is affected:** wire scanner profiles, if the whole beam is on one side of the axis
- **Status:** confirmed

## What is wrong

```python
x_limits = np.array([np.min(x_array), np.max(x_array)]) * 1.1
x_bin_edges = np.linspace(x_limits[0], x_limits[1], bin_number + 1)
x_hist, x_bins = np.histogram(x_array, bins=x_bin_edges)
```

## Why it is wrong

The factor 1.1 should add a margin on both sides. This works if the minimum is negative and the maximum
positive. If both are positive, the lower limit moves *into* the beam (and the same with the upper limit if both are
negative), and `np.histogram` ignores the particles outside of the edges.

## Reproducer

Needs the virtual accelerator in the Python path (no EPICS server is started).

```python
import random

from orbit.core.bunch import Bunch
from virtaccl.PyORBIT_Model.pyorbit_va_nodes import WSclass

random.seed(1)
n = 10000
print("center x [mm]  particles in the histogram")
for center in (0.0, 5.0, -5.0):
    bunch = Bunch()
    bunch.mass(0.939294)
    bunch.getSyncParticle().kinEnergy(2.5e-3)
    for _ in range(n):
        bunch.addParticle(center * 1e-3 + random.uniform(-1e-3, 1e-3), 0, 0.0, 0, 0, 0)
    scanner = WSclass("WS")
    scanner.track({"bunch": bunch})
    count = scanner.getParam("x_histogram")[:, 1].sum()
    print(f"{center:13.1f}  {count:.0f} of {n}")
```

## Output

Expected: all 10000 particles in each case.

Actual:

```text
center x [mm]  particles in the histogram
          0.0  10000 of 10000
          5.0  7995 of 10000
         -5.0  7914 of 10000
```

## Impact

One side of the profile is cut off. `x_avg` and `x_sigma` are computed from all particles and are correct.

## Suggested fix

Add the margin relative to the width of the beam:

```python
margin = 0.05 * (np.max(x_array) - np.min(x_array))
x_bin_edges = np.linspace(
    np.min(x_array) - margin, np.max(x_array) + margin, bin_number + 1
)
```
