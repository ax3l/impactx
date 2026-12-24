# TeapotFieldTrackerNode cannot be imported

- **Where:** `py/orbit/fieldtracker/TeapotFieldTrackerNode.py:18, 30, 40`
- **Who is affected:** users of `TeapotFieldTrackerNode`
- **Status:** confirmed

## What is wrong

```python
from fieldtracker import FieldTracker
...
    def __init__(self, bx, by, ..., b, filename):
        DriftTEAPOT.__init__(self, name)
        self.fieldtracker = FieldTracker(order, bx, by, ..., apflag, b)
...
        self.FieldTracker.trackbunch(bunch)
```

## Why it is wrong

The module is `orbit.core.fieldtracker`. After a fix of the import, the constructor uses the names `name`, `order` and
`apflag`, which are not defined, and does not pass the file name. The method `track` uses the attribute `FieldTracker`
instead of `fieldtracker`, and `trackbunch` instead of `trackBunch`.

## Reproducer

```python
try:
    import orbit.fieldtracker.TeapotFieldTrackerNode
except ImportError as error:
    print(f"{type(error).__name__}: {error}")
```

## Output

Expected: no message.

Actual:

```text
ModuleNotFoundError: No module named 'fieldtracker'
```

## Impact

The class cannot be used. There are no silent wrong results.

## Suggested fix

Import from `orbit.core.fieldtracker`, add the parameter `name`, and pass the arguments that the C++ class expects. The class
itself has the problems of [31](31-field-tracker-momentum.md).
