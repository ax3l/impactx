# Rotation of field sources: the fields are not rotated

- **Where:** `src/utils/field_sources/ShiftedFieldSource.cc:164, 165`
- **Who is affected:** all field sources (`DipoleFieldSource`, `QuadFieldSource`, `LoopFieldSource`,
  `MagnetFieldSourceGrid3D`) with a rotation in `transormfMatrix`
- **Status:** confirmed

## What is wrong

```cpp
for(int ind_x; ind_x < 3; ind_x++){
    for(int ind_y; ind_y < 3; ind_y++){
        coordTransformM3x3->getArray()[ind_x][ind_y] = coordTransformM4x4->getArray()[ind_x][ind_y];
    }
}
```

## Why it is wrong

`ind_x` and `ind_y` are not initialized, so the behavior is undefined. The compiler can remove the loops. Then
`coordTransformM3x3`, which transforms the components of the fields back to the outer system, stays the unit matrix.
The position of a particle is transformed with the rotation, but the direction of the field is not.

## Reproducer

The field of a dipole along y is evaluated in its center, after a rotation around z.

```python
import math

from orbit.core.field_sources import DipoleFieldSource
from orbit.core.orbit_utils import Matrix

for angle in (0.0, 30.0, 90.0):
    dipole = DipoleFieldSource()
    dipole.sizesXYZ(1.0, 1.0, 1.0)
    dipole.fieldsXYZ(0.0, 1.0, 0.0)

    # from the outer to the inner coordinates
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    matrix = Matrix(4, 4)
    matrix.unit()
    matrix.set(0, 0, c)
    matrix.set(0, 1, s)
    matrix.set(1, 0, -s)
    matrix.set(1, 1, c)
    dipole.transormfMatrix(matrix)

    bx, by = dipole.getFields(0.0, 0.0, 0.0)[3:5]
    print(f"{angle:4.0f} deg: Bx, By = {bx:.3f}, {by:.3f} T, expected {0.0 - s:.3f}, {c:.3f} T")
```

## Output

Expected: the field turns with the magnet.

Actual:

```text
   0 deg: Bx, By = 0.000, 1.000 T, expected 0.000, 1.000 T
  30 deg: Bx, By = 0.000, 1.000 T, expected -0.500, 0.866 T
  90 deg: Bx, By = 0.000, 1.000 T, expected -1.000, 0.000 T
```

## Impact

Wrong direction of the field in magnets that are rolled or tilted, for example a skew quadrupole from a rotated
`QuadFieldSource`. The result may depend on the compiler. Shifts without a rotation, as in the examples
of the repository, are not affected.

## Suggested fix

Start both loops at 0 (not tested).
