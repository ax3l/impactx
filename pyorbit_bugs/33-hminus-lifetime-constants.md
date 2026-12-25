# Lifetime of H- in a magnetic field mixes two measurements

- **Where:** `HminusStripping/HminusStripping.cc:284-285` in the extension
  [laser-stripping](https://github.com/PyORBIT-Collaboration/laser-stripping)
- **Who is affected:** users of `HminusStripping`, which removes the first electron in laser stripping
- **Status:** confirmed

## What is wrong

```cpp
double E = E_au*Ea*1e-8;
double A = 7.96e-14;
double C = 44.94;

return ta/((A/E)*exp(C/E));
```

## Why it is wrong

The lifetime in an electric field is `A/E exp(C/E)`. `A` and `C` are fits to the same measurement and have to be used
together:

| Measurement | A [1e-14 s MV/cm] | C [MV/cm] |
|---|---|---|
| Stinson et al., Nucl. Instrum. Methods 74, 333 (1969) | 7.96 | 42.56 |
| Jason et al., IEEE Trans. Nucl. Sci. 28, 2703 (1981) | 2.47 | 44.94 |
| Keating et al., Phys. Rev. A 52, 4547 (1995) | 3.073 | 44.14 |

The code uses `A` of the first and `C` of the second measurement. The constants of these two are listed in M. A. Furman,
[LBNL-42722](https://escholarship.org/content/qt8h71d7nm/qt8h71d7nm.pdf).

## Reproducer

The extension needs the former version of PyORBIT. This script compiles only the function with the constants, from the
source code of the extension. It needs a C++ compiler.

```python
import ctypes
import math
import os
import re
import subprocess
import tempfile

repository = os.environ.get("LASER_STRIPPING", "laser-stripping")
with open(os.path.join(repository, "HminusStripping/HminusStripping.cc")) as f:
    source = f.read()
body = re.search(r"double HminusStripping::Gamma\(double E_au\)\s*(\{.*?\n\})", source, re.S)

with tempfile.TemporaryDirectory() as folder:
    code, library = os.path.join(folder, "gamma.cc"), os.path.join(folder, "gamma.so")
    with open(code, "w") as f:
        f.write('#include <cmath>\nextern "C" double Gamma(double E_au) ' + body.group(1))
    subprocess.run(["c++", "-shared", "-fPIC", "-o", library, code], check=True)
    gamma = ctypes.CDLL(library).Gamma
gamma.argtypes, gamma.restype = [ctypes.c_double], ctypes.c_double

atomic_time = 2.418884326505e-17  # s
atomic_field = 5.14220642e3  # MV/cm
measurements = {"Stinson": (7.96, 42.56), "Jason": (2.47, 44.94), "Keating": (3.073, 44.14)}

print("field [MV/cm]  lifetime [s]: PyORBIT " + "".join(f"{m:>11}" for m in measurements))
for field in [2.0, 3.0, 5.0]:
    lifetime = atomic_time / gamma(field / atomic_field)
    expected = [a * 1e-14 / field * math.exp(c / field) for a, c in measurements.values()]
    print(f"{field:13.1f} {lifetime:22.3e} " + "".join(f"{e:11.3e}" for e in expected))
```

## Output

Expected: a lifetime close to the ones of the measurements.

Actual:

```text
field [MV/cm]  lifetime [s]: PyORBIT     Stinson      Jason    Keating
          2.0              2.283e-04   6.945e-05  7.084e-05  5.908e-05
          3.0              8.502e-08   3.846e-08  2.638e-08  2.514e-08
          5.0              1.275e-10   7.919e-11  3.955e-11  4.193e-11
```

## Impact

The lifetime is 1.6 to 3.9 times longer than in the three measurements. The ions lose their electron later and in a
higher field, which changes the predicted angular spread of the atoms. For beam lines without a laser, the predicted
losses by magnetic stripping are too small by the same factor.

## Suggested fix

Use both constants of the same measurement, e.g., `A = 3.073e-14` and `C = 44.14` of the latest one.
