# Ring RF nodes: z is not rescaled when the synchronous particle is accelerated

- **Where:** `src/orbit/RFCavities/Harmonic_Cav.cc:81-114`, used by the accelerating nodes in
  `py/orbit/rf_cavities/RFNode.py`
- **Who is affected:** rings with acceleration, for example rapid-cycling synchrotrons
- **Status:** confirmed

## What is wrong

```cpp
double adiabat  = gammaold * betaold / (gammanew * betanew);

for(int i = 0; i < bunch->getSize(); i++)
{
  phase = -ZtoPhi * arr[i][4];
  dERF  = bunch->getCharge()* RFVoltage * sin(RFHNum * phase + RFPhase);
  arr[i][5] += dERF - dESync;
  arr[i][1] *= adiabat;
  arr[i][3] *= adiabat;
}
```

## Why it is wrong

A thin cavity does not change the arrival time of a particle. z is a distance, z = -beta c (t - t_s), so when
beta of the synchronous particle changes from `betaold` to `betanew`, z has to be multiplied by
betanew/betaold. The transverse momenta are rescaled in the same place (`adiabat`), and the RF gaps for
linacs rescale z (`BaseRfGap.cc:93`: `bunch->z(i) = bunch->z(i) * beta_out / beta`).

`RingRF` in `src/teapot/teapotbase.cc` also rescales xp and yp but not z (by reading).

Without this, the area in (z, dE) is constant instead of the area in (t, dE), which is the
invariant of longitudinal motion during acceleration.

## Reproducer

A small bunch at the synchronous phase, accelerated from 0.18 to 3 GeV, and the same with z rescaled in the
script.

```python
import math

import numpy as np
from orbit.core.bunch import Bunch
from orbit.core.rfcavities import Harmonic_Cav
from orbit.teapot_base import TPB

c, length, voltage, phase = 299792458.0, 248.0, 4e-3, 20.0  # m/s, m, GV, degrees
z_to_phi = 2 * math.pi / length
gain = voltage * math.sin(math.radians(phase))
n = 300


def accelerate(rescale):
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    sync = bunch.getSyncParticle()
    sync.kinEnergy(0.18)
    rng = np.random.default_rng(1)
    for z, dE in zip(rng.normal(0, 0.5, n), rng.normal(0, 1e-4, n)):
        bunch.addParticle(0, 0, 0, 0, z, dE)
    cavity = Harmonic_Cav(z_to_phi, gain, 1, voltage, phase)

    def emittances():
        z = [bunch.z(i) for i in range(n)]
        dE = [bunch.dE(i) for i in range(n)]
        area = math.sqrt(np.linalg.det(np.cov(z, dE)))
        return np.array([area, area / (sync.beta() * c)])

    start = emittances()
    while sync.kinEnergy() < 3.0:
        TPB.drift(bunch, length)
        beta_old = sync.beta()
        sync.kinEnergy(sync.kinEnergy() + gain)
        cavity.trackBunch(bunch)
        if rescale:
            for i in range(n):
                bunch.z(i, bunch.z(i) * sync.beta() / beta_old)
    return emittances() / start


print("emittance at 3 GeV / emittance at 0.18 GeV   (z, dE)  (t, dE)")
for name, rescale in (("PyORBIT", False), ("z rescaled in the script", True)):
    ratio_z, ratio_t = accelerate(rescale)
    print(f"{name:43s} {ratio_z:8.4f} {ratio_t:8.4f}")
```

## Output

Expected: the emittance in (t, dE) is constant.

Actual:

```text
emittance at 3 GeV / emittance at 0.18 GeV   (z, dE)  (t, dE)
PyORBIT                                       0.9999   0.5601
z rescaled in the script                      1.7848   0.9999
```

## Impact

The longitudinal emittance shrinks artificially by beta_start/beta_end, here to 56 %. The bunch length and
the energy spread are each too small by the square root of this factor. There is no effect without
acceleration, for example in the SNS accumulator ring.

## Suggested fix

In `Harmonic_Cav.cc`, next to the transverse momenta:

```cpp
arr[i][4] *= betanew / betaold;
```

With this change the first line of the output becomes correct (the second one then rescales twice):

```text
emittance at 3 GeV / emittance at 0.18 GeV   (z, dE)  (t, dE)
PyORBIT                                       1.7848   0.9999
z rescaled in the script                      3.1859   1.7847
```
