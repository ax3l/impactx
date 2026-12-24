# Virtual accelerator: the BPM phase changes in the wrong direction with the arrival time

- **Where:** virtual-accelerator, `virtaccl/PyORBIT_Model/pyorbit_va_nodes.py:116` (`BPMclass`)
- **Who is affected:** time-of-flight and phase scan applications that read `phi_avg`
- **Status:** confirmed

## What is wrong

```python
phase_coeff = 2 * math.pi / (sync_beta * 2.99792458e8 / rf_freq)
sync_phase = sync_part.time() * rf_freq * 2 * math.pi
...
phi_avg = (phase_coeff * z_avg + sync_phase) % (2 * math.pi) - math.pi
```

## Why it is wrong

`sync_phase` grows with the arrival time of the synchronous particle. The bunch center arrives at
t = t_sync - z_avg/(beta c), because z > 0 is ahead in PyORBIT. The phase of the bunch is therefore
`sync_phase - phase_coeff * z_avg`. With the plus sign, a bunch that is late because of a lower energy gets a
smaller phase, while the same delay of the synchronous particle gives a larger phase.

## Reproducer

Needs the virtual accelerator in the Python path (no EPICS server is started). One particle with an energy offset
flies 1 m to a BPM. The expected phase follows from its time of flight.

```python
import math

from orbit.core.bunch import Bunch
from orbit.teapot import DriftTEAPOT
from virtaccl.PyORBIT_Model.pyorbit_va_nodes import BPMclass

c, mass, energy, frequency, length = 299792458.0, 0.939294, 2.5e-3, 402.5e6, 1.0
print("dE [keV]  BPM phase [deg]  2 pi f t [deg]")
for dE in (-2e-5, 0.0, 2e-5):
    bunch = Bunch()
    bunch.mass(mass)
    bunch.charge(-1.0)
    bunch.getSyncParticle().kinEnergy(energy)
    bunch.addParticle(0, 0, 0, 0, 0, dE)
    drift = DriftTEAPOT("drift")
    drift.setLength(length)
    drift.trackBunch(bunch)
    bpm = BPMclass("BPM", frequency)
    bpm.track({"bunch": bunch, "beam_current": 1.0, "initial_particle_number": 1})

    beta = math.sqrt(1 - 1 / (1 + (energy + dE) / mass) ** 2)
    expected = math.degrees(2 * math.pi * frequency * length / (beta * c)) % 360 - 180
    print(
        f"{dE * 1e6:+8.0f}  {math.degrees(bpm.getPhaseAvg()):15.2f}  {expected:14.2f}"
    )
```

## Output

Expected: both columns agree (up to second order in dE, less than 1 degree).

Actual:

```text
dE [keV]  BPM phase [deg]  2 pi f t [deg]
     -20           -48.73            4.48
      +0           -22.13          -22.13
     +20             4.16          -48.41
```

## Impact

The measured phase has the right value for a bunch that follows the design, but responds with the wrong sign to
energy errors and to errors of RF phases and amplitudes. Time-of-flight energy measurements get the opposite sign of
the deviation.

## Suggested fix

```python
phi_avg = (sync_phase - phase_coeff * z_avg) % (2 * math.pi) - math.pi
```

If the readout of the real machine has the opposite sign convention, both terms should change sign together. We
checked the formula by hand with the numbers above: it only exchanges the first and the last value.
