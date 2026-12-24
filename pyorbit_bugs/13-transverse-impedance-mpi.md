# Transverse impedance: the kick depends on the number of MPI processes

- **Where:** `src/orbit/Impedances/TImpedance.cc:275-279`
- **Who is affected:** all parallel runs with `TImpedance`
- **Status:** confirmed

## What is wrong

```cpp
zGrid->binBunchSmoothedMoment(0, bunch, _xCentroid);
zGrid->binBunchSmoothedMoment(1, bunch, _xpCentroid);
zGrid->binBunchSmoothedMoment(2, bunch, _yCentroid);
zGrid->binBunchSmoothedMoment(3, bunch, _ypCentroid);
zGrid->synchronizeMPI(bunch->getMPI_Comm_Local());
```

## Why it is wrong

`synchronizeMPI` sums the values of the grid itself (the density) over the processes. The four arrays with the
dipole moments are separate arrays, filled from the local particles only. They are what the kick is
computed from.

## Reproducer

Needs PyORBIT3 with MPI (`-C setup-args="-DUSE_MPI=mpich"`). The same bunch is distributed over the
processes. Run with

```bash
mpiexec -n 1 python 13.py
mpiexec -n 2 python 13.py
```

```python
import numpy as np
from orbit.core import orbit_mpi
from orbit.core.bunch import Bunch
from orbit.core.impedances import LImpedance, TImpedance

comm = orbit_mpi.mpi_comm.MPI_COMM_WORLD
rank, size = orbit_mpi.MPI_Comm_rank(comm), orbit_mpi.MPI_Comm_size(comm)
n, length, bins = 8000, 248.0, 64
z = np.random.default_rng(1).normal(0, 15.0, n)


def make_bunch():
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.macroSize(1e14 / n)
    bunch.getSyncParticle().kinEnergy(1.0)
    for i in range(rank, n, size):
        bunch.addParticle(1e-3, 0, 0, 0, float(z[i]), 0)
    return bunch


transverse = TImpedance(length, 1, bins, 1, 0)
transverse.assignLatFuncs(0.2, 0.0, 10.0, 0.2, 0.0, 10.0)
values = [complex(1e4, -1e5)] * (bins // 2)
transverse.assignImpedance("X", values, values)
bunch = make_bunch()
transverse.trackBunch(bunch)
xp = sum(bunch.xp(i) for i in range(bunch.getSize())) / bunch.getSize()

longitudinal = LImpedance(length, 1, bins)
longitudinal.assignImpedance([complex(10.0, 0.0)] * (bins // 2 - 1))
bunch = make_bunch()
longitudinal.trackBunch(bunch)
dE = sum(bunch.dE(i) for i in range(bunch.getSize())) / bunch.getSize()

if rank == 0:
    print(
        f"{size} processes: mean xp = {xp:.2e} (transverse), dE = {dE:.2e} GeV (longitudinal)"
    )
```

## Output

Expected: the same kicks for 1 and 2 processes (up to small statistical differences between the
processes).

Actual:

```text
1 processes: mean xp = -5.26e-06 (transverse), dE = -1.08e-06 GeV (longitudinal)
2 processes: mean xp = -2.63e-06 (transverse), dE = -1.08e-06 GeV (longitudinal)
```

## Impact

The coherent force is divided by the number of processes. With many processes the impedance practically
has no effect, and instabilities are missed.

## Suggested fix

Sum the four arrays over the processes, for example

```cpp
for (double* moment : {_xCentroid, _xpCentroid, _yCentroid, _ypCentroid}) {
    ORBIT_MPI_Allreduce(MPI_IN_PLACE, moment, _nBins, MPI_DOUBLE, MPI_SUM,
                        bunch->getMPI_Comm_Local()->comm);
}
```

(or with a separate receive buffer, as in `Grid1D::synchronizeMPI`). With this change the script prints:

```text
1 processes: mean xp = -5.26e-06 (transverse), dE = -1.08e-06 GeV (longitudinal)
2 processes: mean xp = -5.26e-06 (transverse), dE = -1.08e-06 GeV (longitudinal)
```
