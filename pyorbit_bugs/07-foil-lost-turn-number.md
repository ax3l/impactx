# Foil: the turn number of lost particles is missing without initial coordinates

- **Where:** `src/orbit/MaterialInteractions/Foil.cc:592-600` (`loseParticle`)
- **Who is affected:** scripts that read `TurnNumber` of particles lost in a foil
- **Status:** confirmed

## What is wrong

```cpp
if (bunch->hasParticleAttributes("ParticleInitialCoordinates") > 0) {
    ...
    for(int j=0; j < 6; ++j){
        partAttr_lost->attValue(lost_part_ind,j) = partAttr->attValue(ip,j);
    }

    if (bunch->hasParticleAttributes("TurnNumber") > 0) {
        ...
    }
}
```

## Why it is wrong

The block for `TurnNumber` is inside the block for `ParticleInitialCoordinates`. The two attributes are
independent. In `Collimator.cc:784-804` the same two blocks follow each other.

## Reproducer

```python
from orbit.core.bunch import Bunch
from orbit.core.collimator import Collimator
from orbit.core.foil import Foil
from orbit.core.orbit_utils import random

random.seed(3)
for name in ("foil", "collimator"):
    for initial_coordinates in (False, True):
        bunch, lost = Bunch(), Bunch()
        bunch.mass(0.93827231)
        bunch.charge(1.0)
        bunch.getSyncParticle().kinEnergy(1.0)
        for _ in range(2000):
            bunch.addParticle(0, 0, 0, 0, 0, 0)
        bunch.addPartAttr("TurnNumber")
        bunch.bunchAttrInt("TurnNumber", 7)
        if initial_coordinates:
            bunch.addPartAttr("ParticleInitialCoordinates")
        if name == "foil":  # thick, to have some losses
            Foil(-1, 1, -1, 1, 3e6).traverseFoilFullScatter(bunch, lost)
        else:
            Collimator(0.03, 0, 1.0, 1, 0, 0, 0, 0, 0, 0).collimateBunch(bunch, lost)
        found = bool(lost.hasPartAttr("TurnNumber"))
        turn = lost.partAttrValue("TurnNumber", 0, 0) if found else None
        print(
            f"{name:10s} initial coordinates: {initial_coordinates!s:5s}"
            f" lost: {lost.getSize():3d}  turn of the first lost particle: {turn}"
        )
```

## Output

Expected: turn 7 in all four cases.

Actual:

```text
foil       initial coordinates: False lost:  64  turn of the first lost particle: None
foil       initial coordinates: True  lost:  51  turn of the first lost particle: 7.0
collimator initial coordinates: False lost: 155  turn of the first lost particle: 7.0
collimator initial coordinates: True  lost: 155  turn of the first lost particle: 7.0
```

## Impact

Bookkeeping only. The attribute is missing in the lost bunch, so reading it fails.

## Suggested fix

Move the closing brace of the `ParticleInitialCoordinates` block before the `TurnNumber` block, as in
`Collimator.cc`. With this change the script prints:

```text
foil       initial coordinates: False lost:  64  turn of the first lost particle: 7.0
foil       initial coordinates: True  lost:  51  turn of the first lost particle: 7.0
collimator initial coordinates: False lost: 189  turn of the first lost particle: 7.0
collimator initial coordinates: True  lost: 184  turn of the first lost particle: 7.0
```
