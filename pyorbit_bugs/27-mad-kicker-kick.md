# Import of HKICKER and VKICKER from MAD: the attribute KICK is ignored

- **Where:** `py/orbit/teapot/teapot.py:321-333`, `py/orbit/parsers/madx_parser.py:766-767`
- **Who is affected:** lattices with `HKICKER` or `VKICKER` elements with a strength
- **Status:** confirmed

## What is wrong

```python
if madElem.getType().lower() == "hkicker" or madElem.getType().lower() == "hkick":
    elem = KickTEAPOT(madElem.getName())
    hkick = 0.0
    if "hkick" in params:
        hkick = params["hkick"]
    elem.addParam("kx", hkick)
```

and the same with `vkick` for `vkicker`. The parser for MAD-X changes both types to `kicker`, which also needs
`hkick` and `vkick`.

## Why it is wrong

In MAD-8 and MAD-X the strength of `HKICKER` and `VKICKER` is the attribute `KICK`, for example
`HK1: HKICKER, KICK=0.001;`. Only the combined `KICKER` has `HKICK` and `VKICK`.

Reference: [MAD-X User's Guide, Closed Orbit Correctors](https://svn.lal.in2p3.fr/projects/PSPA/madxPSPA/doc/usrguide/Introduction/kickers.html).

## Reproducer

```python
from orbit.core.bunch import Bunch
from orbit.teapot import TEAPOT_Lattice

with open("kickers.mad", "w") as f:
    f.write("d1: drift, l=1.0\n")
    f.write("h1: hkicker, l=0.0, kick=0.001\n")
    f.write("v1: vkicker, l=0.0, kick=0.002\n")
    f.write("RING: LINE=(d1,h1,v1,d1)\n")
with open("kickers.seq", "w") as f:
    f.write("h1: hkicker, l:= 0.0, kick:= 0.001;\n")
    f.write("v1: vkicker, l:= 0.0, kick:= 0.002;\n")
    f.write("ring: sequence, l = 3.0;\n")
    f.write("h1, at = 1.0;\n")
    f.write("v1, at = 2.0;\n")
    f.write("endsequence;\n")

for name in ("readMAD", "readMADX"):
    lattice = TEAPOT_Lattice()
    if name == "readMAD":
        lattice.readMAD("kickers.mad", "RING")
    else:
        lattice.readMADX("kickers.seq", "ring")
    bunch = Bunch()
    bunch.mass(0.93827231)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(1.0)
    bunch.addParticle(0, 0, 0, 0, 0, 0)
    lattice.trackBunch(bunch)
    print(f"{name:8s} xp = {bunch.xp(0):.4f}, yp = {bunch.yp(0):.4f}")
```

## Output

Expected: xp = 0.0010, yp = 0.0020 in both cases.

Actual:

```text
readMAD  xp = 0.0000, yp = 0.0000
readMADX xp = 0.0000, yp = 0.0000
```

## Impact

Orbit correctors and bumps of the MAD file are off, without a message. Files that use `KICKER` with `HKICK` and
`VKICK`, like those in the PyORBIT examples, are read correctly.

## Suggested fix

Start with `hkick = params.get("kick", 0.0)` and `vkick = params.get("kick", 0.0)` in the two blocks, and keep
the types `hkicker` and `vkicker` in the MAD-X parser. With these changes the script prints:

```text
readMAD  xp = 0.0010, yp = 0.0020
readMADX xp = 0.0010, yp = 0.0020
```
