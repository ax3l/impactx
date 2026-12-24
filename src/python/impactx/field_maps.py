"""
This file is part of ImpactX

Copyright 2026 ImpactX contributors
Authors: Axel Huebl
License: BSD-3-Clause-LBNL

Field maps for the element ``FieldMap3D``.

All functions describe a field map as a dictionary with keyword arguments of the element:

- ``ds``: length of the map in m,
- ``xmin``, ``xmax``, ``ymin``, ``ymax``: the first and last position in x and y in m,
- ``bx``, ``by``, ``bz``: samples of a static magnetic field,
- ``ex``, ``ey``, ``ez``: samples of a static electric field, or of the electric field of an RF
  field if the element has a frequency, and
- ``cbx``, ``cby``, ``cbz``: samples of the magnetic field of the RF field, times the speed of
  light, in the unit of the electric field,

where the samples are arrays with the shape (nx, ny, nz).

.. code-block:: python

    # one octant of a dipole magnet
    fields = field_maps.read_table("magnet.txt", length_unit=1.0e-2, field_unit=1.0e-4)
    fields = field_maps.mirror(fields, "x", "tangential")
    fields = field_maps.mirror(fields, "y", "normal")
    fields = field_maps.mirror(fields, "-z", "tangential")
    field_maps.write_openpmd("magnet.h5", **fields)

    elements.FieldMap3D(**fields, bscale=1.05, follow_orbit=True)
"""

import numpy as np

__all__ = [
    "from_axisymmetric",
    "mirror",
    "read_openpmd",
    "read_superfish",
    "read_table",
    "write_openpmd",
]

# CODATA 2022: speed of light in m/s, and impedance of the vacuum (mu_0 c) in Ohm
_C = 299792458.0
_Z0 = 376.730313412

_COMPONENTS = ("bx", "by", "bz", "ex", "ey", "ez", "cbx", "cby", "cbz")


def _components(fields):
    """The components of a field map that are not zero everywhere"""
    return {k: np.asarray(fields[k]) for k in _COMPONENTS if fields.get(k) is not None}


def _uniform_axis(values, name):
    """Sorted unique positions, which must have a uniform distance"""
    values = np.sort(values)
    tolerance = 1.0e-6 * (values[-1] - values[0])
    axis = values[np.concatenate([[True], np.diff(values) > tolerance])]
    uniform = np.linspace(axis[0], axis[-1], len(axis))
    # text files have rounded positions
    if len(axis) < 2 or np.max(np.abs(axis - uniform)) > 0.01 * (uniform[1] - axis[0]):
        raise ValueError(f"field map: the positions in {name} are not a uniform grid")
    return uniform


def read_table(
    file,
    columns=("x", "y", "z", "bx", "by", "bz"),
    length_unit=1.0,
    field_unit=1.0,
    **kwargs,
):
    """Read a field map from a text file with one line per grid point, in any order.

    Parameters
    ----------
    file : str or path-like
        the text file
    columns : sequence of str
        names of the columns: ``x``, ``y``, ``z``, and the components of the fields. Columns with
        other names are ignored.
    length_unit : float
        unit of the positions in m
    field_unit : float
        factor for the samples, e.g., 1.0e-4 for a magnetic field in Gauss
    **kwargs
        further arguments of ``numpy.loadtxt``, such as ``skiprows``

    Returns
    -------
    dict
        the field map
    """
    data = np.loadtxt(file, ndmin=2, **kwargs)
    if data.shape[1] < len(columns):
        raise ValueError(
            f"field map: {file} has {data.shape[1]} columns, expected {columns}"
        )
    table = {name: data[:, i] for i, name in enumerate(columns)}
    axes = [_uniform_axis(table[name], name) for name in "xyz"]
    shape = tuple(len(axis) for axis in axes)
    index = np.ravel_multi_index(
        [
            np.rint((table[name] - axis[0]) / (axis[1] - axis[0])).astype(int)
            for name, axis in zip("xyz", axes)
        ],
        shape,
    )
    if len(index) != np.prod(shape) or len(np.unique(index)) != len(index):
        raise ValueError(
            f"field map: {file} needs exactly one line for each of the {shape} grid points"
        )

    x, y, z = [length_unit * axis for axis in axes]
    fields = dict(ds=z[-1] - z[0], xmin=x[0], xmax=x[-1], ymin=y[0], ymax=y[-1])
    for name in _COMPONENTS:
        if name in table:
            samples = np.empty(len(index))
            samples[index] = field_unit * table[name]
            fields[name] = samples.reshape(shape)
    return fields


def mirror(fields, axis, field_lines):
    """Complete a field map that covers only one side of a symmetry plane.

    The plane contains the first or the last samples in the direction of ``axis``. For ``x`` and
    ``y``, this is the plane x = 0 or y = 0.

    Parameters
    ----------
    fields : dict
        the field map
    axis : str
        direction normal to the symmetry plane: ``"x"``, ``"y"``, ``"-z"`` or ``"z"``. The mirror
        image is added before the first plane in z for ``"-z"``, and after the last one for ``"z"``.
    field_lines : str
        ``"normal"`` if the field lines cross the plane at a right angle (the midplane y = 0 of a
        dipole magnet), or ``"tangential"`` if they do not cross it (its plane x = 0). For an RF
        field, these are the lines of the electric field. The ones of its magnetic field are
        tangential where the ones of the electric field are normal, and vice versa.

    Returns
    -------
    dict
        the completed field map
    """
    if axis not in ("x", "y", "z", "-z"):
        raise ValueError(f"field map: cannot mirror along the axis {axis}")
    if field_lines not in ("normal", "tangential"):
        raise ValueError(
            f"field map: field_lines must be normal or tangential, not {field_lines}"
        )
    name = axis[-1]
    dim = "xyz".index(name)

    result = dict(fields)
    if name == "z":
        result["ds"] = 2.0 * fields["ds"]
        mirror_first = axis == "-z"
    else:
        first, last = fields[f"{name}min"], fields[f"{name}max"]
        half_width = last - first
        if abs(first) <= 1.0e-9 * half_width:
            mirror_first = True
        elif abs(last) <= 1.0e-9 * half_width:
            mirror_first = False
        else:
            raise ValueError(f"field map: must start or end at {name} = 0")
        result[f"{name}min"] = -half_width
        result[f"{name}max"] = half_width

    for component, samples in _components(fields).items():
        is_normal = component[-1] == name
        # the magnetic field of an RF field has the other symmetry than its electric field
        is_even = is_normal == (field_lines == "normal")
        sign = 1.0 if is_even != component.startswith("cb") else -1.0
        image = sign * np.flip(samples, axis=dim)
        # the samples in the symmetry plane are part of both sides
        n = samples.shape[dim]
        if mirror_first:
            parts = [np.take(image, range(n - 1), axis=dim), samples]
        else:
            parts = [samples, np.take(image, range(1, n), axis=dim)]
        result[component] = np.concatenate(parts, axis=dim)
    return result


def _lagrange_weights(nodes, positions):
    """Weights of the samples at some nodes for the interpolating polynomial"""
    weights = np.ones((len(positions), len(nodes)))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                weights[:, i] *= (positions - nodes[j]) / (nodes[i] - nodes[j])
    return weights


def _radial_interpolation(r, positions):
    """Interpolate a smooth function of r^2

    @param r radii of the samples
    @param positions radii to interpolate to
    @return a matrix with one row of weights per position
    """
    num_nodes = 4
    u, v = r**2, positions**2
    weights = np.zeros((len(positions), len(r)))
    # neighboring samples, and samples over the whole range for an extrapolation
    first = np.clip(np.searchsorted(r, positions) - 2, 0, len(r) - num_nodes)
    outside = positions > r[-1] * (1.0 + 1.0e-9)
    spread = np.unique(
        np.searchsorted(u, np.linspace(u[0], u[-1], num_nodes)).clip(0, len(r) - 1)
    )
    for i in np.unique(first[~outside]):
        rows = np.flatnonzero((first == i) & ~outside)
        cols = np.arange(i, i + num_nodes)
        weights[np.ix_(rows, cols)] = _lagrange_weights(u[cols], v[rows])
    rows = np.flatnonzero(outside)
    weights[np.ix_(rows, spread)] = _lagrange_weights(u[spread], v[rows])
    return weights


def from_axisymmetric(
    r, z, radial, axial, half_width=None, num_samples=None, field="e", azimuthal=None
):
    """Field map on a Cartesian grid from a field with rotational symmetry.

    Parameters
    ----------
    r, z : array_like
        radii and longitudinal positions of the samples in m; ``r`` starts at the axis and ``z``
        is uniform
    radial, axial : array_like
        samples of the radial and the longitudinal component, with the shape (nr, nz)
    half_width : float, optional
        half of the width of the Cartesian grid in m, by default the largest radius. Outside of
        the largest radius, in the corners of the grid, the field is extrapolated: use the
        aperture of the element for particles that do not stay inside.
    num_samples : int, optional
        number of samples in x and in y, by default two per sample in the radius
    field : str
        ``"e"`` for an electric field, ``"b"`` for a static magnetic field
    azimuthal : array_like, optional
        samples of the azimuthal component of the magnetic field of the RF field, times the speed
        of light, in the unit of the electric field

    Returns
    -------
    dict
        the field map
    """
    if field not in ("e", "b"):
        raise ValueError(f"field map: field must be e or b, not {field}")
    if field == "b" and azimuthal is not None:
        raise ValueError("field map: a static field has no azimuthal component")
    r = np.asarray(r, dtype=float)
    z = _uniform_axis(np.asarray(z, dtype=float), "z")
    radial = np.asarray(radial, dtype=float)
    axial = np.asarray(axial, dtype=float)
    samples = [radial, axial]
    if azimuthal is not None:
        azimuthal = np.asarray(azimuthal, dtype=float)
        samples.append(azimuthal)
    if any(a.shape != (len(r), len(z)) for a in samples):
        raise ValueError("field map: the samples must have the shape (nr, nz)")
    if len(r) < 5 or r[0] != 0.0 or np.any(np.diff(r) <= 0.0):
        raise ValueError(
            "field map: needs at least 5 ascending radii that start at zero"
        )
    half_width = r[-1] if half_width is None else half_width
    num_samples = 2 * len(r) - 1 if num_samples is None else num_samples

    x = np.linspace(-half_width, half_width, num_samples)
    X, Y = [a.ravel() for a in np.meshgrid(x, x, indexing="ij")]
    R = np.hypot(X, Y)
    shape = (num_samples, num_samples, len(z))
    # the other components divided by the radius are smooth functions of r^2 as well
    weights = _radial_interpolation(r[1:], R)
    f_r = weights @ (radial[1:] / r[1:, np.newaxis])
    f_z = _radial_interpolation(r, R) @ axial
    fields = {
        "ds": z[-1] - z[0],
        "xmin": -half_width,
        "xmax": half_width,
        "ymin": -half_width,
        "ymax": half_width,
        f"{field}x": (X[:, np.newaxis] * f_r).reshape(shape),
        f"{field}y": (Y[:, np.newaxis] * f_r).reshape(shape),
        f"{field}z": f_z.reshape(shape),
    }
    if azimuthal is not None:
        f_phi = weights @ (azimuthal[1:] / r[1:, np.newaxis])
        fields["cbx"] = (-Y[:, np.newaxis] * f_phi).reshape(shape)
        fields["cby"] = (X[:, np.newaxis] * f_phi).reshape(shape)
    return fields


def read_superfish(file, max_radius=None, half_width=None, num_samples=None):
    """Read the field of an RF cavity from a table of Poisson Superfish (SF7).

    Parameters
    ----------
    file : str or path-like
        table of the program SF7 on a rectangular grid, with the columns Z and R in cm, Ez, Er
        and the absolute value of E in MV/m, and H in A/m
    max_radius : float, optional
        ignore samples at larger radii in m, for tables that extend into the walls of the cavity
    half_width, num_samples : optional
        the Cartesian grid, see :py:func:`from_axisymmetric`

    Returns
    -------
    dict
        the field map, with the electric field and the magnetic field times c in MV/m
    """
    num_columns = 6
    rows = []
    with open(file, encoding="latin-1") as f:
        lines = iter(f)
        for line in lines:
            if line.split()[:2] == ["(cm)", "(cm)"]:
                break
        for line in lines:
            try:
                rows.append([float(value) for value in line.split()[:num_columns]])
            except ValueError:
                break  # the summary after the table
            if len(rows[-1]) < num_columns:
                rows.pop()
                break
    if not rows:
        raise ValueError(f"field map: found no table of SF7 in {file}")
    z, r, ez, er, _, h = np.array(rows).T
    num_z = np.unique(z).size
    num_r = np.unique(r).size
    if num_z * num_r != len(z):
        raise ValueError(f"field map: the table in {file} is not a rectangular grid")
    order = np.lexsort((z, r))
    z, r, ez, er, h = [a[order].reshape(num_r, num_z) for a in (z, r, ez, er, h)]
    z, r = 1.0e-2 * z[0], 1.0e-2 * r[:, 0]
    keep = slice(None) if max_radius is None else r <= max_radius * (1.0 + 1.0e-9)
    # Superfish: E sin(w t) and H cos(w t), or E cos(w t) and -H sin(w t)
    cb = -1.0e-6 * _Z0 * h
    return from_axisymmetric(
        r[keep],
        z,
        er[keep],
        ez[keep],
        half_width,
        num_samples,
        azimuthal=cb[keep],
    )


def read_openpmd(openpmd_path):
    """Read a field map from an openPMD file.

    Parameters
    ----------
    openpmd_path : str
        path to the openPMD series. Its first iteration has a mesh ``B`` with a static magnetic
        field and/or a mesh ``E`` with an electric field, on a Cartesian grid.
        A mesh ``B_rf`` with the magnetic field of the RF field is optional.

    Returns
    -------
    dict
        the field map in SI units
    """
    from .impactx_pybind import elements

    return elements.read_field_map(str(openpmd_path))


def write_openpmd(openpmd_path, *, ds, xmin, xmax, ymin, ymax, **components):
    """Write a field map to an openPMD file.

    The inputs file of ImpactX reads field maps in this format. The Python package
    ``openpmd-api`` must be installed.

    Parameters
    ----------
    openpmd_path : str
        path to the openPMD series
    ds, xmin, xmax, ymin, ymax, **components
        the field map, with a static magnetic field in T, and an electric or RF field in V/m.
        Other units are possible with the scaling factors ``bscale`` and ``escale`` of the
        element, but the file does not record them.
    """
    import openpmd_api as io

    unknown = set(components) - set(_COMPONENTS)
    if unknown:
        raise TypeError(f"write_openpmd: unknown arguments {sorted(unknown)}")
    components = _components(components)
    if not components:
        raise ValueError("field map: needs at least one component")

    series = io.Series(str(openpmd_path), io.Access.create)
    series.set_software("ImpactX")
    iteration = series.iterations[0]
    # M^a L^b T^c I^d
    tesla = {
        io.Unit_Dimension.M: 1,
        io.Unit_Dimension.T: -2,
        io.Unit_Dimension.I: -1,
    }
    volt_per_meter = {
        io.Unit_Dimension.L: 1,
        io.Unit_Dimension.M: 1,
        io.Unit_Dimension.T: -3,
        io.Unit_Dimension.I: -1,
    }
    for name, prefix, scale, dimension in [
        ("B", "b", 1.0, tesla),
        ("E", "e", 1.0, volt_per_meter),
        ("B_rf", "cb", 1.0 / _C, tesla),
    ]:
        samples = {
            k[-1]: np.ascontiguousarray(scale * v, dtype=np.float64)
            for k, v in components.items()
            if k[:-1] == prefix
        }
        if not samples:
            continue
        nx, ny, nz = next(iter(samples.values())).shape
        mesh = iteration.meshes[name]
        mesh.geometry = io.Geometry.cartesian
        mesh.axis_labels = ["x", "y", "z"]
        mesh.grid_spacing = [
            (xmax - xmin) / (nx - 1),
            (ymax - ymin) / (ny - 1),
            ds / (nz - 1),
        ]
        mesh.grid_global_offset = [xmin, ymin, 0.0]
        mesh.grid_unit_SI = 1.0
        mesh.unit_dimension = dimension
        for axis, values in samples.items():
            component = mesh[axis]
            component.position = [0.0, 0.0, 0.0]
            component.unit_SI = 1.0
            component.reset_dataset(io.Dataset(values.dtype, values.shape))
            component.store_chunk(values)
            series.flush()  # while the array exists
    series.close()
