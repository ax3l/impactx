/* Copyright 2022-2026 The ImpactX Community
 *
 * Authors: Axel Huebl, Eric G. Stern
 * License: BSD-3-Clause-LBNL
 */
#include "pyImpactX.H"

#include <particles/Push.H>
#include <elements/All.H>
#include <elements/helper/Copy.H>
#include <elements/helper/Accessors.H>
#include <elements/helper/Hydrogen.H>
#include <particles/CovarianceMatrix.H>
#include <particles/material/Material.H>

#include <AMReX_Enum.H>
#include <AMReX_REAL.H>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>

#include <complex>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <array>
#include <algorithm>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;
using namespace impactx;


namespace detail
{
    /** Helper Function for Property Getters
     *
     * This queries an amrex::ParmParse entry. This throws a
     * std::runtime_error if the entry is not found.
     *
     * This handles most common throw exception logic in ImpactX instead of
     * going over library boundaries via amrex::Abort().
     *
     * @tparam T type of the amrex::ParmParse entry
     * @param prefix the prefix, e.g., "impactx" or "amr"
     * @param name the actual key of the entry, e.g., "particle_shape"
     * @return the queried value (or throws if not found)
     */
    template< typename T>
    auto get_or_throw (std::string const & prefix, std::string const & name)
    {
        using V = std::decay_t<T>;
        V value;

        bool has_name = false;
        // TODO: if array do queryarr
        // has_name = amrex::ParmParse(prefix).queryarr(name.c_str(), value);
        if constexpr (std::is_same_v<V, bool> || std::is_same_v<V, std::string>)
            has_name = amrex::ParmParse(prefix).query(name.c_str(), value);
        else
            has_name = amrex::ParmParse(prefix).queryWithParser(name.c_str(), value);

        if (!has_name)
            throw std::runtime_error(prefix + "." + name + " is not set yet");
        return value;
    }
}

namespace
{
    /** Registers the mixin BeamOptics::operator methods
     */
    template<typename T_PyClass>
    void register_beamoptics_push (T_PyClass & cl)
    {
        using Element = typename T_PyClass::type;  // py::class<T, options...>

        cl.def("push",
            [](Element & el, ImpactXParticleContainer & pc, int step, int period) {
                el(pc, step, period);
            },
            py::arg("pc"), py::arg("step")=0, py::arg("period")=0,
            "Push first the reference particle, then all other particles."
        )
        .def("finalize", &Element::finalize)
        ;
    }

    /** Registers the mixin LinearTransport::operator method
     */
    template<typename T_PyClass>
    void register_envelope_push (T_PyClass & cl)
    {
        using Element = typename T_PyClass::type;  // py::class<T, options...>

        cl.def("push",
               [](Element & el, Map6x6 & cm, RefPart const & ref) {
                   el(cm, ref);
               },
               py::arg("cm"), py::arg("ref"),
               "Linear push of the covariance matrix through an element. Expects that the reference particle was advanced first."
        );
    }

    /** Register the transfer_map() method
     *
     * Exposes the element's own analytic linear transport map (see the
     * @c mixin::LinearTransport CRTP mixin). An element that implements a linear map
     * (@c has_linear_transport) returns it, one that does not throws a uniform,
     * self-documenting error.
     *
     * This is the element's per-slice map (for @c ds/nslice), i.e. the building
     * block that @c KnownElementsList.transfer_map composes over @c nslice and
     * over the whole lattice.
     *
     * The evaluation convention matches @c diagnostics::walk_lattice and the
     * envelope tracker: advance a private copy of the reference particle by one
     * slice, then evaluate @c transport_map at the post-advance reference state.
     * Elements whose linear map depends on the reference momentum through the
     * slice (@c ShortRF, @c ChrAcc) read the post-advance @c pt, and elements
     * that integrate their map during the reference push (@c RFCavity,
     * @c SoftQuadrupole, @c SoftSolenoid) only have one to return afterwards.
     */
    template<typename T_PyClass>
    void register_transfer_map (T_PyClass & cl)
    {
        using Element = typename T_PyClass::type;  // py::class<T, options...>

        cl.def("transfer_map",
            [](Element const & el, RefPart const & ref) -> Map6x6 {
                if constexpr (Element::has_linear_transport) {
                    // private copy: the caller's reference particle is not modified
                    RefPart ref_slice = ref;
                    // the element starts at the current s, as in walk_lattice
                    ref_slice.set_edge();
                    el(ref_slice);
                    return el.transport_map(ref_slice);
                } else {
                    throw std::runtime_error(
                        std::string(Element::type)
                        + ": Linear transport map is not yet implemented for this element."
                    );
                }
            },
            py::arg("ref"),
            "Return this element's 6x6 linear transport map for the given\n"
            "reference particle.\n\n"
            "Phase-space ordering in the returned matrix is (x, px, y, py, t, pt).\n"
            "For an element with ``nslice`` > 1 this is the map of a single\n"
            "``ds/nslice`` slice (the building block that the lattice transfer\n"
            "map composes). Raises for an element whose linear transport map is\n"
            "not implemented.\n\n"
            "Uses the same convention as ``KnownElementsList.transfer_map``: the\n"
            "reference particle is advanced through one slice first, and the map\n"
            "is evaluated at that post-advance reference state. The reference\n"
            "particle you pass in is copied and left unmodified.\n\n"
            ":param ref: reference particle at the element entrance\n"
        );
    }

    /** Register push() method overloads */
    template<typename T_PyClass>
    void register_push (T_PyClass & cl)
    {
        register_beamoptics_push(cl);
        register_envelope_push(cl);
        register_transfer_map(cl);
    }

    /** Register copy(), giving a distinct element with the same configuration
     *
     * @param cl the element's Python class
     * @param shared_overrides parameter names this element cannot give a copy of its own,
     *        because they live in state shared with the original. Overriding one on a copy
     *        would change the original too, so they are refused rather than applied.
     */
    template<typename T_PyClass>
    void register_copy (T_PyClass & cl, std::vector<std::string> shared_overrides = {})
    {
        using Element = typename T_PyClass::type;

        cl.def("copy",
            [shared_overrides](py::object self, py::kwargs const & overrides) {
                // A Python subclass carries state we cannot reproduce here -- its type, its
                // attributes, whatever its __init__ did. Returning a plain base element
                // would look like it worked and quietly lose all of it, so ask the subclass
                // to say what a copy of it means.
                if (!py::type::of(self).is(py::type::of<Element>()))
                {
                    throw py::type_error(
                        "copy() is not defined for '" +
                        std::string(py::str(py::type::of(self).attr("__name__"))) +
                        "'. Define copy() on your subclass to say what a copy of it should be.");
                }

                py::object copied = py::cast(elements::copy_of(self.cast<Element const &>()));

                py::dict remaining;
                for (auto const & item : overrides) { remaining[item.first] = item.second; }

                // The periods of a repeated aperture mask are checked against its shape and
                // against each other, so one assignment after the other could be refused
                // on the way to a valid result. Lift the repetition of the copy first and
                // set the final periods last, in one step: this checks the result only.
                std::optional<py::tuple> repeat;
                if constexpr (elements::mixin::has_repeated_mask_v<Element>)
                {
                    if (!remaining.empty())
                    {
                        auto const value_of = [&remaining, &copied](char const * key) {
                            if (remaining.contains(key)) {
                                return py::object(remaining.attr("pop")(key));
                            }
                            return py::object(copied.attr(key));
                        };
                        repeat = py::make_tuple(
                            value_of("repeat_x"), value_of("repeat_y"), value_of("shift_odd_x"));
                        copied.attr("set_repeat")(0.0, 0.0, false);
                    }
                }

                // Parameters that only mean something as a pair are handed over together,
                // the way the constructor takes them. Setting one and then the other would
                // measure a new array against the one it is replacing.
                static constexpr std::array<std::array<char const *, 3>, 3> paired = {{
                    {{"cos_coefficients", "sin_coefficients", "set_coefficients"}},
                    {{"k_normal",         "k_skew",           "set_coefficients"}},
                    {{"vertices_x",       "vertices_y",       "set_vertices"}},
                }};
                for (auto const & pair : paired)
                {
                    if (remaining.contains(pair[0]) && remaining.contains(pair[1]) &&
                        py::hasattr(copied, pair[2]))
                    {
                        copied.attr(pair[2])(remaining[pair[0]], remaining[pair[1]]);
                        remaining.attr("pop")(pair[0]);
                        remaining.attr("pop")(pair[1]);
                    }
                }

                // Apply the rest one at a time. Setting a parameter the element does not
                // have has to be reported rather than quietly ignored, and `setattr` alone
                // does not do that everywhere: an element that accepts dynamic attributes
                // (Programmable) would take a mistyped name as a new attribute and leave
                // the parameter it was meant for unchanged. Ask first.
                // Check every name before setting any of them. Setting is not always
                // confined to the copy -- a BeamMonitor's Twiss settings live in state
                // keyed by its name, which the copy shares -- so a bad name discovered
                // half way through would leave the earlier ones already applied.
                //
                // Ask the type, not the instance: on the instance this would call the
                // property's getter, and a getter can refuse for a value that has not
                // been configured yet -- a fresh BeamMonitor's `beta` among them --
                // which would reject an override that is perfectly good to set.
                py::object const cls = py::type::of(copied);
                for (auto const & item : remaining)
                {
                    auto const key = py::str(item.first).cast<std::string>();
                    if (std::find(shared_overrides.begin(), shared_overrides.end(), key)
                        != shared_overrides.end())
                    {
                        throw py::value_error(
                            "'" + key + "' is kept in state this element shares with its "
                            "copy, so giving the copy a different value would change this "
                            "one too. Configure it on the element you want it on, or make "
                            "a separate element instead of a copy.");
                    }
                    if (!py::hasattr(cls, item.first))
                    {
                        throw py::attribute_error(
                            std::string("'") + py::str(cls.attr("__name__")).cast<std::string>() +
                            "' object has no attribute '" +
                            py::str(item.first).cast<std::string>() + "'");
                    }
                }

                for (auto const & item : remaining)
                {
                    py::setattr(copied, item.first, item.second);
                }
                if (repeat) {
                    copied.attr("set_repeat")(*repeat.value());
                }
                return copied;
            },
            "Return a new element with the same configuration.\n\n"
            "``lattice.append(q)`` places ``q`` itself; ``lattice.append(q.copy())``\n"
            "places a separate element.\n\n"
            "Keyword arguments give the copy a different value for a parameter, which is\n"
            "how one element supplies the values for many::\n\n"
            "    cavities = [rf.copy(name=f\"rf{i}\") for i in range(1, 5)]\n"
            "    scan = [quad.copy(k=k) for k in (0.8, 0.9, 1.0)]\n\n"
            "Parameters that only mean something as a pair -- the cosine and sine\n"
            "coefficients, the normal and skew coefficients, the polygon vertices -- are\n"
            "given together, as the constructor takes them. The periods of a repeated\n"
            "aperture mask -- ``repeat_x``, ``repeat_y`` and ``shift_odd_x`` -- are set\n"
            "together after all other parameters, so they are checked against the result."
        );
    }

    /** Register reverse() method */
    template<typename T_PyClass>
    void register_reverse (T_PyClass & cl)
    {
        using Element = typename T_PyClass::type;

        cl.def("reverse", &Element::reverse,
            "Reverse the element in-place so that pushing particles through\n"
            "it reverses the effect of the original element."
        );
    }

    /** Trait for std::optional values, which are formatted as "None" if unset */
    template<typename T>
    struct is_optional : std::false_type {};

    template<typename T>
    struct is_optional<std::optional<T>> : std::true_type {};

    /** Helper to format {key, value} pairs
     *
     * Expected outcome is ", key=value" with key as a string and appropriate formatting for value;
     * an unset std::optional value is formatted as "None".
     *
     * @tparam T value type
     * @param arg a key-value pair
     * @return a string of the form ", key=value"
     */
    template<typename T>
    std::string
    format_extra (std::pair<char const *, T> const & arg)
    {
        if constexpr (is_optional<T>::value)
        {
            // optional: unset is None, otherwise the value it holds
            if (!arg.second.has_value()) {
                return std::string(", ")
                    .append(arg.first)
                    .append("=None");
            }
            return format_extra(std::make_pair(arg.first, arg.second.value()));
        }
        else if constexpr (std::is_floating_point_v<T>)
        {
            // float
            // TODO: format as scientific number
            return std::string(", ")
                .append(arg.first)
                .append("=")
                .append(std::to_string(arg.second));
        }
        else if constexpr (std::is_integral_v<T>)
        {
            // int
            return std::string(", ")
                .append(arg.first)
                .append("=")
                .append(std::to_string(arg.second));
        } else
        {
            // already a string
            return std::string(", ")
                .append(arg.first)
                .append("=")
                .append(arg.second);
        }
    }

    /** Helper to build a __repr__ for an Element
     *
     * @tparam T_Element type for the C++ element type
     * @tparam ExtraArgs type for pairs of name, value to add
     * @param el the current element
     * @param args pars of name, value to add
     * @return a string suitable for Python's __repr__
     */
    template<typename T_Element, typename... ExtraArgs>
    std::string element_name (T_Element const & el, std::pair<char const *, ExtraArgs> const &... args)
    {
        // Fixed element type name, e.g., "SBend"
        std::string const type = T_Element::type;

        // User-provided element name, e.g., "name=bend1"
        std::string const name = el.has_name() ? ", name=" + el.name() : "";

        // Noteworthy element parameters, e.g., "ds=2.3, key=value, ..."
        std::string extra_args;

        // properties of mixin classes
        if constexpr (elements::mixin::is_thick_v<T_Element>) {
            extra_args.append(format_extra(std::make_pair("ds", el.ds())));
        }

        // select properties specific to the element
        ((extra_args.append(format_extra(args))), ...);

        // combine it all together
        return "<impactx.elements." +
               type +
               name +
               extra_args +
               ">";
    }

    // Names of the components of the electrons in an ElectronCloud
    constexpr std::array<char const *, 6> electron_components = {"x", "y", "ux", "uy", "uz", "w"};

    // List of property types we store in elements
    using ElementPropertyTypes = std::variant<
        amrex::ParticleReal,
        int,
        long,
        bool,
        std::string,
        std::vector<amrex::ParticleReal>,
        std::vector<int>,
        std::vector<long>,
        Map6x6,
        Vector3,
        Map3x6,
        py::array_t<amrex::ParticleReal>,
        py::none
    >;

    /** Samples of a field component on a 3D grid, as a numpy array or nested lists */
    using FieldArray = py::array_t<
        amrex::ParticleReal,
        py::array::c_style | py::array::forcecast
    >;

    /** Create a 3D field map from arrays
     *
     * @param extent first and last position in x and in y: (xmin, xmax, ymin, ymax)
     * @param components arrays of the shape (nx, ny, nz):
     *        Bx, By, Bz, Ex, Ey, Ez, c*Bx, c*By, c*Bz (the last three of the RF field)
     * @return the field map
     */
    std::shared_ptr<elements::FieldMap const>
    make_field_map (
        std::array<amrex::ParticleReal, 4> const & extent,
        std::array<std::optional<FieldArray>, 9> const & components
    )
    {
        std::array<int, 3> shape = {0, 0, 0};
        std::array<elements::FieldMap::Samples, 3> samples;
        bool found = false;
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            if (!components[i].has_value()) { continue; }
            FieldArray const & component = *components[i];
            if (component.ndim() != 3) {
                throw std::invalid_argument(
                    "FieldMap3D: the field components must have three dimensions: x, y, z!");
            }
            std::array<int, 3> const component_shape = {
                static_cast<int>(component.shape(0)),
                static_cast<int>(component.shape(1)),
                static_cast<int>(component.shape(2))
            };
            if (found && component_shape != shape) {
                throw std::invalid_argument(
                    "FieldMap3D: all field components must have the same shape!");
            }
            shape = component_shape;
            found = true;
            samples[i / 3][i % 3].assign(component.data(), component.data() + component.size());
        }
        if (!found) {
            throw std::invalid_argument("FieldMap3D: needs at least one field component!");
        }
        return std::make_shared<elements::FieldMap const>(
            shape, extent, std::move(samples[0]), std::move(samples[1]), std::move(samples[2]));
    }

    /** Copy a component of a 3D field map to a numpy array of the shape (nx, ny, nz)
     *
     * @param map the field map
     * @param samples the component, which can be empty
     * @return an array, or None for a component that is zero everywhere
     */
    ElementPropertyTypes
    field_array (elements::FieldMap const & map, std::vector<amrex::ParticleReal> const & samples)
    {
        if (samples.empty()) { return py::none(); }
        auto const [nx, ny, nz] = map.shape();
        return py::array_t<amrex::ParticleReal>(
            std::vector<py::ssize_t>{nx, ny, nz}, samples.data());
    }

    /** Add the components of a 3D field map to a dictionary: bx, ..., ex, ..., cbx, ... */
    void
    insert_field_arrays (
        elements::FieldMap const & map,
        std::map<std::string, ElementPropertyTypes> & dict
    )
    {
        for (std::size_t i = 0; i < 3; ++i) {
            std::string const axis(1, "xyz"[i]);
            dict["b" + axis] = field_array(map, map.b()[i]);
            dict["e" + axis] = field_array(map, map.e()[i]);
            dict["cb" + axis] = field_array(map, map.cb()[i]);
        }
    }

    /** One value for all laser pulses, or a list with one value per pulse */
    template<typename T>
    using PerPulse = std::variant<T, std::vector<T>>;

    /** Make a list with one value per laser pulse
     *
     * @param values one value for all pulses, or a list
     * @param size the number of pulses
     * @return the list
     */
    template<typename T>
    std::vector<T>
    per_pulse (PerPulse<T> const & values, std::size_t size)
    {
        if (std::holds_alternative<T>(values)) {
            return std::vector<T>(size, std::get<T>(values));
        }
        return std::get<std::vector<T>>(values);
    }

    /** Register a property with one value per laser pulse
     *
     * @param cl the Python class of the element
     * @param name name of the property
     * @param member the list in the laser pulses of the element
     * @param doc description of the property
     */
    template<typename T_PyClass, typename T>
    void
    register_pulse_property (
        T_PyClass & cl,
        char const * name,
        std::vector<T> elements::StrippingLasers::* member,
        char const * doc
    )
    {
        using Element = typename T_PyClass::type;

        cl.def_property(name,
            [member](Element const & el) { return el.m_lasers.*member; },
            [member](Element & el, PerPulse<T> const & values) {
                el.m_lasers.*member = per_pulse(values, el.m_lasers.z.size());
            },
            doc
        );
    }

    /** Create a map (for a Python dictionary) of properties of an element
     *
     * The values are meant to align with the element type's Python constructor keyword
     * arguments where possible, used internally for copies and (de)serialization.
     *
     * The dict always includes a ``type`` string (the element class name) for dispatch;
     * we also include ``ds`` as 0.0 for thin elements for simplicity (plots, etc.);
     * ``type`` is not a constructor argument and neither is ``ds`` for thin elements
     * (subclasses of ``elements.mixin.Thin``), so both must be omitted when unpacking.
     * Decide this from the element type, not from the value: all other elements
     * require ``ds``, even when it is zero. E.g.:
     * ```py
     * dr = elements.Drift(name="drift1", ds=1.0)
     * d = dr.to_dict()
     * cls = getattr(elements, d.pop("type"))
     * if issubclass(cls, elements.mixin.Thin):
     *     del d["ds"]
     * dr2 = cls(**d)
     * ```
     */
    template<typename T_Element, typename... ExtraArgs>
    std::map<std::string, ElementPropertyTypes>
    element_dict (T_Element const & el, std::pair<char const *, ExtraArgs> const &... args)
    {
        // Fixed element type name, e.g., "SBend"
        std::string const type = T_Element::type;

        ElementPropertyTypes name = py::none();
        if (el.has_name()) { name = el.name(); }

        // combine it all together
        std::map<std::string, ElementPropertyTypes> ret = {
            {"type", type},
            {"name", name},
            // Thin / Thick properties
            {"ds", el.ds()}
        };

        // properties of mixin classes
        if (el.nslice() != 1) {
            // for thick elements, nslice default is 1 and can be omitted
            // for thin elements, nslice is 1 by definition and not a constructor argument
            ret.insert(std::make_pair("nslice", el.nslice()));
        }
        if constexpr (elements::mixin::has_alignment_v<T_Element>) {
            ret.insert(std::make_pair("dx", el.dx()));
            ret.insert(std::make_pair("dy", el.dy()));
            ret.insert(std::make_pair("rotation", el.rotation()));
        }
        if constexpr (elements::mixin::has_pipe_aperture_v<T_Element>) {
            ret.insert(std::make_pair("aperture_x", el.aperture_x()));
            ret.insert(std::make_pair("aperture_y", el.aperture_y()));
        }
        if constexpr (elements::mixin::has_repeated_mask_v<T_Element>) {
            ret.insert(std::make_pair("repeat_x", el.repeat_x()));
            ret.insert(std::make_pair("repeat_y", el.repeat_y()));
            ret.insert(std::make_pair("shift_odd_x", el.shift_odd_x()));
        }

        // properties specific to the element
        ((ret.insert(args)), ...);

        return ret;
    }
}


void init_lattice(py::module&);

void init_elements(py::module& m)
{
    using namespace elements;

    m.attr("Map6x6") = py::type::of<Map6x6>();
    m.attr("Map3x6") = py::type::of<Map3x6>();
    m.attr("Vector3") = py::type::of<Vector3>();

    py::module_ me = m.def_submodule(
        "elements",
        "Accelerator lattice elements in ImpactX"
    );

    // mixin classes

    py::module_ const mx = me.def_submodule(
        "mixin",
        "Mixin classes for accelerator lattice elements in ImpactX"
    );

    py::class_<elements::mixin::Named, py::smart_holder>(mx, "Named")
        .def_property("name",
            [](elements::mixin::Named & nm) -> std::optional<std::string> {
                return nm.has_name() ? std::optional<std::string>{nm.name()} : std::nullopt;
            },
            [](elements::mixin::Named & nm, std::string new_name) { nm.set_name(new_name); },
            "segment length in m"
        )
        .def_property_readonly("has_name", &elements::mixin::Named::has_name)
    ;

    py::class_<elements::mixin::Thick, py::smart_holder>(mx, "Thick")
        .def_property("ds",
            [](elements::mixin::Thick & th) { return th.m_ds; },
            [](elements::mixin::Thick & th, amrex::ParticleReal ds) { th.m_ds = ds; },
            "segment length in m"
        )
        .def_property("nslice",
            [](elements::mixin::Thick & th) { return th.m_nslice; },
            [](elements::mixin::Thick & th, int nslice) {
                if (nslice <= 0)
                    throw std::invalid_argument("Thick: nslice must be > 0!");
                th.m_nslice = nslice;
            },
            "number of slices used for the application of space charge"
        )
    ;

    py::class_<elements::mixin::Thin, py::smart_holder>(mx, "Thin")
        .def_property_readonly("ds",
            &elements::mixin::Thin::ds,
            "segment length in m"
        )
        .def_property_readonly("nslice",
            &elements::mixin::Thin::nslice,
            "number of slices used for the application of space charge"
        )
    ;

    py::class_<elements::mixin::Alignment, py::smart_holder>(mx, "Alignment")
        .def_property("dx",
            [](elements::mixin::Alignment & a) { return a.dx(); },
            [](elements::mixin::Alignment & a, amrex::ParticleReal dx) { a.m_dx = dx; },
            "horizontal translation error in m"
        )
        .def_property("dy",
            [](elements::mixin::Alignment & a) { return a.dy(); },
            [](elements::mixin::Alignment & a, amrex::ParticleReal dy) { a.m_dy = dy; },
            "vertical translation error in m"
        )
        .def_property("rotation",
            [](elements::mixin::Alignment & a) { return a.rotation(); },
            [](elements::mixin::Alignment & a, amrex::ParticleReal rotation_degree)
            {
                a.m_rotation = rotation_degree * elements::mixin::Alignment::degree2rad;
            },
            "rotation error in the transverse plane in degree"
        )
    ;

    py::class_<elements::mixin::PipeAperture, py::smart_holder>(mx, "PipeAperture")
        .def_property("aperture_x",
            [](elements::mixin::PipeAperture & pa) { return pa.aperture_x(); },
            [](elements::mixin::PipeAperture & pa, amrex::ParticleReal aperture_x)
            {
                pa.set_aperture_x(aperture_x);
            },
            "horizontal aperture in m; zero or less removes the aperture restriction"
        )
        .def_property("aperture_y",
            [](elements::mixin::PipeAperture & pa) { return pa.aperture_y(); },
            [](elements::mixin::PipeAperture & pa, amrex::ParticleReal aperture_y)
            {
                pa.set_aperture_y(aperture_y);
            },
            "vertical aperture in m; zero or less removes the aperture restriction"
        )
    ;

    py::class_<elements::mixin::RepeatedMask, py::smart_holder>(mx, "RepeatedMask")
        .def_property("repeat_x",
            [](elements::mixin::RepeatedMask & rm) { return rm.repeat_x(); },
            [](elements::mixin::RepeatedMask & rm, amrex::ParticleReal repeat_x)
            {
                rm.set_repeat_x(repeat_x);
            },
            "horizontal period for repeated aperture masking in m; zero disables the repetition"
        )
        .def_property("repeat_y",
            [](elements::mixin::RepeatedMask & rm) { return rm.repeat_y(); },
            [](elements::mixin::RepeatedMask & rm, amrex::ParticleReal repeat_y)
            {
                rm.set_repeat_y(repeat_y);
            },
            "vertical period for repeated aperture masking in m; zero disables the repetition"
        )
        .def_property("shift_odd_x",
            [](elements::mixin::RepeatedMask & rm) { return rm.shift_odd_x(); },
            [](elements::mixin::RepeatedMask & rm, bool shift_odd_x)
            {
                rm.set_shift_odd_x(shift_odd_x);
            },
            "for hexagonal/triangular mask patterns: horizontal shift of every 2nd (odd) vertical "
            "period by repeat_x / 2. Requires repeat_x and repeat_y. Use alignment offsets dx,dy "
            "to move whole mask as needed."
        )
        .def("set_repeat",
            [](elements::mixin::RepeatedMask & rm, amrex::ParticleReal repeat_x,
               amrex::ParticleReal repeat_y, bool shift_odd_x)
            {
                rm.set_repeat(repeat_x, repeat_y, shift_odd_x);
            },
            py::arg("repeat_x"), py::arg("repeat_y"), py::arg("shift_odd_x"),
            "Set the periods and the odd-row shift at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
    ;

    /* TODO
    py::class_<elements::mixin::LinearTransport>(mx, "LinearTransport")
        // type of map
        .def_property_readonly_static("Map6x6",
              [](py::object){ return py::type::of<elements::mixin::LinearTransport::R>(); },
              "1-indexed, Fortran-ordered, 6x6 linear transport map type"
        )
        // values of the map
        //.def_property_readonly("R",
        //      [](elements::mixin::LinearTransport const & lt) { return lt.m_transport_map; },
        //      "1-indexed, Fortran-ordered, 6x6 linear transport map values"
        //)
    ;
    */

    // diagnostics

    py::class_<diagnostics::BeamMonitor, elements::mixin::Thin, py::smart_holder> py_BeamMonitor(me, "BeamMonitor");
    py_BeamMonitor
        .def("__repr__",
             [](diagnostics::BeamMonitor const & bm) {
                 return element_name(bm);
             }
        )
        .def("to_dict",
             [](diagnostics::BeamMonitor const & bm) {
                 return element_dict(
                     bm,
                     std::make_pair("backend", bm.backend()),
                     std::make_pair("encoding", bm.encoding()),
                     std::make_pair("period_sample_intervals", bm.period_sample_intervals()),
                     std::make_pair("particles", bm.particles()),
                     std::make_pair("beam_moments", bm.beam_moments())
                 );
             }
        )
        .def(py::init<std::string, std::string, std::string, int, bool, bool>(),
             py::arg("name"),
             py::kw_only(),
             py::arg("backend") = diagnostics::BeamMonitor::DEFAULT_backend,
             py::arg("encoding") = diagnostics::BeamMonitor::DEFAULT_encoding,
             py::arg("period_sample_intervals") =
                 diagnostics::BeamMonitor::DEFAULT_period_sample_intervals,
             py::arg("particles") = diagnostics::BeamMonitor::DEFAULT_particles,
             py::arg("beam_moments") = diagnostics::BeamMonitor::DEFAULT_beam_moments,
             "This element writes the particle beam out to openPMD data."
        )
        .def_property_readonly("name",
            &diagnostics::BeamMonitor::name,
            "name of the series"
        )
        .def_property_readonly("has_name", &diagnostics::BeamMonitor::has_name)
        .def_property_readonly("backend",
            &diagnostics::BeamMonitor::backend,
            "openPMD file backend (e.g. default, bp4, h5)"
        )
        .def_property_readonly("encoding",
            &diagnostics::BeamMonitor::encoding,
            R"(openPMD iteration encoding: "v" variable-based, "f" file-based, "g" group-based)"
        )
        .def_property_readonly("period_sample_intervals",
            &diagnostics::BeamMonitor::period_sample_intervals,
            "for periodic lattices, only output every Nth period (turn or cycle)"
        )
        .def_property("particles",
            [](diagnostics::BeamMonitor & bm) { return bm.particles(); },
            [](diagnostics::BeamMonitor & bm, bool particles) { bm.set_particles(particles); },
            "Output the individual particles of the beam (default: True)"
        )
        .def_property("beam_moments",
            [](diagnostics::BeamMonitor & bm) { return bm.beam_moments(); },
            [](diagnostics::BeamMonitor & bm, bool beam_moments) { bm.set_beam_moments(beam_moments); },
            "Output the beam moments (reduced beam characteristics) as openPMD attributes (default: True)"
        )
        .def_property("nonlinear_lens_invariants",
            [](diagnostics::BeamMonitor & bm) { return detail::get_or_throw<bool>(bm.name(), "nonlinear_lens_invariants"); },
            [](diagnostics::BeamMonitor & bm, bool nonlinear_lens_invariants) {
                amrex::ParmParse pp_element(bm.name());
                pp_element.add("nonlinear_lens_invariants", nonlinear_lens_invariants);
            },
            "Compute and output the invariants H and I within the nonlinear magnetic insert element. "
            "Requires particles=True."
        )
        .def_property("alpha",
            [](diagnostics::BeamMonitor & bm) { return detail::get_or_throw<amrex::Real>(bm.name(), "alpha"); },
            [](diagnostics::BeamMonitor & bm, amrex::Real alpha) {
                amrex::ParmParse pp_element(bm.name());
                pp_element.add("alpha", alpha);
            },
            "Twiss alpha of the bare linear lattice at the location of output for the nonlinear IOTA invariants H and I.\n"
            "Horizontal and vertical values must be equal."
        )
        .def_property("beta",
            [](diagnostics::BeamMonitor & bm) { return detail::get_or_throw<amrex::Real>(bm.name(), "beta"); },
            [](diagnostics::BeamMonitor & bm, amrex::Real beta) {
                amrex::ParmParse pp_element(bm.name());
                pp_element.add("beta", beta);
            },
            "Twiss beta (in meters) of the bare linear lattice at the location of output for the nonlinear IOTA invariants H and I.\n"
            "Horizontal and vertical values must be equal."
        )
        .def_property("tn",
            [](diagnostics::BeamMonitor & bm) { return detail::get_or_throw<amrex::Real>(bm.name(), "tn"); },
            [](diagnostics::BeamMonitor & bm, amrex::Real tn) {
                amrex::ParmParse pp_element(bm.name());
                pp_element.add("tn", tn);
            },
            "Dimensionless strength of the IOTA nonlinear magnetic insert element used for computing H and I."
        )
        .def_property("cn",
            [](diagnostics::BeamMonitor & bm) { return detail::get_or_throw<amrex::Real>(bm.name(), "cn"); },
            [](diagnostics::BeamMonitor & bm, amrex::Real cn) {
                amrex::ParmParse pp_element(bm.name());
                pp_element.add("cn", cn);
            },
            "Scale factor (in meters^(1/2)) of the IOTA nonlinear magnetic insert element used for computing H and I."
        )
    ;
    register_push(py_BeamMonitor);
    register_reverse(py_BeamMonitor);
    // A BeamMonitor's Twiss settings live in inputs keyed by its name, and its name has
    // no setter, so a copy is always the same series and cannot be given its own values.
    register_copy(py_BeamMonitor,
                  {"nonlinear_lens_invariants", "alpha", "beta", "tn", "cn"});

    // beam optics

    py::class_<Aperture, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::RepeatedMask, py::smart_holder> py_Aperture(me, "Aperture");
    py_Aperture
        .def("__repr__",
             [](Aperture const & ap) {
                 return element_name(
                    ap,
                    std::make_pair("shape", amrex::getEnumNameString(ap.m_shape)),
                    std::make_pair("action", amrex::getEnumNameString(ap.m_action))
                );
             }
        )
        .def("to_dict",
            [](Aperture const & ap) {
                return element_dict(
                    ap,
                    std::make_pair("shape", amrex::getEnumNameString(ap.m_shape)),
                    std::make_pair("action", amrex::getEnumNameString(ap.m_action)),
                    std::make_pair("aperture_x", ap.aperture_x()),
                    std::make_pair("aperture_y", ap.aperture_y())
                );
            }
        )
        .def(py::init([](
                 amrex::ParticleReal aperture_x,
                 amrex::ParticleReal aperture_y,
                 amrex::ParticleReal repeat_x,
                 amrex::ParticleReal repeat_y,
                 bool shift_odd_x,
                 std::string const & shape,
                 std::string const & action,
                 amrex::ParticleReal dx,
                 amrex::ParticleReal dy,
                 amrex::ParticleReal rotation_degree,
                 std::optional<std::string> name
             )
             {
                 Aperture::Shape const s = amrex::getEnum<Aperture::Shape>(shape);
                 Aperture::Action const a = amrex::getEnum<Aperture::Action>(action);
                 return new Aperture(aperture_x, aperture_y, repeat_x, repeat_y, shift_odd_x, s, a, dx, dy, rotation_degree, name);
             }),
             py::kw_only(),
             py::arg("aperture_x"),
             py::arg("aperture_y"),
             py::arg("repeat_x") = Aperture::DEFAULT_repeat_x,
             py::arg("repeat_y") = Aperture::DEFAULT_repeat_y,
             py::arg("shift_odd_x") = Aperture::DEFAULT_shift_odd_x,
             py::arg("shape") = amrex::getEnumNameString(Aperture::DEFAULT_shape),
             py::arg("action") = amrex::getEnumNameString(Aperture::DEFAULT_action),
             py::arg("dx") = Aperture::DEFAULT_dx,
             py::arg("dy") = Aperture::DEFAULT_dy,
             py::arg("rotation") = Aperture::DEFAULT_rotation_degree,
             py::arg("name") = py::none(),
             "A short collimator element applying a transverse aperture boundary."
        )
        .def_property("shape",
            [](Aperture & ap)
            {
                return amrex::getEnumNameString(ap.m_shape);
            },
            [](Aperture & ap, std::string const & shape)
            {
                ap.m_shape = amrex::getEnum<Aperture::Shape>(shape);
            },
            "aperture type (rectangular, elliptical)"
        )
        .def_property("action",
            [](Aperture & ap)
            {
                return amrex::getEnumNameString(ap.m_action);
            },
            [](Aperture & ap, std::string const & action)
            {
                ap.m_action = amrex::getEnum<Aperture::Action>(action);
            },
            "action type (transmit, absorb)"
        )
        .def_property("aperture_x",
            [](Aperture & ap) { return ap.aperture_x(); },
            [](Aperture & ap, amrex::ParticleReal aperture_x) { ap.set_aperture_x(aperture_x); },
            "maximum horizontal coordinate in m; zero or less removes the horizontal boundary"
        )
        .def_property("aperture_y",
            [](Aperture & ap) { return ap.aperture_y(); },
            [](Aperture & ap, amrex::ParticleReal aperture_y) { ap.set_aperture_y(aperture_y); },
            "maximum vertical coordinate in m; zero or less removes the vertical boundary"
        )
    ;
    register_push(py_Aperture);
    register_reverse(py_Aperture);
    register_copy(py_Aperture);

    py::class_<
        LongitudinalAperture,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_LongitudinalAperture(me, "LongitudinalAperture");
    py_LongitudinalAperture
        .def("__repr__",
             [](LongitudinalAperture const & ap) {
                 return element_name(
                     ap,
                     std::make_pair("aperture_t", ap.m_aperture_t),
                     std::make_pair("aperture_pt", ap.m_aperture_pt),
                     std::make_pair("offset_t", ap.m_offset_t),
                     std::make_pair("offset_pt", ap.m_offset_pt)
                 );
             }
        )
        .def("to_dict",
            [](LongitudinalAperture const & ap) {
                return element_dict(
                    ap,
                    std::make_pair("aperture_t", ap.m_aperture_t),
                    std::make_pair("aperture_pt", ap.m_aperture_pt),
                    std::make_pair("offset_t", ap.m_offset_t),
                    std::make_pair("offset_pt", ap.m_offset_pt)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("aperture_t") = LongitudinalAperture::DEFAULT_aperture,
             py::arg("aperture_pt") = LongitudinalAperture::DEFAULT_aperture,
             py::arg("offset_t") = LongitudinalAperture::DEFAULT_offset,
             py::arg("offset_pt") = LongitudinalAperture::DEFAULT_offset,
             py::arg("name") = py::none(),
             "A thin element that removes particles by their arrival time and energy."
        )
        .def_property("aperture_t",
            [](LongitudinalAperture & ap) { return ap.m_aperture_t; },
            [](LongitudinalAperture & ap, amrex::ParticleReal aperture_t) {
                ap.m_aperture_t = aperture_t;
            },
            "half-width of the accepted range in t in m; zero or less removes this boundary"
        )
        .def_property("aperture_pt",
            [](LongitudinalAperture & ap) { return ap.m_aperture_pt; },
            [](LongitudinalAperture & ap, amrex::ParticleReal aperture_pt) {
                ap.m_aperture_pt = aperture_pt;
            },
            "half-width of the accepted range in pt; zero or less removes this boundary"
        )
        .def_property("offset_t",
            [](LongitudinalAperture & ap) { return ap.m_offset_t; },
            [](LongitudinalAperture & ap, amrex::ParticleReal offset_t) {
                ap.m_offset_t = offset_t;
            },
            "center of the accepted range in t in m"
        )
        .def_property("offset_pt",
            [](LongitudinalAperture & ap) { return ap.m_offset_pt; },
            [](LongitudinalAperture & ap, amrex::ParticleReal offset_pt) {
                ap.m_offset_pt = offset_pt;
            },
            "center of the accepted range in pt"
        )
    ;
    register_push(py_LongitudinalAperture);
    register_reverse(py_LongitudinalAperture);
    register_copy(py_LongitudinalAperture);

    py::class_<
        LongitudinalImpedance,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_LongitudinalImpedance(me, "LongitudinalImpedance");
    py_LongitudinalImpedance
        .def("__repr__",
             [](LongitudinalImpedance const & el) {
                 return element_name(
                     el,
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("geometry_factor", el.m_geometry_factor),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def("to_dict",
             [](LongitudinalImpedance const & el) {
                 return element_dict(
                     el,
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("frequency", el.m_impedance.m_frequency),
                     std::make_pair("real", el.m_impedance.m_real),
                     std::make_pair("imag", el.m_impedance.m_imag),
                     std::make_pair("geometry_factor", el.m_geometry_factor),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def(py::init([](
                 amrex::ParticleReal circumference,
                 std::vector<amrex::ParticleReal> frequency,
                 std::vector<amrex::ParticleReal> real,
                 std::vector<amrex::ParticleReal> imag,
                 amrex::ParticleReal geometry_factor,
                 int num_harmonics,
                 std::optional<std::string> name
             )
             {
                 return new LongitudinalImpedance(
                     circumference,
                     LongitudinalImpedance::ImpedanceTable(
                         std::move(frequency), std::move(real), std::move(imag)),
                     geometry_factor, num_harmonics, name);
             }),
             py::kw_only(),
             py::arg("circumference"),
             py::arg("frequency") = std::vector<amrex::ParticleReal>{},
             py::arg("real") = std::vector<amrex::ParticleReal>{},
             py::arg("imag") = std::vector<amrex::ParticleReal>{},
             py::arg("geometry_factor") = LongitudinalImpedance::DEFAULT_geometry_factor,
             py::arg("num_harmonics") = LongitudinalImpedance::DEFAULT_num_harmonics,
             py::arg("name") = py::none(),
             "The longitudinal impedance of a ring, concentrated at one position."
        )
        .def_property("circumference",
            [](LongitudinalImpedance & el) { return el.m_circumference; },
            [](LongitudinalImpedance & el, amrex::ParticleReal circumference) {
                el.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
        .def_property_readonly("frequency",
            [](LongitudinalImpedance const & el) { return el.m_impedance.m_frequency; },
            "frequencies of the impedance in Hz"
        )
        .def_property_readonly("real",
            [](LongitudinalImpedance const & el) { return el.m_impedance.m_real; },
            "real part of the impedance in Ohm"
        )
        .def_property_readonly("imag",
            [](LongitudinalImpedance const & el) { return el.m_impedance.m_imag; },
            "imaginary part of the impedance in Ohm"
        )
        .def("set_impedance",
            [](LongitudinalImpedance & el,
               std::vector<amrex::ParticleReal> frequency,
               std::vector<amrex::ParticleReal> real,
               std::vector<amrex::ParticleReal> imag) {
                el.m_impedance = LongitudinalImpedance::ImpedanceTable(
                    std::move(frequency), std::move(real), std::move(imag));
            },
            py::arg("frequency"), py::arg("real"), py::arg("imag"),
            "Replace the impedance, e.g., if it depends on the energy of the beam.\n\n"
            "The arrays are validated together, so a rejected update leaves the element unchanged."
        )
        .def_property("num_harmonics",
            [](LongitudinalImpedance & el) { return el.m_num_harmonics; },
            [](LongitudinalImpedance & el, int num_harmonics) {
                el.set_num_harmonics(num_harmonics);
            },
            "number of harmonics of the revolution frequency"
        )
        .def_property("geometry_factor",
            [](LongitudinalImpedance & el) { return el.m_geometry_factor; },
            [](LongitudinalImpedance & el, amrex::ParticleReal g) { el.m_geometry_factor = g; },
            "geometry factor g of the longitudinal space charge impedance per turn, "
            "Z/n = i Z_0 g / (2 beta gamma^2)"
        )
    ;
    register_push(py_LongitudinalImpedance);
    register_reverse(py_LongitudinalImpedance);
    register_copy(py_LongitudinalImpedance);

    py::class_<
        LongitudinalResonator,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_LongitudinalResonator(me, "LongitudinalResonator");
    py_LongitudinalResonator
        .def("__repr__",
             [](LongitudinalResonator const & el) {
                 return element_name(
                     el,
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("shunt_impedance", el.m_resonator.m_shunt_impedance),
                     std::make_pair("quality_factor", el.m_resonator.m_quality_factor),
                     std::make_pair("resonance", el.m_resonator.m_resonance)
                 );
             }
        )
        .def("to_dict",
             [](LongitudinalResonator const & el) {
                 return element_dict(
                     el,
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("shunt_impedance", el.m_resonator.m_shunt_impedance),
                     std::make_pair("quality_factor", el.m_resonator.m_quality_factor),
                     std::make_pair("resonance", el.m_resonator.m_resonance),
                     std::make_pair("steady_state", el.m_steady_state),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def(py::init<
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 bool,
                 int,
                 std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("circumference"),
             py::arg("shunt_impedance"),
             py::arg("quality_factor"),
             py::arg("resonance"),
             py::arg("steady_state") = LongitudinalResonator::DEFAULT_steady_state,
             py::arg("num_harmonics") = LongitudinalResonator::DEFAULT_num_harmonics,
             py::arg("name") = py::none(),
             "A resonator in a ring that remembers its voltage from turn to turn."
        )
        .def_property("circumference",
            [](LongitudinalResonator & el) { return el.m_circumference; },
            [](LongitudinalResonator & el, amrex::ParticleReal circumference) {
                el.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
        .def_property("shunt_impedance",
            [](LongitudinalResonator & el) { return el.m_resonator.m_shunt_impedance; },
            [](LongitudinalResonator & el, amrex::ParticleReal R) {
                el.m_resonator.m_shunt_impedance = R;
            },
            "shunt impedance in Ohm"
        )
        .def_property("quality_factor",
            [](LongitudinalResonator & el) { return el.m_resonator.m_quality_factor; },
            [](LongitudinalResonator & el, amrex::ParticleReal Q) { el.set_quality_factor(Q); },
            "quality factor, larger than 0.5"
        )
        .def_property("resonance",
            [](LongitudinalResonator & el) { return el.m_resonator.m_resonance; },
            [](LongitudinalResonator & el, amrex::ParticleReal resonance) {
                el.set_resonance(resonance);
            },
            "resonance frequency in Hz"
        )
        .def_property("steady_state",
            [](LongitudinalResonator & el) { return el.m_steady_state; },
            [](LongitudinalResonator & el, bool steady_state) { el.m_steady_state = steady_state; },
            "the beam had the same line density in all turns before its first passage"
        )
        .def_property("num_harmonics",
            [](LongitudinalResonator & el) { return el.m_num_harmonics; },
            [](LongitudinalResonator & el, int num_harmonics) {
                el.set_num_harmonics(num_harmonics);
            },
            "number of harmonics of the revolution frequency"
        )
        .def_property("voltage",
            [](LongitudinalResonator & el) { return el.m_voltage; },
            [](LongitudinalResonator & el, std::optional<std::complex<double>> voltage) {
                el.m_voltage = voltage;
            },
            "Complex voltage in V that the beam induced in all previous turns, at the next "
            "passage\n"
            "of the reference particle, or None before the first passage. The real part changes\n"
            "the energy of the particles. Set it to None to start again."
        )
    ;
    register_push(py_LongitudinalResonator);
    register_reverse(py_LongitudinalResonator);
    register_copy(py_LongitudinalResonator);

    py::class_<ChrDrift, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ChrDrift(me, "ChrDrift");
    py_ChrDrift
        .def("__repr__",
             [](ChrDrift const & chr_drift) {
                 return element_name(chr_drift);
             }
        )
        .def("to_dict",
            [](ChrDrift const & chr_drift) {
                return element_dict(chr_drift);
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("dx") = ChrDrift::DEFAULT_dx,
             py::arg("dy") = ChrDrift::DEFAULT_dy,
             py::arg("rotation") = ChrDrift::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ChrDrift::DEFAULT_aperture_x,
             py::arg("aperture_y") = ChrDrift::DEFAULT_aperture_y,
             py::arg("nslice") = ChrDrift::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A Drift with chromatic effects included."
        )
    ;
    register_push(py_ChrDrift);
    register_reverse(py_ChrDrift);
    register_copy(py_ChrDrift);

    py::class_<ChrQuad, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ChrQuad(me, "ChrQuad");
    py_ChrQuad
        .def("__repr__",
             [](ChrQuad const & chr_quad) {
                 return element_name(
                     chr_quad,
                     std::make_pair("k", chr_quad.m_k)
                 );
             }
        )
        .def("to_dict",
             [](ChrQuad const & chr_quad) {
                 return element_dict(
                     chr_quad,
                     std::make_pair("k", chr_quad.m_k),
                     std::make_pair("unit", chr_quad.m_unit)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k"),
             py::arg("unit") = ChrQuad::DEFAULT_unit,
             py::arg("dx") = ChrQuad::DEFAULT_dx,
             py::arg("dy") = ChrQuad::DEFAULT_dy,
             py::arg("rotation") = ChrQuad::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ChrQuad::DEFAULT_aperture_x,
             py::arg("aperture_y") = ChrQuad::DEFAULT_aperture_y,
             py::arg("nslice") = ChrQuad::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A Quadrupole magnet with chromatic effects included."
        )
        .def_property("k",
            [](ChrQuad & cq) { return cq.m_k; },
            [](ChrQuad & cq, amrex::ParticleReal k) { cq.m_k = k; },
            "quadrupole strength in 1/m^2 (or T/m)"
        )
        .def_property("unit",
            [](ChrQuad & cq) { return cq.m_unit; },
            [](ChrQuad & cq, int unit) { cq.m_unit = unit; },
            "unit specification for quad strength"
        )
    ;
    register_push(py_ChrQuad);
    register_reverse(py_ChrQuad);
    register_copy(py_ChrQuad);

    py::class_<ChrPlasmaLens, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ChrPlasmaLens(me, "ChrPlasmaLens");
    py_ChrPlasmaLens
        .def("__repr__",
             [](ChrPlasmaLens const & chr_pl_lens) {
                 return element_name(
                     chr_pl_lens,
                     std::make_pair("k", chr_pl_lens.m_k)
                 );
             }
        )
        .def("to_dict",
             [](ChrPlasmaLens const & chr_pl_lens) {
                 return element_dict(
                     chr_pl_lens,
                     std::make_pair("k", chr_pl_lens.m_k),
                     std::make_pair("unit", chr_pl_lens.m_unit)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k"),
             py::arg("unit") = ChrPlasmaLens::DEFAULT_unit,
             py::arg("dx") = ChrPlasmaLens::DEFAULT_dx,
             py::arg("dy") = ChrPlasmaLens::DEFAULT_dy,
             py::arg("rotation") = ChrPlasmaLens::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ChrPlasmaLens::DEFAULT_aperture_x,
             py::arg("aperture_y") = ChrPlasmaLens::DEFAULT_aperture_y,
             py::arg("nslice") = ChrPlasmaLens::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An active Plasma Lens with chromatic effects included."
        )
        .def_property("k",
            [](ChrPlasmaLens & chr_pl_lens) { return chr_pl_lens.m_k; },
            [](ChrPlasmaLens & chr_pl_lens, amrex::ParticleReal k) { chr_pl_lens.m_k = k; },
            "focusing strength in 1/m^2 (or T/m)"
        )
        .def_property("unit",
            [](ChrPlasmaLens & chr_pl_lens) { return chr_pl_lens.m_unit; },
            [](ChrPlasmaLens & chr_pl_lens, int unit) { chr_pl_lens.m_unit = unit; },
            "unit specification for focusing strength"
        )
    ;
    register_push(py_ChrPlasmaLens);
    register_reverse(py_ChrPlasmaLens);
    register_copy(py_ChrPlasmaLens);

    py::class_<ChrAcc, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, py::smart_holder> py_ChrAcc(me, "ChrAcc");
    py_ChrAcc
        .def("__repr__",
             [](ChrAcc const & chr_acc) {
                 return element_name(
                     chr_acc,
                     std::make_pair("ez", chr_acc.m_ez),
                     std::make_pair("bz", chr_acc.m_bz)
                 );
             }
        )
        .def("to_dict",
             [](ChrAcc const & chr_acc) {
                 return element_dict(
                     chr_acc,
                     std::make_pair("ez", chr_acc.m_ez),
                     std::make_pair("bz", chr_acc.m_bz)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("ez"),
             py::arg("bz"),
             py::arg("dx") = ChrAcc::DEFAULT_dx,
             py::arg("dy") = ChrAcc::DEFAULT_dy,
             py::arg("rotation") = ChrAcc::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ChrAcc::DEFAULT_aperture_x,
             py::arg("aperture_y") = ChrAcc::DEFAULT_aperture_y,
             py::arg("nslice") = ChrAcc::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A region of Uniform Acceleration, with chromatic effects included."
        )
        .def_property("ez",
            [](ChrAcc & ca) { return ca.m_ez; },
            [](ChrAcc & ca, amrex::ParticleReal ez) { ca.m_ez = ez; },
            "electric field strength in 1/m"
        )
        .def_property("bz",
            [](ChrAcc & ca) { return ca.m_bz; },
            [](ChrAcc & ca, amrex::ParticleReal bz) { ca.m_bz = bz; },
            "magnetic field strength in 1/m"
        )
    ;
    register_push(py_ChrAcc);
    register_reverse(py_ChrAcc);
    register_copy(py_ChrAcc);

    py::class_<
        Collimator,
        elements::mixin::Named,
        elements::mixin::Thick,
        elements::mixin::Alignment,
        py::smart_holder
    > py_Collimator(me, "Collimator");
    py_Collimator
        .def("__repr__",
             [](Collimator const & col) {
                 return element_name(
                     col,
                     std::make_pair("material", amrex::getEnumNameString(col.m_material)),
                     std::make_pair("shape", amrex::getEnumNameString(col.m_shape)),
                     std::make_pair("action", amrex::getEnumNameString(col.m_action))
                 );
             }
        )
        .def("to_dict",
             [](Collimator const & col) {
                 return element_dict(
                     col,
                     std::make_pair("material", amrex::getEnumNameString(col.m_material)),
                     std::make_pair("aperture_x", col.m_aperture_x),
                     std::make_pair("aperture_y", col.m_aperture_y),
                     std::make_pair("shape", amrex::getEnumNameString(col.m_shape)),
                     std::make_pair("action", amrex::getEnumNameString(col.m_action)),
                     std::make_pair("density", col.m_density)
                 );
             }
        )
        .def(py::init([](
                 amrex::ParticleReal ds,
                 std::string const & material,
                 amrex::ParticleReal aperture_x,
                 amrex::ParticleReal aperture_y,
                 std::string const & shape,
                 std::string const & action,
                 amrex::ParticleReal density,
                 amrex::ParticleReal dx,
                 amrex::ParticleReal dy,
                 amrex::ParticleReal rotation_degree,
                 int nslice,
                 std::optional<std::string> name
             )
             {
                 return new Collimator(
                     ds,
                     amrex::getEnum<Collimator::Material>(material),
                     aperture_x, aperture_y,
                     amrex::getEnum<Collimator::Shape>(shape),
                     amrex::getEnum<Collimator::Action>(action),
                     density, dx, dy, rotation_degree, nslice, name);
             }),
             py::kw_only(),
             py::arg("ds"),
             py::arg("material"),
             py::arg("aperture_x") = Collimator::DEFAULT_aperture,
             py::arg("aperture_y") = Collimator::DEFAULT_aperture,
             py::arg("shape") = amrex::getEnumNameString(Collimator::DEFAULT_shape),
             py::arg("action") = amrex::getEnumNameString(Collimator::DEFAULT_action),
             py::arg("density") = Collimator::DEFAULT_density,
             py::arg("dx") = Collimator::DEFAULT_dx,
             py::arg("dy") = Collimator::DEFAULT_dy,
             py::arg("rotation") = Collimator::DEFAULT_rotation_degree,
             py::arg("nslice") = Collimator::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A collimator of finite length, in which protons scatter and lose energy."
        )
        .def_property("material",
            [](Collimator & col) { return amrex::getEnumNameString(col.m_material); },
            [](Collimator & col, std::string const & material) {
                col.m_material = amrex::getEnum<Collimator::Material>(material);
            },
            "material (black, carbon, aluminum, iron, copper, tantalum, tungsten, platinum, lead)"
        )
        .def_property("aperture_x",
            [](Collimator & col) { return col.m_aperture_x; },
            [](Collimator & col, amrex::ParticleReal aperture_x) { col.m_aperture_x = aperture_x; },
            "horizontal half-aperture in m; zero or less removes the horizontal boundary"
        )
        .def_property("aperture_y",
            [](Collimator & col) { return col.m_aperture_y; },
            [](Collimator & col, amrex::ParticleReal aperture_y) { col.m_aperture_y = aperture_y; },
            "vertical half-aperture in m; zero or less removes the vertical boundary"
        )
        .def_property("shape",
            [](Collimator & col) { return amrex::getEnumNameString(col.m_shape); },
            [](Collimator & col, std::string const & shape) {
                col.m_shape = amrex::getEnum<Collimator::Shape>(shape);
            },
            "shape of the boundary (rectangular, elliptical)"
        )
        .def_property("action",
            [](Collimator & col) { return amrex::getEnumNameString(col.m_action); },
            [](Collimator & col, std::string const & action) {
                col.m_action = amrex::getEnum<Collimator::Action>(action);
            },
            "opening in the material (transmit) or material inside of the boundary (absorb)"
        )
        .def_property("density",
            [](Collimator & col) { return col.m_density; },
            [](Collimator & col, amrex::ParticleReal density) { col.set_density(density); },
            "density of the material in kg/m^3; zero for the default of the material"
        )
        .def_static("default_density",
            [](std::string const & material) {
                return particles::material::get_properties(
                    amrex::getEnum<Collimator::Material>(material)).density;
            },
            py::arg("material"),
            "Default density of a material in kg/m^3"
        )
    ;
    register_push(py_Collimator);
    register_reverse(py_Collimator);
    register_copy(py_Collimator);

    py::class_<ConstF, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ConstF(me, "ConstF");
    py_ConstF
        .def("__repr__",
             [](ConstF const & constf) {
                 return element_name(
                     constf,
                     std::make_pair("kx", constf.m_kx),
                     std::make_pair("ky", constf.m_ky),
                     std::make_pair("kt", constf.m_kt)
                 );
             }
        )
        .def("to_dict",
             [](ConstF const & constf) {
                 return element_dict(
                     constf,
                     std::make_pair("kx", constf.m_kx),
                     std::make_pair("ky", constf.m_ky),
                     std::make_pair("kt", constf.m_kt)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("kx"),
             py::arg("ky"),
             py::arg("kt"),
             py::arg("dx") = ConstF::DEFAULT_dx,
             py::arg("dy") = ConstF::DEFAULT_dy,
             py::arg("rotation") = ConstF::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ConstF::DEFAULT_aperture_x,
             py::arg("aperture_y") = ConstF::DEFAULT_aperture_y,
             py::arg("nslice") = ConstF::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A linear Constant Focusing element."
        )
        .def_property("kx",
            [](ConstF & cf) { return cf.m_kx; },
            [](ConstF & cf, amrex::ParticleReal kx) { cf.m_kx = kx; },
            "focusing x strength in 1/m"
        )
        .def_property("ky",
            [](ConstF & cf) { return cf.m_ky; },
            [](ConstF & cf, amrex::ParticleReal ky) { cf.m_ky = ky; },
            "focusing y strength in 1/m"
        )
        .def_property("kt",
            [](ConstF & cf) { return cf.m_kt; },
            [](ConstF & cf, amrex::ParticleReal kt) { cf.m_kt = kt; },
            "focusing t strength in 1/m"
        )
    ;
    register_push(py_ConstF);
    register_reverse(py_ConstF);
    register_copy(py_ConstF);

    py::class_<
        DetuningImpedance,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_DetuningImpedance(me, "DetuningImpedance");
    py_DetuningImpedance
        .def("__repr__",
             [](DetuningImpedance const & el) {
                 return element_name(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def("to_dict",
             [](DetuningImpedance const & el) {
                 return element_dict(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("frequency", el.m_impedance.m_frequency),
                     std::make_pair("real", el.m_impedance.m_real),
                     std::make_pair("imag", el.m_impedance.m_imag),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def(py::init([](
                 std::string const & plane,
                 amrex::ParticleReal circumference,
                 std::vector<amrex::ParticleReal> frequency,
                 std::vector<amrex::ParticleReal> real,
                 std::vector<amrex::ParticleReal> imag,
                 int num_harmonics,
                 std::optional<std::string> name
             )
             {
                 return new DetuningImpedance(
                     amrex::getEnum<DetuningImpedance::Plane>(plane),
                     circumference,
                     DetuningImpedance::ImpedanceTable(
                         std::move(frequency), std::move(real), std::move(imag)),
                     num_harmonics, name);
             }),
             py::kw_only(),
             py::arg("plane"),
             py::arg("circumference"),
             py::arg("frequency"),
             py::arg("real"),
             py::arg("imag"),
             py::arg("num_harmonics") = DetuningImpedance::DEFAULT_num_harmonics,
             py::arg("name") = py::none(),
             "The detuning (quadrupolar) impedance of a ring in one plane, concentrated at one "
             "position."
        )
        .def_property("plane",
            [](DetuningImpedance & el) { return amrex::getEnumNameString(el.m_plane); },
            [](DetuningImpedance & el, std::string const & plane) {
                el.m_plane = amrex::getEnum<DetuningImpedance::Plane>(plane);
            },
            "plane of the deflection (x, y)"
        )
        .def_property("circumference",
            [](DetuningImpedance & el) { return el.m_circumference; },
            [](DetuningImpedance & el, amrex::ParticleReal circumference) {
                el.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
        .def_property_readonly("frequency",
            [](DetuningImpedance const & el) { return el.m_impedance.m_frequency; },
            "frequencies of the impedance in Hz"
        )
        .def_property_readonly("real",
            [](DetuningImpedance const & el) { return el.m_impedance.m_real; },
            "real part of the impedance in Ohm/m"
        )
        .def_property_readonly("imag",
            [](DetuningImpedance const & el) { return el.m_impedance.m_imag; },
            "imaginary part of the impedance in Ohm/m"
        )
        .def("set_impedance",
            [](DetuningImpedance & el,
               std::vector<amrex::ParticleReal> frequency,
               std::vector<amrex::ParticleReal> real,
               std::vector<amrex::ParticleReal> imag) {
                el.m_impedance = DetuningImpedance::ImpedanceTable(
                    std::move(frequency), std::move(real), std::move(imag));
            },
            py::arg("frequency"), py::arg("real"), py::arg("imag"),
            "Replace the impedance, e.g., if it depends on the energy of the beam.\n\n"
            "The arrays are validated together, so a rejected update leaves the element unchanged."
        )
        .def_property("num_harmonics",
            [](DetuningImpedance & el) { return el.m_num_harmonics; },
            [](DetuningImpedance & el, int num_harmonics) { el.set_num_harmonics(num_harmonics); },
            "number of harmonics of the revolution frequency"
        )
    ;
    register_push(py_DetuningImpedance);
    register_reverse(py_DetuningImpedance);
    register_copy(py_DetuningImpedance);

    py::class_<DipEdge, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_DipEdge(me, "DipEdge");
    py_DipEdge
        .def("__repr__",
             [](DipEdge const & dip_edge) {
                 return element_name(
                     dip_edge,
                     std::make_pair("psi", dip_edge.m_psi),
                     std::make_pair("rc", dip_edge.m_rc),
                     std::make_pair("g", dip_edge.m_g),
                     std::make_pair("R", dip_edge.m_R),
                     std::make_pair("K0", dip_edge.m_K0),
                     std::make_pair("K1", dip_edge.m_K1),
                     std::make_pair("K2", dip_edge.m_K2),
                     std::make_pair("K3", dip_edge.m_K3),
                     std::make_pair("K4", dip_edge.m_K4),
                     std::make_pair("K5", dip_edge.m_K5),
                     std::make_pair("K6", dip_edge.m_K6),
                     std::make_pair("model", amrex::getEnumNameString(dip_edge.m_model)),
                     std::make_pair("location", amrex::getEnumNameString(dip_edge.m_location)),
                     std::make_pair("modify_ref_part", dip_edge.m_modify_ref_part)
                 );
             }
        )
        .def("to_dict",
             [](DipEdge const & dip_edge) {
                 return element_dict(
                     dip_edge,
                     std::make_pair("psi", dip_edge.m_psi),
                     std::make_pair("rc", dip_edge.m_rc),
                     std::make_pair("g", dip_edge.m_g),
                     std::make_pair("R", dip_edge.m_R),
                     std::make_pair("K0", dip_edge.m_K0),
                     std::make_pair("K1", dip_edge.m_K1),
                     std::make_pair("K2", dip_edge.m_K2),
                     std::make_pair("K3", dip_edge.m_K3),
                     std::make_pair("K4", dip_edge.m_K4),
                     std::make_pair("K5", dip_edge.m_K5),
                     std::make_pair("K6", dip_edge.m_K6),
                     std::make_pair("model", amrex::getEnumNameString(dip_edge.m_model)),
                     std::make_pair("location", amrex::getEnumNameString(dip_edge.m_location)),
                     std::make_pair("modify_ref_part", dip_edge.m_modify_ref_part)
                 );
             }
        )
        .def(py::init([](
            amrex::ParticleReal psi,
            amrex::ParticleReal rc,
            amrex::ParticleReal g,
            amrex::ParticleReal R,
            amrex::ParticleReal K0,
            amrex::ParticleReal K1,
            amrex::ParticleReal K2,
            amrex::ParticleReal K3,
            amrex::ParticleReal K4,
            amrex::ParticleReal K5,
            amrex::ParticleReal K6,
            std::string const & model,
            std::string const & location,
            bool modify_ref_part,
            amrex::ParticleReal dx,
            amrex::ParticleReal dy,
            amrex::ParticleReal rotation_degree,
            amrex::ParticleReal aperture_x,
            amrex::ParticleReal aperture_y,
            std::optional<std::string> name
            )
            {
                 if (R <= 0.0)
                     throw std::invalid_argument(R"(DipEdge parameter R must be > 0.)");

                DipEdge::Model const fm = amrex::getEnum<DipEdge::Model>(model);
                DipEdge::Location const fl = amrex::getEnum<DipEdge::Location>(location);
                return new DipEdge(psi, rc, g, R, K0, K1, K2, K3, K4, K5, K6, fm, fl, modify_ref_part, dx, dy, rotation_degree, aperture_x, aperture_y, name);
            }),
            py::kw_only(),
            py::arg("psi"),
            py::arg("rc"),
            py::arg("g"),
            py::arg("R") = DipEdge::DEFAULT_R,
            py::arg("K0") = DipEdge::DEFAULT_K0,
            py::arg("K1") = DipEdge::DEFAULT_K1,
            py::arg("K2") = DipEdge::DEFAULT_K2,
            py::arg("K3") = DipEdge::DEFAULT_K3,
            py::arg("K4") = DipEdge::DEFAULT_K4,
            py::arg("K5") = DipEdge::DEFAULT_K5,
            py::arg("K6") = DipEdge::DEFAULT_K6,
            py::arg("model") = amrex::getEnumNameString(DipEdge::DEFAULT_model),
            py::arg("location") = amrex::getEnumNameString(DipEdge::DEFAULT_location),
            py::arg("modify_ref_part") = DipEdge::DEFAULT_modify_ref_part,
            py::arg("dx") = DipEdge::DEFAULT_dx,
            py::arg("dy") = DipEdge::DEFAULT_dy,
            py::arg("rotation") = DipEdge::DEFAULT_rotation_degree,
            py::arg("aperture_x") = DipEdge::DEFAULT_aperture_x,
            py::arg("aperture_y") = DipEdge::DEFAULT_aperture_y,
            py::arg("name") = py::none(),
            "Edge focusing associated with bend entry or exit."
        )
        .def_property("psi",
            [](DipEdge & dip_edge) { return dip_edge.m_psi; },
            [](DipEdge & dip_edge, amrex::ParticleReal psi) { dip_edge.m_psi = psi; },
            "Pole face angle in rad"
        )
        .def_property("rc",
            [](DipEdge & dip_edge) { return dip_edge.m_rc; },
            [](DipEdge & dip_edge, amrex::ParticleReal rc) { dip_edge.m_rc = rc; },
            "Radius of curvature in m"
        )
        .def_property("g",
            [](DipEdge & dip_edge) { return dip_edge.m_g; },
            [](DipEdge & dip_edge, amrex::ParticleReal g) { dip_edge.m_g = g; },
            "Gap parameter in m"
        )
        .def_property("R",
            [](DipEdge & dip_edge) { return dip_edge.m_R; },
            [](DipEdge & dip_edge, amrex::ParticleReal R) {
                if (R <= 0.0)
                     throw std::invalid_argument(R"(DipEdge parameter R must be > 0.)");
                dip_edge.m_R = R;
            },
            "Length scale for field integrals in m"
        )
        .def_property("K0",
            [](DipEdge & dip_edge) { return dip_edge.m_K0; },
            [](DipEdge & dip_edge, amrex::ParticleReal K0) { dip_edge.m_K0 = K0; },
            "Fringe field integral (unitless)"
        )
        .def_property("K1",
            [](DipEdge & dip_edge) { return dip_edge.m_K1; },
            [](DipEdge & dip_edge, amrex::ParticleReal K1) { dip_edge.m_K1 = K1; },
            "Fringe field integral (unitless)"
        )
        .def_property("K2",
            [](DipEdge & dip_edge) { return dip_edge.m_K2; },
            [](DipEdge & dip_edge, amrex::ParticleReal K2) { dip_edge.m_K2 = K2; },
            "Fringe field integral (unitless)"
        )
        .def_property("K3",
            [](DipEdge & dip_edge) { return dip_edge.m_K3; },
            [](DipEdge & dip_edge, amrex::ParticleReal K3) { dip_edge.m_K3 = K3; },
            "Fringe field integral (unitless)"
        )
        .def_property("K4",
            [](DipEdge & dip_edge) { return dip_edge.m_K4; },
            [](DipEdge & dip_edge, amrex::ParticleReal K4) { dip_edge.m_K4 = K4; },
            "Fringe field integral (unitless)"
        )
        .def_property("K5",
            [](DipEdge & dip_edge) { return dip_edge.m_K5; },
            [](DipEdge & dip_edge, amrex::ParticleReal K5) { dip_edge.m_K5 = K5; },
            "Fringe field integral (unitless)"
        )
        .def_property("K6",
            [](DipEdge & dip_edge) { return dip_edge.m_K6; },
            [](DipEdge & dip_edge, amrex::ParticleReal K6) { dip_edge.m_K6 = K6; },
            "Fringe field integral (unitless)"
        )
        .def_property("model",
            [](DipEdge & dip_edge) { return amrex::getEnumNameString(dip_edge.m_model); },
            [](DipEdge & dip_edge, std::string const & model) {
                dip_edge.m_model = amrex::getEnum<DipEdge::Model>(model);
            },
            "Fringe field model"
        )
        .def_property("location",
            [](DipEdge & dip_edge) { return amrex::getEnumNameString(dip_edge.m_location); },
            [](DipEdge & dip_edge, std::string const & location) {
                dip_edge.m_location = amrex::getEnum<DipEdge::Location>(location);
            },
            "Fringe field location (entry or exit)"
        )
        .def_property("modify_ref_part",
            [](DipEdge & dip_edge) { return dip_edge.m_modify_ref_part; },
            [](DipEdge & dip_edge, bool modify_ref_part) { dip_edge.m_modify_ref_part = modify_ref_part; },
            "Apply DipEdge to reference particle (boolean)."
        )

    ;
    register_push(py_DipEdge);
    register_reverse(py_DipEdge);
    register_copy(py_DipEdge);

    py::class_<QuadEdge, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_QuadEdge(me, "QuadEdge");
    py_QuadEdge
        .def("__repr__",
             [](QuadEdge const & quadedge) {
                 return element_name(
                     quadedge,
                     std::make_pair("k", quadedge.m_k)
                 );
             }
        )
        .def("to_dict",
            [](QuadEdge const & quadedge) {
                return element_dict(
                    quadedge,
                    std::make_pair("k", quadedge.m_k),
                    std::make_pair("unit", quadedge.m_unit),
                    std::make_pair("flag", amrex::getEnumNameString(quadedge.m_flag))
                );
            }
        )
        .def(py::init([](
                amrex::ParticleReal k,
                int unit,
                std::string const & flag,
                amrex::ParticleReal dx,
                amrex::ParticleReal dy,
                amrex::ParticleReal rotation_degree,
                amrex::ParticleReal aperture_x,
                amrex::ParticleReal aperture_y,
                std::optional<std::string> name
             )
             {
                 QuadEdge::Location const fl = amrex::getEnum<QuadEdge::Location>(flag);
                 return new QuadEdge(k, unit, fl, dx, dy, rotation_degree, aperture_x, aperture_y, name);
             }),
             py::kw_only(),
             py::arg("k"),
             py::arg("unit") = QuadEdge::DEFAULT_unit,
             py::arg("flag") = amrex::getEnumNameString(QuadEdge::DEFAULT_flag),
             py::arg("dx") = QuadEdge::DEFAULT_dx,
             py::arg("dy") = QuadEdge::DEFAULT_dy,
             py::arg("rotation") = QuadEdge::DEFAULT_rotation_degree,
             py::arg("aperture_x") = QuadEdge::DEFAULT_aperture_x,
             py::arg("aperture_y") = QuadEdge::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             R"(A thin quadrupole fringe field element. Flag must be "entry" or "exit".)"
        )
        .def_property("k",
            [](QuadEdge & quadedge) { return quadedge.m_k; },
            [](QuadEdge & quadedge, amrex::ParticleReal k) { quadedge.m_k = k; },
            "quadrupole focusing strength (1/meter^2 OR T/m)"
        )
        .def_property("unit",
            [](QuadEdge & quadedge) { return quadedge.m_unit; },
            [](QuadEdge & quadedge, int unit) { quadedge.m_unit = unit; },
            "unit specification for quad strength"
        )
    ;
    register_push(py_QuadEdge);
    register_reverse(py_QuadEdge);
    register_copy(py_QuadEdge);

    py::class_<Drift, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Drift(me, "Drift");
    py_Drift
        .def("__repr__",
             [](Drift const & drift) {
                 return element_name(drift);
             }
        )
        .def("to_dict",
             [](Drift const & drift) {
                 return element_dict(drift);
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("dx") = Drift::DEFAULT_dx,
             py::arg("dy") = Drift::DEFAULT_dy,
             py::arg("rotation") = Drift::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Drift::DEFAULT_aperture_x,
             py::arg("aperture_y") = Drift::DEFAULT_aperture_y,
             py::arg("nslice") = Drift::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A drift."
        )
    ;
    register_push(py_Drift);
    register_reverse(py_Drift);
    register_copy(py_Drift);

    py::class_<
        ElectronCloud,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_ElectronCloud(me, "ElectronCloud");
    py_ElectronCloud
        .def("__repr__",
             [](ElectronCloud const & el) {
                 return element_name(
                     el,
                     std::make_pair("length", el.m_model.m_length),
                     std::make_pair("density", el.m_model.m_density),
                     std::make_pair(
                         "pipe_shape", amrex::getEnumNameString(el.m_model.m_pipe.m_shape)),
                     std::make_pair("pipe_aperture_x", el.m_model.m_pipe.m_aperture_x),
                     std::make_pair("pipe_aperture_y", el.m_model.m_pipe.m_aperture_y)
                 );
             }
        )
        .def("to_dict",
             [](ElectronCloud const & el) {
                 auto const optional = [](std::optional<amrex::ParticleReal> const & v) {
                     return v ? ElementPropertyTypes(*v) : ElementPropertyTypes(py::none());
                 };
                 return element_dict(
                     el,
                     std::make_pair("length", el.m_model.m_length),
                     std::make_pair("density", el.m_model.m_density),
                     std::make_pair(
                         "pipe_shape", amrex::getEnumNameString(el.m_model.m_pipe.m_shape)),
                     std::make_pair("pipe_aperture_x", el.m_model.m_pipe.m_aperture_x),
                     std::make_pair("pipe_aperture_y", el.m_model.m_pipe.m_aperture_y),
                     std::make_pair("cloud_size_x", optional(el.m_model.m_cloud_size_x)),
                     std::make_pair("cloud_size_y", optional(el.m_model.m_cloud_size_y)),
                     std::make_pair("num_cells", el.m_model.m_num_cells),
                     std::make_pair("num_steps", el.m_model.m_num_steps),
                     std::make_pair("num_electrons", el.m_model.m_num_electrons),
                     std::make_pair("circumference", optional(el.m_model.m_circumference)),
                     std::make_pair("wall", amrex::getEnumNameString(el.m_model.m_wall)),
                     std::make_pair("peak_yield", optional(el.m_model.m_peak_yield)),
                     std::make_pair("wall_source", el.m_model.m_wall_source),
                     std::make_pair("gas_source", el.m_model.m_gas_source),
                     std::make_pair("magnetic_field", std::vector<amrex::ParticleReal>(
                         el.m_model.m_magnetic_field.begin(), el.m_model.m_magnetic_field.end())),
                     std::make_pair("beam_smoothing", el.m_model.m_beam_smoothing)
                 );
             }
        )
        .def(py::init([](
                 amrex::ParticleReal length,
                 amrex::ParticleReal density,
                 amrex::Real pipe_aperture_x,
                 amrex::Real pipe_aperture_y,
                 std::string const & pipe_shape,
                 std::optional<amrex::ParticleReal> cloud_size_x,
                 std::optional<amrex::ParticleReal> cloud_size_y,
                 int num_cells,
                 int num_steps,
                 int num_electrons,
                 std::optional<amrex::ParticleReal> circumference,
                 std::string const & wall,
                 std::optional<amrex::ParticleReal> peak_yield,
                 amrex::ParticleReal wall_source,
                 amrex::ParticleReal gas_source,
                 std::array<amrex::ParticleReal, 3> const & magnetic_field,
                 amrex::ParticleReal beam_smoothing,
                 std::optional<std::string> name
             )
             {
                 ElectronCloud::Pipe const pipe{
                     amrex::getEnum<ElectronCloud::Shape>(pipe_shape),
                     pipe_aperture_x, pipe_aperture_y
                 };
                 auto cloud = std::make_unique<ElectronCloud>(
                     length, density, pipe, cloud_size_x, cloud_size_y,
                     num_cells, num_steps, num_electrons, name);
                 cloud->set_circumference(circumference);
                 cloud->set_wall(amrex::getEnum<ElectronCloud::Wall>(wall), peak_yield);
                 cloud->set_sources(wall_source, gas_source);
                 cloud->set_magnetic_field(magnetic_field);
                 cloud->set_beam_smoothing(beam_smoothing);
                 return cloud;
             }),
             py::kw_only(),
             py::arg("length"),
             py::arg("density"),
             py::arg("pipe_aperture_x"),
             py::arg("pipe_aperture_y"),
             py::arg("pipe_shape") = ElectronCloud::DEFAULT_pipe_shape,
             py::arg("cloud_size_x") = py::none(),
             py::arg("cloud_size_y") = py::none(),
             py::arg("num_cells") = ElectronCloud::DEFAULT_num_cells,
             py::arg("num_steps") = ElectronCloud::DEFAULT_num_steps,
             py::arg("num_electrons") = ElectronCloud::DEFAULT_num_electrons,
             py::arg("circumference") = py::none(),
             py::arg("wall") = ElectronCloud::DEFAULT_wall,
             py::arg("peak_yield") = py::none(),
             py::arg("wall_source") = 0,
             py::arg("gas_source") = 0,
             py::arg("magnetic_field") = std::array<amrex::ParticleReal, 3>{},
             py::arg("beam_smoothing") = 0,
             py::arg("name") = py::none(),
             "An electron cloud in a beam pipe, which acts on the beam at one position."
        )
        .def_property("length",
            [](ElectronCloud & el) { return el.m_model.m_length; },
            [](ElectronCloud & el, amrex::ParticleReal length) { el.m_model.m_length = length; },
            "length of the cloud along the beam pipe in m"
        )
        .def_property("density",
            [](ElectronCloud & el) { return el.m_model.m_density; },
            [](ElectronCloud & el, amrex::ParticleReal density) { el.set_density(density); },
            "density of the electrons in 1/m^3 in a new cloud"
        )
        .def_property("pipe_shape",
            [](ElectronCloud & el) { return amrex::getEnumNameString(el.m_model.m_pipe.m_shape); },
            [](ElectronCloud & el, std::string const & shape) {
                auto pipe = el.m_model.m_pipe;
                pipe.m_shape = amrex::getEnum<ElectronCloud::Shape>(shape);
                el.set_pipe(pipe);
            },
            "cross section of the beam pipe (elliptical, rectangular)"
        )
        .def_property("pipe_aperture_x",
            [](ElectronCloud & el) { return el.m_model.m_pipe.m_aperture_x; },
            [](ElectronCloud & el, amrex::Real aperture_x) {
                auto pipe = el.m_model.m_pipe;
                pipe.m_aperture_x = aperture_x;
                el.set_pipe(pipe);
            },
            "horizontal half aperture of the beam pipe in m"
        )
        .def_property("pipe_aperture_y",
            [](ElectronCloud & el) { return el.m_model.m_pipe.m_aperture_y; },
            [](ElectronCloud & el, amrex::Real aperture_y) {
                auto pipe = el.m_model.m_pipe;
                pipe.m_aperture_y = aperture_y;
                el.set_pipe(pipe);
            },
            "vertical half aperture of the beam pipe in m"
        )
        .def_property("cloud_size_x",
            [](ElectronCloud & el) { return el.m_model.m_cloud_size_x; },
            [](ElectronCloud & el, std::optional<amrex::ParticleReal> size_x) {
                el.set_cloud_size(size_x, el.m_model.m_cloud_size_y);
            },
            "horizontal half size of a new cloud in m, or None for the beam pipe"
        )
        .def_property("cloud_size_y",
            [](ElectronCloud & el) { return el.m_model.m_cloud_size_y; },
            [](ElectronCloud & el, std::optional<amrex::ParticleReal> size_y) {
                el.set_cloud_size(el.m_model.m_cloud_size_x, size_y);
            },
            "vertical half size of a new cloud in m, or None for the beam pipe"
        )
        .def_property("num_cells",
            [](ElectronCloud & el) { return el.m_model.m_num_cells; },
            [](ElectronCloud & el, int num_cells) { el.set_num_cells(num_cells); },
            "number of cells over the beam pipe in x, and in y"
        )
        .def_property("num_steps",
            [](ElectronCloud & el) { return el.m_model.m_num_steps; },
            [](ElectronCloud & el, int num_steps) { el.set_num_steps(num_steps); },
            "number of time steps over the length of the beam, or over the circumference"
        )
        .def_property("num_electrons",
            [](ElectronCloud & el) { return el.m_model.m_num_electrons; },
            [](ElectronCloud & el, int num_electrons) { el.set_num_electrons(num_electrons); },
            "number of macro-electrons, an even number"
        )
        .def_property("circumference",
            [](ElectronCloud & el) { return el.m_model.m_circumference; },
            [](ElectronCloud & el, std::optional<amrex::ParticleReal> circumference) {
                el.set_circumference(circumference);
            },
            "distance of two passages of the beam in m, between which the electrons stay in the\n"
            "pipe, or None for a new cloud in every passage"
        )
        .def_property("wall",
            [](ElectronCloud & el) { return amrex::getEnumNameString(el.m_model.m_wall); },
            [](ElectronCloud & el, std::string const & wall) {
                el.set_wall(amrex::getEnum<ElectronCloud::Wall>(wall), el.m_model.m_peak_yield);
            },
            "surface of the wall (absorbing, copper, stainless_steel, titanium_nitride)"
        )
        .def_property("peak_yield",
            [](ElectronCloud & el) { return el.m_model.m_peak_yield; },
            [](ElectronCloud & el, std::optional<amrex::ParticleReal> peak_yield) {
                el.set_wall(el.m_model.m_wall, peak_yield);
            },
            "maximum number of emitted electrons per electron that hits the wall, for normal\n"
            "incidence, or None for the one of the wall"
        )
        .def_property("wall_source",
            [](ElectronCloud & el) { return el.m_model.m_wall_source; },
            [](ElectronCloud & el, amrex::ParticleReal source) {
                el.set_sources(source, el.m_model.m_gas_source);
            },
            "electrons from the wall per beam particle and m of the pipe"
        )
        .def_property("gas_source",
            [](ElectronCloud & el) { return el.m_model.m_gas_source; },
            [](ElectronCloud & el, amrex::ParticleReal source) {
                el.set_sources(el.m_model.m_wall_source, source);
            },
            "electrons from the residual gas per beam particle and m of the pipe"
        )
        .def_property("magnetic_field",
            [](ElectronCloud & el) { return el.m_model.m_magnetic_field; },
            [](ElectronCloud & el, std::array<amrex::ParticleReal, 3> const & magnetic_field) {
                el.set_magnetic_field(magnetic_field);
            },
            "uniform magnetic field (x, y, z) in T, which acts on the electrons"
        )
        .def_property("beam_smoothing",
            [](ElectronCloud & el) { return el.m_model.m_beam_smoothing; },
            [](ElectronCloud & el, amrex::ParticleReal rms_length) {
                el.set_beam_smoothing(rms_length);
            },
            "rms length in t in m of an average of the beam, which reduces the noise in the field\n"
            "that acts on the electrons"
        )
        .def("secondary_yield",
            py::vectorize([](
                ElectronCloud const * el, amrex::ParticleReal energy, amrex::ParticleReal angle
            ) {
                return el->secondary_yield(energy, angle);
            }),
            py::arg("energy"),
            py::arg("angle") = 0,
            "Mean number of emitted electrons per electron that hits the wall, for its energy in eV\n"
            "and the angle between its direction and the normal of the wall in rad."
        )
        .def_property("electrons",
            [](ElectronCloud & el) -> std::optional<py::dict> {
                if (!el.m_electrons) { return std::nullopt; }
                py::dict electrons;
                for (std::size_t l = 0; l < electron_components.size(); ++l) {
                    auto const & values = el.m_electrons->m_data[l];
                    electrons[electron_components[l]] = py::array_t<double>(
                        static_cast<py::ssize_t>(values.size()), values.data());
                }
                return electrons;
            },
            [](ElectronCloud & el, std::optional<std::map<std::string, std::vector<double>>>
                const & electrons)
            {
                if (!electrons) {
                    el.m_electrons.reset();
                    return;
                }
                decltype(el.m_electrons)::value_type state;
                for (std::size_t l = 0; l < electron_components.size(); ++l) {
                    auto const values = electrons->find(electron_components[l]);
                    if (values == electrons->end() || electrons->size() != state.m_data.size()) {
                        throw py::key_error(
                            "ElectronCloud: electrons need the keys x, y, ux, uy, uz and w.");
                    }
                    state.m_data[l] = values->second;
                    if (state.m_data[l].size() != state.m_data[0].size()) {
                        throw py::value_error(
                            "ElectronCloud: the arrays of the electrons need the same length.");
                    }
                }
                el.m_electrons = std::move(state);
            },
            "Electrons on this MPI rank at the end of the last passage, or None. The next passage\n"
            "starts with them if there is a circumference, and with a new cloud for None. The arrays\n"
            "are the position x, y in m, the velocity ux, uy, uz in units of c, and the number of\n"
            "electrons per m, w."
        )
        .def_property_readonly("history",
            [](ElectronCloud & el) {
                auto const array = [](std::vector<double> const & v) {
                    return py::array_t<double>(static_cast<py::ssize_t>(v.size()), v.data());
                };
                py::dict history;
                history["t"] = array(el.m_history.m_t);
                history["beam_line_density"] = array(el.m_history.m_beam_line_density);
                history["beam_mean_x"] = array(el.m_history.m_beam_mean_x);
                history["beam_mean_y"] = array(el.m_history.m_beam_mean_y);
                history["line_density"] = array(el.m_history.m_line_density);
                history["mean_x"] = array(el.m_history.m_mean_x);
                history["mean_y"] = array(el.m_history.m_mean_y);
                history["center_density"] = array(el.m_history.m_center_density);
                history["wall_electrons"] = array(el.m_history.m_wall_electrons);
                history["wall_energy"] = array(el.m_history.m_wall_energy);
                return history;
            },
            "Arrays with the line densities in 1/m and the centers in m of the beam and of the\n"
            "electrons for each time step t in m of the last passage of a beam, the density of the\n"
            "electrons in the beam in 1/m^3, and for the last time step the electrons that hit the\n"
            "wall in 1/m and the energy that stays there in J/m. The arrays are empty before the\n"
            "first passage."
        )
    ;
    register_push(py_ElectronCloud);
    register_reverse(py_ElectronCloud);
    register_copy(py_ElectronCloud);

    py::class_<ExactDrift, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ExactDrift(me, "ExactDrift");
    py_ExactDrift
        .def("__repr__",
             [](ExactDrift const & exact_drift) {
                 return element_name(exact_drift);
             }
        )
        .def("to_dict",
             [](ExactDrift const & exact_drift) {
                 return element_dict(exact_drift);
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("dx") = ExactDrift::DEFAULT_dx,
             py::arg("dy") = ExactDrift::DEFAULT_dy,
             py::arg("rotation") = ExactDrift::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ExactDrift::DEFAULT_aperture_x,
             py::arg("aperture_y") = ExactDrift::DEFAULT_aperture_y,
             py::arg("nslice") = ExactDrift::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A Drift using the exact nonlinear map."
        )
    ;
    register_push(py_ExactDrift);
    register_reverse(py_ExactDrift);
    register_copy(py_ExactDrift);

    py::class_<ExactMultipole, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ExactMultipole(me, "ExactMultipole");
    py_ExactMultipole
        .def("__repr__",
             [](ExactMultipole const & exact_multipole) {
                 return element_name(
                     exact_multipole,
                     std::make_pair("unit", exact_multipole.m_unit)
                 );
             }
        )
        .def_property("k_normal",
            [](elements::ExactMultipole const & el) { return el.k_normal_coefficients(); },
            [](elements::ExactMultipole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.k_skew_coefficients());
            },
            "normal multipole coefficients, up to order m=12\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("k_skew",
            [](elements::ExactMultipole const & el) { return el.k_skew_coefficients(); },
            [](elements::ExactMultipole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.k_normal_coefficients(), std::move(v));
            },
            "skew multipole coefficients, up to order m=12\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::ExactMultipole & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("k_normal"), py::arg("k_skew"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
             [](ExactMultipole const & exact_multipole) {
                 return element_dict(
                     exact_multipole,
                     std::make_pair("unit", exact_multipole.m_unit),
                     std::make_pair("k_normal", exact_multipole.k_normal_coefficients()),
                     std::make_pair("k_skew", exact_multipole.k_skew_coefficients()),
                     std::make_pair("mapsteps", exact_multipole.m_mapsteps),
                     std::make_pair("int_order", exact_multipole.m_int_order)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                std::vector<amrex::ParticleReal>,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                int,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k_normal"),
             py::arg("k_skew"),
             py::arg("unit") = ExactMultipole::DEFAULT_unit,
             py::arg("dx") = ExactMultipole::DEFAULT_dx,
             py::arg("dy") = ExactMultipole::DEFAULT_dy,
             py::arg("rotation") = ExactMultipole::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ExactMultipole::DEFAULT_aperture_x,
             py::arg("aperture_y") = ExactMultipole::DEFAULT_aperture_y,
             py::arg("int_order") = ExactMultipole::DEFAULT_int_order,
             py::arg("mapsteps") = ExactMultipole::DEFAULT_mapsteps,
             py::arg("nslice") = ExactMultipole::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A thick Multipole magnet using the exact nonlinear Hamiltonian."
        )
        .def_property("unit",
            [](ExactMultipole & exact_multipole) { return exact_multipole.m_unit; },
            [](ExactMultipole & exact_multipole, int unit) { exact_multipole.m_unit = unit; },
            "unit specification for multipole strength"
        )
        .def_property("int_order",
            [](ExactMultipole & exact_multipole) { return exact_multipole.m_int_order; },
            [](ExactMultipole & exact_multipole, int int_order) {
                if (int_order != 2 && int_order != 4 && int_order != 6)
                    throw std::invalid_argument("ExactMultipole: The order used for symplectic integration must be 2, 4 or 6.");
                exact_multipole.m_int_order = int_order;
            },
            "order of symplectic integration used for particle push in applied fields"
        )
        .def_property("mapsteps",
            [](ExactMultipole & exact_multipole) { return exact_multipole.m_mapsteps; },
            [](ExactMultipole & exact_multipole, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("ExactMultipole: mapsteps must be > 0!");
                exact_multipole.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for particle push in the applied fields"
        )
    ;
    register_push(py_ExactMultipole);
    register_reverse(py_ExactMultipole);
    register_copy(py_ExactMultipole);

    py::class_<ExactCFbend, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ExactCFbend(me, "ExactCFbend");
    py_ExactCFbend
        .def("__repr__",
             [](ExactCFbend const & exact_cfbend) {
                 return element_name(
                     exact_cfbend,
                     std::make_pair("unit", exact_cfbend.m_unit)
                 );
             }
        )
        .def_property("k_normal",
            [](elements::ExactCFbend const & el) { return el.k_normal_coefficients(); },
            [](elements::ExactCFbend & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.k_skew_coefficients());
            },
            "normal multipole coefficients, up to decapole order (m=5)\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("k_skew",
            [](elements::ExactCFbend const & el) { return el.k_skew_coefficients(); },
            [](elements::ExactCFbend & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.k_normal_coefficients(), std::move(v));
            },
            "skew multipole coefficients, up to decapole order (m=5)\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::ExactCFbend & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("k_normal"), py::arg("k_skew"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
             [](ExactCFbend const & exact_cfbend) {
                 return element_dict(
                     exact_cfbend,
                     std::make_pair("unit", exact_cfbend.m_unit),
                     std::make_pair("k_normal", exact_cfbend.k_normal_coefficients()),
                     std::make_pair("k_skew", exact_cfbend.k_skew_coefficients()),
                     std::make_pair("mapsteps", exact_cfbend.m_mapsteps),
                     std::make_pair("int_order", exact_cfbend.m_int_order)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                std::vector<amrex::ParticleReal>,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                int,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k_normal"),
             py::arg("k_skew"),
             py::arg("unit") = ExactCFbend::DEFAULT_unit,
             py::arg("dx") = ExactCFbend::DEFAULT_dx,
             py::arg("dy") = ExactCFbend::DEFAULT_dy,
             py::arg("rotation") = ExactCFbend::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ExactCFbend::DEFAULT_aperture_x,
             py::arg("aperture_y") = ExactCFbend::DEFAULT_aperture_y,
             py::arg("int_order") = ExactCFbend::DEFAULT_int_order,
             py::arg("mapsteps") = ExactCFbend::DEFAULT_mapsteps,
             py::arg("nslice") = ExactCFbend::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A thick combined function bending magnet using the exact nonlinear Hamiltonian."
        )
        .def_property("unit",
            [](ExactCFbend & exact_cfbend) { return exact_cfbend.m_unit; },
            [](ExactCFbend & exact_cfbend, int unit) { exact_cfbend.m_unit = unit; },
            "unit specification for multipole strength"
        )
        .def_property("int_order",
            [](ExactCFbend & exact_cfbend) { return exact_cfbend.m_int_order; },
            [](ExactCFbend & exact_cfbend, int int_order) {
                if (int_order != 2 && int_order != 4 && int_order != 6)
                    throw std::invalid_argument("ExactCFbend: The order used for symplectic integration must be 2, 4 or 6.");
                exact_cfbend.m_int_order = int_order;
            },
            "order of symplectic integration used for particle push in applied fields"
        )
        .def_property("mapsteps",
            [](ExactCFbend & exact_cfbend) { return exact_cfbend.m_mapsteps; },
            [](ExactCFbend & exact_cfbend, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("ExactCFbend: mapsteps must be > 0!");
                exact_cfbend.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for particle push in the applied fields"
        )
    ;
    register_push(py_ExactCFbend);
    register_reverse(py_ExactCFbend);
    register_copy(py_ExactCFbend);

    py::class_<ExactQuad, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ExactQuad(me, "ExactQuad");
    py_ExactQuad
        .def("__repr__",
             [](ExactQuad const & exact_quad) {
                 return element_name(
                     exact_quad,
                     std::make_pair("k", exact_quad.m_k),
                     std::make_pair("unit", exact_quad.m_unit)
                 );
             }
        )
        .def("to_dict",
             [](ExactQuad const & exact_quad) {
                 return element_dict(
                     exact_quad,
                     std::make_pair("k", exact_quad.m_k),
                     std::make_pair("unit", exact_quad.m_unit),
                     std::make_pair("mapsteps", exact_quad.m_mapsteps),
                     std::make_pair("int_order", exact_quad.m_int_order)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                int,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k"),
             py::arg("unit") = ExactQuad::DEFAULT_unit,
             py::arg("dx") = ExactQuad::DEFAULT_dx,
             py::arg("dy") = ExactQuad::DEFAULT_dy,
             py::arg("rotation") = ExactQuad::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ExactQuad::DEFAULT_aperture_x,
             py::arg("aperture_y") = ExactQuad::DEFAULT_aperture_y,
             py::arg("int_order") = ExactQuad::DEFAULT_int_order,
             py::arg("mapsteps") = ExactQuad::DEFAULT_mapsteps,
             py::arg("nslice") = ExactQuad::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A Quadrupole magnet using the exact nonlinear Hamiltonian."
        )
        .def_property("k",
            [](ExactQuad & exact_quad) { return exact_quad.m_k; },
            [](ExactQuad & exact_quad, amrex::ParticleReal k) { exact_quad.m_k = k; },
            "quadrupole strength in 1/m^2 (or T/m)"
        )
        .def_property("unit",
            [](ExactQuad & exact_quad) { return exact_quad.m_unit; },
            [](ExactQuad & exact_quad, int unit) { exact_quad.m_unit = unit; },
            "unit specification for quad strength"
        )
        .def_property("int_order",
            [](ExactQuad & exact_quad) { return exact_quad.m_int_order; },
            [](ExactQuad & exact_quad, int int_order) {
                if (int_order != 2 && int_order != 4 && int_order != 6)
                    throw std::invalid_argument("ExactQuad: The order used for symplectic integration must be 2, 4 or 6.");
                exact_quad.m_int_order = int_order;
            },
            "order of symplectic integration used for particle push in applied fields"
        )
        .def_property("mapsteps",
            [](ExactQuad & exact_quad) { return exact_quad.m_mapsteps; },
            [](ExactQuad & exact_quad, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("ExactQuad: mapsteps must be > 0!");
                exact_quad.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for particle push in the applied fields"
        )
    ;
    register_push(py_ExactQuad);
    register_reverse(py_ExactQuad);
    register_copy(py_ExactQuad);

    py::class_<ExactSbend, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ExactSbend(me, "ExactSbend");
    py_ExactSbend
        .def("__repr__",
             [](ExactSbend const & exact_sbend) {
                 return element_name(
                     exact_sbend,
                     std::make_pair("phi", exact_sbend.m_phi / ExactSbend::degree2rad),
                     std::make_pair("B", exact_sbend.m_B)
                 );
             }
        )
        .def("to_dict",
            [](ExactSbend const & exact_sbend, bool in_degrees) {
                if (in_degrees) {
                    return element_dict(
                        exact_sbend,
                        std::make_pair("phi", exact_sbend.m_phi / ExactSbend::degree2rad),
                                                                   // once fixed, update src/python/impactx/extensions/KnownElementsList.py
                        std::make_pair("B", exact_sbend.m_B)
                    );
                } else {
                    // legacy: buggy radians instead of degrees
                    py::warnings::warn(
                        "Warning: ExactSbend.to_dict() has a known bug, "
                        "returning phi in radians than degrees. "
                        "Please use ExactSbend.to_dict(in_degrees=True) instead.",
                        PyExc_RuntimeWarning,
                        2
                    );
                    return element_dict(
                        exact_sbend,
                        std::make_pair("phi", exact_sbend.m_phi),  // BUG: constructor is in degrees
                        std::make_pair("B", exact_sbend.m_B)
                    );
                }
            },
            py::arg("in_degrees") = false
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("phi"),
             py::arg("B") = ExactSbend::DEFAULT_B,
             py::arg("dx") = ExactSbend::DEFAULT_dx,
             py::arg("dy") = ExactSbend::DEFAULT_dy,
             py::arg("rotation") = ExactSbend::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ExactSbend::DEFAULT_aperture_x,
             py::arg("aperture_y") = ExactSbend::DEFAULT_aperture_y,
             py::arg("nslice") = ExactSbend::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An ideal sector bend using the exact nonlinear map.  When B = 0, the reference bending radius is defined by r0 = length / (angle in rad), corresponding to a magnetic field of B = rigidity / r0; otherwise the reference bending radius is defined by r0 = rigidity / B."
        )
        .def("rc", &ExactSbend::rc,
            py::arg("ref"),
            "Radius of curvature in m"
        )
        .def_property("phi",
            [](ExactSbend & exact_sbend) { return exact_sbend.m_phi; },
            [](ExactSbend & exact_sbend, amrex::ParticleReal phi) { exact_sbend.m_phi = phi; },
            "Bend angle in radian"
        )
        /* BUG, should be in degrees like this:
        .def_property("phi",
            [](ExactSbend & exact_sbend) { return exact_sbend.m_phi / ExactSbend::degree2rad; },
            [](ExactSbend & exact_sbend, amrex::ParticleReal phi_deg) {
                exact_sbend.m_phi = phi_deg * ExactSbend::degree2rad;
            },
            "Bend angle in degrees"
        )
        */
        .def_property("B",
            [](ExactSbend & exact_sbend) { return exact_sbend.m_B; },
            [](ExactSbend & exact_sbend, amrex::ParticleReal B) { exact_sbend.m_B = B; },
            "Magnetic field in Tesla; when B = 0 (default), the reference bending radius is defined by r0 = length / (angle in rad), corresponding to a magnetic field of B = rigidity / r0; otherwise the reference bending radius is defined by r0 = rigidity / B"
        )
    ;
    register_push(py_ExactSbend);
    register_reverse(py_ExactSbend);
    register_copy(py_ExactSbend);

    py::class_<
        FieldMap3D,
        elements::mixin::Named,
        elements::mixin::Thick,
        elements::mixin::Alignment,
        elements::mixin::PipeAperture,
        py::smart_holder
    > py_FieldMap3D(me, "FieldMap3D");
    py_FieldMap3D
        .def("__repr__",
             [](FieldMap3D const & map) {
                 return element_name(
                     map,
                     std::make_pair("bscale", map.m_bscale),
                     std::make_pair("escale", map.m_escale),
                     std::make_pair("freq", map.m_freq),
                     std::make_pair("phase", map.m_phase)
                 );
             }
        )
        .def("to_dict",
            [](FieldMap3D const & map) {
                FieldMap const & field = map.field();
                auto ret = element_dict(
                    map,
                    std::make_pair("xmin", field.extent()[0]),
                    std::make_pair("xmax", field.extent()[1]),
                    std::make_pair("ymin", field.extent()[2]),
                    std::make_pair("ymax", field.extent()[3]),
                    std::make_pair("bscale", map.m_bscale),
                    std::make_pair("escale", map.m_escale),
                    std::make_pair("freq", map.m_freq),
                    std::make_pair("phase", map.m_phase),
                    std::make_pair("follow_orbit", map.m_follow_orbit),
                    std::make_pair("x_in", map.m_x_in),
                    std::make_pair("phi_in", map.m_phi_in),
                    std::make_pair("int_order", map.m_int_order),
                    std::make_pair("mapsteps", map.m_mapsteps)
                );
                insert_field_arrays(field, ret);
                return ret;
            }
        )
        .def(py::init([](
                amrex::ParticleReal ds,
                amrex::ParticleReal xmin,
                amrex::ParticleReal xmax,
                amrex::ParticleReal ymin,
                amrex::ParticleReal ymax,
                std::optional<FieldArray> bx,
                std::optional<FieldArray> by,
                std::optional<FieldArray> bz,
                amrex::ParticleReal bscale,
                std::optional<FieldArray> ex,
                std::optional<FieldArray> ey,
                std::optional<FieldArray> ez,
                std::optional<FieldArray> cbx,
                std::optional<FieldArray> cby,
                std::optional<FieldArray> cbz,
                amrex::ParticleReal escale,
                amrex::ParticleReal freq,
                amrex::ParticleReal phase,
                bool follow_orbit,
                amrex::ParticleReal x_in,
                amrex::ParticleReal phi_in,
                amrex::ParticleReal dx,
                amrex::ParticleReal dy,
                amrex::ParticleReal rotation,
                amrex::ParticleReal aperture_x,
                amrex::ParticleReal aperture_y,
                int int_order,
                int mapsteps,
                int nslice,
                std::optional<std::string> name
             )
             {
                 return new FieldMap3D(
                     ds,
                     make_field_map(
                         {xmin, xmax, ymin, ymax}, {bx, by, bz, ex, ey, ez, cbx, cby, cbz}),
                     bscale, escale, freq, phase, follow_orbit, x_in, phi_in, dx, dy, rotation,
                     aperture_x, aperture_y, int_order, mapsteps, nslice, name
                 );
             }),
             py::kw_only(),
             py::arg("ds"),
             py::arg("xmin"),
             py::arg("xmax"),
             py::arg("ymin"),
             py::arg("ymax"),
             py::arg("bx") = py::none(),
             py::arg("by") = py::none(),
             py::arg("bz") = py::none(),
             py::arg("bscale") = FieldMap3D::DEFAULT_scale,
             py::arg("ex") = py::none(),
             py::arg("ey") = py::none(),
             py::arg("ez") = py::none(),
             py::arg("cbx") = py::none(),
             py::arg("cby") = py::none(),
             py::arg("cbz") = py::none(),
             py::arg("escale") = FieldMap3D::DEFAULT_scale,
             py::arg("freq") = FieldMap3D::DEFAULT_freq,
             py::arg("phase") = FieldMap3D::DEFAULT_phase,
             py::arg("follow_orbit") = FieldMap3D::DEFAULT_follow_orbit,
             py::arg("x_in") = FieldMap3D::DEFAULT_x_in,
             py::arg("phi_in") = FieldMap3D::DEFAULT_phi_in,
             py::arg("dx") = FieldMap3D::DEFAULT_dx,
             py::arg("dy") = FieldMap3D::DEFAULT_dy,
             py::arg("rotation") = FieldMap3D::DEFAULT_rotation_degree,
             py::arg("aperture_x") = FieldMap3D::DEFAULT_aperture_x,
             py::arg("aperture_y") = FieldMap3D::DEFAULT_aperture_y,
             py::arg("int_order") = FieldMap3D::DEFAULT_int_order,
             py::arg("mapsteps") = FieldMap3D::DEFAULT_mapsteps,
             py::arg("nslice") = FieldMap3D::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "Symplectic tracking in a static magnetic field and a static electric or RF field on "
             "a 3D grid."
        )
        .def_property_readonly("xmin",
            [](FieldMap3D const & map) { return map.field().extent()[0]; },
            "position of the first sample in x in m"
        )
        .def_property_readonly("xmax",
            [](FieldMap3D const & map) { return map.field().extent()[1]; },
            "position of the last sample in x in m"
        )
        .def_property_readonly("ymin",
            [](FieldMap3D const & map) { return map.field().extent()[2]; },
            "position of the first sample in y in m"
        )
        .def_property_readonly("ymax",
            [](FieldMap3D const & map) { return map.field().extent()[3]; },
            "position of the last sample in y in m"
        )
        .def_property_readonly("bx",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().b()[0]); },
            "samples of the x component of the static magnetic field, or None"
        )
        .def_property_readonly("by",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().b()[1]); },
            "samples of the y component of the static magnetic field, or None"
        )
        .def_property_readonly("bz",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().b()[2]); },
            "samples of the z component of the static magnetic field, or None"
        )
        .def_property_readonly("ex",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().e()[0]); },
            "samples of the x component of the electric field, or None"
        )
        .def_property_readonly("ey",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().e()[1]); },
            "samples of the y component of the electric field, or None"
        )
        .def_property_readonly("ez",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().e()[2]); },
            "samples of the z component of the electric field, or None"
        )
        .def_property_readonly("cbx",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().cb()[0]); },
            "samples of the x component of the RF magnetic field times c, or None"
        )
        .def_property_readonly("cby",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().cb()[1]); },
            "samples of the y component of the RF magnetic field times c, or None"
        )
        .def_property_readonly("cbz",
            [](FieldMap3D const & map) { return field_array(map.field(), map.field().cb()[2]); },
            "samples of the z component of the RF magnetic field times c, or None"
        )
        .def_property("bscale",
            [](FieldMap3D & map) { return map.m_bscale; },
            [](FieldMap3D & map, amrex::ParticleReal bscale) { map.m_bscale = bscale; },
            "scaling factor for the magnetic field: the scaled field is in T"
        )
        .def_property("escale",
            [](FieldMap3D & map) { return map.m_escale; },
            [](FieldMap3D & map, amrex::ParticleReal escale) { map.m_escale = escale; },
            "scaling factor for the electric or RF field: the scaled electric field is E*q/(m*c^2) "
            "in 1/m"
        )
        .def_property("freq",
            [](FieldMap3D & map) { return map.m_freq; },
            [](FieldMap3D & map, amrex::ParticleReal freq) { map.m_freq = freq; },
            "RF frequency in Hz"
        )
        .def_property("phase",
            [](FieldMap3D & map) { return map.m_phase; },
            [](FieldMap3D & map, amrex::ParticleReal phase) { map.m_phase = phase; },
            "RF driven phase in degrees"
        )
        .def_property("follow_orbit",
            [](FieldMap3D & map) { return map.m_follow_orbit; },
            [](FieldMap3D & map, bool follow_orbit) { map.m_follow_orbit = follow_orbit; },
            "does the reference particle follow its orbit in the field?"
        )
        .def_property("x_in",
            [](FieldMap3D & map) { return map.m_x_in; },
            [](FieldMap3D & map, amrex::ParticleReal x_in) { map.m_x_in = x_in; },
            "horizontal position of the reference particle in the map at the entrance in m, with "
            "follow_orbit"
        )
        .def_property("phi_in",
            [](FieldMap3D & map) { return map.m_phi_in; },
            [](FieldMap3D & map, amrex::ParticleReal phi_in) { map.m_phi_in = phi_in; },
            "horizontal angle of the reference particle to the axis of the map at the entrance in "
            "degrees, with follow_orbit"
        )
        .def_property("int_order",
            [](FieldMap3D & map) { return map.m_int_order; },
            [](FieldMap3D & map, int int_order) {
                if (int_order != 2 && int_order != 4) {
                    throw std::invalid_argument("FieldMap3D: int_order must be 2 or 4!");
                }
                map.m_int_order = int_order;
            },
            "order used for the symplectic integration (2 or 4)"
        )
        .def_property("mapsteps",
            [](FieldMap3D & map) { return map.m_mapsteps; },
            [](FieldMap3D & map, int mapsteps) {
                if (mapsteps <= 0) {
                    throw std::invalid_argument("FieldMap3D: mapsteps must be > 0!");
                }
                map.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice"
        )
    ;
    register_push(py_FieldMap3D);
    register_reverse(py_FieldMap3D);
    register_copy(py_FieldMap3D);

    me.def("read_field_map",
        [](std::string const & openpmd_path) {
            FieldMapFile const file = read_field_map(openpmd_path);
            FieldMap const & field = file.map;
            std::map<std::string, ElementPropertyTypes> ret = {
                {"ds", file.length},
                {"xmin", field.extent()[0]},
                {"xmax", field.extent()[1]},
                {"ymin", field.extent()[2]},
                {"ymax", field.extent()[3]}
            };
            insert_field_arrays(field, ret);
            return ret;
        },
        py::arg("openpmd_path"),
        "Read the arguments ds, xmin, xmax, ymin, ymax, and the field components bx, by, bz, "
        "ex, ey, ez, cbx, cby, and cbz of a FieldMap3D from an openPMD file."
    );

    py::class_<
        Foil,
        elements::mixin::Named,
        elements::mixin::Thin,
        elements::mixin::Alignment,
        py::smart_holder
    > py_Foil(me, "Foil");
    py_Foil
        .def("__repr__",
             [](Foil const & foil) {
                 return element_name(
                     foil,
                     std::make_pair("material", amrex::getEnumNameString(foil.m_material)),
                     std::make_pair("areal_density", foil.m_areal_density)
                 );
             }
        )
        .def("to_dict",
             [](Foil const & foil) {
                 return element_dict(
                     foil,
                     std::make_pair("areal_density", foil.m_areal_density),
                     std::make_pair("material", amrex::getEnumNameString(foil.m_material)),
                     std::make_pair("half_size_x", foil.m_half_size_x),
                     std::make_pair("half_size_y", foil.m_half_size_y)
                 );
             }
        )
        .def(py::init([](
                 amrex::ParticleReal areal_density,
                 std::string const & material,
                 amrex::ParticleReal half_size_x,
                 amrex::ParticleReal half_size_y,
                 amrex::ParticleReal dx,
                 amrex::ParticleReal dy,
                 amrex::ParticleReal rotation_degree,
                 std::optional<std::string> name
             )
             {
                 return new Foil(
                     areal_density,
                     amrex::getEnum<Foil::Material>(material),
                     half_size_x, half_size_y, dx, dy, rotation_degree, name);
             }),
             py::kw_only(),
             py::arg("areal_density"),
             py::arg("material") = amrex::getEnumNameString(Foil::DEFAULT_material),
             py::arg("half_size_x") = Foil::DEFAULT_half_size,
             py::arg("half_size_y") = Foil::DEFAULT_half_size,
             py::arg("dx") = Foil::DEFAULT_dx,
             py::arg("dy") = Foil::DEFAULT_dy,
             py::arg("rotation") = Foil::DEFAULT_rotation_degree,
             py::arg("name") = py::none(),
             "A thin foil, in which protons scatter and lose energy."
        )
        .def_property("areal_density",
            [](Foil & foil) { return foil.m_areal_density; },
            [](Foil & foil, amrex::ParticleReal areal_density) {
                foil.set_areal_density(areal_density);
            },
            "mass per area in kg/m^2 (1 ug/cm^2 = 1e-5 kg/m^2)"
        )
        .def_property("material",
            [](Foil & foil) { return amrex::getEnumNameString(foil.m_material); },
            [](Foil & foil, std::string const & material) {
                foil.m_material = amrex::getEnum<Foil::Material>(material);
            },
            "material (black, carbon, aluminum, iron, copper, tantalum, tungsten, platinum, lead)"
        )
        .def_property("half_size_x",
            [](Foil & foil) { return foil.m_half_size_x; },
            [](Foil & foil, amrex::ParticleReal half_size_x) { foil.m_half_size_x = half_size_x; },
            "horizontal half-size in m; zero or less for an unlimited foil"
        )
        .def_property("half_size_y",
            [](Foil & foil) { return foil.m_half_size_y; },
            [](Foil & foil, amrex::ParticleReal half_size_y) { foil.m_half_size_y = half_size_y; },
            "vertical half-size in m; zero or less for an unlimited foil"
        )
        .def("hits",
            [](Foil const & foil, bool only_local) { return foil.hits(only_local); },
            py::arg("only_local") = false,
            "Number of real particles that hit the foil since the last reset.\n\n"
            "A particle that hits the foil several times, e.g., in several turns, counts\n"
            "several times.\n\n"
            ":param only_local: count only the particles of this MPI rank. Otherwise, this is\n"
            "    a collective operation."
        )
        .def("reset_hits", &Foil::reset_hits,
            "Set the number of hits to zero."
        )
    ;
    register_push(py_Foil);
    register_reverse(py_Foil);
    register_copy(py_Foil);

    py::class_<Kicker, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Kicker(me, "Kicker");
    py_Kicker
        .def("__repr__",
             [](Kicker const & kicker) {
                 return element_name(
                     kicker,
                     std::make_pair("xkick", kicker.m_xkick),
                     std::make_pair("ykick", kicker.m_ykick)
                 );
             }
        )
        .def("to_dict",
            [](Kicker const & kicker) {
                return element_dict(
                    kicker,
                    std::make_pair("xkick", kicker.m_xkick),
                    std::make_pair("ykick", kicker.m_ykick),
                    std::make_pair("unit", Kicker::unit_name(kicker.m_unit))
                );
            }
        )
        .def(py::init([](
                amrex::ParticleReal xkick,
                amrex::ParticleReal ykick,
                std::string const & unit,
                amrex::ParticleReal dx,
                amrex::ParticleReal dy,
                amrex::ParticleReal rotation_degree,
                amrex::ParticleReal aperture_x,
                amrex::ParticleReal aperture_y,
                std::optional<std::string> name
             )
             {
                 Kicker::UnitSystem const u = Kicker::unit_from_name(unit);
                 return new Kicker(xkick, ykick, u, dx, dy, rotation_degree, aperture_x, aperture_y, name);
             }),
             py::kw_only(),
             py::arg("xkick"),
             py::arg("ykick"),
             py::arg("unit") = Kicker::unit_name(Kicker::DEFAULT_unit),
             py::arg("dx") = Kicker::DEFAULT_dx,
             py::arg("dy") = Kicker::DEFAULT_dy,
             py::arg("rotation") = Kicker::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Kicker::DEFAULT_aperture_x,
             py::arg("aperture_y") = Kicker::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             R"(A thin transverse kicker element. Kicks are for unit "dimensionless" or in "T-m".)"
        )
        .def_property("xkick",
            [](Kicker & kicker) { return kicker.m_xkick; },
            [](Kicker & kicker, amrex::ParticleReal xkick) { kicker.m_xkick = xkick; },
            "horizontal kick strength (dimensionless OR T-m)"
        )
        .def_property("ykick",
            [](Kicker & kicker) { return kicker.m_ykick; },
            [](Kicker & kicker, amrex::ParticleReal ykick) { kicker.m_ykick = ykick; },
            "vertical kick strength (dimensionless OR T-m)"
        )
        // TODO unit
    ;
    register_push(py_Kicker);
    register_reverse(py_Kicker);
    register_copy(py_Kicker);

    py::class_<
        LaserStripping,
        elements::mixin::Named,
        elements::mixin::Thick,
        elements::mixin::Alignment,
        py::smart_holder
    > py_LaserStripping(me, "LaserStripping");
    py_LaserStripping
        .def("__repr__",
             [](LaserStripping const & strip) {
                 return element_name(
                     strip,
                     std::make_pair("bscale", strip.m_bscale),
                     std::make_pair("lasers", static_cast<int>(strip.m_lasers.z.size()))
                 );
             }
        )
        .def("to_dict",
            [](LaserStripping const & strip) {
                FieldMap const & field = strip.field();
                StrippingLasers const & lasers = strip.m_lasers;
                auto ret = element_dict(
                    strip,
                    std::make_pair("xmin", field.extent()[0]),
                    std::make_pair("xmax", field.extent()[1]),
                    std::make_pair("ymin", field.extent()[2]),
                    std::make_pair("ymax", field.extent()[3]),
                    std::make_pair("bx", field_array(field, field.b()[0])),
                    std::make_pair("by", field_array(field, field.b()[1])),
                    std::make_pair("bz", field_array(field, field.b()[2])),
                    std::make_pair("bscale", strip.m_bscale),
                    std::make_pair("laser_z", lasers.z),
                    std::make_pair("laser_wavelength", lasers.wavelength),
                    std::make_pair("laser_level", lasers.level),
                    std::make_pair("laser_power", lasers.power),
                    std::make_pair("laser_sigma_x", lasers.sigma_x),
                    std::make_pair("laser_sigma_y", lasers.sigma_y),
                    std::make_pair("laser_sigma_t", lasers.sigma_t),
                    std::make_pair("laser_curvature_x", lasers.curvature_x),
                    std::make_pair("laser_curvature_y", lasers.curvature_y),
                    std::make_pair("mapsteps", strip.m_mapsteps)
                );
                if (lasers.angle.empty()) {
                    ret["laser_angle"] = py::none();
                } else {
                    ret["laser_angle"] = lasers.angle;
                }
                return ret;
            }
        )
        .def(py::init([](
                amrex::ParticleReal ds,
                amrex::ParticleReal xmin,
                amrex::ParticleReal xmax,
                amrex::ParticleReal ymin,
                amrex::ParticleReal ymax,
                std::optional<FieldArray> bx,
                std::optional<FieldArray> by,
                std::optional<FieldArray> bz,
                amrex::ParticleReal bscale,
                PerPulse<amrex::ParticleReal> const & laser_z,
                PerPulse<amrex::ParticleReal> const & laser_wavelength,
                PerPulse<int> const & laser_level,
                PerPulse<amrex::ParticleReal> const & laser_power,
                PerPulse<amrex::ParticleReal> const & laser_sigma_x,
                PerPulse<amrex::ParticleReal> const & laser_sigma_y,
                PerPulse<amrex::ParticleReal> const & laser_sigma_t,
                PerPulse<amrex::ParticleReal> const & laser_curvature_x,
                PerPulse<amrex::ParticleReal> const & laser_curvature_y,
                std::optional<PerPulse<amrex::ParticleReal>> const & laser_angle,
                amrex::ParticleReal dx,
                amrex::ParticleReal dy,
                amrex::ParticleReal rotation,
                int mapsteps,
                std::optional<std::string> name
             )
             {
                 StrippingLasers lasers;
                 lasers.z = per_pulse(laser_z, 1);
                 std::size_t const n = lasers.z.size();
                 lasers.wavelength = per_pulse(laser_wavelength, n);
                 lasers.level = per_pulse(laser_level, n);
                 lasers.power = per_pulse(laser_power, n);
                 lasers.sigma_x = per_pulse(laser_sigma_x, n);
                 lasers.sigma_y = per_pulse(laser_sigma_y, n);
                 lasers.sigma_t = per_pulse(laser_sigma_t, n);
                 lasers.curvature_x = per_pulse(laser_curvature_x, n);
                 lasers.curvature_y = per_pulse(laser_curvature_y, n);
                 if (laser_angle.has_value()) { lasers.angle = per_pulse(*laser_angle, n); }
                 std::optional<FieldArray> const none;
                 return new LaserStripping(
                     ds,
                     make_field_map(
                         {xmin, xmax, ymin, ymax},
                         {bx, by, bz, none, none, none, none, none, none}),
                     std::move(lasers), bscale, dx, dy, rotation, mapsteps, name
                 );
             }),
             py::kw_only(),
             py::arg("ds"),
             py::arg("xmin"),
             py::arg("xmax"),
             py::arg("ymin"),
             py::arg("ymax"),
             py::arg("bx") = py::none(),
             py::arg("by") = py::none(),
             py::arg("bz") = py::none(),
             py::arg("bscale") = LaserStripping::DEFAULT_scale,
             py::arg("laser_z"),
             py::arg("laser_wavelength"),
             py::arg("laser_level"),
             py::arg("laser_power"),
             py::arg("laser_sigma_x"),
             py::arg("laser_sigma_y"),
             py::arg("laser_sigma_t") = 0.0,
             py::arg("laser_curvature_x") = 0.0,
             py::arg("laser_curvature_y") = 0.0,
             py::arg("laser_angle") = py::none(),
             py::arg("dx") = LaserStripping::DEFAULT_dx,
             py::arg("dy") = LaserStripping::DEFAULT_dy,
             py::arg("rotation") = LaserStripping::DEFAULT_rotation_degree,
             py::arg("mapsteps") = LaserStripping::DEFAULT_mapsteps,
             py::arg("name") = py::none(),
             "Laser-assisted stripping of negative hydrogen ions to protons, between two magnets."
        )
        .def_property_readonly("xmin",
            [](LaserStripping const & strip) { return strip.field().extent()[0]; },
            "position of the first sample in x in m"
        )
        .def_property_readonly("xmax",
            [](LaserStripping const & strip) { return strip.field().extent()[1]; },
            "position of the last sample in x in m"
        )
        .def_property_readonly("ymin",
            [](LaserStripping const & strip) { return strip.field().extent()[2]; },
            "position of the first sample in y in m"
        )
        .def_property_readonly("ymax",
            [](LaserStripping const & strip) { return strip.field().extent()[3]; },
            "position of the last sample in y in m"
        )
        .def_property_readonly("bx",
            [](LaserStripping const & strip) {
                return field_array(strip.field(), strip.field().b()[0]);
            },
            "samples of the x component of the magnetic field, or None"
        )
        .def_property_readonly("by",
            [](LaserStripping const & strip) {
                return field_array(strip.field(), strip.field().b()[1]);
            },
            "samples of the y component of the magnetic field, or None"
        )
        .def_property_readonly("bz",
            [](LaserStripping const & strip) {
                return field_array(strip.field(), strip.field().b()[2]);
            },
            "samples of the z component of the magnetic field, or None"
        )
        .def_property("bscale",
            [](LaserStripping const & strip) { return strip.m_bscale; },
            [](LaserStripping & strip, amrex::ParticleReal bscale) { strip.m_bscale = bscale; },
            "scaling factor for the magnetic field: the scaled field is in T"
        )
        .def_property("laser_angle",
            [](LaserStripping const & strip) -> std::optional<std::vector<amrex::ParticleReal>> {
                if (strip.m_lasers.angle.empty()) { return std::nullopt; }
                return strip.m_lasers.angle;
            },
            [](LaserStripping & strip, std::optional<PerPulse<amrex::ParticleReal>> const & angle) {
                strip.m_lasers.angle.clear();
                if (angle.has_value()) {
                    strip.m_lasers.angle = per_pulse(*angle, strip.m_lasers.z.size());
                }
            },
            "angles of the laser pulses in degrees, zero for a head-on collision; None for the\n"
            "angles that excite atoms that move like the reference particle, see angles()"
        )
        .def_property("mapsteps",
            [](LaserStripping const & strip) { return strip.m_mapsteps; },
            [](LaserStripping & strip, int mapsteps) {
                if (mapsteps <= 0) {
                    throw std::invalid_argument("LaserStripping: mapsteps must be > 0!");
                }
                strip.m_mapsteps = mapsteps;
            },
            "number of integration steps"
        )
        .def("angles",
            [](LaserStripping const & strip, RefPart const & ref) { return strip.angles(ref); },
            py::arg("ref"),
            "Angles of the laser pulses in degrees for a reference particle at the element.\n\n"
            ":param ref: the reference particle"
        )
        .def("counts",
            [](LaserStripping const & strip, bool only_local) {
                auto const counts = strip.counts(only_local);
                return std::map<std::string, double>{
                    {"Hminus", counts.ions}, {"H0", counts.atoms}, {"proton", counts.protons}};
            },
            py::arg("only_local") = false,
            "Number of real particles at the exit of the element since the last reset, by their\n"
            "charge state: ``\"Hminus\"``, ``\"H0\"`` and ``\"proton\"``.\n\n"
            ":param only_local: count only the particles of this MPI rank. Otherwise, this is\n"
            "    a collective operation."
        )
        .def("reset_counts", &LaserStripping::reset_counts,
            "Set the number of particles to zero."
        )
        .def_static("detachment_rate", &hydrogen::detachment_rate,
            py::arg("field"),
            "Rate at which a negative hydrogen ion loses its outer electron, in 1/s.\n\n"
            ":param field: electric field in the rest frame in V/m"
        )
        .def_static("ionization_rate", &hydrogen::ionization_rate,
            py::arg("n1"), py::arg("n2"), py::arg("m"), py::arg("field"),
            "Rate at which a hydrogen atom in a parabolic state loses its electron, in 1/s.\n\n"
            ":param n1: parabolic quantum number, larger than n2 for a state with a higher energy\n"
            ":param n2: parabolic quantum number\n"
            ":param m: magnetic quantum number, zero or positive\n"
            ":param field: electric field in the rest frame in V/m"
        )
    ;
    register_pulse_property(py_LaserStripping, "laser_z", &StrippingLasers::z,
        "positions at which the laser pulses cross the beam in m, from the start of the element");
    register_pulse_property(py_LaserStripping, "laser_wavelength", &StrippingLasers::wavelength,
        "wavelengths in m");
    register_pulse_property(py_LaserStripping, "laser_level", &StrippingLasers::level,
        "principal quantum numbers of the levels to which the laser pulses excite the atoms");
    register_pulse_property(py_LaserStripping, "laser_power", &StrippingLasers::power,
        "peak powers in W");
    register_pulse_property(py_LaserStripping, "laser_sigma_x", &StrippingLasers::sigma_x,
        "rms sizes of the power density in the plane of the crossing in m");
    register_pulse_property(py_LaserStripping, "laser_sigma_y", &StrippingLasers::sigma_y,
        "vertical rms sizes of the power density in m");
    register_pulse_property(py_LaserStripping, "laser_sigma_t", &StrippingLasers::sigma_t,
        "rms lengths of the pulses times c in m, zero for a constant power");
    register_pulse_property(py_LaserStripping, "laser_curvature_x", &StrippingLasers::curvature_x,
        "curvatures of the wavefront in the plane of the crossing in 1/m");
    register_pulse_property(py_LaserStripping, "laser_curvature_y", &StrippingLasers::curvature_y,
        "vertical curvatures of the wavefront in 1/m");
    register_push(py_LaserStripping);
    register_reverse(py_LaserStripping);
    register_copy(py_LaserStripping);

    py::class_<Multipole, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Multipole(me, "Multipole");
    py_Multipole
        .def("__repr__",
             [](Multipole const & multipole) {
                 return element_name(
                     multipole,
                     std::make_pair("multipole", multipole.m_multipole),
                     std::make_pair("K_normal", multipole.m_Kn),
                     std::make_pair("K_skew", multipole.m_Ks)
                 );
             }
        )
        .def("to_dict",
            [](Multipole const & multipole) {
                return element_dict(
                    multipole,
                    std::make_pair("multipole", multipole.m_multipole),
                    std::make_pair("K_normal", multipole.m_Kn),
                    std::make_pair("K_skew", multipole.m_Ks)
                );
            }
        )
        .def(py::init<
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("multipole"),
             py::arg("K_normal"),
             py::arg("K_skew"),
             py::arg("dx") = Multipole::DEFAULT_dx,
             py::arg("dy") = Multipole::DEFAULT_dy,
             py::arg("rotation") = Multipole::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Multipole::DEFAULT_aperture_x,
             py::arg("aperture_y") = Multipole::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A general thin multipole element."
        )
        .def_property("multipole",
            [](Multipole & multipole) { return multipole.m_multipole; },
            [](Multipole & multipole, int multipole_index) {
                multipole.set_multipole(multipole_index);
            },
            "index m (m=1 dipole, m=2 quadrupole, m=3 sextupole etc., up to m=13)"
        )
        .def_property("K_normal",
            [](Multipole & multipole) { return multipole.m_Kn; },
            [](Multipole & multipole, amrex::ParticleReal K_normal) { multipole.m_Kn = K_normal; },
            "Integrated normal multipole coefficient (1/meter^m)"
        )
        .def_property("K_skew",
            [](Multipole & multipole) { return multipole.m_Ks; },
            [](Multipole & multipole, amrex::ParticleReal K_skew) { multipole.m_Ks = K_skew; },
            "Integrated skew multipole coefficient (1/meter^m)"
        )
    ;
    register_push(py_Multipole);
    register_reverse(py_Multipole);
    register_copy(py_Multipole);

    py::class_<Empty, elements::mixin::Named, elements::mixin::Thin, py::smart_holder> py_Empty(me, "Empty");
    py_Empty
        .def("__repr__",
             [](Empty const & /* empty */) {
                 return std::string("<impactx.elements.Empty>");
             }
        )
        .def("to_dict",
            [](Empty const & empty) {
                return element_dict(empty);
            }
        )
        .def(py::init<>(),
             "This element does nothing."
        )
    ;
    register_push(py_Empty);
    register_reverse(py_Empty);
    register_copy(py_Empty);

    py::class_<Marker, elements::mixin::Named, elements::mixin::Thin, py::smart_holder> py_Marker(me, "Marker");
    py_Marker
        .def("__repr__",
             [](Marker const & marker) {
                 return element_name(marker);
             }
        )
        .def("to_dict",
            [](Marker const & marker) {
                return element_dict(marker);
            }
        )
        .def(py::init<std::string>(),
             py::arg("name"),
             "This named element does nothing."
        )
    ;
    register_push(py_Marker);
    register_reverse(py_Marker);
    register_copy(py_Marker);

    py::class_<NonlinearLens, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_NonlinearLens(me, "NonlinearLens");
    py_NonlinearLens
        .def("__repr__",
             [](NonlinearLens const & nl) {
                 return element_name(
                     nl,
                     std::make_pair("knll", nl.m_knll),
                     std::make_pair("cnll", nl.m_cnll)
                 );
             }
        )
        .def("to_dict",
            [](NonlinearLens const & nl) {
                return element_dict(
                    nl,
                    std::make_pair("knll", nl.m_knll),
                    std::make_pair("cnll", nl.m_cnll)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("knll"),
             py::arg("cnll"),
             py::arg("dx") = NonlinearLens::DEFAULT_dx,
             py::arg("dy") = NonlinearLens::DEFAULT_dy,
             py::arg("rotation") = NonlinearLens::DEFAULT_rotation_degree,
             py::arg("aperture_x") = NonlinearLens::DEFAULT_aperture_x,
             py::arg("aperture_y") = NonlinearLens::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "Single short segment of the nonlinear magnetic insert element."
        )
        .def_property("knll",
            [](NonlinearLens & nl) { return nl.m_knll; },
            [](NonlinearLens & nl, amrex::ParticleReal knll) { nl.m_knll = knll; },
            "integrated strength of the nonlinear lens (m)"
        )
        .def_property("cnll",
            [](NonlinearLens & nl) { return nl.m_cnll; },
            [](NonlinearLens & nl, amrex::ParticleReal cnll) { nl.m_cnll = cnll; },
            "distance of singularities from the origin (m)"
        )
    ;
    register_push(py_NonlinearLens);
    register_reverse(py_NonlinearLens);
    register_copy(py_NonlinearLens);

    py::class_<PlaneXYRot, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, py::smart_holder> py_PlaneXYRot(me, "PlaneXYRot");
    py_PlaneXYRot
        .def("__repr__",
             [](PlaneXYRot const & plane_xyrot) {
                 return element_name(
                     plane_xyrot,
                     std::make_pair("angle", plane_xyrot.m_phi / PlaneXYRot::degree2rad)
                 );
             }
        )
        .def("to_dict",
            [](PlaneXYRot const & plane_xyrot, bool in_degrees) {
                if (in_degrees) {
                    return element_dict(
                        plane_xyrot,
                        std::make_pair("angle", plane_xyrot.m_phi / PlaneXYRot::degree2rad)
                                                                      // once fixed, update src/python/impactx/extensions/KnownElementsList.py
                    );
                } else {
                    // legacy: buggy radians instead of degrees
                    py::warnings::warn(
                        "Warning: PlaneXYRot.to_dict() has a known bug, "
                        "returning angle in radians than degrees. "
                        "Please use PlaneXYRot.to_dict(in_degrees=True) instead.",
                        PyExc_RuntimeWarning,
                        2
                    );
                    return element_dict(
                        plane_xyrot,
                        std::make_pair("angle", plane_xyrot.m_phi)  // BUG: constructor is in degrees
                    );
                }
            },
            py::arg("in_degrees") = false
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("angle"),
             py::arg("dx") = PlaneXYRot::DEFAULT_dx,
             py::arg("dy") = PlaneXYRot::DEFAULT_dy,
             py::arg("rotation") = PlaneXYRot::DEFAULT_rotation_degree,
             py::arg("name") = py::none(),
             "A rotation in the x-y plane."
        )
        .def_property("angle",
            [](PlaneXYRot & plane_xyrot) { return plane_xyrot.m_phi; },
            [](PlaneXYRot & plane_xyrot, amrex::ParticleReal phi) { plane_xyrot.m_phi = phi; },
            "Rotation angle (rad)."
        )
        /* BUG: should be in degrees
        .def_property("angle",
            [](PlaneXYRot & plane_xyrot) { return plane_xyrot.m_phi / PlaneXYRot::degree2rad; },
            [](PlaneXYRot & plane_xyrot, amrex::ParticleReal phi_deg) {
                plane_xyrot.m_phi = phi_deg * PlaneXYRot::degree2rad;
            },
            "Rotation angle in degrees (in the x-y plane about the reference trajectory)."
        )
        */
    ;
    register_push(py_PlaneXYRot);
    register_reverse(py_PlaneXYRot);
    register_copy(py_PlaneXYRot);

    py::class_<PolygonAperture, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::RepeatedMask, py::smart_holder> py_PolygonAperture(me, "PolygonAperture");
    py_PolygonAperture
        .def("__repr__",
             [](PolygonAperture const & polygon_aperture) {
                 return element_name(
                    polygon_aperture,
                    std::make_pair("action", polygon_aperture.action_name(polygon_aperture.m_action))
                );
             }
        )
        .def_property("vertices_x",
            [](elements::PolygonAperture const & el) { return el.vertices_x(); },
            [](elements::PolygonAperture & el, std::vector<amrex::ParticleReal> v) {
                el.set_vertices(std::move(v), el.vertices_y());
            },
            "horizontal vertex coordinates in m\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_vertices()``."
        )
        .def_property("vertices_y",
            [](elements::PolygonAperture const & el) { return el.vertices_y(); },
            [](elements::PolygonAperture & el, std::vector<amrex::ParticleReal> v) {
                el.set_vertices(el.vertices_x(), std::move(v));
            },
            "vertical vertex coordinates in m\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_vertices()``."
        )
        .def("set_vertices",
            [](elements::PolygonAperture & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_vertices(std::move(f), std::move(s));
            },
            py::arg("vertices_x"), py::arg("vertices_y"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
            [](PolygonAperture const & polygon_aperture) {
                using namespace amrex::literals;
                return element_dict(
                    polygon_aperture,
                    std::make_pair("vertices_x", polygon_aperture.vertices_x()),
                    std::make_pair("vertices_y", polygon_aperture.vertices_y()),
                    std::make_pair("min_radius2", polygon_aperture.m_min_radius2),
                    std::make_pair("action", polygon_aperture.action_name(polygon_aperture.m_action))
                );
            }
        )
        .def(py::init([](
                 std::vector<amrex::ParticleReal> vertices_x,
                 std::vector<amrex::ParticleReal> vertices_y,
                 amrex::ParticleReal min_radius2,
                 amrex::ParticleReal repeat_x,
                 amrex::ParticleReal repeat_y,
                 bool shift_odd_x,
                 std::string const & action,
                 amrex::ParticleReal dx,
                 amrex::ParticleReal dy,
                 amrex::ParticleReal rotation_degree,
                 std::optional<std::string> name
             )
             {
                 return new PolygonAperture(
                     vertices_x, vertices_y, min_radius2, repeat_x, repeat_y, shift_odd_x,
                     amrex::getEnum<PolygonAperture::Action>(action),
                     dx, dy, rotation_degree, name
                 );
             }),
             py::kw_only(),
             py::arg("vertices_x"),
             py::arg("vertices_y"),
             py::arg("min_radius2") = PolygonAperture::DEFAULT_min_radius2,
             py::arg("repeat_x") = PolygonAperture::DEFAULT_repeat_x,
             py::arg("repeat_y") = PolygonAperture::DEFAULT_repeat_y,
             py::arg("shift_odd_x") = PolygonAperture::DEFAULT_shift_odd_x,
             py::arg("action") = amrex::getEnumNameString(PolygonAperture::DEFAULT_action),
             py::arg("dx") = PolygonAperture::DEFAULT_dx,
             py::arg("dy") = PolygonAperture::DEFAULT_dy,
             py::arg("rotation") = PolygonAperture::DEFAULT_rotation_degree,
             py::arg("name") = py::none(),
             "A short collimator element described by a polygon with vertices given by their x and y coordinates."
        )
        .def_property("action",
            [](PolygonAperture & ap)
            {
                return ap.action_name(ap.m_action);
            },
            [](PolygonAperture & ap, std::string const & action)
            {
                ap.m_action = amrex::getEnum<PolygonAperture::Action>(action);
            },
            "action type (transmit, absorb)"
        )
        .def_property("min_radius2",
            [](PolygonAperture & pa) { return pa.m_min_radius2; },
            [](PolygonAperture & pa, amrex::ParticleReal mr2) { pa.m_min_radius2 = mr2; },
            "All particles with radius squared smaller than min_radius2 pass the aperture"
        )
    ;
    register_push(py_PolygonAperture);
    register_reverse(py_PolygonAperture);
    register_copy(py_PolygonAperture);

    py::class_<Programmable, elements::mixin::Named, py::smart_holder> py_Programmable(me, "Programmable", py::dynamic_attr());
    py_Programmable
        .def("__repr__",
             [](Programmable const & prg) {
                 return element_name(prg);
             }
        )
        .def("to_dict",
            [](Programmable const & prg) {
                return element_dict(
                    prg,
                    std::make_pair("ds", prg.m_ds),
                    std::make_pair("nslice", prg.m_nslice),
                    std::make_pair("includes_collective_effects", prg.includes_collective_effects())
                );
            }
        )
        .def(py::init(
                 [](
                     amrex::ParticleReal ds,
                     bool includes_collective_effects,
                     int nslice,
                     std::optional<std::string> name
                 ) {
                     return Programmable(ds, includes_collective_effects, nslice, name);
                 }
             ),
             py::kw_only(),
             py::arg("ds") = Programmable::DEFAULT_ds,
             py::arg("includes_collective_effects").noconvert() =
                 Programmable::DEFAULT_includes_collective_effects,
             py::arg("nslice") = Programmable::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A programmable beam optics element."
        )
        .def_property("nslice",
            [](Programmable & p) { return p.nslice(); },
            [](Programmable & p, int nslice) {
                if (nslice <= 0)
                    throw std::invalid_argument("Programmable: nslice must be > 0!");
                p.m_nslice = nslice;
            }
        )
        .def_property("ds",
              [](Programmable & p) { return p.ds(); },
              [](Programmable & p, amrex::ParticleReal ds) { p.m_ds = ds; }
        )
        .def_property("threadsafe",
            [](Programmable & p) { return p.m_threadsafe; },
            [](Programmable & p, bool threadsafe) { p.m_threadsafe = threadsafe; },
            "allow threading via OpenMP for the particle iterator loop, default=False (note: if OMP backend is active)"
        )
        .def_property("includes_collective_effects",
            [](Programmable & p) { return p.includes_collective_effects(); },
            [](Programmable & p, bool includes_collective_effects) {
                p.m_includes_collective_effects = includes_collective_effects;
            },
            "the push hooks already model collective effects over the length of this element: "
            "if True, no additional space charge, wakefield, CSR or ISR kicks are applied by "
            "ImpactX, default=False"
        )
        .def_property("push",
              [](Programmable & p) { return p.m_push; },
              [](Programmable & p,
                 std::function<void(ImpactXParticleContainer *, int, int)> new_hook
              ) { p.m_push = std::move(new_hook); },
              "hook for push of whole container (pc, step, period)"
        )
        .def_property("beam_particles",
              [](Programmable & p) { return p.m_beam_particles; },
              [](Programmable & p,
                 std::function<void(ImpactXParticleContainer::iterator *, RefPart &)> new_hook
              ) { p.m_beam_particles = std::move(new_hook); },
              "hook for beam particles (pti, RefPart)"
        )
        .def_property("ref_particle",
              [](Programmable & p) { return p.m_ref_particle; },
              [](Programmable & p,
                 std::function<void(RefPart &)> new_hook
              ) { p.m_ref_particle = std::move(new_hook); },
              "hook for reference particle (RefPart)"
        )
    ;
    register_copy(py_Programmable);

    py::class_<Quad, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Quad(me, "Quad");
    py_Quad
        .def("__repr__",
             [](Quad const & quad) {
                 return element_name(
                     quad,
                     std::make_pair("k", quad.m_k)
                 );
             }
        )
        .def("to_dict",
             [](Quad const & quad) {
                 return element_dict(
                     quad,
                     std::make_pair("k", quad.m_k)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("k"),
             py::arg("dx") = Quad::DEFAULT_dx,
             py::arg("dy") = Quad::DEFAULT_dy,
             py::arg("rotation") = Quad::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Quad::DEFAULT_aperture_x,
             py::arg("aperture_y") = Quad::DEFAULT_aperture_y,
             py::arg("nslice") = Quad::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A Quadrupole magnet."
        )
        .def_property("k",
            [](Quad & quad) { return quad.m_k; },
            [](Quad & quad, amrex::ParticleReal k) { quad.m_k = k; },
            "Quadrupole strength in m^(-2) (MADX convention) = (gradient in T/m) / (rigidity in T-m) k > 0 horizontal focusing k < 0 horizontal defocusing"
        )
    ;
    register_push(py_Quad);
    register_reverse(py_Quad);
    register_copy(py_Quad);

    py::class_<RFCavity, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_RFCavity(me, "RFCavity");
    py_RFCavity
        .def("__repr__",
             [](RFCavity const & rfc) {
                 return element_name(
                     rfc,
                     std::make_pair("escale", rfc.m_escale),
                     std::make_pair("freq", rfc.m_freq),
                     std::make_pair("phase", rfc.m_phase)
                 );
             }
        )
        .def_property("cos_coefficients",
            [](elements::RFCavity const & el) { return el.cos_coefficients(); },
            [](elements::RFCavity & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.sin_coefficients());
            },
            "cosine coefficients in the Fourier expansion of the on-axis RF electric field\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("sin_coefficients",
            [](elements::RFCavity const & el) { return el.sin_coefficients(); },
            [](elements::RFCavity & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.cos_coefficients(), std::move(v));
            },
            "sine coefficients in the Fourier expansion of the on-axis RF electric field\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::RFCavity & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("cos_coefficients"), py::arg("sin_coefficients"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
            [](RFCavity const & rfc) {
                return element_dict(
                    rfc,
                    std::make_pair("escale", rfc.m_escale),
                    std::make_pair("freq", rfc.m_freq),
                    std::make_pair("phase", rfc.m_phase),
                    std::make_pair("cos_coefficients", rfc.cos_coefficients()),
                    std::make_pair("sin_coefficients", rfc.sin_coefficients()),
                    std::make_pair("z_data", rfc.z_data()),
                    std::make_pair("wake_x_data", rfc.wake_x_data()),
                    std::make_pair("wake_y_data", rfc.wake_y_data()),
                    std::make_pair("wake_z_data", rfc.wake_z_data()),
                    std::make_pair("mapsteps", rfc.m_mapsteps)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                std::vector<amrex::ParticleReal>,
                std::optional<std::vector<amrex::ParticleReal>>,
                std::optional<std::vector<amrex::ParticleReal>>,
                std::optional<std::vector<amrex::ParticleReal>>,
                std::optional<std::vector<amrex::ParticleReal>>,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("escale"),
             py::arg("freq"),
             py::arg("phase"),
             py::arg("cos_coefficients"),
             py::arg("sin_coefficients"),
             py::arg("z_data") = py::none(),
             py::arg("wake_x_data") = py::none(),
             py::arg("wake_y_data") = py::none(),
             py::arg("wake_z_data") = py::none(),
             py::arg("dx") = RFCavity::DEFAULT_dx,
             py::arg("dy") = RFCavity::DEFAULT_dy,
             py::arg("rotation") = RFCavity::DEFAULT_rotation_degree,
             py::arg("aperture_x") = RFCavity::DEFAULT_aperture_x,
             py::arg("aperture_y") = RFCavity::DEFAULT_aperture_y,
             py::arg("mapsteps") = RFCavity::DEFAULT_mapsteps,
             py::arg("nslice") = RFCavity::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An RF cavity."
        )
        .def_property("escale",
            [](RFCavity & rfc) { return rfc.m_escale; },
            [](RFCavity & rfc, amrex::ParticleReal escale) { rfc.m_escale = escale; },
            "scaling factor for on-axis RF electric field in 1/m = (peak on-axis electric field Ez in MV/m) / (particle rest energy in MeV)"
        )
        .def_property("freq",
            [](RFCavity & rfc) { return rfc.m_freq; },
            [](RFCavity & rfc, amrex::ParticleReal freq) { rfc.m_freq = freq; },
            "RF frequency in Hz"
        )
        .def_property("phase",
            [](RFCavity & rfc) { return rfc.m_phase; },
            [](RFCavity & rfc, amrex::ParticleReal phase) { rfc.m_phase = phase; },
            "RF driven phase in degrees"
        )
        // TODO cos_coefficients
        // TODO sin_coefficients
        .def_property("mapsteps",
            [](RFCavity & rfc) { return rfc.m_mapsteps; },
            [](RFCavity & rfc, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("RFCavity: mapsteps must be > 0!");
                rfc.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for map and reference particle push in applied fields"
        )
        .def_property_readonly("map",
            [](RFCavity const & rfc) { return rfc.m_map; },
            "linearized transport map around the reference particle (valid after a reference-particle push)"
        )
        .def_property_readonly("spin_coupling",
            [](RFCavity const & rfc) { return rfc.m_spin_coupling; },
            "linearized spin-orbit coupling matrix (valid after a reference-particle push)"
        )
    ;
    register_push(py_RFCavity);
    register_reverse(py_RFCavity);
    register_copy(py_RFCavity);

    py::class_<Sbend, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Sbend(me, "Sbend");
    py_Sbend
        .def("__repr__",
             [](Sbend const & sbend) {
                 return element_name(
                     sbend,
                     std::make_pair("rc", sbend.m_rc)
                 );
             }
        )
        .def("to_dict",
            [](Sbend const & sbend) {
                return element_dict(
                    sbend,
                    std::make_pair("rc", sbend.m_rc)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("rc"),
             py::arg("dx") = Sbend::DEFAULT_dx,
             py::arg("dy") = Sbend::DEFAULT_dy,
             py::arg("rotation") = Sbend::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Sbend::DEFAULT_aperture_x,
             py::arg("aperture_y") = Sbend::DEFAULT_aperture_y,
             py::arg("nslice") = Sbend::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An ideal sector bend."
        )
        .def("rc", &Sbend::rc,
            py::arg("ref") = py::none(),
            "Radius of curvature in m"
        )
    ;
    register_push(py_Sbend);
    register_reverse(py_Sbend);
    register_copy(py_Sbend);

    py::class_<CFbend, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_CFbend(me, "CFbend");
    py_CFbend
        .def("__repr__",
             [](CFbend const & cfbend) {
                 return element_name(
                     cfbend,
                     std::make_pair("rc", cfbend.m_rc),
                     std::make_pair("k", cfbend.m_k)
                 );
             }
        )
        .def("to_dict",
            [](CFbend const & cfbend) {
                return element_dict(
                    cfbend,
                    std::make_pair("rc", cfbend.m_rc),
                    std::make_pair("k", cfbend.m_k)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("rc"),
             py::arg("k"),
             py::arg("dx") = CFbend::DEFAULT_dx,
             py::arg("dy") = CFbend::DEFAULT_dy,
             py::arg("rotation") = CFbend::DEFAULT_rotation_degree,
             py::arg("aperture_x") = CFbend::DEFAULT_aperture_x,
             py::arg("aperture_y") = CFbend::DEFAULT_aperture_y,
             py::arg("nslice") = CFbend::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An ideal combined function bend (sector bend with quadrupole component)."
        )
        .def_property("rc",
            [](CFbend & cfbend) { return cfbend.m_rc; },
            [](CFbend & cfbend, amrex::ParticleReal rc) { cfbend.m_rc = rc; },
            "Radius of curvature in m"
        )
        .def_property("k",
            [](CFbend & cfbend) { return cfbend.m_k; },
            [](CFbend & cfbend, amrex::ParticleReal k) { cfbend.m_k = k; },
            "Quadrupole strength in m^(-2) (MADX convention) = (gradient in T/m) / (rigidity in T-m) k > 0 horizontal focusing k < 0 horizontal defocusing"
        )
    ;
    register_push(py_CFbend);
    register_reverse(py_CFbend);
    register_copy(py_CFbend);

    py::class_<Buncher, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Buncher(me, "Buncher");
    py_Buncher
        .def("__repr__",
             [](Buncher const & buncher) {
                 return element_name(
                     buncher,
                     std::make_pair("V", buncher.m_V),
                     std::make_pair("k", buncher.m_k)
                 );
             }
        )
        .def("to_dict",
            [](Buncher const & buncher) {
                return element_dict(
                    buncher,
                    std::make_pair("V", buncher.m_V),
                    std::make_pair("k", buncher.m_k)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("V"),
             py::arg("k"),
             py::arg("dx") = Buncher::DEFAULT_dx,
             py::arg("dy") = Buncher::DEFAULT_dy,
             py::arg("rotation") = Buncher::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Buncher::DEFAULT_aperture_x,
             py::arg("aperture_y") = Buncher::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A short linear RF cavity element at zero-crossing for bunching."
        )
        .def_property("V",
            [](Buncher & buncher) { return buncher.m_V; },
            [](Buncher & buncher, amrex::ParticleReal V) { buncher.m_V = V; },
            "Normalized RF voltage drop V = Emax*L/(c*Brho)"
        )
        .def_property("k",
            [](Buncher & buncher) { return buncher.m_k; },
            [](Buncher & buncher, amrex::ParticleReal k) { buncher.m_k = k; },
            "Wavenumber of RF in 1/m"
        )
    ;
    register_push(py_Buncher);
    register_reverse(py_Buncher);
    register_copy(py_Buncher);

    py::class_<ShortRF, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ShortRF(me, "ShortRF");
    py_ShortRF
        .def("__repr__",
             [](ShortRF const & short_rf) {
                 return element_name(
                     short_rf,
                     std::make_pair("V", short_rf.m_V),
                     std::make_pair("freq", short_rf.m_freq),
                     std::make_pair("phase", short_rf.m_phase)
                 );
             }
        )
        .def("to_dict",
            [](ShortRF const & short_rf) {
                return element_dict(
                    short_rf,
                    std::make_pair("V", short_rf.m_V),
                    std::make_pair("freq", short_rf.m_freq),
                    std::make_pair("phase", short_rf.m_phase)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("V"),
             py::arg("freq"),
             py::arg("phase") = ShortRF::DEFAULT_phase,
             py::arg("dx") = ShortRF::DEFAULT_dx,
             py::arg("dy") = ShortRF::DEFAULT_dy,
             py::arg("rotation") = ShortRF::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ShortRF::DEFAULT_aperture_x,
             py::arg("aperture_y") = ShortRF::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A short RF cavity element."
        )
        .def_property("V",
            [](ShortRF & short_rf) { return short_rf.m_V; },
            [](ShortRF & short_rf, amrex::ParticleReal V) { short_rf.m_V = V; },
            "Normalized RF voltage V = maximum energy gain/(m*c^2)"
        )
        .def_property("freq",
            [](ShortRF & short_rf) { return short_rf.m_freq; },
            [](ShortRF & short_rf, amrex::ParticleReal freq) { short_rf.m_freq = freq; },
            "RF frequency in Hz"
        )
        .def_property("phase",
            [](ShortRF & short_rf) { return short_rf.m_phase; },
            [](ShortRF & short_rf, amrex::ParticleReal phase) { short_rf.m_phase = phase; },
            "RF synchronous phase in degrees (phase = 0 corresponds to maximum energy gain, phase = -90 corresponds go zero energy gain for bunching)"
        )
    ;
    register_push(py_ShortRF);
    register_reverse(py_ShortRF);
    register_copy(py_ShortRF);

    py::class_<
        RFGap,
        elements::mixin::Named,
        elements::mixin::Thin,
        elements::mixin::Alignment,
        elements::mixin::PipeAperture,
        py::smart_holder
    > py_RFGap(me, "RFGap");
    py_RFGap
        .def("__repr__",
             [](RFGap const & rf_gap) {
                 return element_name(
                     rf_gap,
                     std::make_pair("V", rf_gap.m_V),
                     std::make_pair("freq", rf_gap.m_freq),
                     std::make_pair("phase", rf_gap.m_phase)
                 );
             }
        )
        .def("to_dict",
            [](RFGap const & rf_gap) {
                return element_dict(
                    rf_gap,
                    std::make_pair("V", rf_gap.m_V),
                    std::make_pair("freq", rf_gap.m_freq),
                    std::make_pair("phase", rf_gap.m_phase),
                    std::make_pair("ttf_T", rf_gap.m_ttf_T.coefficients()),
                    std::make_pair("ttf_S", rf_gap.m_ttf_S.coefficients()),
                    std::make_pair("driven", rf_gap.m_driven)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                std::vector<amrex::ParticleReal>,
                bool,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("V"),
             py::arg("freq"),
             py::arg("phase") = RFGap::DEFAULT_phase,
             py::arg("ttf_T") = std::vector<amrex::ParticleReal>{1},
             py::arg("ttf_S") = std::vector<amrex::ParticleReal>{},
             py::arg("driven") = RFGap::DEFAULT_driven,
             py::arg("dx") = RFGap::DEFAULT_dx,
             py::arg("dy") = RFGap::DEFAULT_dy,
             py::arg("rotation") = RFGap::DEFAULT_rotation_degree,
             py::arg("aperture_x") = RFGap::DEFAULT_aperture_x,
             py::arg("aperture_y") = RFGap::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A thin accelerating gap of an RF cavity with transit time factors."
        )
        .def_property("V",
            [](RFGap & rf_gap) { return rf_gap.m_V; },
            [](RFGap & rf_gap, amrex::ParticleReal V) { rf_gap.m_V = V; },
            "Normalized gap voltage V = q * integral of the on-axis field/(m*c^2)"
        )
        .def_property("freq",
            [](RFGap & rf_gap) { return rf_gap.m_freq; },
            [](RFGap & rf_gap, amrex::ParticleReal freq) { rf_gap.set_freq(freq); },
            "RF frequency in Hz"
        )
        .def_property("phase",
            [](RFGap & rf_gap) { return rf_gap.m_phase; },
            [](RFGap & rf_gap, amrex::ParticleReal phase) { rf_gap.m_phase = phase; },
            "RF phase in the center of the gap in degrees, of the reference particle "
            "(driven=False) or at t=0 (driven=True)"
        )
        .def_property("ttf_T",
            [](RFGap & rf_gap) { return rf_gap.m_ttf_T.coefficients(); },
            [](RFGap & rf_gap, std::vector<amrex::ParticleReal> const & ttf_T) {
                rf_gap.m_ttf_T = elements::TransitTimePolynomial(ttf_T, "ttf_T");
            },
            "coefficients of the polynomial T(kappa) for the even transit time factor, ascending, "
            "kappa in 1/m"
        )
        .def_property("ttf_S",
            [](RFGap & rf_gap) { return rf_gap.m_ttf_S.coefficients(); },
            [](RFGap & rf_gap, std::vector<amrex::ParticleReal> const & ttf_S) {
                rf_gap.m_ttf_S = elements::TransitTimePolynomial(ttf_S, "ttf_S");
            },
            "coefficients of the polynomial S(kappa) for the odd transit time factor, ascending, "
            "kappa in 1/m"
        )
        .def_property("driven",
            [](RFGap & rf_gap) { return rf_gap.m_driven; },
            [](RFGap & rf_gap, bool driven) { rf_gap.m_driven = driven; },
            "the RF phase follows the global time instead of the reference particle"
        )
    ;
    register_push(py_RFGap);
    register_reverse(py_RFGap);
    register_copy(py_RFGap);

    py::class_<
        RFWaveform,
        elements::mixin::Named,
        elements::mixin::Thin,
        elements::mixin::Alignment,
        elements::mixin::PipeAperture,
        py::smart_holder
    > py_RFWaveform(me, "RFWaveform");
    py_RFWaveform
        .def("__repr__",
             [](RFWaveform const & rf) {
                 return element_name(
                     rf,
                     std::make_pair("V", rf.m_V),
                     std::make_pair("circumference", rf.m_circumference)
                 );
             }
        )
        .def("to_dict",
             [](RFWaveform const & rf) {
                 return element_dict(
                     rf,
                     std::make_pair("V", rf.m_V),
                     std::make_pair("waveform", rf.waveform()),
                     std::make_pair("circumference", rf.m_circumference)
                 );
             }
        )
        .def(py::init<
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("V"),
             py::arg("waveform"),
             py::arg("circumference"),
             py::arg("dx") = RFWaveform::DEFAULT_dx,
             py::arg("dy") = RFWaveform::DEFAULT_dy,
             py::arg("rotation") = RFWaveform::DEFAULT_rotation_degree,
             py::arg("aperture_x") = RFWaveform::DEFAULT_aperture_x,
             py::arg("aperture_y") = RFWaveform::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A short RF cavity of a ring with a tabulated waveform."
        )
        .def_property("V",
            [](RFWaveform & rf) { return rf.m_V; },
            [](RFWaveform & rf, amrex::ParticleReal V) { rf.m_V = V; },
            "normalized voltage: energy gain/(m*c^2) for a value of one in the waveform"
        )
        .def_property("waveform",
            [](RFWaveform const & rf) { return rf.waveform(); },
            [](RFWaveform & rf, std::vector<amrex::ParticleReal> v) {
                rf.set_waveform(std::move(v));
            },
            "values at equidistant times over one revolution period; the first value is half a "
            "period before the reference particle"
        )
        .def_property("circumference",
            [](RFWaveform & rf) { return rf.m_circumference; },
            [](RFWaveform & rf, amrex::ParticleReal circumference) {
                rf.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
    ;
    register_push(py_RFWaveform);
    register_reverse(py_RFWaveform);
    register_copy(py_RFWaveform);

    py::class_<
        OnAxisFieldMap,
        elements::mixin::Named,
        elements::mixin::Thick,
        elements::mixin::Alignment,
        elements::mixin::PipeAperture,
        py::smart_holder
    > py_OnAxisFieldMap(me, "OnAxisFieldMap");
    py_OnAxisFieldMap
        .def("__repr__",
             [](OnAxisFieldMap const & field_map) {
                 return element_name(
                     field_map,
                     std::make_pair("escale", field_map.m_escale),
                     std::make_pair("freq", field_map.m_freq),
                     std::make_pair("phase", field_map.m_phase),
                     std::make_pair("bscale", field_map.m_bscale),
                     std::make_pair("gscale", field_map.m_gscale)
                 );
             }
        )
        .def("to_dict",
            [](OnAxisFieldMap const & field_map) {
                return element_dict(
                    field_map,
                    std::make_pair("ez", field_map.ez()),
                    std::make_pair("escale", field_map.m_escale),
                    std::make_pair("freq", field_map.m_freq),
                    std::make_pair("phase", field_map.m_phase),
                    std::make_pair("bz", field_map.bz()),
                    std::make_pair("bscale", field_map.m_bscale),
                    std::make_pair("gradient", field_map.gradient()),
                    std::make_pair("gscale", field_map.m_gscale),
                    std::make_pair("mapsteps", field_map.m_mapsteps)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                amrex::ParticleReal,
                std::vector<amrex::ParticleReal>,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("ez") = std::vector<amrex::ParticleReal>{},
             py::arg("escale") = OnAxisFieldMap::DEFAULT_scale,
             py::arg("freq") = OnAxisFieldMap::DEFAULT_freq,
             py::arg("phase") = OnAxisFieldMap::DEFAULT_phase,
             py::arg("bz") = std::vector<amrex::ParticleReal>{},
             py::arg("bscale") = OnAxisFieldMap::DEFAULT_scale,
             py::arg("gradient") = std::vector<amrex::ParticleReal>{},
             py::arg("gscale") = OnAxisFieldMap::DEFAULT_scale,
             py::arg("dx") = OnAxisFieldMap::DEFAULT_dx,
             py::arg("dy") = OnAxisFieldMap::DEFAULT_dy,
             py::arg("rotation") = OnAxisFieldMap::DEFAULT_rotation_degree,
             py::arg("aperture_x") = OnAxisFieldMap::DEFAULT_aperture_x,
             py::arg("aperture_y") = OnAxisFieldMap::DEFAULT_aperture_y,
             py::arg("mapsteps") = OnAxisFieldMap::DEFAULT_mapsteps,
             py::arg("nslice") = OnAxisFieldMap::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "Superimposed RF, solenoid and quadrupole fields, given by their on-axis profiles."
        )
        .def_property("ez",
            [](OnAxisFieldMap & field_map) { return field_map.ez(); },
            [](OnAxisFieldMap & field_map, std::vector<amrex::ParticleReal> profile) {
                field_map.set_ez(std::move(profile));
            },
            "profile of the on-axis RF electric field, sampled on a uniform grid from the entrance "
            "to the exit"
        )
        .def_property("bz",
            [](OnAxisFieldMap & field_map) { return field_map.bz(); },
            [](OnAxisFieldMap & field_map, std::vector<amrex::ParticleReal> profile) {
                field_map.set_bz(std::move(profile));
            },
            "profile of the on-axis solenoid field, sampled on a uniform grid from the entrance to "
            "the exit"
        )
        .def_property("gradient",
            [](OnAxisFieldMap & field_map) { return field_map.gradient(); },
            [](OnAxisFieldMap & field_map, std::vector<amrex::ParticleReal> profile) {
                field_map.set_gradient(std::move(profile));
            },
            "profile of the quadrupole gradient dBy/dx, sampled on a uniform grid from the "
            "entrance to the exit"
        )
        .def_property("escale",
            [](OnAxisFieldMap & field_map) { return field_map.m_escale; },
            [](OnAxisFieldMap & field_map, amrex::ParticleReal escale) {
                field_map.m_escale = escale;
            },
            "scaling factor for ez in 1/m: peak electric field * q/(m*c^2)"
        )
        .def_property("freq",
            [](OnAxisFieldMap & field_map) { return field_map.m_freq; },
            [](OnAxisFieldMap & field_map, amrex::ParticleReal freq) { field_map.m_freq = freq; },
            "RF frequency in Hz"
        )
        .def_property("phase",
            [](OnAxisFieldMap & field_map) { return field_map.m_phase; },
            [](OnAxisFieldMap & field_map, amrex::ParticleReal phase) {
                field_map.m_phase = phase;
            },
            "RF driven phase in degrees"
        )
        .def_property("bscale",
            [](OnAxisFieldMap & field_map) { return field_map.m_bscale; },
            [](OnAxisFieldMap & field_map, amrex::ParticleReal bscale) {
                field_map.m_bscale = bscale;
            },
            "scaling factor for bz in T"
        )
        .def_property("gscale",
            [](OnAxisFieldMap & field_map) { return field_map.m_gscale; },
            [](OnAxisFieldMap & field_map, amrex::ParticleReal gscale) {
                field_map.m_gscale = gscale;
            },
            "scaling factor for gradient in T/m"
        )
        .def_property("mapsteps",
            [](OnAxisFieldMap & field_map) { return field_map.m_mapsteps; },
            [](OnAxisFieldMap & field_map, int mapsteps) {
                if (mapsteps <= 0) {
                    throw std::invalid_argument("OnAxisFieldMap: mapsteps must be > 0!");
                }
                field_map.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice"
        )
    ;
    register_push(py_OnAxisFieldMap);
    register_reverse(py_OnAxisFieldMap);
    register_copy(py_OnAxisFieldMap);

    py::class_<SoftSolenoid, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_SoftSolenoid(me, "SoftSolenoid");
    py_SoftSolenoid
        .def("__repr__",
             [](SoftSolenoid const & soft_sol) {
                 return element_name(
                     soft_sol,
                     std::make_pair("bscale", soft_sol.m_bscale)
                 );
             }
        )
        .def_property("cos_coefficients",
            [](elements::SoftSolenoid const & el) { return el.cos_coefficients(); },
            [](elements::SoftSolenoid & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.sin_coefficients());
            },
            "cosine coefficients in the Fourier expansion of the on-axis magnetic field Bz\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("sin_coefficients",
            [](elements::SoftSolenoid const & el) { return el.sin_coefficients(); },
            [](elements::SoftSolenoid & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.cos_coefficients(), std::move(v));
            },
            "sine coefficients in the Fourier expansion of the on-axis magnetic field Bz\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::SoftSolenoid & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("cos_coefficients"), py::arg("sin_coefficients"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
            [](SoftSolenoid const & soft_sol) {
                return element_dict(
                    soft_sol,
                    std::make_pair("bscale", soft_sol.m_bscale),
                    std::make_pair("unit", soft_sol.m_unit),
                    std::make_pair("cos_coefficients", soft_sol.cos_coefficients()),
                    std::make_pair("sin_coefficients", soft_sol.sin_coefficients()),
                    std::make_pair("mapsteps", soft_sol.m_mapsteps)
                );
            }
        )
        .def(py::init<
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 std::vector<amrex::ParticleReal>,
                 std::vector<amrex::ParticleReal>,
                 int,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 int,
                 int,
                 std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("bscale"),
             py::arg("cos_coefficients"),
             py::arg("sin_coefficients"),
             py::arg("unit") = SoftSolenoid::DEFAULT_unit,
             py::arg("dx") = SoftSolenoid::DEFAULT_dx,
             py::arg("dy") = SoftSolenoid::DEFAULT_dy,
             py::arg("rotation") = SoftSolenoid::DEFAULT_rotation_degree,
             py::arg("aperture_x") = SoftSolenoid::DEFAULT_aperture_x,
             py::arg("aperture_y") = SoftSolenoid::DEFAULT_aperture_y,
             py::arg("mapsteps") = SoftSolenoid::DEFAULT_mapsteps,
             py::arg("nslice") = SoftSolenoid::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A soft-edge solenoid."
        )
        .def_property("bscale",
            [](SoftSolenoid & soft_sol) { return soft_sol.m_bscale; },
            [](SoftSolenoid & soft_sol, amrex::ParticleReal bscale) { soft_sol.m_bscale = bscale; },
            "Scaling factor for on-axis magnetic field Bz in inverse meters (if unit = 0) or magnetic field Bz in T (SI units, if unit = 1)"
        )
        .def_property("unit",
            [](SoftSolenoid & soft_sol) { return soft_sol.m_unit; },
            [](SoftSolenoid & soft_sol, int unit) { soft_sol.m_unit = unit; },
            "specification of units for scaling of the on-axis longitudinal magnetic field"
        )
        .def_property("mapsteps",
            [](SoftSolenoid & soft_sol) { return soft_sol.m_mapsteps; },
            [](SoftSolenoid & soft_sol, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("SoftSolenoid: mapsteps must be > 0!");
                soft_sol.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for map and reference particle push in applied fields"
        )
        .def_property_readonly("map",
            [](SoftSolenoid const & soft_sol) { return soft_sol.m_map; },
            "linearized transport map around the reference particle (valid after a reference-particle push)"
        )
        .def_property_readonly("spin_coupling",
            [](SoftSolenoid const & soft_sol) { return soft_sol.m_spin_coupling; },
            "linearized spin-orbit coupling matrix (valid after a reference-particle push)"
        )
        .def_property_readonly("spin_rotation_vector",
            [](SoftSolenoid const & soft_sol) { return soft_sol.m_spin_rotation_vector; },
            "reference spin rotation vector (valid after a reference-particle push)"
        )
    ;
    register_push(py_SoftSolenoid);
    register_reverse(py_SoftSolenoid);
    register_copy(py_SoftSolenoid);

    py::class_<Source, elements::mixin::Named, elements::mixin::Thin, py::smart_holder> py_Source(me, "Source");
    py_Source
        .def("__repr__",
             [](Source const & src) {
                 return element_name(
                     src,
                     std::make_pair("distribution", src.m_distribution),
                     std::make_pair("openpmd_path", src.m_series_name),
                     std::make_pair("active_once", src.m_active_once),
                     std::make_pair("load_ref_particle", src.m_load_ref_particle),
                     std::make_pair("load_step", src.m_load_step),
                     std::make_pair("load_step_index", src.m_load_step_index)
                 );
             }
        )
        .def("to_dict",
            [](Source const & src) {
                // an unset option is None, so that the dict can be passed to the constructor
                ElementPropertyTypes load_step = py::none();
                if (src.m_load_step.has_value()) { load_step = src.m_load_step.value(); }
                ElementPropertyTypes load_step_index = py::none();
                if (src.m_load_step_index.has_value()) { load_step_index = src.m_load_step_index.value(); }

                return element_dict(
                    src,
                    std::make_pair("distribution", src.m_distribution),
                    std::make_pair("openpmd_path", src.m_series_name),
                    std::make_pair("active_once", src.m_active_once),
                    std::make_pair("load_ref_particle", src.m_load_ref_particle),
                    std::make_pair("load_step", load_step),
                    std::make_pair("load_step_index", load_step_index)
                );
            }
        )
        .def(py::init<
             std::string,
             std::string,
             bool,
             bool,
             std::optional<int>,
             std::optional<int>,
             std::optional<std::string>
         >(),
             py::arg("distribution"),
             py::arg("openpmd_path"),
             py::kw_only(),
             py::arg("active_once") = Source::DEFAULT_active_once,
             py::arg("load_ref_particle") = Source::DEFAULT_load_ref_particle,
             py::arg("load_step") = Source::DEFAULT_load_step,
             py::arg("load_step_index") = Source::DEFAULT_load_step_index,
             py::arg("name") = py::none(),
             "A particle source."
        )
        .def_property("distribution",
            [](Source & src) { return src.m_distribution; },
            [](Source & src, std::string distribution) { src.m_distribution = distribution; },
            "Distribution type of particles in the source"
        )
        .def_property("series_name",
            [](Source & src) { return src.m_series_name; },
            [](Source & src, std::string series_name) { src.m_series_name = series_name; },
            "Path to openPMD series as accepted by openPMD_api.Series"
        )
        .def_property("active_once",
            [](Source & src) { return src.m_active_once; },
            [](Source & src, bool actice_once) { src.m_active_once = actice_once; },
            "Inject particles only for the first lattice period."
        )
        .def_property("load_ref_particle",
            [](Source & src) { return src.m_load_ref_particle; },
            [](Source & src, bool load_ref_particle) { src.m_load_ref_particle = load_ref_particle; },
            "Restore the reference particle from the species metadata of the openPMD file (particle tracking only)."
        )
        .def_property("load_step",
            [](Source & src) { return src.m_load_step; },
            [](Source & src, std::optional<int> load_step) { src.m_load_step = load_step; },
            "Which step (iteration) to load from the openPMD series: the ImpactX step at which "
            "the beam monitor wrote the beam, which is stored as the openPMD iteration in the "
            "file. Set at most one of load_step and load_step_index; if neither is set, the "
            "last step in the file is loaded."
        )
        .def_property("load_step_index",
            [](Source & src) { return src.m_load_step_index; },
            [](Source & src, std::optional<int> load_step_index) { src.m_load_step_index = load_step_index; },
            "Which step (iteration) to load from the openPMD series, by position in the file: "
            "0 is the first step and -1 the last, counting back from it as in Python "
            "(-2 is the second to last step). Set at most one of load_step and load_step_index; "
            "if neither is set, the last step in the file is loaded."
        )
    ;
    register_push(py_Source);
    register_reverse(py_Source);
    register_copy(py_Source);

    py::class_<Sol, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_Sol(me, "Sol");
    py_Sol
        .def("__repr__",
             [](Sol const & sol) {
                 return element_name(
                     sol,
                     std::make_pair("ks", sol.m_ks)
                 );
             }
        )
        .def("to_dict",
            [](Sol const & sol) {
                return element_dict(
                    sol,
                    std::make_pair("ks", sol.m_ks)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("ks"),
             py::arg("dx") = Sol::DEFAULT_dx,
             py::arg("dy") = Sol::DEFAULT_dy,
             py::arg("rotation") = Sol::DEFAULT_rotation_degree,
             py::arg("aperture_x") = Sol::DEFAULT_aperture_x,
             py::arg("aperture_y") = Sol::DEFAULT_aperture_y,
             py::arg("nslice") = Sol::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "An ideal hard-edge Solenoid magnet."
        )
        .def_property("ks",
            [](Sol & soft_sol) { return soft_sol.m_ks; },
            [](Sol & soft_sol, amrex::ParticleReal ks) { soft_sol.m_ks = ks; },
            "Solenoid strength in m^(-1) (MADX convention) in (magnetic field Bz in T) / (rigidity in T-m)"
        )
    ;
    register_push(py_Sol);
    register_reverse(py_Sol);
    register_copy(py_Sol);

    py::class_<PRot, elements::mixin::Named, elements::mixin::Thin, py::smart_holder> py_PRot(me, "PRot");
    py_PRot
        .def("__repr__",
             [](PRot const & prot) {
                 return element_name(
                     prot,
                     std::make_pair("phi_in", prot.m_phi_in / elements::mixin::Alignment::degree2rad),
                     std::make_pair("phi_out", prot.m_phi_out / elements::mixin::Alignment::degree2rad)
                 );
             }
        )
        .def("to_dict",
            [](PRot const & prot, bool in_degrees) {
                if (in_degrees) {
                    return element_dict(
                        prot,
                        std::make_pair("phi_in", prot.m_phi_in / elements::mixin::Alignment::degree2rad),
                                                                     // once fixed, update src/python/impactx/extensions/KnownElementsList.py
                        std::make_pair("phi_out", prot.m_phi_out / elements::mixin::Alignment::degree2rad)
                    );
                } else {
                    // legacy: buggy radians instead of degrees
                    py::warnings::warn(
                        "Warning: PRot.to_dict() has a known bug, "
                        "returning phi_in and phi_out in radians than degrees. "
                        "Please use PRot.to_dict(in_degrees=True) instead.",
                        PyExc_RuntimeWarning,
                        2
                    );
                    return element_dict(
                        prot,
                        std::make_pair("phi_in", prot.m_phi_in),   // BUG: constructor is in degrees
                        std::make_pair("phi_out", prot.m_phi_out)  // BUG: constructor is in degrees
                    );
                }
            },
            py::arg("in_degrees") = false
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("phi_in"),
             py::arg("phi_out"),
             py::arg("name") = py::none(),
             "An exact pole-face rotation in the x-z plane. Both angles are in degrees."
        )
        .def_property("phi_in",
            [](PRot & prot) { return prot.m_phi_in; },
            [](PRot & prot, amrex::ParticleReal phi_in) { prot.m_phi_in = phi_in; },
            "angle of the reference particle with respect to the longitudinal (z) axis in the original frame in radian"
        )
        .def_property("phi_out",
            [](PRot & prot) { return prot.m_phi_out; },
            [](PRot & prot, amrex::ParticleReal phi_out) { prot.m_phi_out = phi_out; },
            "angle of the reference particle with respect to the longitudinal (z) axis in the rotated frame in radian"
        )
        /* BUG: this should be in degree
        .def_property("phi_in",
            [](PRot & prot) { return prot.m_phi_in / elements::mixin::Alignment::degree2rad; },
            [](PRot & prot, amrex::ParticleReal phi_in_deg) { prot.m_phi_in = phi_in_deg * elements::mixin::Alignment::degree2rad; },
            "angle of the reference particle with respect to the longitudinal (z) axis in the original frame in degrees"
        )
        .def_property("phi_out",
            [](PRot & prot) { return prot.m_phi_out / elements::mixin::Alignment::degree2rad; },
            [](PRot & prot, amrex::ParticleReal phi_out_deg) { prot.m_phi_out = phi_out_deg * elements::mixin::Alignment::degree2rad; },
            "angle of the reference particle with respect to the longitudinal (z) axis in the rotated frame in degrees"
        )
        */
    ;
    register_push(py_PRot);
    register_reverse(py_PRot);
    register_copy(py_PRot);

    py::class_<SoftQuadrupole, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_SoftQuadrupole(me, "SoftQuadrupole");
    py_SoftQuadrupole
        .def("__repr__",
             [](SoftQuadrupole const & soft_quad) {
                 return element_name(
                     soft_quad,
                     std::make_pair("gscale", soft_quad.m_gscale)
                 );
             }
        )
        .def_property("cos_coefficients",
            [](elements::SoftQuadrupole const & el) { return el.cos_coefficients(); },
            [](elements::SoftQuadrupole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.sin_coefficients());
            },
            "cosine coefficients in the Fourier expansion of the on-axis field gradient\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("sin_coefficients",
            [](elements::SoftQuadrupole const & el) { return el.sin_coefficients(); },
            [](elements::SoftQuadrupole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.cos_coefficients(), std::move(v));
            },
            "sine coefficients in the Fourier expansion of the on-axis field gradient\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::SoftQuadrupole & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("cos_coefficients"), py::arg("sin_coefficients"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
            [](SoftQuadrupole const & soft_quad) {
                return element_dict(
                    soft_quad,
                    std::make_pair("gscale", soft_quad.m_gscale),
                    std::make_pair("cos_coefficients", soft_quad.cos_coefficients()),
                    std::make_pair("sin_coefficients", soft_quad.sin_coefficients()),
                    std::make_pair("mapsteps", soft_quad.m_mapsteps)
                );
            }
        )
        .def(py::init<
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 std::vector<amrex::ParticleReal>,
                 std::vector<amrex::ParticleReal>,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 int,
                 int,
                 std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("ds"),
             py::arg("gscale"),
             py::arg("cos_coefficients"),
             py::arg("sin_coefficients"),
             py::arg("dx") = SoftQuadrupole::DEFAULT_dx,
             py::arg("dy") = SoftQuadrupole::DEFAULT_dy,
             py::arg("rotation") = SoftQuadrupole::DEFAULT_rotation_degree,
             py::arg("aperture_x") = SoftQuadrupole::DEFAULT_aperture_x,
             py::arg("aperture_y") = SoftQuadrupole::DEFAULT_aperture_y,
             py::arg("mapsteps") = SoftQuadrupole::DEFAULT_mapsteps,
             py::arg("nslice") = SoftQuadrupole::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A soft-edge quadrupole."
        )
        .def_property("gscale",
            [](SoftQuadrupole & soft_quad) { return soft_quad.m_gscale; },
            [](SoftQuadrupole & soft_quad, amrex::ParticleReal gscale) { soft_quad.m_gscale = gscale; },
            "Scaling factor for on-axis field gradient in inverse meters"
        )
        // TODO cos_coefficients
        // TODO sin_coefficients
        .def_property("mapsteps",
            [](SoftQuadrupole & soft_quad) { return soft_quad.m_mapsteps; },
            [](SoftQuadrupole & soft_quad, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("SoftQuadrupole: mapsteps must be > 0!");
                soft_quad.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for map and reference particle push in applied fields"
        )
        .def_property_readonly("map",
            [](SoftQuadrupole const & soft_quad) { return soft_quad.m_map; },
            "linearized transport map around the reference particle (valid after a reference-particle push)"
        )
        .def_property_readonly("spin_coupling",
            [](SoftQuadrupole const & soft_quad) { return soft_quad.m_spin_coupling; },
            "linearized spin-orbit coupling matrix (valid after a reference-particle push)"
        )
    ;
    register_push(py_SoftQuadrupole);
    register_reverse(py_SoftQuadrupole);
    register_copy(py_SoftQuadrupole);

    py::class_<ChrSoftQuadrupole, elements::mixin::Named, elements::mixin::Thick, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ChrSoftQuadrupole(me, "ChrSoftQuadrupole");
    py_ChrSoftQuadrupole
        .def("__repr__",
             [](ChrSoftQuadrupole const & chr_soft_quad) {
                 return element_name(
                     chr_soft_quad,
                     std::make_pair("gscale", chr_soft_quad.m_gscale)
                 );
             }
        )
        .def_property("cos_coefficients",
            [](elements::ChrSoftQuadrupole const & el) { return el.cos_coefficients(); },
            [](elements::ChrSoftQuadrupole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(std::move(v), el.sin_coefficients());
            },
            "cosine coefficients in the Fourier expansion of the on-axis field gradient\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def_property("sin_coefficients",
            [](elements::ChrSoftQuadrupole const & el) { return el.sin_coefficients(); },
            [](elements::ChrSoftQuadrupole & el, std::vector<amrex::ParticleReal> v) {
                el.set_coefficients(el.cos_coefficients(), std::move(v));
            },
            "sine coefficients in the Fourier expansion of the on-axis field gradient\n\n"
            "Both arrays are always the same length. To change the length, set both at\n"
            "once with ``set_coefficients()``."
        )
        .def("set_coefficients",
            [](elements::ChrSoftQuadrupole & el, std::vector<amrex::ParticleReal> f, std::vector<amrex::ParticleReal> s) {
                el.set_coefficients(std::move(f), std::move(s));
            },
            py::arg("cos_coefficients"), py::arg("sin_coefficients"),
            "Replace both arrays at once.\n\n"
            "They are validated together and applied as one step, so a rejected update\n"
            "leaves the element unchanged."
        )
        .def("to_dict",
            [](ChrSoftQuadrupole const & chr_soft_quad) {
                return element_dict(
                    chr_soft_quad,
                    std::make_pair("gscale", chr_soft_quad.m_gscale),
                    std::make_pair("cos_coefficients", chr_soft_quad.cos_coefficients()),
                    std::make_pair("sin_coefficients", chr_soft_quad.sin_coefficients()),
                    std::make_pair("unit", chr_soft_quad.m_unit),
                    std::make_pair("mapsteps", chr_soft_quad.m_mapsteps)
                );
            }
        )
        .def(py::init<
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 std::vector<amrex::ParticleReal>,
                 std::vector<amrex::ParticleReal>,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 amrex::ParticleReal,
                 int,
                 int,
                 int,
                 std::optional<std::string>
             >(),
             py::arg("ds"),
             py::arg("gscale"),
             py::arg("cos_coefficients"),
             py::arg("sin_coefficients"),
             py::arg("dx") = ChrSoftQuadrupole::DEFAULT_dx,
             py::arg("dy") = ChrSoftQuadrupole::DEFAULT_dy,
             py::arg("rotation") = ChrSoftQuadrupole::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ChrSoftQuadrupole::DEFAULT_aperture_x,
             py::arg("aperture_y") = ChrSoftQuadrupole::DEFAULT_aperture_y,
             py::arg("unit") = ChrSoftQuadrupole::DEFAULT_unit,
             py::arg("mapsteps") = ChrSoftQuadrupole::DEFAULT_mapsteps,
             py::arg("nslice") = ChrSoftQuadrupole::DEFAULT_nslice,
             py::arg("name") = py::none(),
             "A chromatic soft-edge quadrupole."
        )
        .def_property("gscale",
            [](ChrSoftQuadrupole & chr_soft_quad) { return chr_soft_quad.m_gscale; },
            [](ChrSoftQuadrupole & chr_soft_quad, amrex::ParticleReal gscale) { chr_soft_quad.m_gscale = gscale; },
            "Scaling factor for on-axis field gradient in inverse meters"
        )
        // TODO cos_coefficients
        // TODO sin_coefficients
        .def_property("mapsteps",
            [](ChrSoftQuadrupole & chr_soft_quad) { return chr_soft_quad.m_mapsteps; },
            [](ChrSoftQuadrupole & chr_soft_quad, int mapsteps) {
                if (mapsteps <= 0)
                    throw std::invalid_argument("ChrSoftQuadrupole: mapsteps must be > 0!");
                chr_soft_quad.m_mapsteps = mapsteps;
            },
            "number of integration steps per slice used for map and reference particle push in applied fields"
        )
        .def_property("unit",
            [](ChrSoftQuadrupole & chr_soft_quad) { return chr_soft_quad.m_unit; },
            [](ChrSoftQuadrupole & chr_soft_quad, int unit) { chr_soft_quad.m_unit = unit; },
            "unit specification for quad strength"
        )
        .def_property_readonly("map",
            [](ChrSoftQuadrupole const & chr_soft_quad) { return chr_soft_quad.m_map; },
            "linearized transport map around the reference particle (valid after a reference-particle push)"
        )
        .def_property_readonly("spin_coupling",
            [](ChrSoftQuadrupole const & chr_soft_quad) { return chr_soft_quad.m_spin_coupling; },
            "linearized spin-orbit coupling matrix (valid after a reference-particle push)"
        )
    ;
    register_push(py_ChrSoftQuadrupole);
    register_reverse(py_ChrSoftQuadrupole);
    register_copy(py_ChrSoftQuadrupole);

    py::class_<ThinDipole, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_ThinDipole(me, "ThinDipole");
    py_ThinDipole
        .def("__repr__",
             [](ThinDipole const & thin_dp) {
                 return element_name(
                     thin_dp,
                     std::make_pair("theta", thin_dp.m_theta / ThinDipole::degree2rad),
                     std::make_pair("rc", thin_dp.m_rc)
                 );
             }
        )
        .def("to_dict",
            [](ThinDipole const & thin_dp, bool in_degrees) {
                if (in_degrees) {
                    return element_dict(
                        thin_dp,
                        std::make_pair("theta", thin_dp.m_theta / ThinDipole::degree2rad),
                                                                     // once fixed, update src/python/impactx/extensions/KnownElementsList.py
                        std::make_pair("rc", thin_dp.m_rc)
                    );
                } else {
                    // legacy: buggy radians instead of degrees
                    py::warnings::warn(
                        "Warning: ThinDipole.to_dict() has a known bug, "
                        "returning theta in radians than degrees. "
                        "Please use ThinDipole.to_dict(in_degrees=True) instead.",
                        PyExc_RuntimeWarning,
                        2
                    );
                    return element_dict(
                        thin_dp,
                        std::make_pair("theta", thin_dp.m_theta),  // BUG: constructor is in degrees
                        std::make_pair("rc", thin_dp.m_rc)
                    );
                }
            },
            py::arg("in_degrees") = false
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("theta"),
             py::arg("rc"),
             py::arg("dx") = ThinDipole::DEFAULT_dx,
             py::arg("dy") = ThinDipole::DEFAULT_dy,
             py::arg("rotation") = ThinDipole::DEFAULT_rotation_degree,
             py::arg("aperture_x") = ThinDipole::DEFAULT_aperture_x,
             py::arg("aperture_y") = ThinDipole::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "A thin kick model of a dipole bend."
        )
        .def_property("theta",
            [](ThinDipole & thin_dp) { return thin_dp.m_theta; },
            [](ThinDipole & thin_dp, amrex::ParticleReal theta) { thin_dp.m_theta = theta; },
            "Bend angle (radian)"
        )
        /* BUG: this should be in degree
        .def_property("theta",
            [](ThinDipole & thin_dp) { return thin_dp.m_theta / ThinDipole::degree2rad; },
            [](ThinDipole & thin_dp, amrex::ParticleReal theta_deg) {
                thin_dp.m_theta = theta_deg * ThinDipole::degree2rad;
            },
            "Bend angle (degrees)"
        )
        .def_property("rc",
            [](ThinDipole & thin_dp) { return thin_dp.m_rc; },
            [](ThinDipole & thin_dp, amrex::ParticleReal rc) { thin_dp.m_rc = rc; },
            "Effective curvature radius (meters)"
        )
        */
    ;
    register_push(py_ThinDipole);
    register_reverse(py_ThinDipole);
    register_copy(py_ThinDipole);

    py::class_<
        TransverseImpedance,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_TransverseImpedance(me, "TransverseImpedance");
    py_TransverseImpedance
        .def("__repr__",
             [](TransverseImpedance const & el) {
                 return element_name(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("tune", el.m_tune),
                     std::make_pair("beta", el.m_beta),
                     std::make_pair("alpha", el.m_alpha),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def("to_dict",
             [](TransverseImpedance const & el) {
                 return element_dict(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("tune", el.m_tune),
                     std::make_pair("beta", el.m_beta),
                     std::make_pair("alpha", el.m_alpha),
                     std::make_pair("frequency", el.m_impedance.m_frequency),
                     std::make_pair("real", el.m_impedance.m_real),
                     std::make_pair("imag", el.m_impedance.m_imag),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def(py::init([](
                 std::string const & plane,
                 amrex::ParticleReal circumference,
                 amrex::ParticleReal tune,
                 amrex::ParticleReal beta,
                 std::vector<amrex::ParticleReal> frequency,
                 std::vector<amrex::ParticleReal> real,
                 std::vector<amrex::ParticleReal> imag,
                 amrex::ParticleReal alpha,
                 int num_harmonics,
                 std::optional<std::string> name
             )
             {
                 return new TransverseImpedance(
                     amrex::getEnum<TransverseImpedance::Plane>(plane),
                     circumference, tune, beta, alpha,
                     TransverseImpedance::ImpedanceTable(
                         std::move(frequency), std::move(real), std::move(imag)),
                     num_harmonics, name);
             }),
             py::kw_only(),
             py::arg("plane"),
             py::arg("circumference"),
             py::arg("tune"),
             py::arg("beta"),
             py::arg("frequency"),
             py::arg("real"),
             py::arg("imag"),
             py::arg("alpha") = TransverseImpedance::DEFAULT_alpha,
             py::arg("num_harmonics") = TransverseImpedance::DEFAULT_num_harmonics,
             py::arg("name") = py::none(),
             "The transverse (dipole) impedance of a ring in one plane, concentrated at one "
             "position."
        )
        .def_property("plane",
            [](TransverseImpedance & el) { return amrex::getEnumNameString(el.m_plane); },
            [](TransverseImpedance & el, std::string const & plane) {
                el.m_plane = amrex::getEnum<TransverseImpedance::Plane>(plane);
            },
            "plane of the oscillation and of the deflection (x, y)"
        )
        .def_property("circumference",
            [](TransverseImpedance & el) { return el.m_circumference; },
            [](TransverseImpedance & el, amrex::ParticleReal circumference) {
                el.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
        .def_property("tune",
            [](TransverseImpedance & el) { return el.m_tune; },
            [](TransverseImpedance & el, amrex::ParticleReal tune) { el.m_tune = tune; },
            "betatron tune"
        )
        .def_property("beta",
            [](TransverseImpedance & el) { return el.m_beta; },
            [](TransverseImpedance & el, amrex::ParticleReal beta) { el.set_beta(beta); },
            "Twiss beta function in m"
        )
        .def_property("alpha",
            [](TransverseImpedance & el) { return el.m_alpha; },
            [](TransverseImpedance & el, amrex::ParticleReal alpha) { el.m_alpha = alpha; },
            "Twiss alpha function"
        )
        .def_property_readonly("frequency",
            [](TransverseImpedance const & el) { return el.m_impedance.m_frequency; },
            "frequencies of the impedance in Hz"
        )
        .def_property_readonly("real",
            [](TransverseImpedance const & el) { return el.m_impedance.m_real; },
            "real part of the impedance in Ohm/m"
        )
        .def_property_readonly("imag",
            [](TransverseImpedance const & el) { return el.m_impedance.m_imag; },
            "imaginary part of the impedance in Ohm/m"
        )
        .def("set_impedance",
            [](TransverseImpedance & el,
               std::vector<amrex::ParticleReal> frequency,
               std::vector<amrex::ParticleReal> real,
               std::vector<amrex::ParticleReal> imag) {
                el.m_impedance = TransverseImpedance::ImpedanceTable(
                    std::move(frequency), std::move(real), std::move(imag));
            },
            py::arg("frequency"), py::arg("real"), py::arg("imag"),
            "Replace the impedance, e.g., if it depends on the energy of the beam.\n\n"
            "The arrays are validated together, so a rejected update leaves the element unchanged."
        )
        .def_property("num_harmonics",
            [](TransverseImpedance & el) { return el.m_num_harmonics; },
            [](TransverseImpedance & el, int num_harmonics) {
                el.set_num_harmonics(num_harmonics);
            },
            "number of harmonics of the revolution frequency"
        )
    ;
    register_push(py_TransverseImpedance);
    register_reverse(py_TransverseImpedance);
    register_copy(py_TransverseImpedance);

    py::class_<
        TransverseResonator,
        elements::mixin::Named,
        elements::mixin::Thin,
        py::smart_holder
    > py_TransverseResonator(me, "TransverseResonator");
    py_TransverseResonator
        .def("__repr__",
             [](TransverseResonator const & el) {
                 return element_name(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("shunt_impedance", el.m_resonator.m_shunt_impedance),
                     std::make_pair("quality_factor", el.m_resonator.m_quality_factor),
                     std::make_pair("resonance", el.m_resonator.m_resonance)
                 );
             }
        )
        .def("to_dict",
             [](TransverseResonator const & el) {
                 return element_dict(
                     el,
                     std::make_pair("plane", amrex::getEnumNameString(el.m_plane)),
                     std::make_pair("circumference", el.m_circumference),
                     std::make_pair("shunt_impedance", el.m_resonator.m_shunt_impedance),
                     std::make_pair("quality_factor", el.m_resonator.m_quality_factor),
                     std::make_pair("resonance", el.m_resonator.m_resonance),
                     std::make_pair("num_harmonics", el.m_num_harmonics)
                 );
             }
        )
        .def(py::init([](
                 std::string const & plane,
                 amrex::ParticleReal circumference,
                 amrex::ParticleReal shunt_impedance,
                 amrex::ParticleReal quality_factor,
                 amrex::ParticleReal resonance,
                 int num_harmonics,
                 std::optional<std::string> name
             )
             {
                 return new TransverseResonator(
                     amrex::getEnum<TransverseResonator::Plane>(plane),
                     circumference, shunt_impedance, quality_factor, resonance,
                     num_harmonics, name);
             }),
             py::kw_only(),
             py::arg("plane"),
             py::arg("circumference"),
             py::arg("shunt_impedance"),
             py::arg("quality_factor"),
             py::arg("resonance"),
             py::arg("num_harmonics") = TransverseResonator::DEFAULT_num_harmonics,
             py::arg("name") = py::none(),
             "A transverse (dipole) resonator in a ring that remembers its voltage from turn to "
             "turn."
        )
        .def_property("plane",
            [](TransverseResonator & el) { return amrex::getEnumNameString(el.m_plane); },
            [](TransverseResonator & el, std::string const & plane) {
                el.m_plane = amrex::getEnum<TransverseResonator::Plane>(plane);
            },
            "plane of the oscillation and of the deflection (x, y)"
        )
        .def_property("circumference",
            [](TransverseResonator & el) { return el.m_circumference; },
            [](TransverseResonator & el, amrex::ParticleReal circumference) {
                el.set_circumference(circumference);
            },
            "circumference of the ring in m"
        )
        .def_property("shunt_impedance",
            [](TransverseResonator & el) { return el.m_resonator.m_shunt_impedance; },
            [](TransverseResonator & el, amrex::ParticleReal R) {
                el.m_resonator.m_shunt_impedance = R;
            },
            "shunt impedance in Ohm/m"
        )
        .def_property("quality_factor",
            [](TransverseResonator & el) { return el.m_resonator.m_quality_factor; },
            [](TransverseResonator & el, amrex::ParticleReal Q) { el.set_quality_factor(Q); },
            "quality factor, larger than 0.5"
        )
        .def_property("resonance",
            [](TransverseResonator & el) { return el.m_resonator.m_resonance; },
            [](TransverseResonator & el, amrex::ParticleReal resonance) {
                el.set_resonance(resonance);
            },
            "resonance frequency in Hz"
        )
        .def_property("num_harmonics",
            [](TransverseResonator & el) { return el.m_num_harmonics; },
            [](TransverseResonator & el, int num_harmonics) {
                el.set_num_harmonics(num_harmonics);
            },
            "number of harmonics of the revolution frequency"
        )
        .def_property("voltage",
            [](TransverseResonator & el) { return el.m_voltage; },
            [](TransverseResonator & el, std::optional<std::complex<double>> voltage) {
                el.m_voltage = voltage;
            },
            "Complex deflecting voltage in V that the beam induced in all previous turns, at the\n"
            "next passage of the reference particle, or None before the first passage. The real\n"
            "part deflects the particles. Set it to None to start again."
        )
    ;
    register_push(py_TransverseResonator);
    register_reverse(py_TransverseResonator);
    register_copy(py_TransverseResonator);

    py::class_<TaperedPL, elements::mixin::Named, elements::mixin::Thin, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_TaperedPL(me, "TaperedPL");
    py_TaperedPL
        .def("__repr__",
             [](TaperedPL const & taperedpl) {
                 return element_name(
                     taperedpl,
                     std::make_pair("k", taperedpl.m_k),
                     std::make_pair("taper", taperedpl.m_taper)
                 );
             }
        )
        .def("to_dict",
            [](TaperedPL const & taperedpl) {
                return element_dict(
                    taperedpl,
                    std::make_pair("k", taperedpl.m_k),
                    std::make_pair("taper", taperedpl.m_taper),
                    std::make_pair("unit", taperedpl.m_unit)
                );
            }
        )
        .def(py::init<
                amrex::ParticleReal,
                amrex::ParticleReal,
                int,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("k"),
             py::arg("taper"),
             py::arg("unit") = TaperedPL::DEFAULT_unit,
             py::arg("dx") = TaperedPL::DEFAULT_dx,
             py::arg("dy") = TaperedPL::DEFAULT_dy,
             py::arg("rotation") = TaperedPL::DEFAULT_rotation_degree,
             py::arg("aperture_x") = TaperedPL::DEFAULT_aperture_x,
             py::arg("aperture_y") = TaperedPL::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             R"doc(A thin nonlinear plasma lens with transverse (horizontal) taper

             .. math::

                B_x = g \left( y + \frac{xy}{D_x} \right), \quad \quad B_y = -g \left(x + \frac{x^2 + y^2}{2 D_x} \right)

             where :math:`g` is the (linear) field gradient in T/m and :math:`D_x` is the targeted horizontal dispersion in m.
             )doc"
        )
        .def_property("k",
            [](TaperedPL & taperedpl) { return taperedpl.m_k; },
            [](TaperedPL & taperedpl, amrex::ParticleReal k) { taperedpl.m_k = k; },
            "integrated focusing strength in m^(-1) (if unit = 0) or integrated focusing strength in T (if unit = 1)"
        )
        .def_property("taper",
            [](TaperedPL & taperedpl) { return taperedpl.m_taper; },
            [](TaperedPL & taperedpl, amrex::ParticleReal taper) { taperedpl.m_taper = taper; },
            "horizontal taper parameter in m^(-1) = 1 / (target horizontal dispersion in m)"
        )
        .def_property("unit",
            [](TaperedPL & taperedpl) { return taperedpl.m_unit; },
            [](TaperedPL & taperedpl, int unit) { taperedpl.m_unit = unit; },
            "specification of units for plasma lens focusing strength"
        )
    ;
    register_push(py_TaperedPL);
    register_reverse(py_TaperedPL);
    register_copy(py_TaperedPL);

    py::class_<LinearMap, elements::mixin::Named, elements::mixin::Alignment, elements::mixin::PipeAperture, py::smart_holder> py_LinearMap(me, "LinearMap");
    py_LinearMap
        .def("__repr__",
             [](LinearMap const & linearmap) {
                 return element_name(linearmap);
             }
        )
        .def("to_dict",
            [](LinearMap const & linearmap) {
                return element_dict(
                    linearmap,
                    std::make_pair("ds", linearmap.m_ds),
                    std::make_pair("R", linearmap.m_transport_map)
                );
            }
        )
        .def(py::init<
                Map6x6,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("R"),
             py::arg("ds") = LinearMap::DEFAULT_ds,
             py::arg("dx") = LinearMap::DEFAULT_dx,
             py::arg("dy") = LinearMap::DEFAULT_dy,
             py::arg("rotation") = LinearMap::DEFAULT_rotation_degree,
             py::arg("aperture_x") = LinearMap::DEFAULT_aperture_x,
             py::arg("aperture_y") = LinearMap::DEFAULT_aperture_y,
             py::arg("name") = py::none(),
             "(A user-provided linear map, represented as a 6x6 transport matrix.)"
        )
        .def_property("R",
            [](LinearMap & linearmap) { return linearmap.m_transport_map; },
            [](LinearMap & linearmap, Map6x6 R) { linearmap.m_transport_map = R; },
            "linear map as a 6x6 transport matrix"
        )
        .def_property("ds",
            [](LinearMap & linearmap) { return linearmap.m_ds; },
            [](LinearMap & linearmap, amrex::ParticleReal ds) { linearmap.m_ds = ds; },
            "segment length in m"
        )
        .def_property_readonly("nslice",
            [](LinearMap & linearmap) { return linearmap.nslice(); },
            "one, because we do not support slicing of this element"
        )
        .def_property_readonly("symplectic", &LinearMap::symplectic,
            "Check if the transport map is symplectic.\n\n"
            "A matrix R is symplectic if R^T J R = J, where J is the\n"
            "standard 6x6 skew-symmetric symplectic form (also called Omega)."
        )
     ;
     register_push(py_LinearMap);
     register_reverse(py_LinearMap);
     register_copy(py_LinearMap);

    py::class_<SpinMap, elements::mixin::Named, elements::mixin::Alignment, py::smart_holder> py_SpinMap(me, "SpinMap");
    py_SpinMap
        .def("__repr__",
             [](SpinMap const & spinmap) {
                 return element_name(spinmap);
             }
        )
        .def("to_dict",
            [](SpinMap const & spinmap) {
                return element_dict(
                    spinmap,
                    std::make_pair("ds", spinmap.m_ds),
                    std::make_pair("v", spinmap.m_spin_rotation_vector),
                    std::make_pair("A", spinmap.m_spin_orbit_coupling)
                );
            }
        )
        .def(py::init<
                Vector3,
                Map3x6,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                amrex::ParticleReal,
                std::optional<std::string>
             >(),
             py::kw_only(),
             py::arg("v"),
             py::arg("A"),
             py::arg("ds") = SpinMap::DEFAULT_ds,
             py::arg("dx") = SpinMap::DEFAULT_dx,
             py::arg("dy") = SpinMap::DEFAULT_dy,
             py::arg("rotation") = SpinMap::DEFAULT_rotation_degree,
             py::arg("name") = py::none(),
             "(A user-provided spin map, represented as a 3-vector and a 3x6 coupling matrix.)"
        )
        .def_property("v",
            [](SpinMap & spinmap) { return spinmap.m_spin_rotation_vector; },
            [](SpinMap & spinmap, Vector3 v) { spinmap.m_spin_rotation_vector = v; },
            "design axis-angle generator of spin rotation as a 3x1 vector"
        )
        .def_property("A",
            [](SpinMap & spinmap) { return spinmap.m_spin_orbit_coupling; },
            [](SpinMap & spinmap, Map3x6 A) { spinmap.m_spin_orbit_coupling = A; },
            "spin-orbit coupling generator of rotation as a 3x6 matrix"
        )
        .def_property("ds",
            [](SpinMap & spinmap) { return spinmap.m_ds; },
            [](SpinMap & spinmap, amrex::ParticleReal ds) { spinmap.m_ds = ds; },
            "segment length in m"
        )
        .def_property_readonly("nslice",
            [](SpinMap & spinmap) { return spinmap.nslice(); },
            "one, because we do not support slicing of this element"
        )
     ;
     register_push(py_SpinMap);
     register_reverse(py_SpinMap);
     register_copy(py_SpinMap);


    // freestanding push function
    m.def("push", py::overload_cast<ImpactXParticleContainer &, elements::ElementHandle &, int, int>(&push),
        py::call_guard<py::gil_scoped_release>(),
        py::arg("pc"), py::arg("element"), py::arg("step")=0, py::arg("period")=0,
        "Push a whole particle beam (incl. reference particle) through an element"
    );
    m.def("push", py::overload_cast<RefPart &, elements::ElementHandle &>(&push),
        py::arg("ref"), py::arg("element"),
        "Push the reference particle through an element"
    );

    m.def("reverse", [](elements::ElementHandle & el) {
            elements::reverse(el);
        },
        py::arg("element"),
        "Reverse an element in-place so that pushing particles through\n"
        "it reverses the effect of the original element."
    );

    // init lattice next, under the elements sub-module
    init_lattice(me);
}
