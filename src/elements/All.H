/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELEMENTS_ALL_H
#define IMPACTX_ELEMENTS_ALL_H

#include "Aperture.H"
#include "Buncher.H"
#include "CFbend.H"
#include "ChrDrift.H"
#include "ChrPlasmaLens.H"
#include "ChrQuad.H"
#include "ChrSoftQuad.H"
#include "ChrUniformAcc.H"
#include "Collimator.H"
#include "ConstF.H"
#include "DetuningImpedance.H"
#include "DipEdge.H"
#include "Drift.H"
#include "ElectronCloud.H"
#include "Empty.H"
#include "ExactCFbend.H"
#include "ExactDrift.H"
#include "ExactMultipole.H"
#include "ExactQuad.H"
#include "ExactSbend.H"
#include "FieldMap3D.H"
#include "Foil.H"
#include "Kicker.H"
#include "LaserStripping.H"
#include "LinearMap.H"
#include "LongitudinalAperture.H"
#include "LongitudinalImpedance.H"
#include "LongitudinalResonator.H"
#include "Marker.H"
#include "Multipole.H"
#include "NonlinearLens.H"
#include "OnAxisFieldMap.H"
#include "PlaneXYRot.H"
#include "PolygonAperture.H"
#include "Programmable.H"
#include "PRot.H"
#include "Quad.H"
#include "QuadEdge.H"
#include "RFCavity.H"
#include "RFGap.H"
#include "RFWaveform.H"
#include "Sbend.H"
#include "ShortRF.H"
#include "SoftSol.H"
#include "SoftQuad.H"
#include "Sol.H"
#include "SpinMap.H"
#include "Source.H"
#include "TaperedPL.H"
#include "ThinDipole.H"
#include "TransverseImpedance.H"
#include "TransverseResonator.H"
#include "diagnostics/BeamMonitor.H"

#include <variant>

namespace impactx::elements
{
    using KnownElements = std::variant<
        Empty, /* must be first, so KnownElements creates a default constructor */
        Aperture,
        Buncher,
        CFbend,
        ChrAcc,
        ChrDrift,
        ChrPlasmaLens,
        ChrQuad,
        ChrSoftQuadrupole,
        Collimator,
        ConstF,
        DetuningImpedance,
        diagnostics::BeamMonitor,
        DipEdge,
        Drift,
        ElectronCloud,
        ExactCFbend,
        ExactDrift,
        ExactMultipole,
        ExactQuad,
        ExactSbend,
        FieldMap3D,
        Foil,
        Kicker,
        LaserStripping,
        LinearMap,
        LongitudinalAperture,
        LongitudinalImpedance,
        LongitudinalResonator,
        Marker,
        Multipole,
        NonlinearLens,
        OnAxisFieldMap,
        PlaneXYRot,
        PolygonAperture,
        Programmable,
        PRot,
        Quad,
        QuadEdge,
        RFCavity,
        RFGap,
        RFWaveform,
        Sbend,
        ShortRF,
        SoftSolenoid,
        SoftQuadrupole,
        Sol,
        Source,
        SpinMap,
        TaperedPL,
        ThinDipole,
        TransverseImpedance,
        TransverseResonator
    >;

} // namespace impactx

#endif // IMPACTX_ELEMENTS_ALL_H
