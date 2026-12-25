/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef IMPACTX_ELEMENTS_MIXIN_NOTSLICEABLE_H
#define IMPACTX_ELEMENTS_MIXIN_NOTSLICEABLE_H


namespace impactx::elements::mixin
{
    /** This is a helper class for finite-length lattice elements with a push that always covers
     *  the whole element.
     *
     * Tracking subdivides every other @see Thick element to apply collective effects in the
     * middle of a slice, @see can_slice_v.
     */
    struct NotSliceable
    {
    };

} // namespace impactx::elements::mixin

#endif // IMPACTX_ELEMENTS_MIXIN_NOTSLICEABLE_H
