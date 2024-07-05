#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"

namespace physics::response {

enum class NormalImpulseStatus { Applied, NoImpulse, InvalidInput, NumericalFailure };

struct NormalImpulseResult {
    NormalImpulseStatus status = NormalImpulseStatus::NumericalFailure;
    double impulse = 0.0;
};

// Frictionless, non-restitutive response at one current contact. Anchors are
// body-local (shape origins coincide with centers of mass); normal_a is unit
// and expressed in A's frame. Body rotations must be unit. The caller supplies
// current surface features; this query only checks their signed separation.
// Static stored velocities are ignored. Positive current gaps receive no impulse.
// Only Applied changes anything, and only the velocities of dynamic bodies.
[[nodiscard]] NormalImpulseResult apply_normal_contact_impulse(dynamics::RigidBody& a,
                                                               dynamics::RigidBody& b,
                                                               const geometry::ContactGeometry& contact);

} // namespace physics::response
