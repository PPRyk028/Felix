#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/math/vec3.h"

#include <array>

namespace physics::response {

enum class ManifoldImpulseStatus { Applied, NoImpulse, NoConvergence, InvalidInput, NumericalFailure };

struct ManifoldImpulseOptions {
    double absolute_velocity_tolerance = 0.0;
    double relative_velocity_tolerance = 1e-10;
    int max_iterations = 256;
};

struct ContactImpulse {
    // Nonnegative impulse along the world normal rotate(a.orientation, manifold.normal_a).
    double normal = 0.0;
    // World-space tangential impulse on B (negated on A).
    math::Vec3 tangent{};
};

struct ManifoldImpulseResult {
    ManifoldImpulseStatus status = ManifoldImpulseStatus::NumericalFailure;
    int iterations = 0;
    // Populated on Applied for active points only. Other entries are zero.
    std::array<ContactImpulse, 4> impulses{};
};

// Non-restitutive velocity response for 1..4 current contacts sharing one
// isotropic Coulomb friction coefficient (finite and nonnegative).
// The normal points in the direction that increases separation and is unit
// in A-local coordinates. The normal and body rotations must have squared
// norm within r = 64 * double epsilon of one. Local origins are centers of mass.
// Each signed gap must match its stored separation, and the tangential anchor
// offset must vanish, within r times the largest absolute component of the
// center difference, world lever arms, or separation. Tail slots are ignored.
// Positive gaps are inactive. Static stored velocities are ignored.
//
// A manifold-wide angular-compliance weight shifts each anchor pair to a
// common point. For normal offsets it minimizes inverse-inertia-weighted
// rotational Jacobian distortion. It preserves swap symmetry and two-body
// angular momentum to roundoff. Against a static body it selects the dynamic
// surface anchor. Tangential anchor roundoff perturbs the normal Jacobian
// at that same order. Lever-arm
// signs and penetration-independent impulses are not guaranteed.
//
// Applied certifies the velocity-unit Coulomb residual, cone feasibility and
// nonpositive contact work within the stopping tolerance. Only the dynamic
// velocities are updated. Convergence and solution uniqueness are not
// guaranteed, and the solver can select different roots on different inputs.
// Every other status leaves both bodies byte-identical and returns zero impulses.
[[nodiscard]] ManifoldImpulseResult apply_contact_manifold_impulse(
    dynamics::RigidBody& a,
    dynamics::RigidBody& b,
    const geometry::ContactManifold& manifold,
    double friction,
    const ManifoldImpulseOptions& options = {});

} // namespace physics::response
