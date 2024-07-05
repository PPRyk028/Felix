#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"

namespace physics::response {

enum class ManifoldPositionStatus { Applied, NoCorrection, NoConvergence, InvalidInput, NumericalFailure };

struct ManifoldPositionOptions {
    // Permitted penetration in world length units (finite and nonnegative).
    // The meter-scale default allows a Box-Box penetration larger than the
    // zero-gap SAT roundoff envelope.
    double slop = 1e-4;
    // Absolute tolerance has length units. Relative tolerance is multiplied
    // by the initial maximum penetration in excess of slop.
    double absolute_position_tolerance = 0.0;
    double relative_position_tolerance = 1e-10;
    int max_iterations = 256;
};

struct ManifoldPositionResult {
    ManifoldPositionStatus status = ManifoldPositionStatus::NumericalFailure;
    int iterations = 0;
};

// Stateless pose-only nonlinear Gauss-Seidel on 1..4 saved contact points.
// The normal points from A toward B in A-local coordinates. Its squared
// length and the bodies' squared rotation norms must be within r = 64 *
// double epsilon of one. The body-local origins are centers of mass.
// Positions and dynamic velocities must be finite.
// Entry signed gaps must match the stored separations, and tangential anchor
// offsets must vanish, within r times the largest absolute component of the
// center difference, world lever arms, or separation. Tail slots are ignored.
//
// NoCorrection means all entry gaps satisfy slop. NoConvergence means a
// penetrating input could not be certified in the iteration budget, including
// when both bodies are static. Both entry exits report zero iterations.
// Applied certifies saved-anchor feasibility and fixed-point complementarity
// along the frozen entry world normal at the local candidate pose, subject to
// rounding when adding the displacement to the world position. This solve
// can be path dependent in both pose and multipliers. Fresh detection can find newly penetrating
// features, and zero slop can give Box-Box SAT status Indeterminate.
//
// Only dynamic positions and orientations can change on Applied. Stored
// velocities, loads, mass properties and every static body byte are preserved.
// At fixed world angular velocity, orientation changes can change anisotropic
// rotational energy. Translation can change orbital angular momentum.
// Every non-Applied status leaves both bodies byte-identical.
[[nodiscard]] ManifoldPositionResult resolve_contact_manifold_penetration(
    dynamics::RigidBody& a,
    dynamics::RigidBody& b,
    const geometry::ContactManifold& manifold,
    const ManifoldPositionOptions& options = {});

} // namespace physics::response
