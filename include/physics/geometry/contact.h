#pragma once

#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <cstddef>
#include <optional>

namespace physics::geometry {

struct ContactPoint {
    math::Vec3 local_point_a{};
    math::Vec3 local_point_b{};
    // dot(transform_point(b_to_a, local_point_b) - local_point_a, normal_a)
    // Positive is a gap, zero is touching, negative is penetration.
    double separation = 0.0;
};

struct ContactGeometry {
    // Unit direction in A-local space in which to move B to increase separation.
    math::Vec3 normal_a{};
    ContactPoint point{};
};

enum class ContactStatus { Generated, Separated, UnsupportedPair, InvalidOptions, NumericalFailure };

struct ContactResult {
    ContactStatus status = ContactStatus::NumericalFailure;
    std::optional<ContactGeometry> contact{}; // Present only on Generated.
};

// Single surface-anchor candidate for Sphere–Sphere, Box–Sphere or Sphere–Box.
// Shape variants must hold values. b_to_a maps B-local into A-local and must
// have a unit rotation. Nonfinite or unrepresentable geometry fails explicitly.
// Finite contact_distance >= 0 is a physical gap limit, not a tolerance.
// Coincident spheres use A-local +X. Box exit-face ties use box-local X, Y,
// Z priority, with the positive face chosen for a zero center coordinate.
[[nodiscard]] ContactResult generate_contact(const ConvexShape& a, const ConvexShape& b,
                                             const math::Transform& b_to_a, double contact_distance = 0.0);

struct ContactManifold {
    // Unit direction in A-local space in which to move B to increase separation.
    math::Vec3 normal_a{};
    std::array<ContactPoint, 4> points{};
    // On Generated: 1 <= count <= 4, with zeroed points[count..3].
    std::size_t count = 0;
};

enum class ContactManifoldStatus { Generated, Separated, Indeterminate, UnsupportedPair, InvalidInput, NumericalFailure };

struct ContactManifoldResult {
    ContactManifoldStatus status = ContactManifoldStatus::NumericalFailure;
    std::optional<ContactManifold> manifold{}; // Present only on Generated.
};

// b_to_a maps B-local points into A-local space. Let r = 64 * double epsilon.
// InvalidInput: either variant is valueless, the pose has a nonfinite component,
// or |norm_squared(rotation) - 1| > r. This check precedes pair dispatch.
// UnsupportedPair: valid input with at least one Capsule.
// NumericalFailure: arithmetic overflow, nonfinite results, or representability
// loss (including subnormal collapse) prevents a reliable evaluation or anchor.
// Indeterminate: the maximum finite Box–Box SAT gap lies within the roundoff
// envelope (including zero), or on the penetrating side, an edge cross product
// with maximum component <= r wins over the reliable axis by more than the
// envelope. Finite reconstruction failures, including out-of-bounds skew
// anchors, empty/capacity-limited clipping, or invalid surface, gap, or
// tangential residual checks, also yield Indeterminate.
// The SAT envelope is max(r * scale, 64 * double denorm_min), where scale is
// the largest absolute half extent or translation component.
// Separated: the Box–Box maximum SAT gap exceeds the envelope without numerical
// failure, or a supported Sphere–Sphere or Box/Sphere pair has positive separation.
// Generated: the normal is unit within r, with surface anchors checked per box
// axis or relative to sphere radius. For each point, the maximum component of
// transform_point(b_to_a, local_point_b) - local_point_a - separation * normal_a
// is bounded in absolute value by r times the geometry scale. For analytical
// pairs, that scale is the largest absolute anchor, translation, or separation
// component.
// Sphere–Sphere, Box–Sphere, and Sphere–Box generate one point at separation
// <= 0, including exact touching. Box–Box requires reliable SAT penetration
// below the envelope. Edge contact has one point. Face contact keeps the
// deepest point and returns one to four points in cyclic order. Reduction
// maximizes area using anisotropic scaling and determinant error bounds, with
// a span or single-point fallback for one- or zero-dimensional patches.
[[nodiscard]] ContactManifoldResult generate_contact_manifold(
    const ConvexShape& a, const ConvexShape& b, const math::Transform& b_to_a);

} // namespace physics::geometry
