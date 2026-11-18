#pragma once

#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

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

} // namespace physics::geometry
