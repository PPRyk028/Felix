#pragma once

#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <variant>

namespace physics::geometry {

namespace detail {

// Precondition: direction has finite components. Preserve zero; otherwise
// rescale by a positive factor before normalization or rotation to avoid
// overflow/underflow from the direction's overall magnitude.
inline math::Vec3 scaled_direction(math::Vec3 direction) {
    const double scale = std::max({std::abs(direction.x), std::abs(direction.y), std::abs(direction.z)});
    return scale == 0.0 ? direction : direction / scale;
}

inline math::Vec3 unit_support_direction(math::Vec3 direction) {
    const math::Vec3 scaled = scaled_direction(direction);
    const double magnitude = math::length(scaled);
    // At zero every point is a maximizer. Choose the +X radial direction.
    return magnitude == 0.0 ? math::Vec3{1.0, 0.0, 0.0} : scaled / magnitude;
}

} // namespace detail

// All support queries require finite directions. Shape dimensions are trusted
// after construction. No near-zero cutoff: every nonzero direction is used.
// A ConvexShape must hold a value (not be valueless after a failed emplace).
inline math::Vec3 support_local(const Sphere& sphere, math::Vec3 direction) {
    return detail::unit_support_direction(direction) * sphere.radius();
}

// Zero components, including -0, choose the positive half extent.
inline math::Vec3 support_local(const Box& box, math::Vec3 direction) {
    const math::Vec3 h = box.half_extents();
    return {direction.x < 0.0 ? -h.x : h.x,
            direction.y < 0.0 ? -h.y : h.y,
            direction.z < 0.0 ? -h.z : h.z};
}

// A tied segment endpoint (direction.y == 0) selects +half_length.
// At zero direction the result is (radius, +half_length, 0).
inline math::Vec3 support_local(const Capsule& capsule, math::Vec3 direction) {
    math::Vec3 point = detail::unit_support_direction(direction) * capsule.radius();
    point.y += direction.y < 0.0 ? -capsule.half_length() : capsule.half_length();
    return point;
}

inline math::Vec3 support_local(const ConvexShape& shape, math::Vec3 direction) {
    return std::visit([direction](const auto& value) { return support_local(value, direction); }, shape);
}

// Witnesses a and b, and their difference w, are ALL in shape A's local space.
struct SupportPoint {
    math::Vec3 a;
    math::Vec3 b;
    math::Vec3 w;
};

// b_to_a = relative_transform(world_from_a, world_from_b), computed once by caller.
// Its rotation must have unit norm. direction_a is finite and A-local.
// Transformed witnesses and their subtraction require representable arithmetic.
inline SupportPoint support_minkowski(const ConvexShape& a, const ConvexShape& b,
                                      const math::Transform& b_to_a, math::Vec3 direction_a) {
    const math::Vec3 point_a = support_local(a, direction_a);
    // Directions rotate without translation. Bound components before rotation;
    // positive rescaling leaves the support objective unchanged.
    const math::Vec3 direction_b = math::rotate(math::conjugate(b_to_a.rotation),
                                               -detail::scaled_direction(direction_a));
    const math::Vec3 point_b = math::transform_point(b_to_a, support_local(b, direction_b));
    return {point_a, point_b, point_a - point_b};
}

} // namespace physics::geometry
