#pragma once

#include "physics/math/quat.h"
#include "physics/math/vec3.h"

namespace physics::math {

// Rigid local-to-world map: world_point = rotation * local_point + translation.
// Precondition for all operations: rotation has unit norm.
struct Transform {
    Vec3 translation{};
    Quat rotation{};

    static constexpr Transform identity() { return {}; }
};

constexpr Vec3 transform_point(const Transform& t, Vec3 point) {
    return rotate(t.rotation, point) + t.translation;
}

// Directions have no position, so translation does not apply.
constexpr Vec3 transform_direction(const Transform& t, Vec3 direction) {
    return rotate(t.rotation, direction);
}

constexpr Transform inverse(const Transform& t) {
    const Quat inverse_rotation = conjugate(t.rotation);
    return {rotate(inverse_rotation, -t.translation), inverse_rotation};
}

// a * b applies b first, then a. No implicit renormalization.
constexpr Transform operator*(const Transform& a, const Transform& b) {
    return {rotate(a.rotation, b.translation) + a.translation,
            a.rotation * b.rotation};
}

// Maps B-local points into A-local space. Subtract world positions before
// rotating to avoid cancellation between large rotated translations.
// Both rotations must have unit norm; there is no renormalization.
constexpr Transform relative_transform(const Transform& world_from_a, const Transform& world_from_b) {
    const Quat inverse_a = conjugate(world_from_a.rotation);
    return {rotate(inverse_a, world_from_b.translation - world_from_a.translation),
            inverse_a * world_from_b.rotation};
}

} // namespace physics::math
