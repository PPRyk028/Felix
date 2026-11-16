#pragma once

#include "physics/math/mat3.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <optional>

namespace physics::math {

// Hamilton convention, (w, x, y, z). Rotation operations require unit norm.
struct Quat {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    static constexpr Quat identity() { return {}; }
};

// For active rotations, a * b applies b first, then a. No renormalization.
constexpr Quat operator*(Quat a, Quat b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

constexpr Quat conjugate(Quat q) { return {q.w, -q.x, -q.y, -q.z}; }

constexpr double norm_squared(Quat q) {
    return q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
}

inline double norm(Quat q) {
    return std::hypot(std::hypot(q.w, q.x), std::hypot(q.y, q.z));
}

// Returns nullopt for zero or any nonfinite component, with no epsilon cutoff.
inline std::optional<Quat> normalized(Quat q) {
    if (!std::isfinite(q.w) || !std::isfinite(q.x) ||
        !std::isfinite(q.y) || !std::isfinite(q.z)) {
        return std::nullopt;
    }
    const double scale = std::max({std::abs(q.w), std::abs(q.x),
                                   std::abs(q.y), std::abs(q.z)});
    if (scale == 0.0) {
        return std::nullopt;
    }
    const Quat scaled{q.w / scale, q.x / scale, q.y / scale, q.z / scale};
    const double magnitude = std::sqrt(norm_squared(scaled));
    return Quat{scaled.w / magnitude, scaled.x / magnitude,
                scaled.y / magnitude, scaled.z / magnitude};
}

// Precondition: q has unit norm. Right-handed active rotation of v.
constexpr Vec3 rotate(Quat q, Vec3 v) {
    const Vec3 imaginary{q.x, q.y, q.z};
    const Vec3 twice_cross = 2.0 * cross(imaginary, v);
    return v + q.w * twice_cross + cross(imaginary, twice_cross);
}

// Axis need not be unit length. Rejects zero/nonfinite axes and nonfinite
// angles, including an invalid axis with a zero angle. Angles are radians.
inline std::optional<Quat> from_axis_angle(Vec3 axis, double angle) {
    if (!std::isfinite(angle)) {
        return std::nullopt;
    }
    const auto unit_axis = normalized(axis);
    if (!unit_axis) {
        return std::nullopt;
    }
    const double half_angle = angle * 0.5;
    const Vec3 imaginary = *unit_axis * std::sin(half_angle);
    return Quat{std::cos(half_angle), imaginary.x, imaginary.y, imaginary.z};
}

// Precondition: q has unit norm. Equivalent to rotate(q, v) when multiplied by v.
constexpr Mat3 to_mat3(Quat q) {
    const double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return Mat3{{{1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)},
                 {2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)},
                 {2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)}}};
}

} // namespace physics::math
