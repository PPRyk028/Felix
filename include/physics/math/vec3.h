#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace physics::math {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

constexpr Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

constexpr Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

constexpr Vec3 operator-(Vec3 v) { return {-v.x, -v.y, -v.z}; }

constexpr Vec3 operator*(Vec3 v, double scalar) {
    return {v.x * scalar, v.y * scalar, v.z * scalar};
}

constexpr Vec3 operator*(double scalar, Vec3 v) { return v * scalar; }

// Precondition: scalar is nonzero. Divide components directly so that a
// representable quotient does not require a representable reciprocal.
constexpr Vec3 operator/(Vec3 v, double scalar) {
    return {v.x / scalar, v.y / scalar, v.z / scalar};
}

constexpr double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

constexpr Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

constexpr double length_squared(Vec3 v) { return dot(v, v); }

inline double length(Vec3 v) { return std::hypot(v.x, v.y, v.z); }

// Returns nullopt for zero or any nonfinite component. Scaling permits
// normalization even when the original length would overflow or underflow.
inline std::optional<Vec3> normalized(Vec3 v) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        return std::nullopt;
    }
    const double scale = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    if (scale == 0.0) {
        return std::nullopt;
    }
    const Vec3 scaled = v / scale;
    return scaled / std::sqrt(length_squared(scaled));
}

} // namespace physics::math


