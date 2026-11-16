#pragma once

#include "physics/math/vec3.h"

#include <cmath>
#include <stdexcept>
#include <variant>

namespace physics::geometry {

// Geometry is centered at the local origin. Dimensions are private so that
// construction establishes invariants which support queries can trust.
class Sphere {
public:
    explicit Sphere(double radius) : radius_(radius) {
        if (!std::isfinite(radius) || radius <= 0.0) {
            throw std::invalid_argument("Sphere radius must be positive and finite");
        }
    }
    constexpr double radius() const { return radius_; }

private:
    double radius_;
};

// Axis-aligned locally; dimensions are HALF extents, not full side lengths.
class Box {
public:
    explicit Box(math::Vec3 half_extents) : half_extents_(half_extents) {
        if (!std::isfinite(half_extents.x) || half_extents.x <= 0.0 ||
            !std::isfinite(half_extents.y) || half_extents.y <= 0.0 ||
            !std::isfinite(half_extents.z) || half_extents.z <= 0.0) {
            throw std::invalid_argument("Box half extents must be positive and finite");
        }
    }
    constexpr math::Vec3 half_extents() const { return half_extents_; }

private:
    math::Vec3 half_extents_;
};

// Segment endpoints are (0, -half_length, 0) and (0, +half_length, 0).
// half_length excludes the hemispherical caps; half_length == 0 gives a sphere.
class Capsule {
public:
    Capsule(double radius, double half_length) : radius_(radius), half_length_(half_length) {
        if (!std::isfinite(radius) || radius <= 0.0 ||
            !std::isfinite(half_length) || half_length < 0.0 ||
            !std::isfinite(radius + half_length)) {
            throw std::invalid_argument("Capsule needs positive finite radius, nonnegative finite half length, "
                                        "and finite axial extent");
        }
    }
    constexpr double radius() const { return radius_; }
    constexpr double half_length() const { return half_length_; }

private:
    double radius_;
    double half_length_;
};

// Fixed-size value dispatch; no inheritance or heap allocation.
using ConvexShape = std::variant<Sphere, Box, Capsule>;

} // namespace physics::geometry
