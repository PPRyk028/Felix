#pragma once

#include "physics/math/vec3.h"

#include <cmath>
#include <optional>

namespace physics::dynamics {

// Local origin is the center of mass; local axes are principal inertia axes.
// Stores mass and principal moments only; reciprocals are derived on demand.
// The default value is static: mass() == 0 is a marker, not a physical zero mass.
class MassProperties {
public:
    constexpr MassProperties() = default;

    static std::optional<MassProperties> sphere(double mass, double radius) {
        if (!invertible_positive(mass) || !std::isfinite(radius) || radius <= 0.0) {
            return std::nullopt;
        }
        // I = (2/5) m r^2. Weight the radius before squaring to avoid overflowing
        // r^2 when a small mass still makes the final moment representable.
        const double weighted_radius = std::sqrt(0.4 * mass) * radius;
        const double moment = weighted_radius * weighted_radius;
        return with_inertia(mass, {moment, moment, moment});
    }

    // full_side_lengths contains full lengths, not half extents.
    static std::optional<MassProperties> box(double mass, math::Vec3 full_side_lengths) {
        if (!invertible_positive(mass) ||
            !std::isfinite(full_side_lengths.x) || full_side_lengths.x <= 0.0 ||
            !std::isfinite(full_side_lengths.y) || full_side_lengths.y <= 0.0 ||
            !std::isfinite(full_side_lengths.z) || full_side_lengths.z <= 0.0) {
            return std::nullopt;
        }
        // Ixx = m(b^2 + c^2)/12, cyclically. Apply the mass weight before squaring.
        const math::Vec3 weighted = full_side_lengths * std::sqrt(mass / 12.0);
        const double a2 = weighted.x * weighted.x;
        const double b2 = weighted.y * weighted.y;
        const double c2 = weighted.z * weighted.z;
        return with_inertia(mass, {b2 + c2, a2 + c2, a2 + b2});
    }

    constexpr bool is_static() const { return mass_ == 0.0; }
    constexpr double mass() const { return mass_; }
    constexpr math::Vec3 local_inertia_diagonal() const { return inertia_; }

    constexpr double inverse_mass() const {
        return is_static() ? 0.0 : 1.0 / mass_;
    }

    constexpr math::Vec3 local_inverse_inertia_diagonal() const {
        if (is_static()) {
            return {};
        }
        return {1.0 / inertia_.x, 1.0 / inertia_.y, 1.0 / inertia_.z};
    }

private:
    double mass_ = 0.0;
    math::Vec3 inertia_{};

    constexpr MassProperties(double mass, math::Vec3 inertia)
        : mass_(mass), inertia_(inertia) {}

    // Dynamic values and their reciprocals must be positive and representable.
    static bool invertible_positive(double value) {
        return std::isfinite(value) && value > 0.0 && std::isfinite(1.0 / value);
    }

    // Private construction boundary: mass has already been validated by caller.
    static std::optional<MassProperties> with_inertia(double mass, math::Vec3 inertia) {
        if (!invertible_positive(inertia.x) || !invertible_positive(inertia.y) ||
            !invertible_positive(inertia.z)) {
            return std::nullopt;
        }
        return MassProperties{mass, inertia};
    }
};

} // namespace physics::dynamics
