#pragma once

#include "physics/dynamics/mass_properties.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <cmath>
#include <optional>

namespace physics::dynamics {

// Position is the center of mass. Orientation is unit, active, local-to-world.
// Velocities, force, and torque are world-space. State and loads must be finite;
// callers normalize orientations they assign. Default construction is static.
struct RigidBody {
    math::Vec3 position{};
    math::Quat orientation{};
    math::Vec3 linear_velocity{};
    math::Vec3 angular_velocity{};
    MassProperties mass_properties{};
    math::Vec3 accumulated_force{};
    math::Vec3 accumulated_torque{};
};

constexpr void apply_force(RigidBody& body, math::Vec3 force) {
    body.accumulated_force = body.accumulated_force + force;
}

constexpr void apply_torque(RigidBody& body, math::Vec3 torque) {
    body.accumulated_torque = body.accumulated_torque + torque;
}

constexpr void apply_force_at_point(RigidBody& body, math::Vec3 force, math::Vec3 point) {
    apply_force(body, force);
    apply_torque(body, math::cross(point - body.position, force));
}

constexpr void clear_forces(RigidBody& body) {
    body.accumulated_force = {};
    body.accumulated_torque = {};
}

constexpr math::Mat3 world_inertia(const RigidBody& body) {
    const math::Mat3 rotation = math::to_mat3(body.orientation);
    return rotation * math::Mat3::diagonal(body.mass_properties.local_inertia_diagonal()) *
           math::transpose(rotation);
}

constexpr math::Mat3 world_inverse_inertia(const RigidBody& body) {
    const math::Mat3 rotation = math::to_mat3(body.orientation);
    return rotation * math::Mat3::diagonal(body.mass_properties.local_inverse_inertia_diagonal()) *
           math::transpose(rotation);
}

constexpr math::Vec3 linear_acceleration(const RigidBody& body) {
    return body.accumulated_force * body.mass_properties.inverse_mass();
}

constexpr math::Vec3 angular_acceleration(const RigidBody& body) {
    if (body.mass_properties.is_static()) {
        return {};
    }
    const math::Vec3 momentum = world_inertia(body) * body.angular_velocity;
    return world_inverse_inertia(body) *
           (body.accumulated_torque - math::cross(body.angular_velocity, momentum));
}

// First order: evaluate both accelerations at the old state, update velocities,
// then position and orientation using the new velocities. The exponential-map
// increment multiplies on the LEFT because angular velocity is world-space.
// Normalize the resulting quaternion once per step to control roundoff drift.
// This explicit angular update is not energy conserving or fully symplectic.
//
// Returns false for dt <= 0, nonfinite dt, or a nonfinite/degenerate result.
// On failure nothing changes, including loads. On success loads are cleared.
// Static bodies keep their pose and have both velocities set to zero.
[[nodiscard]] inline bool integrate(RigidBody& body, double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) {
        return false;
    }
    if (body.mass_properties.is_static()) {
        body.linear_velocity = {};
        body.angular_velocity = {};
        clear_forces(body);
        return true;
    }

    const math::Vec3 next_linear_velocity = body.linear_velocity + linear_acceleration(body) * dt;
    const math::Vec3 next_angular_velocity = body.angular_velocity + angular_acceleration(body) * dt;
    const math::Vec3 next_position = body.position + next_linear_velocity * dt;
    const auto finite = [](math::Vec3 v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    if (!finite(next_linear_velocity) || !finite(next_angular_velocity) || !finite(next_position)) {
        return false;
    }

    const math::Vec3 rotation_vector = next_angular_velocity * dt;
    const double angle = math::length(rotation_vector);
    if (!std::isfinite(angle)) {
        return false;
    }
    math::Quat increment{};
    if (angle != 0.0) {
        // sin(angle/2)/angle tends to 1/2 as angle tends to zero. There is no
        // axis normalization, arbitrary small-angle cutoff, or zero division.
        const math::Vec3 imaginary = rotation_vector * (std::sin(0.5 * angle) / angle);
        increment = {std::cos(0.5 * angle), imaginary.x, imaginary.y, imaginary.z};
    }
    const auto next_orientation = math::normalized(increment * body.orientation);
    if (!next_orientation) {
        return false;
    }

    body.linear_velocity = next_linear_velocity;
    body.angular_velocity = next_angular_velocity;
    body.position = next_position;
    body.orientation = *next_orientation;
    clear_forces(body);
    return true;
}

} // namespace physics::dynamics
