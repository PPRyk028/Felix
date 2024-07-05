#include "physics/response/normal_impulse.h"

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace physics::response {
namespace {

using dynamics::RigidBody;
using math::Vec3;

// Allow rounding in unit-vector checks and in the relative anchor calculation.
constexpr double roundoff = 64.0 * std::numeric_limits<double>::epsilon();

bool finite(Vec3 vector) {
    return std::isfinite(vector.x) && std::isfinite(vector.y) && std::isfinite(vector.z);
}

double max_component(Vec3 vector) {
    return std::max({std::abs(vector.x), std::abs(vector.y), std::abs(vector.z)});
}

bool valid_body(const RigidBody& body, bool fixed) {
    return finite(body.position) && std::abs(math::norm_squared(body.orientation) - 1.0) <= roundoff &&
           (fixed || (finite(body.linear_velocity) && finite(body.angular_velocity)));
}

struct Velocity {
    Vec3 linear;
    Vec3 angular;
};

double cross_product_scale(Vec3 angular, Vec3 arm) {
    return std::max({std::abs(angular.y * arm.z), std::abs(angular.z * arm.y),
                     std::abs(angular.z * arm.x), std::abs(angular.x * arm.z),
                     std::abs(angular.x * arm.y), std::abs(angular.y * arm.x)});
}

double point_velocity_scale(Velocity velocity, Vec3 arm, Vec3 rotational, Vec3 combined) {
    return std::max({max_component(velocity.linear), max_component(rotational),
                     cross_product_scale(velocity.angular, arm), max_component(combined)});
}

} // namespace

NormalImpulseResult apply_normal_contact_impulse(RigidBody& a, RigidBody& b,
                                                 const geometry::ContactGeometry& contact) {
    const bool fixed_a = a.mass_properties.is_static(), fixed_b = b.mass_properties.is_static();
    const auto& point = contact.point;
    if (&a == &b || !valid_body(a, fixed_a) || !valid_body(b, fixed_b) ||
        !finite(point.local_point_a) || !finite(point.local_point_b) ||
        !std::isfinite(point.separation) ||
        !(std::abs(math::length_squared(contact.normal_a) - 1.0) <= roundoff)) {
        return {NormalImpulseStatus::InvalidInput, 0.0};
    }

    const Vec3 normal = math::rotate(a.orientation, contact.normal_a);
    const Vec3 arm_a = math::rotate(a.orientation, point.local_point_a);
    const Vec3 arm_b = math::rotate(b.orientation, point.local_point_b);
    const Vec3 center_difference = b.position - a.position;
    const double gap = math::dot(center_difference + (arm_b - arm_a), normal);
    if (!std::isfinite(gap)) {
        return {};
    }
    const double scale = std::max({max_component(center_difference), max_component(arm_a),
                                   max_component(arm_b), std::abs(point.separation)});
    if (std::abs(gap - point.separation) > roundoff * scale) {
        return {NormalImpulseStatus::InvalidInput, 0.0};
    }
    if (gap > 0.0 || (fixed_a && fixed_b)) {
        return {NormalImpulseStatus::NoImpulse, 0.0};
    }

    const Velocity before_a = fixed_a ? Velocity{} : Velocity{a.linear_velocity, a.angular_velocity};
    const Velocity before_b = fixed_b ? Velocity{} : Velocity{b.linear_velocity, b.angular_velocity};
    const Vec3 rotational_velocity_a = math::cross(before_a.angular, arm_a);
    const Vec3 rotational_velocity_b = math::cross(before_b.angular, arm_b);
    const Vec3 contact_velocity_a = before_a.linear + rotational_velocity_a;
    const Vec3 contact_velocity_b = before_b.linear + rotational_velocity_b;
    const double closing = math::dot(contact_velocity_b - contact_velocity_a, normal);
    if (!std::isfinite(closing)) {
        return {};
    }
    if (closing >= 0.0) {
        return {NormalImpulseStatus::NoImpulse, 0.0};
    }

    const double inverse_mass_a = a.mass_properties.inverse_mass();
    const double inverse_mass_b = b.mass_properties.inverse_mass();
    const Vec3 axis_a = fixed_a ? Vec3{} : math::cross(arm_a, normal);
    const Vec3 axis_b = fixed_b ? Vec3{} : math::cross(arm_b, normal);
    const Vec3 angular_a = fixed_a ? Vec3{} : dynamics::world_inverse_inertia(a) * axis_a;
    const Vec3 angular_b = fixed_b ? Vec3{} : dynamics::world_inverse_inertia(b) * axis_b;
    const double rotational_a = math::dot(axis_a, angular_a);
    const double rotational_b = math::dot(axis_b, angular_b);
    const double inverse_effective_mass = inverse_mass_a + inverse_mass_b + rotational_a + rotational_b;
    if (rotational_a < 0.0 || rotational_b < 0.0 ||
        !std::isfinite(inverse_effective_mass) || inverse_effective_mass <= 0.0) {
        return {};
    }
    const double impulse = -closing / inverse_effective_mass;
    if (!std::isfinite(impulse) || impulse <= 0.0) {
        return {};
    }

    const Velocity after_a{before_a.linear - (impulse * inverse_mass_a) * normal,
                           before_a.angular - impulse * angular_a};
    const Velocity after_b{before_b.linear + (impulse * inverse_mass_b) * normal,
                           before_b.angular + impulse * angular_b};
    if (!finite(after_a.linear) || !finite(after_a.angular) || !finite(after_b.linear) || !finite(after_b.angular)) {
        return {};
    }
    const Vec3 next_rotational_velocity_a = math::cross(after_a.angular, arm_a);
    const Vec3 next_rotational_velocity_b = math::cross(after_b.angular, arm_b);
    const Vec3 next_contact_velocity_a = after_a.linear + next_rotational_velocity_a;
    const Vec3 next_contact_velocity_b = after_b.linear + next_rotational_velocity_b;
    const double remaining = math::dot(next_contact_velocity_b - next_contact_velocity_a, normal);
    // Cancellation can hide large addition or cross-product operands in the net velocity.
    const double speed_scale = std::max({point_velocity_scale(before_a, arm_a, rotational_velocity_a, contact_velocity_a),
                                         point_velocity_scale(before_b, arm_b, rotational_velocity_b, contact_velocity_b),
                                         point_velocity_scale(after_a, arm_a, next_rotational_velocity_a, next_contact_velocity_a),
                                         point_velocity_scale(after_b, arm_b, next_rotational_velocity_b, next_contact_velocity_b)});
    if (!std::isfinite(remaining) || !std::isfinite(speed_scale) ||
        std::abs(remaining) > roundoff * speed_scale) {
        return {};
    }
    if (!fixed_a) {
        a.linear_velocity = after_a.linear;
        a.angular_velocity = after_a.angular;
    }
    if (!fixed_b) {
        b.linear_velocity = after_b.linear;
        b.angular_velocity = after_b.angular;
    }
    return {NormalImpulseStatus::Applied, impulse};
}

} // namespace physics::response
