#include "physics/geometry/contact.h"
#include "box_box_manifold.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <variant>

namespace physics::geometry {
namespace {

using math::Transform;
using math::Vec3;

bool finite(Vec3 point) {
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

double max_component(Vec3 point) {
    return std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)});
}

double contact_length(Vec3 offset) {
    const double scale = max_component(offset);
    // Some hypot implementations lose a subnormal component internally.
    if (scale > 0.0 && scale < std::numeric_limits<double>::min()) {
        return scale * math::length(offset / scale);
    }
    return math::length(offset);
}

Vec3 sphere_anchor(double radius, Vec3 normal, const Transform& b_to_a) {
    return radius * math::rotate(math::conjugate(b_to_a.rotation), -normal);
}

ContactGeometry sphere_sphere(const Sphere& a, const Sphere& b, const Transform& b_to_a) {
    const Vec3 center = b_to_a.translation;
    const Vec3 normal = math::normalized(center).value_or(Vec3{1, 0, 0});
    // Subtract the larger radius first to preserve a small residual near its
    // surface and to avoid an overflowing sum of radii.
    const double separation = contact_length(center) - std::max(a.radius(), b.radius()) -
                              std::min(a.radius(), b.radius());
    return {normal, {a.radius() * normal, sphere_anchor(b.radius(), normal, b_to_a), separation}};
}

ContactGeometry box_sphere(const Box& box, const Sphere& sphere, const Transform& sphere_to_box) {
    const Vec3 center = sphere_to_box.translation;
    const Vec3 half = box.half_extents();
    Vec3 anchor{std::clamp(center.x, -half.x, half.x), std::clamp(center.y, -half.y, half.y),
                std::clamp(center.z, -half.z, half.z)};
    const Vec3 delta = center - anchor;
    Vec3 normal{};
    double center_separation;
    if (const auto outside = math::normalized(delta)) {
        normal = *outside;
        center_separation = contact_length(delta);
    } else {
        // Center on or inside the box: exit through the nearest face (X, Y, Z tie order; +face at zero).
        const Vec3 exit{half.x - std::abs(center.x), half.y - std::abs(center.y),
                        half.z - std::abs(center.z)};
        const double clearance = std::min({exit.x, exit.y, exit.z});
        center_separation = -clearance;
        if (exit.x == clearance) {
            normal.x = center.x < 0.0 ? -1.0 : 1.0;
            anchor.x = normal.x * half.x;
        } else if (exit.y == clearance) {
            normal.y = center.y < 0.0 ? -1.0 : 1.0;
            anchor.y = normal.y * half.y;
        } else {
            normal.z = center.z < 0.0 ? -1.0 : 1.0;
            anchor.z = normal.z * half.z;
        }
    }
    return {normal, {anchor, sphere_anchor(sphere.radius(), normal, sphere_to_box),
                     center_separation - sphere.radius()}};
}

} // namespace

ContactResult generate_contact(const ConvexShape& a, const ConvexShape& b, const Transform& b_to_a,
                               double contact_distance) {
    if (!std::isfinite(contact_distance) || contact_distance < 0.0) {
        return {ContactStatus::InvalidOptions, {}};
    }
    const auto* sphere_a = std::get_if<Sphere>(&a);
    const auto* sphere_b = std::get_if<Sphere>(&b);
    const auto* box_a = std::get_if<Box>(&a);
    const auto* box_b = std::get_if<Box>(&b);
    if (!(sphere_a && sphere_b) && !(box_a && sphere_b) && !(sphere_a && box_b)) {
        return {ContactStatus::UnsupportedPair, {}};
    }
    const auto& rotation = b_to_a.rotation;
    if (!finite(b_to_a.translation) || !std::isfinite(rotation.w) ||
        !finite({rotation.x, rotation.y, rotation.z})) {
        return {};
    }

    ContactGeometry contact;
    if (sphere_a && sphere_b) {
        contact = sphere_sphere(*sphere_a, *sphere_b, b_to_a);
    } else if (box_a) {
        contact = box_sphere(*box_a, *sphere_b, b_to_a);
    } else {
        const Transform a_to_b = math::inverse(b_to_a);
        if (!finite(a_to_b.translation)) {
            return {};
        }
        contact = box_sphere(*box_b, *sphere_a, a_to_b);
        std::swap(contact.point.local_point_a, contact.point.local_point_b);
        contact.normal_a = math::transform_direction(b_to_a, -contact.normal_a);
    }

    const auto& point = contact.point;
    if (!std::isfinite(point.separation)) {
        return {};
    }
    if (point.separation > contact_distance) {
        return {ContactStatus::Separated, {}};
    }

    // Roundoff allowance for unit rotation, radial scaling and reconstruction.
    // It does not enter the physical contact-distance comparison above.
    constexpr double roundoff = 64.0 * std::numeric_limits<double>::epsilon();
    const auto on_sphere = [](Vec3 anchor, const Sphere* sphere) {
        return !sphere || std::abs(math::length(anchor / sphere->radius()) - 1.0) <= roundoff;
    };
    const double reconstructed = math::dot(math::transform_point(b_to_a, point.local_point_b) -
                                           point.local_point_a, contact.normal_a);
    const double scale = std::max({max_component(b_to_a.translation), max_component(point.local_point_a),
                                   max_component(point.local_point_b), std::abs(point.separation)});
    if (!(std::abs(reconstructed - point.separation) <= roundoff * scale) ||
        !on_sphere(point.local_point_a, sphere_a) || !on_sphere(point.local_point_b, sphere_b)) {
        return {};
    }
    return {ContactStatus::Generated, contact};
}

ContactManifoldResult generate_contact_manifold(const ConvexShape& a, const ConvexShape& b,
                                                 const Transform& b_to_a) {
    constexpr double roundoff = 64.0 * std::numeric_limits<double>::epsilon();
    const auto& rotation = b_to_a.rotation;
    if (a.valueless_by_exception() || b.valueless_by_exception() || !finite(b_to_a.translation) ||
        !std::isfinite(rotation.w) || !finite({rotation.x, rotation.y, rotation.z}) ||
        !(std::abs(math::norm_squared(rotation) - 1.0) <= roundoff)) {
        return {ContactManifoldStatus::InvalidInput, {}};
    }
    if (std::holds_alternative<Capsule>(a) || std::holds_alternative<Capsule>(b)) {
        return {ContactManifoldStatus::UnsupportedPair, {}};
    }
    const auto* box_a = std::get_if<Box>(&a);
    const auto* box_b = std::get_if<Box>(&b);
    if (box_a && box_b) {
        return detail::box_box_manifold(*box_a, *box_b, b_to_a);
    }
    const auto result = generate_contact(a, b, b_to_a, 0.0);
    if (result.status == ContactStatus::Separated) {
        return {ContactManifoldStatus::Separated, {}};
    }
    if (result.status != ContactStatus::Generated) {
        return {};
    }
    const auto& [normal, point] = *result.contact;
    const Vec3 residual = math::transform_point(b_to_a, point.local_point_b) - point.local_point_a -
                          point.separation * normal;
    const double scale = std::max({max_component(b_to_a.translation), max_component(point.local_point_a),
                                   max_component(point.local_point_b), std::abs(point.separation)});
    if (!finite(residual) || max_component(residual) > roundoff * scale ||
        !(std::abs(math::length_squared(normal) - 1.0) <= roundoff)) {
        return {};
    }
    return {ContactManifoldStatus::Generated, ContactManifold{normal, {point}, 1}};
}

} // namespace physics::geometry
