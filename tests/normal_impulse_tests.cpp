#include "physics/response/normal_impulse.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string_view>
#include <utility>

using namespace physics::dynamics;
using namespace physics::geometry;
using namespace physics::math;
using namespace physics::response;

namespace {

int checks = 0;
// Allow rounding in chained rotations, world inertia, and momentum sums.
constexpr double tolerance = 512.0 * std::numeric_limits<double>::epsilon();

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << description << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
T require(std::optional<T> value) {
    check(value.has_value(), "Fixture construction");
    return *value;
}

bool near(double a, double b, double scale = 1.0) {
    return std::abs(a - b) <= tolerance * scale;
}

bool near(Vec3 a, Vec3 b, double scale = 1.0) {
    return length(a - b) <= tolerance * scale;
}

bool same(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool same(Vec3 a, Vec3 b) { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z); }

bool same_nonvelocity(const RigidBody& a, const RigidBody& b) {
    return same(a.position, b.position) && same(a.orientation.w, b.orientation.w) &&
           same(a.orientation.x, b.orientation.x) && same(a.orientation.y, b.orientation.y) &&
           same(a.orientation.z, b.orientation.z) && same(a.mass_properties.mass(), b.mass_properties.mass()) &&
           same(a.mass_properties.local_inertia_diagonal(), b.mass_properties.local_inertia_diagonal()) &&
           same(a.accumulated_force, b.accumulated_force) && same(a.accumulated_torque, b.accumulated_torque);
}

bool same_state(const RigidBody& a, const RigidBody& b) {
    return same_nonvelocity(a, b) && same(a.linear_velocity, b.linear_velocity) &&
           same(a.angular_velocity, b.angular_velocity);
}

RigidBody body(MassProperties mass, Vec3 position = {}) {
    return {.position = position, .mass_properties = mass, .accumulated_force = {1, 2, 3},
            .accumulated_torque = {-2, 3, 4}};
}

ContactGeometry geometry(const ConvexShape& shape_a, const ConvexShape& shape_b,
                         const RigidBody& a, const RigidBody& b, double distance = 0.0) {
    const Transform world_a{a.position, a.orientation}, world_b{b.position, b.orientation};
    const auto result = generate_contact(shape_a, shape_b, relative_transform(world_a, world_b), distance);
    check(result.status == ContactStatus::Generated, "Contact fixture must generate geometry");
    return require(result.contact);
}

Vec3 point_velocity(const RigidBody& body, Vec3 local) {
    return body.mass_properties.is_static() ? Vec3{} :
        body.linear_velocity + cross(body.angular_velocity, rotate(body.orientation, local));
}

double normal_speed(const RigidBody& a, const RigidBody& b, const ContactGeometry& contact) {
    const Vec3 normal = rotate(a.orientation, contact.normal_a);
    return dot(point_velocity(b, contact.point.local_point_b) - point_velocity(a, contact.point.local_point_a), normal);
}

double energy(const RigidBody& body) {
    if (body.mass_properties.is_static()) {
        return 0.0;
    }
    return 0.5 * (body.mass_properties.mass() * length_squared(body.linear_velocity) +
                  dot(body.angular_velocity, world_inertia(body) * body.angular_velocity));
}

Vec3 momentum(const RigidBody& body) { return body.mass_properties.mass() * body.linear_velocity; }
Vec3 angular_momentum(const RigidBody& body) {
    return cross(body.position, momentum(body)) + world_inertia(body) * body.angular_velocity;
}

void unchanged(RigidBody& a, RigidBody& b, const ContactGeometry& contact, NormalImpulseStatus expected) {
    const auto before_a = a, before_b = b;
    const auto result = apply_normal_contact_impulse(a, b, contact);
    check(result.status == expected && result.impulse == 0.0, "Expected no applied impulse");
    check(same_state(a, before_a) && same_state(b, before_b), "Both bodies unchanged");
}

double applied(RigidBody& a, RigidBody& b, const ContactGeometry& contact) {
    const auto before_a = a, before_b = b;
    const double speed = normal_speed(a, b, contact);
    check(speed < 0.0, "Fixture is approaching");
    const auto result = apply_normal_contact_impulse(a, b, contact);
    check(result.status == NormalImpulseStatus::Applied && result.impulse > 0.0 &&
          std::isfinite(result.impulse), "Finite positive impulse applied");
    check(same_nonvelocity(a, before_a) && same_nonvelocity(b, before_b), "Only velocity fields may change");
    check(near(normal_speed(a, b, contact), 0.0, std::max(1.0, std::abs(speed))), "Closing speed removed");
    const double before_energy = energy(before_a) + energy(before_b);
    const double after_energy = energy(a) + energy(b);
    check(after_energy <= before_energy + tolerance * before_energy &&
          near(after_energy - before_energy, 0.5 * speed * result.impulse, before_energy),
          "Kinetic energy lost equals inelastic normal work");
    if (a.mass_properties.is_static()) {
        check(same_state(a, before_a), "Static A unchanged");
    } else if (b.mass_properties.is_static()) {
        check(same_state(b, before_b), "Static B unchanged");
    } else {
        check(near(momentum(a) + momentum(b), momentum(before_a) + momentum(before_b),
                   1.0 + length(momentum(before_a)) + length(momentum(before_b))), "Linear momentum conserved");
        check(near(angular_momentum(a) + angular_momentum(b), angular_momentum(before_a) + angular_momentum(before_b),
                   1.0 + length(angular_momentum(before_a)) + length(angular_momentum(before_b))),
              "Angular momentum conserved for collinear analytical anchors");
    }
    return result.impulse;
}

void analytical_cases() {
    const Sphere unit{1}, small{0.65};
    const Box box{{0.5, 0.5, 0.5}};
    const auto unit_mass = require(MassProperties::sphere(1, 1));
    const auto small_mass = require(MassProperties::sphere(1, 0.65));
    auto a = body(unit_mass), b = body(unit_mass, {1.5, 0, 0});
    b.linear_velocity = {-3, 0, 0};
    const auto head_on = geometry(unit, unit, a, b);
    check(near(applied(a, b, head_on), 1.5) && near(a.linear_velocity, {-1.5, 0, 0}) &&
          near(b.linear_velocity, {-1.5, 0, 0}) && near(a.angular_velocity, {}) &&
          near(b.angular_velocity, {}), "Equal-mass inelastic head-on result");
    unchanged(a, b, head_on, NormalImpulseStatus::NoImpulse);

    a = body({});
    b = body(small_mass, {1, 0.1, 0.1});
    a.linear_velocity = {-50, 60, 70};
    a.angular_velocity = {70, -80, 90};
    b.linear_velocity = {-2, 3, -1};
    const auto fixed_box = geometry(box, small, a, b);
    auto reverse_a = b, reverse_b = a;
    const auto reverse_contact = geometry(small, box, reverse_a, reverse_b);
    check(near(applied(a, b, fixed_box), 2.0) && near(b.linear_velocity, {0, 3, -1}) &&
          near(b.angular_velocity, {}), "Static box stops radial speed and preserves tangential speed");
    check(near(applied(reverse_a, reverse_b, reverse_contact), 2.0) &&
          near(reverse_a.linear_velocity, b.linear_velocity), "Dynamic A against static B");
    b.mass_properties = {};
    unchanged(a, b, fixed_box, NormalImpulseStatus::NoImpulse);

    a = body(require(MassProperties::box(1.5, {1, 1, 1})), {2, -3, 1});
    b = body(small_mass, {3, -2.8, 1});
    b.linear_velocity = {-2, 0, 0};
    const auto off_center = geometry(box, small, a, b);
    constexpr double expected = 2.0 / (2.0 / 3.0 + 1.0 + 0.16);
    check(near(applied(a, b, off_center), expected) && near(a.linear_velocity, {-expected / 1.5, 0, 0}) &&
          near(b.linear_velocity, {-2 + expected, 0, 0}) && near(a.angular_velocity, {0, 0, 0.8 * expected}) &&
          near(b.angular_velocity, {}), "Off-center rotational effective mass and response signs");
}

void gating_and_rotation() {
    const Sphere sphere{1};
    auto a = body(require(MassProperties::sphere(1, 1))), b = a;
    b.position.x = 2.25;
    b.linear_velocity.x = -1.0;
    unchanged(a, b, geometry(sphere, sphere, a, b, 0.25), NormalImpulseStatus::NoImpulse);
    b.position.x = std::nextafter(2.0, 3.0);
    auto tiny_gap = geometry(sphere, sphere, a, b, 1.0);
    tiny_gap.point.separation = 0.0;
    unchanged(a, b, tiny_gap, NormalImpulseStatus::NoImpulse);
    for (double distance : {1.75, 2.0}) {
        b.position.x = distance;
        b.linear_velocity.x = 1.0;
        const auto contact = geometry(sphere, sphere, a, b);
        unchanged(a, b, contact, NormalImpulseStatus::NoImpulse);
        b.linear_velocity = {0, 2, 0};
        unchanged(a, b, contact, NormalImpulseStatus::NoImpulse);
    }

    const Box box{{0.5, 0.5, 0.5}};
    const Sphere small{0.65};
    a = body(require(MassProperties::box(1.5, {1, 1, 1})));
    b = body(require(MassProperties::sphere(1, 0.65)), {1, 0.2, 0});
    const auto contact = geometry(box, small, a, b);
    b.linear_velocity = {-1, 0, 0};
    a.angular_velocity = {0, 0, 10};
    unchanged(a, b, contact, NormalImpulseStatus::NoImpulse);
    b.linear_velocity = {};
    a.angular_velocity = {0, 0, -10};
    check(near(applied(a, b, contact), 2.0 / (2.0 / 3.0 + 1.0 + 0.16)), "Angular motion alone drives impulse");
}

void frame_and_order() {
    const Box box{{0.5, 0.75, 1}};
    const Sphere sphere{0.65};
    auto a = body(require(MassProperties::box(1.5, {1, 1.5, 2})), {2, 1, -2});
    auto b = body(require(MassProperties::sphere(0.8, 0.65)), {3, 1.25, -1.8});
    a.linear_velocity = {0.5, -3, 1};
    a.angular_velocity = {0.2, 0.6, -0.3};
    b.orientation = require(from_axis_angle({1, 2, -3}, 0.45));
    b.linear_velocity = {-2, 0.3, 0.6};
    b.angular_velocity = {0.4, -0.6, 0.9};

    const Transform change{{3, -5, 7}, require(from_axis_angle({2, 3, 4}, 1.1))};
    const auto moved = [&](RigidBody value) {
        value.position = transform_point(change, value.position);
        value.orientation = change.rotation * value.orientation;
        value.linear_velocity = transform_direction(change, value.linear_velocity);
        value.angular_velocity = transform_direction(change, value.angular_velocity);
        return value;
    };
    auto rotated_a = moved(a), rotated_b = moved(b);
    auto swapped_a = rotated_b, swapped_b = rotated_a;
    const auto original_contact = geometry(box, sphere, a, b);
    const auto rotated_contact = geometry(box, sphere, rotated_a, rotated_b);
    const auto swapped_contact = geometry(sphere, box, swapped_a, swapped_b);
    const double base_energy = energy(a) + energy(b);
    const double rotated_energy = energy(rotated_a) + energy(rotated_b);
    const double impulse = applied(a, b, original_contact);
    check(near(applied(rotated_a, rotated_b, rotated_contact), impulse) &&
          near(applied(swapped_a, swapped_b, swapped_contact), impulse), "Frame and order preserve magnitude");
    check(near(rotate(rotated_a.orientation, rotated_contact.normal_a),
               -rotate(swapped_a.orientation, swapped_contact.normal_a)), "Swapping flips the world normal");
    check(near(rotated_a.linear_velocity, moved(a).linear_velocity) && near(rotated_b.linear_velocity, moved(b).linear_velocity) &&
          near(rotated_a.angular_velocity, moved(a).angular_velocity) && near(rotated_b.angular_velocity, moved(b).angular_velocity),
          "Common rigid transform rotates velocity results");
    check(near(swapped_b.linear_velocity, rotated_a.linear_velocity) && near(swapped_a.linear_velocity, rotated_b.linear_velocity) &&
          near(swapped_b.angular_velocity, rotated_a.angular_velocity) && near(swapped_a.angular_velocity, rotated_b.angular_velocity),
          "Swapped order gives corresponding final velocities");
    check(near(energy(rotated_a) + energy(rotated_b) - rotated_energy, energy(a) + energy(b) - base_energy),
          "Kinetic energy change is frame invariant");
}

void translated_sphere_contacts() {
    const Sphere sphere{1.0};
    const auto mass = require(MassProperties::sphere(1.0, 1.0));
    const Vec3 displacement{1.5, 0.2, 0.1};
    const auto check_fresh = [&](Vec3 origin, Quat rotation_a, Quat rotation_b) {
        auto a = body(mass, origin);
        auto b = body(mass, origin + rotate(rotation_a, displacement));
        a.orientation = rotation_a;
        b.orientation = rotation_b;
        // Use the actual stored world displacement, including its input rounding.
        const Vec3 center_difference = b.position - a.position;
        const Vec3 normal = require(normalized(center_difference));
        b.linear_velocity = -3.0 * normal;
        const auto contact = geometry(sphere, sphere, a, b);
        check(near(contact.point.separation, length(center_difference) - 2.0), "Fresh analytical separation");
        check(near(rotate(a.orientation, contact.point.local_point_a), normal) &&
              near(rotate(b.orientation, contact.point.local_point_b), -normal), "Both sphere surface anchors");
        check(near(applied(a, b, contact), 1.5) &&
              near(a.linear_velocity, -1.5 * normal) && near(b.linear_velocity, -1.5 * normal) &&
              near(a.angular_velocity, {}) && near(b.angular_velocity, {}), "Fresh contact gives head-on response");
    };
    const Quat rotation_a = require(from_axis_angle({2, -3, 5}, 0.702));
    const Quat rotation_b = require(from_axis_angle({-1, 7, 3}, 0.61));
    for (double offset : {0.0, 20.0, 100.0, 1000.0, 1e6, 1e9}) {
        check_fresh({offset, -7.0 * offset / 10.0, 11.0 * offset / 10.0}, rotation_a, rotation_b);
    }

    std::mt19937 random{0x4918u};
    std::uniform_real_distribution<double> sample{-1.0, 1.0};
    std::uniform_real_distribution<double> exponent{0.0, 9.0};
    for (int index = 0; index < 24; ++index) {
        const double scale = std::pow(10.0, exponent(random));
        const Vec3 origin = scale * Vec3{sample(random), sample(random), sample(random)};
        check_fresh(origin, require(from_axis_angle({1, sample(random), 2}, sample(random))),
                    require(from_axis_angle({sample(random), -2, 1}, sample(random))));
    }

    for (Vec3 origin : {Vec3{}, Vec3{1e9, -0.7e9, 1.1e9}}) {
        auto a = body(mass, origin), b = body(mass, origin + rotate(rotation_a, displacement));
        a.orientation = rotation_a;
        b.orientation = rotation_b;
        const auto contact = geometry(sphere, sphere, a, b);
        const Vec3 normal = rotate(a.orientation, contact.normal_a);
        b.linear_velocity = -3.0 * normal;
        b.position = b.position + 0.0625 * normal;
        check(length(b.position - a.position) < 2.0, "Stale fixture is still overlapping");
        unchanged(a, b, contact, NormalImpulseStatus::InvalidInput);
    }
}

void randomized() {
    std::mt19937 random{0x21b48u};
    std::uniform_real_distribution<double> sample{-0.5, 0.5};
    const auto vector = [&] { return Vec3{sample(random), sample(random), sample(random)}; };
    const auto orientation = [&] { return require(from_axis_angle({1, sample(random), 2}, 2 * sample(random))); };
    for (int index = 0; index < 120; ++index) {
        const double radius = 0.8 + sample(random);
        const double other_radius = 0.8 + sample(random);
        const Vec3 half{0.8 + sample(random), 0.8 + sample(random), 0.8 + sample(random)};
        const bool use_box = index % 3 != 0;
        ConvexShape shape_a = use_box ? ConvexShape{Box{half}} : ConvexShape{Sphere{other_radius}};
        ConvexShape shape_b = Sphere{radius};
        const double mass_a = 1 + sample(random), mass_b = 1 + sample(random);
        const auto properties_a = use_box ? require(MassProperties::box(mass_a, 2.0 * half)) :
                                            require(MassProperties::sphere(mass_a, other_radius));
        auto a = body(properties_a, vector());
        auto b = body(require(MassProperties::sphere(mass_b, radius)));
        a.orientation = orientation();
        b.orientation = orientation();
        const Vec3 offset = use_box ? Vec3{half.x + 0.5 * radius, 0.3 * half.y, -0.4 * half.z} :
                                      Vec3{0.7 * (other_radius + radius), 0, 0};
        b.position = a.position + rotate(a.orientation, offset);
        if (index % 5 == 0) {
            a.mass_properties = {};
        } else if (index % 5 == 1) {
            b.mass_properties = {};
        }
        if (index % 3 == 2) {
            std::swap(a, b);
            std::swap(shape_a, shape_b);
        }
        a.linear_velocity = vector();
        b.linear_velocity = vector();
        a.angular_velocity = vector();
        b.angular_velocity = vector();
        const auto contact = geometry(shape_a, shape_b, a, b);
        const Vec3 normal = rotate(a.orientation, contact.normal_a);
        const double correction = normal_speed(a, b, contact) + 0.5 + std::abs(sample(random));
        if (!b.mass_properties.is_static()) {
            b.linear_velocity = b.linear_velocity - correction * normal;
        } else {
            a.linear_velocity = a.linear_velocity + correction * normal;
        }
        applied(a, b, contact);
    }
}

void failures() {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto invalid = NormalImpulseStatus::InvalidInput;
    constexpr auto numerical = NormalImpulseStatus::NumericalFailure;
    const auto mass = require(MassProperties::sphere(1, 1));
    auto a = body(mass), b = body(mass, {1.5, 0, 0});
    b.linear_velocity.x = -1.0;
    const auto contact = geometry(Sphere{1}, Sphere{1}, a, b);
    for (const Vec3 bad : {Vec3{nan, 0, 0}, Vec3{inf, 0, 0}, Vec3{}, Vec3{2, 0, 0}}) {
        auto corrupt = contact;
        corrupt.normal_a = bad;
        unchanged(a, b, corrupt, invalid);
    }
    auto corrupt = contact;
    corrupt.point.local_point_a.y = nan;
    unchanged(a, b, corrupt, invalid);
    corrupt = contact;
    corrupt.point.local_point_b.z = inf;
    unchanged(a, b, corrupt, invalid);
    corrupt = contact;
    corrupt.point.separation = nan;
    unchanged(a, b, corrupt, invalid);
    a.position.y = b.position.y = 1e150;
    b.position.x += 0.125;
    unchanged(a, b, contact, invalid);
    b.position.x -= 0.125;
    b.linear_velocity.z = nan;
    unchanged(a, b, contact, invalid);
    b.linear_velocity.z = 0;
    b.angular_velocity.y = inf;
    unchanged(a, b, contact, invalid);
    b.angular_velocity.y = 0;
    a.position.y = inf;
    unchanged(a, b, contact, invalid);
    a.position.y = b.position.y;
    a.orientation.w = nan;
    unchanged(a, b, contact, invalid);
    a.orientation.w = 0.5;
    unchanged(a, b, contact, invalid);
    a.orientation.w = 1;
    unchanged(a, a, contact, invalid);

    constexpr ContactGeometry centered{{1, 0, 0}, {}};
    a = body(require(MassProperties::sphere(1e-308, 4)));
    b = a;
    b.linear_velocity.x = -1;
    unchanged(a, b, centered, numerical);
    a = body({});
    b = body(require(MassProperties::sphere(1e308, 1)));
    b.linear_velocity.x = -4;
    unchanged(a, b, centered, numerical);
    b.mass_properties = require(MassProperties::sphere(0.25, 1));
    b.linear_velocity.x = -std::numeric_limits<double>::denorm_min();
    unchanged(a, b, centered, numerical);
    b.mass_properties = require(MassProperties::sphere(1.0 / 3.0, 1));
    b.linear_velocity.x = -2.0 * std::numeric_limits<double>::denorm_min();
    unchanged(a, b, centered, numerical);

    // Finite denominator and impulse, but B's tiny inertia makes its angular
    // update unrepresentable; A would have a finite, nonzero update.
    a = body(mass, {0, 1e-150, 0});
    b = body(require(MassProperties::box(1.0, {2e-150, 2e-150, 2e-150})));
    b.linear_velocity.x = -1e160;
    constexpr ContactGeometry overflow{{1, 0, 0}, {{}, {0, 1e-150, 0}, 0}};
    unchanged(a, b, overflow, numerical);
}

} // namespace

int main() {
    analytical_cases();
    gating_and_rotation();
    frame_and_order();
    translated_sphere_contacts();
    randomized();
    failures();
    std::cout << checks << " normal impulse checks passed\n";
}
