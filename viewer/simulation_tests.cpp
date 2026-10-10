#include "simulation.h"

#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <string_view>

namespace {

using physics::math::Vec3;
using physics::math::Quat;
using viewer::fixed_dt;
constexpr Vec3 axis_y{0.0, 1.0, 0.0};
constexpr Vec3 axis_x{1.0, 0.0, 0.0};

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool near(Vec3 actual, Vec3 expected) {
    return length(actual - expected) < 1e-12;
}

void initialization_and_step() {
    auto demo = viewer::make_demo();
    check(fixed_dt == 1.0 / 120.0, "Fixed step must be 120 Hz");
    check(demo.box.body.mass_properties.mass() == 1.5 &&
          near(demo.box.body.mass_properties.local_inertia_diagonal(), {0.25, 0.25, 0.25}), "Unit box inertia");
    constexpr double sphere_inertia = 0.4 * 0.65 * 0.65;
    check(demo.sphere.body.mass_properties.mass() == 1.0 &&
          near(demo.sphere.body.mass_properties.local_inertia_diagonal(),
               {sphere_inertia, sphere_inertia, sphere_inertia}), "Sphere inertia");
    check(demo.capsule.body.mass_properties.is_static(), "Capsule must be static");
    check(near(demo.box.body.position, {-1.8, 0.2, 0}) && near(demo.sphere.body.position, {0.2, 0, 0}) &&
          near(demo.capsule.body.position, {1.8, 0, 0}), "Initial positions");
    for (const auto* object : {&demo.box, &demo.sphere, &demo.capsule}) {
        check(object->body.orientation.w == 1.0 && norm_squared(object->body.orientation) == 1.0 &&
              near(object->previous_pose.translation, object->body.position) &&
              object->previous_pose.rotation.w == 1.0, "Initial snapshots");
    }
    // Even the rotating box's maximum X extent leaves clear space between shapes.
    check(demo.sphere.body.position.x - demo.box.body.position.x > std::sqrt(0.5) + 0.65 &&
          demo.capsule.body.position.x - demo.sphere.body.position.x > 0.65 + 0.48, "Initial separation");

    auto free = demo.sphere;
    free.body.linear_velocity = {1, 2, 3};
    check(viewer::step_body(free, {}), "Force-free step failed");
    check(near(free.body.position, Vec3{0.2, 0, 0} + fixed_dt * Vec3{1, 2, 3}), "Force-free translation");
    demo.sphere.body.linear_velocity = {0.4, 0, 0};
    check(viewer::advance_frame(demo, fixed_dt) == nullptr, "Spring step failed");
    constexpr double expected_velocity = 0.4 + (-3.0 * 0.2 - 0.15 * 0.4) * fixed_dt;
    check(near(demo.sphere.body.linear_velocity, {expected_velocity, 0, 0}) &&
          near(demo.sphere.body.position, {0.2 + expected_velocity * fixed_dt, 0, 0}) &&
          near(demo.sphere.body.accumulated_force, {}), "Spring, damping, position and load clearing");

    // Start tilted to distinguish a world-Y increment from a body-local Y increment.
    auto tilted = demo.box;
    const Quat initial = *from_axis_angle(axis_x, std::numbers::pi / 2);
    tilted.body.orientation = initial;
    for (int step = 0; step < 120; ++step) {
        check(viewer::step_body(tilted, {}), "Angular step failed");
    }
    const double angle = 0.7;
    check(near(rotate(tilted.body.orientation, axis_y), {std::sin(angle), 0, std::cos(angle)}),
          "Box angular velocity must use world axes");

    demo.sphere.body.linear_velocity.x = std::numeric_limits<double>::infinity();
    const auto previous = demo.sphere.previous_pose;
    const char* failure = viewer::advance_frame(demo, fixed_dt);
    check(failure && std::string_view(failure) == "sphere" &&
          near(demo.sphere.previous_pose.translation, previous.translation), "Failure propagation");
}

void interpolation() {
    auto demo = viewer::make_demo();
    auto& object = demo.box;
    object.previous_pose = {};
    object.body.position = {2, 4, 6};
    object.body.orientation = *from_axis_angle(axis_y, std::numbers::pi / 2);
    const auto before = object.body;
    const auto start = viewer::render_pose(object, 0.0);
    const auto middle = viewer::render_pose(object, 0.5);
    const auto end = viewer::render_pose(object, 1.0);
    const double diagonal = std::sqrt(0.5);
    check(near(start.translation, {}) && near(rotate(start.rotation, axis_x), axis_x), "Start pose");
    check(near(end.translation, {2, 4, 6}) && near(rotate(end.rotation, axis_x), {0, 0, -1}), "End pose");
    check(near(transform_point(middle, axis_x), {1 + diagonal, 2, 3 - diagonal}), "Active local-to-world midpoint");
    check(std::abs(norm_squared(middle.rotation) - 1.0) < 1e-14, "SLERP unit norm");
    check(near(object.body.position, before.position) && object.body.orientation.y == before.orientation.y &&
          object.body.orientation.w == before.orientation.w, "Interpolation must not mutate physics");

    object.body.orientation = *from_axis_angle(axis_y, 1.5 * std::numbers::pi);
    check(near(rotate(viewer::render_pose(object, 0.5).rotation, axis_x), {diagonal, 0, diagonal}),
          "SLERP must take the short arc");
    object.body.orientation = {-1, 0, 0, 0};
    check(near(rotate(viewer::render_pose(object, 0.5).rotation, axis_x), axis_x), "Antipodal equivalence");
    object.body.orientation = *from_axis_angle(axis_y, 1e-8);
    const Quat close = viewer::render_pose(object, 0.5).rotation;
    check(std::abs(norm_squared(close) - 1.0) < 1e-14 &&
          near(rotate(close, axis_x), {1, 0, -5e-9}), "Stable small-angle interpolation");
}

void scheduling() {
    auto single = viewer::make_demo();
    auto grouped = single;
    // Binary-exact fractions of one fixed step avoid ambiguity at a step boundary.
    check(viewer::advance_frame(grouped, 0.5 * fixed_dt) == nullptr &&
          grouped.accumulator == 0.5 * fixed_dt &&
          near(grouped.box.body.position, grouped.box.previous_pose.translation), "No-step frame");
    check(viewer::advance_frame(single, fixed_dt) == nullptr, "First step");
    const Vec3 previous = single.box.body.position;
    check(viewer::advance_frame(single, fixed_dt) == nullptr &&
          viewer::advance_frame(grouped, 2.0 * fixed_dt) == nullptr, "Grouped steps");
    check(near(grouped.box.previous_pose.translation, previous) &&
          near(grouped.box.body.position, single.box.body.position) &&
          near(grouped.sphere.body.linear_velocity, single.sphere.body.linear_velocity) &&
          near(rotate(grouped.box.body.orientation, axis_x), rotate(single.box.body.orientation, axis_x)) &&
          std::abs(grouped.accumulator / fixed_dt - 0.5) < 1e-14, "Grouping preserves steps and adjacent poses");

    auto stalled = viewer::make_demo();
    auto bounded = stalled;
    auto capped = stalled;
    for (int step = 0; step < 16; ++step) {
        check(viewer::advance_frame(bounded, fixed_dt) == nullptr, "Budget reference step");
    }
    check(viewer::advance_frame(stalled, 100.0) == nullptr &&
          near(stalled.sphere.body.position, bounded.sphere.body.position) &&
          stalled.accumulator >= 0.0 && stalled.accumulator < fixed_dt, "Stall budget and remainder");
    check(viewer::advance_frame(capped, 0.15) == nullptr &&
          capped.accumulator == stalled.accumulator, "Long frames contribute only the capped time");
    // The window omits suspended frames; an update with no elapsed time must not catch up.
    const auto suspended = stalled;
    check(viewer::advance_frame(stalled, 0.0) == nullptr && stalled.accumulator == suspended.accumulator &&
          near(stalled.sphere.body.position, suspended.sphere.body.position), "Paused time must not advance physics");

    for (int step = 0; step < 2400; ++step) {
        check(viewer::advance_frame(stalled, fixed_dt) == nullptr, "Long-running demo failed");
        check(length(stalled.box.body.position - Vec3{-1.8, 0, 0}) <= 0.201 &&
              length(stalled.sphere.body.position) <= 0.201, "Damped springs must stay bounded");
    }
    const auto capsule = viewer::render_pose(stalled.capsule, 0.3);
    check(near(capsule.translation, {1.8, 0, 0}) && near(rotate(capsule.rotation, axis_y), axis_y) &&
          stalled.capsule.body.orientation.w == 1.0, "Static capsule pose");
}

} // namespace

int main() {
    initialization_and_step();
    interpolation();
    scheduling();
    std::cout << "Viewer dynamics, interpolation, and fixed-step checks passed\n";
}
