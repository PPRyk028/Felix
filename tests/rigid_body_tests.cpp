#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <string_view>

using namespace physics::math;
using namespace physics::dynamics;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

// Default fixtures have order-one physical scales. Absolute tolerance has the
// units of the compared quantity; relative tolerance is dimensionless.
bool near(double a, double b, double absolute = 1e-12, double relative = 1e-12) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= absolute + relative * std::max(std::abs(a), std::abs(b));
}

bool near(Vec3 a, Vec3 b, double absolute = 1e-12, double relative = 1e-12) {
    return near(a.x, b.x, absolute, relative) && near(a.y, b.y, absolute, relative) &&
           near(a.z, b.z, absolute, relative);
}

bool near(const Mat3& a, const Mat3& b) {
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            if (!near(a(row, column), b(row, column))) {
                return false;
            }
        }
    }
    return true;
}

template<class T>
T require(std::optional<T> value) {
    if (!value) {
        std::cerr << "FAIL: valid fixture construction rejected\n";
        std::exit(EXIT_FAILURE);
    }
    return *value;
}

Quat rotation(Vec3 axis, double angle) { return require(from_axis_angle(axis, angle)); }

bool same_state(const RigidBody& a, const RigidBody& b) {
    // Exact component comparisons are intentional for the no-mutation contract.
    const auto equal = [](Vec3 u, Vec3 v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
    return equal(a.position, b.position) && equal(a.linear_velocity, b.linear_velocity) &&
           equal(a.angular_velocity, b.angular_velocity) &&
           equal(a.accumulated_force, b.accumulated_force) &&
           equal(a.accumulated_torque, b.accumulated_torque) &&
           a.orientation.w == b.orientation.w && a.orientation.x == b.orientation.x &&
           a.orientation.y == b.orientation.y && a.orientation.z == b.orientation.z &&
           a.mass_properties.mass() == b.mass_properties.mass() &&
           equal(a.mass_properties.local_inertia_diagonal(), b.mass_properties.local_inertia_diagonal());
}

void test_mass_properties() {
    const auto sphere = require(MassProperties::sphere(5.0, 3.0));
    check(!sphere.is_static() && near(sphere.mass(), 5.0), "positive finite sphere mass");
    check(near(sphere.local_inertia_diagonal(), {18.0, 18.0, 18.0}), "solid sphere analytical inertia");
    check(near(sphere.inverse_mass(), 0.2) &&
          near(sphere.local_inverse_inertia_diagonal(), {1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0}),
          "sphere inverse mass and inertia");
    const auto box = require(MassProperties::box(12.0, {2.0, 4.0, 6.0}));
    check(near(box.local_inertia_diagonal(), {52.0, 40.0, 20.0}), "box inertia uses full side lengths");
    check(near(box.inverse_mass(), 1.0 / 12.0) &&
          near(box.local_inverse_inertia_diagonal(), {1.0 / 52.0, 1.0 / 40.0, 1.0 / 20.0}),
          "box inverse mass and inertia");
    const MassProperties fixed{};
    check(fixed.is_static() && fixed.mass() == 0.0 && fixed.inverse_mass() == 0.0 &&
          near(fixed.local_inertia_diagonal(), {}) && near(fixed.local_inverse_inertia_diagonal(), {}),
          "default mass properties use explicit static marker and zero tensors");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double invalid : {0.0, -1.0, nan, inf, -inf}) {
        check(!MassProperties::sphere(invalid, 1.0) && !MassProperties::box(invalid, {1.0, 2.0, 3.0}),
              "invalid mass rejected");
        check(!MassProperties::sphere(1.0, invalid), "invalid radius rejected");
        for (Vec3 sides : {Vec3{invalid, 2.0, 3.0}, Vec3{1.0, invalid, 3.0}, Vec3{1.0, 2.0, invalid}}) {
            check(!MassProperties::box(1.0, sides), "invalid box length rejected in each axis");
        }
    }
    const double huge = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    check(!MassProperties::sphere(tiny, 1.0) && !MassProperties::box(tiny, {1.0, 2.0, 3.0}),
          "unrepresentable inverse mass rejected");
    check(!MassProperties::sphere(1.0, huge) && !MassProperties::box(1.0, {huge, 2.0, 3.0}),
          "overflowing moments rejected");
    check(!MassProperties::sphere(1.0, tiny) && !MassProperties::box(1.0, {tiny, tiny, tiny}),
          "underflowing moments rejected");
    check(!MassProperties::sphere(1.0, 1e-160) && !MassProperties::box(1.0, {1e-160, 1e-160, 1e-160}),
          "unrepresentable inverse moments rejected");
    const auto large_sphere = require(MassProperties::sphere(1e-200, 1e200));
    check(near(large_sphere.local_inertia_diagonal().x, 4e199, 0.0),
          "weighted radius avoids intermediate squared-radius overflow");
    const auto large_box = require(MassProperties::box(1e-200, {1e200, 2e200, 3e200}));
    check(near(large_box.local_inertia_diagonal(), {13e200 / 12.0, 10e200 / 12.0, 5e200 / 12.0}, 0.0),
          "weighted sides avoid intermediate squared-length overflow");
    const auto small_sphere = require(MassProperties::sphere(1e200, 1e-200));
    check(near(small_sphere.local_inertia_diagonal().x, 4e-201, 0.0),
          "weighted radius avoids intermediate squared-radius underflow");
    const auto small_box = require(MassProperties::box(1e200, {1e-200, 2e-200, 3e-200}));
    check(near(small_box.local_inertia_diagonal(), {13e-200 / 12.0, 10e-200 / 12.0, 5e-200 / 12.0}, 0.0),
          "weighted sides avoid intermediate squared-length underflow");
}

void test_forces_and_translation() {
    RigidBody body;
    body.mass_properties = require(MassProperties::sphere(2.0, 1.0));
    body.position = {1.0, 2.0, 3.0};
    body.linear_velocity = {2.0, -1.0, 4.0};
    const Quat initial_orientation = rotation({1.0, 2.0, -1.0}, 0.7);
    body.orientation = initial_orientation;
    check(integrate(body, 0.5), "force-free translation integrates");
    check(near(body.position, {2.0, 1.5, 5.0}) && near(body.linear_velocity, {2.0, -1.0, 4.0}),
          "constant velocity without force");
    check(near(to_mat3(body.orientation), to_mat3(initial_orientation)), "zero angular velocity preserves orientation");

    body.position = {};
    body.linear_velocity = {};
    apply_force(body, {2.0, 1.0, -1.0});
    apply_force(body, {2.0, -1.0, 1.0});
    check(near(body.accumulated_force, {4.0, 0.0, 0.0}) &&
          near(linear_acceleration(body), {2.0, 0.0, 0.0}), "force accumulation and F/m");
    check(integrate(body, 0.25), "forced translation integrates");
    check(near(body.linear_velocity, {0.5, 0.0, 0.0}) && near(body.position, {0.125, 0.0, 0.0}),
          "semi-implicit Euler uses updated velocity");
    check(near(body.accumulated_force, {}) && near(body.accumulated_torque, {}), "successful step consumes loads");
    check(integrate(body, 0.25) && near(body.linear_velocity, {0.5, 0.0, 0.0}),
          "force does not persist into next step");

    body.position = {};
    body.linear_velocity = {};
    for (int step = 0; step < 10; ++step) {
        apply_force(body, {0.0, -4.0, 0.0});
        check(integrate(body, 0.1), "reapplied constant force integrates");
    }
    check(near(body.linear_velocity, {0.0, -2.0, 0.0}) && near(body.position, {0.0, -1.1, 0.0}),
          "constant-force discrete trajectory");
    body.position = {4.0, -3.0, 2.0};
    apply_force_at_point(body, {0.0, 3.0, 0.0}, {6.0, -3.0, 2.0});
    check(near(body.accumulated_force, {0.0, 3.0, 0.0}) &&
          near(body.accumulated_torque, {0.0, 0.0, 6.0}), "off-center force uses world COM lever arm");
    apply_force_at_point(body, {1.0, 0.0, 0.0}, body.position);
    apply_torque(body, {1.0, -2.0, 3.0});
    check(near(body.accumulated_force, {1.0, 3.0, 0.0}) &&
          near(body.accumulated_torque, {1.0, -2.0, 9.0}), "COM force adds no torque, explicit torque accumulates");
    clear_forces(body);
    check(near(body.accumulated_force, {}) && near(body.accumulated_torque, {}), "explicit load clearing");

    RigidBody fixed;
    fixed.position = {3.0, -4.0, 5.0};
    fixed.orientation = initial_orientation;
    fixed.linear_velocity = {1.0, 2.0, 3.0};
    fixed.angular_velocity = {-1.0, 3.0, 2.0};
    apply_force_at_point(fixed, {100.0, -200.0, 300.0}, {});
    check(near(linear_acceleration(fixed), {}) && near(angular_acceleration(fixed), {}), "static accelerations are zero");
    check(near(world_inertia(fixed), Mat3::zero()) && near(world_inverse_inertia(fixed), Mat3::zero()),
          "static world tensors are zero");
    for (int step = 0; step < 3; ++step) {
        check(integrate(fixed, 0.1), "static step succeeds");
    }
    check(near(fixed.position, {3.0, -4.0, 5.0}) && near(to_mat3(fixed.orientation), to_mat3(initial_orientation)) &&
          near(fixed.linear_velocity, {}) && near(fixed.angular_velocity, {}), "static body remains stationary despite assigned velocities");
    check(near(fixed.accumulated_force, {}) && near(fixed.accumulated_torque, {}), "static step clears loads");
}

void test_inertia_and_rotation() {
    const double pi = std::numbers::pi_v<double>;
    RigidBody body;
    body.mass_properties = require(MassProperties::box(12.0, {2.0, 4.0, 6.0}));
    body.orientation = rotation({0.0, 0.0, 1.0}, pi / 2.0);
    check(near(world_inertia(body), Mat3::diagonal({40.0, 52.0, 20.0})), "quarter turn swaps world principal moments");
    check(near(world_inverse_inertia(body), Mat3::diagonal({1.0 / 40.0, 1.0 / 52.0, 1.0 / 20.0})),
          "inverse inertia follows same rotation");
    body.orientation = rotation({1.0, 2.0, -1.0}, 0.83);
    const Vec3 local_vector{2.0, -3.0, 4.0};
    const Vec3 world_vector = rotate(body.orientation, local_vector);
    const Vec3 local_momentum = Mat3::diagonal(body.mass_properties.local_inertia_diagonal()) * local_vector;
    check(near(world_inertia(body) * world_vector, rotate(body.orientation, local_momentum)),
          "nontrivial inertia is consistent with local-to-world rotation");
    check(near(world_inertia(body) * world_inverse_inertia(body), Mat3::identity()), "world inverse tensor is true inverse");
    check(near(transpose(world_inertia(body)), world_inertia(body)), "world inertia symmetry");

    const Quat initial_orientation = body.orientation;
    const Vec3 world_axis = rotate(initial_orientation, {0.0, 1.0, 0.0});
    body.angular_velocity = world_axis * 2.0;
    check(near(angular_acceleration(body), {}), "torque-free principal-axis spin has zero acceleration");
    for (int step = 0; step < 100; ++step) {
        check(integrate(body, 0.01), "principal-axis rotation step");
    }
    const Quat expected = initial_orientation * rotation({0.0, 1.0, 0.0}, 2.0);
    check(near(to_mat3(body.orientation), to_mat3(expected)) && near(body.angular_velocity, world_axis * 2.0),
          "principal-axis spin at nonidentity orientation has known angle and world velocity");
    check(near(norm(body.orientation), 1.0), "orientation remains unit after repeated steps");

    RigidBody sphere;
    sphere.mass_properties = require(MassProperties::sphere(5.0, 1.0)); // I = 2.
    sphere.orientation = rotation({1.0, -1.0, 2.0}, 0.6);
    const Quat sphere_start = sphere.orientation;
    sphere.angular_velocity = {0.0, 2.0, 0.0};
    check(integrate(sphere, pi / 4.0), "known world quarter turn integrates");
    const Quat world_expected = rotation({0.0, 1.0, 0.0}, pi / 2.0) * sphere_start;
    check(near(to_mat3(sphere.orientation), to_mat3(world_expected)), "world angular increment LEFT-multiplies nonidentity orientation");
    sphere.angular_velocity = {};
    apply_torque(sphere, {0.0, 0.0, 4.0});
    check(near(angular_acceleration(sphere), {0.0, 0.0, 2.0}), "angular acceleration from torque on sphere");
    const Quat before_torque = sphere.orientation;
    check(integrate(sphere, 0.5), "torque step integrates");
    check(near(sphere.angular_velocity, {0.0, 0.0, 1.0}) &&
          near(to_mat3(sphere.orientation), to_mat3(rotation({0.0, 0.0, 1.0}, 0.5) * before_torque)),
          "orientation uses updated angular velocity");

    RigidBody tiny_spin;
    tiny_spin.mass_properties = sphere.mass_properties;
    tiny_spin.angular_velocity = {1e-150, 0.0, 0.0};
    check(integrate(tiny_spin, 1.0) && near(tiny_spin.orientation.x, 5e-151, 0.0),
          "small-angle increment avoids arbitrary cutoff");
}

void test_gyroscopic_acceleration() {
    RigidBody body;
    body.mass_properties = require(MassProperties::box(12.0, {2.0, 4.0, 6.0}));
    body.angular_velocity = {1.0, 2.0, 3.0};
    const Vec3 expected{120.0 / 52.0, -96.0 / 40.0, 24.0 / 20.0};
    check(near(angular_acceleration(body), expected), "Euler principal-axis equations include nonzero gyroscopic acceleration");
    const Quat orientation = rotation({1.0, -2.0, 3.0}, 0.72);
    body.orientation = orientation;
    body.angular_velocity = rotate(orientation, {1.0, 2.0, 3.0});
    check(near(angular_acceleration(body), rotate(orientation, expected)), "gyroscopic acceleration is rotation covariant");
    const Vec3 local_torque{2.0, -3.0, 4.0};
    apply_torque(body, rotate(orientation, local_torque));
    const Vec3 torque_response{2.0 / 52.0, -3.0 / 40.0, 4.0 / 20.0};
    check(near(angular_acceleration(body), rotate(orientation, expected + torque_response)), "torque and gyroscopic contributions combine");
    const Vec3 old_angular_velocity = body.angular_velocity;
    const Vec3 old_acceleration = angular_acceleration(body);
    const Quat old_orientation = body.orientation;
    check(integrate(body, 0.01), "asymmetric forced rotation integrates");
    check(near(body.angular_velocity, old_angular_velocity + old_acceleration * 0.01),
          "angular acceleration evaluated at current state");
    const double angle = length(body.angular_velocity) * 0.01;
    check(near(to_mat3(body.orientation), to_mat3(rotation(body.angular_velocity, angle) * old_orientation)),
          "asymmetric orientation uses updated world angular velocity");
}

struct ConservationError {
    double momentum = 0.0;
    double energy = 0.0;
};

ConservationError simulate_free_body(int steps) {
    RigidBody body;
    body.mass_properties = require(MassProperties::box(2.0, {2.0, 3.0, 4.0}));
    body.orientation = rotation({1.0, -2.0, 3.0}, 0.8);
    body.angular_velocity = rotate(body.orientation, {0.7, 1.1, 0.9});
    const Vec3 initial_momentum = world_inertia(body) * body.angular_velocity;
    const double initial_energy = 0.5 * dot(body.angular_velocity, initial_momentum);
    ConservationError error;
    // Fixed one-second interval; compare maximum relative drift over the whole
    // trajectory, not just an accidentally favorable endpoint.
    const double dt = 1.0 / steps;
    for (int step = 0; step < steps; ++step) {
        if (!integrate(body, dt)) {
            check(false, "torque-free simulation step");
            return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        }
        const Vec3 momentum = world_inertia(body) * body.angular_velocity;
        const double energy = 0.5 * dot(body.angular_velocity, momentum);
        error.momentum = std::max(error.momentum, length(momentum - initial_momentum) / length(initial_momentum));
        error.energy = std::max(error.energy, std::abs(energy - initial_energy) / initial_energy);
        if (!near(norm(body.orientation), 1.0)) {
            check(false, "quaternion norm during asymmetric free rotation");
        }
    }
    return error;
}

void test_conservation_and_refinement() {
    const ConservationError coarse = simulate_free_body(200);
    const ConservationError medium = simulate_free_body(400);
    const ConservationError fine = simulate_free_body(800);
    std::cout << "Torque-free max relative momentum drift: " << coarse.momentum << ", "
              << medium.momentum << ", " << fine.momentum << '\n';
    std::cout << "Torque-free max relative energy drift: " << coarse.energy << ", "
              << medium.energy << ", " << fine.energy << '\n';
    // This is a first-order method, not an exact conservation law. At these
    // scales the coarse budget is 1%, fine budget 0.25%; halving dt should
    // roughly halve error. A 0.7 ratio allows higher-order/roundoff terms.
    check(std::isfinite(coarse.momentum) && coarse.momentum < 0.01 && fine.momentum < 0.0025,
          "torque-free angular momentum approximately conserved");
    check(std::isfinite(coarse.energy) && coarse.energy < 0.01 && fine.energy < 0.0025,
          "torque-free kinetic energy approximately conserved");
    check(coarse.momentum > 0.0 && medium.momentum < 0.7 * coarse.momentum &&
          fine.momentum < 0.7 * medium.momentum, "momentum drift decreases with time-step refinement");
    check(coarse.energy > 0.0 && medium.energy < 0.7 * coarse.energy && fine.energy < 0.7 * medium.energy,
          "energy drift decreases with time-step refinement");
}

void test_failure_contracts() {
    RigidBody body;
    body.mass_properties = require(MassProperties::sphere(2.0, 1.0));
    body.position = {1.0, 2.0, 3.0};
    body.orientation = rotation({1.0, 2.0, 3.0}, 0.5);
    body.linear_velocity = {1.0, -2.0, 3.0};
    body.angular_velocity = {0.2, -0.1, 0.3};
    apply_force(body, {4.0, 2.0, -3.0});
    apply_torque(body, {-1.0, 0.5, 0.2});
    const RigidBody original = body;
    for (double invalid_dt : {0.0, -0.1, std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        check(!integrate(body, invalid_dt) && same_state(body, original), "invalid dt fails without mutation or load loss");
        RigidBody fixed;
        apply_force(fixed, {1.0, 2.0, 3.0});
        const RigidBody fixed_original = fixed;
        check(!integrate(fixed, invalid_dt) && same_state(fixed, fixed_original), "invalid dt also rejected for static bodies");
    }
    const double huge = std::numeric_limits<double>::max();
    body = original;
    body.position = {huge, 0.0, 0.0};
    body.linear_velocity = {huge, 0.0, 0.0};
    const RigidBody before_overflow = body;
    check(!integrate(body, 2.0) && same_state(body, before_overflow), "translation overflow fails atomically");
    body = original;
    body.linear_velocity = {};
    body.accumulated_force = {};
    body.accumulated_torque = {};
    body.angular_velocity = {huge, huge, huge};
    const RigidBody before_gyro_overflow = body;
    check(!integrate(body, 0.1) && same_state(body, before_gyro_overflow), "angular arithmetic overflow fails atomically");
    // Tiny isotropic inertia permits a huge finite principal-axis velocity
    // without gyroscopic overflow, isolating overflow in the rotation increment.
    body = {};
    body.mass_properties = require(MassProperties::sphere(1e-300, 1.0));
    body.angular_velocity = {huge, 0.0, 0.0};
    const RigidBody before_angle_overflow = body;
    check(!integrate(body, 2.0) && same_state(body, before_angle_overflow), "nonfinite rotation increment fails atomically");
}

} // namespace

int main() {
    test_mass_properties();
    test_forces_and_translation();
    test_inertia_and_rotation();
    test_gyroscopic_acceleration();
    test_conservation_and_refinement();
    test_failure_contracts();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
