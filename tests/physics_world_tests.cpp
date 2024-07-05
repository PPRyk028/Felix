#include "physics/world/physics_world.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"
#include "physics/response/manifold_position.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <new>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocation_count = 0;
}

void* operator new(std::size_t size) {
    ++allocation_count;
    if (void* p = std::malloc(std::max(size, std::size_t{1}))) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete[](p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocation_count;
    const auto align = static_cast<std::size_t>(alignment);
    size = std::max(size, std::size_t{1});
#ifdef _WIN32
    if (void* p = _aligned_malloc(size, align)) return p;
#else
    const std::size_t padding = (align - size % align) % align;
    if (size <= std::numeric_limits<std::size_t>::max() - padding)
        if (void* p = std::aligned_alloc(align, size + padding)) return p;
#endif
    throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t alignment) noexcept { ::operator delete(p, alignment); }
void operator delete(void* p, std::size_t, std::align_val_t alignment) noexcept { ::operator delete(p, alignment); }
void operator delete[](void* p, std::size_t, std::align_val_t alignment) noexcept { ::operator delete[](p, alignment); }

namespace {

using physics::dynamics::MassProperties;
using physics::dynamics::RigidBody;
using physics::geometry::Box;
using physics::geometry::Capsule;
using physics::geometry::ContactManifoldResult;
using physics::geometry::ContactManifoldStatus;
using physics::geometry::Sphere;
using physics::geometry::generate_contact_manifold;
using physics::math::Quat;
using physics::math::Transform;
using physics::math::Vec3;
using physics::world::PhysicsWorld;
using physics::world::WorldBody;
using physics::world::WorldStepOptions;
using physics::world::WorldStepResult;
using Status = physics::world::WorldStepStatus;

constexpr Vec3 up{0, 1, 0}, x_axis{1, 0, 0}, z_axis{0, 0, 1};
constexpr double eps = std::numeric_limits<double>::epsilon(), roundoff = 64 * eps;
constexpr double slop = WorldStepOptions{}.slop;
int checks = 0, failures = 0, measured_steps = 0;
std::size_t allocations_in_steps = 0, setup_allocations = 0;

void check(bool value, std::string_view description) {
    ++checks;
    if (value) return;
    ++failures;
    std::cerr << "FAIL: " << description << '\n';
}

bool near(double a, double b, double tolerance = roundoff) { return std::abs(a - b) <= tolerance; }
bool near(Vec3 a, Vec3 b, double tolerance = roundoff) { return length(a - b) <= tolerance; }
double magnitude(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }

double angle_difference(Quat a, Quat b) {
    const Quat d = a * conjugate(b);
    return 2 * length(Vec3{d.x, d.y, d.z});
}

Quat rotation(Vec3 axis, double angle) { return physics::math::from_axis_angle(axis, angle).value(); }

WorldBody box(Vec3 half, Vec3 center, double mass = 0, double mu = 0) {
    WorldBody result{.shape = Box{half}, .friction = mu};
    result.body.position = center;
    if (mass > 0) result.body.mass_properties = MassProperties::box(mass, 2 * half).value();
    return result;
}

WorldBody sphere(double radius, Vec3 center, double mass = 0, double mu = 0) {
    WorldBody result{.shape = Sphere{radius}, .friction = mu};
    result.body.position = center;
    if (mass > 0) result.body.mass_properties = MassProperties::sphere(mass, radius).value();
    return result;
}

void dummy_static(RigidBody& b) {
    b.linear_velocity = {1e12, -0.0, -1e12};
    b.angular_velocity = {-1e12, 1e12, -0.0};
    b.accumulated_force = {-0.0, 1e12, 1e12};
    b.accumulated_torque = {1e12, -0.0, -1e12};
}

WorldStepResult step(PhysicsWorld& world, double dt, const WorldStepOptions& options = {}) {
    using Bytes = std::array<std::byte, sizeof(WorldBody)>;
    std::array<Bytes, 8> before{};
    if (world.body_count() > before.size()) throw std::runtime_error("Test byte snapshot capacity exceeded");
    for (std::size_t i = 0; i < world.body_count(); ++i)
        std::memcpy(before[i].data(), &world.body(i), sizeof(WorldBody));
    const std::size_t start = allocation_count;
    const auto result = world.step(dt, options);
    const auto allocations = allocation_count - start;
    ++measured_steps;
    allocations_in_steps += allocations;
    check(allocations == 0, "step allocates nothing");
    for (std::size_t i = 0; i < world.body_count(); ++i)
        if (result.status != Status::Stepped || world.body(i).body.mass_properties.is_static())
            check(std::memcmp(before[i].data(), &world.body(i), sizeof(WorldBody)) == 0, "Whole-body byte isolation");
    return result;
}

ContactManifoldResult detect(const WorldBody& a, const WorldBody& b) {
    const Quat inverse = conjugate(a.body.orientation);
    const Transform transform{rotate(inverse, b.body.position - a.body.position),
                              normalized(inverse * b.body.orientation).value()};
    return generate_contact_manifold(a.shape, b.shape, transform);
}

double deepest(const WorldBody& a, const WorldBody& b) {
    const auto m = detect(a, b);
    if (m.status == ContactManifoldStatus::Separated) return 0;
    if (!m.manifold) throw std::runtime_error("Expected reliable fresh geometry");
    double gap = 0;
    for (std::size_t i = 0; i < m.manifold->count; ++i) gap = std::min(gap, m.manifold->points[i].separation);
    return gap;
}

void certify_geometry(const PhysicsWorld& world, double allowed, double solver_tolerance) {
    for (std::size_t i = 0; i < world.body_count(); ++i) {
        for (std::size_t j = i + 1; j < world.body_count(); ++j) {
            const auto& a = world.body(i);
            const auto& b = world.body(j);
            if (a.body.mass_properties.is_static() && b.body.mass_properties.is_static()) continue;
            const auto result = detect(a, b);
            if (result.status == ContactManifoldStatus::Separated) continue;
            check(result.status == ContactManifoldStatus::Generated, "Every movable pair has reliable fresh geometry");
            if (!result.manifold) continue;
            for (std::size_t k = 0; k < result.manifold->count; ++k) {
                const auto& p = result.manifold->points[k];
                const double scale = std::max({magnitude(a.body.position), magnitude(b.body.position),
                    magnitude(b.body.position - a.body.position), magnitude(rotate(a.body.orientation, p.local_point_a)),
                    magnitude(rotate(b.body.orientation, p.local_point_b)), std::abs(p.separation)});
                check(-p.separation <= allowed + solver_tolerance + roundoff * scale,
                      "Generated point satisfies slop plus tolerance and world representation bound");
            }
        }
    }
}

void empty_and_free_bodies() {
    PhysicsWorld world;
    const auto empty = step(world, 1.0 / 60);
    check(empty.status == Status::Stepped && empty.velocity_manifolds == 0 && empty.velocity_iterations == 0 &&
          empty.position_manifolds == 0 && empty.position_passes == 0 && empty.position_iterations == 0 &&
          near(world.gravity(), {}), "Empty world reports zero diagnostics and default gravity");
    check(step(world, 0).status == Status::InvalidInput, "Empty world still validates dt");
    world.set_gravity({0, std::numeric_limits<double>::infinity(), 0});
    check(step(world, 1).status == Status::InvalidInput, "Empty world validates gravity");

    const Vec3 g{0.5, -9.8, 0.3};
    world.set_gravity(g);
    for (auto original : {sphere(0.5, {2, 3, 4}, 2), box({0.5, 1, 1.5}, {-2, 4, 0}, 2)}) {
        original.body.orientation = rotation({1, 2, -1}, 0.4);
        original.body.angular_velocity = {0.4, -1, 0.5};
        original.body.linear_velocity = {-1, 2, 3};
        apply_force(original.body, {3, -2, 1});
        apply_torque(original.body, {0.5, 2, 1});
        auto expected = original.body;
        apply_force(expected, expected.mass_properties.mass() * g);
        check(integrate(expected, 0.01), "Reference rigid-body integrate succeeds");
        world.clear();
        const auto begin = allocation_count;
        const auto id = world.add_body(original);
        setup_allocations += allocation_count - begin;
        check(id == 0 && world.body_count() == 1 && std::as_const(world).bodies().size() == 1,
              "World body indexing and const view after clear");
        const auto result = step(world, 0.01);
        const auto& b = std::as_const(world).body(0).body;
        check(result.status == Status::Stepped && near(b.position, expected.position) &&
              near(b.linear_velocity, expected.linear_velocity) && near(b.angular_velocity, expected.angular_velocity) &&
              angle_difference(b.orientation, expected.orientation) <= roundoff &&
              near(b.accumulated_force, {}, 0) && near(b.accumulated_torque, {}, 0),
              "Free sphere and anisotropic box match integrate and clear loads");
    }
}

void static_environment() {
    PhysicsWorld world;
    auto floor = box({4, 0.5, 4}, -0.5 * up);
    auto wall = box({0.5, 2, 4}, -0.5 * x_axis);
    WorldBody capsule{.shape = Capsule{0.5, 1}};
    for (auto b : {floor, wall, capsule, capsule}) {
        dummy_static(b.body);
        world.add_body(b);
    }
    const auto result = step(world, 0.1);
    check(result.status == Status::Stepped && result.velocity_manifolds == 0 && result.position_manifolds == 0,
          "Overlapping static boxes and capsules skip all pair enumeration");
}

void two_supports() {
    const double h = std::sqrt(1.5);
    PhysicsWorld world;
    world.add_body(sphere(0.25, {1, -h - 0.25, 0}));
    world.add_body(sphere(0.25, {0, -h - 0.25, 1}));
    auto cube = box({h, h, h}, -0.06 * up, 1);
    cube.body.linear_velocity = -up;
    world.add_body(cube);
    const auto result = step(world, 0.001);
    const auto& b = world.body(2).body;
    check(result.status == Status::Stepped && result.velocity_manifolds == 2 && result.velocity_iterations > 1 &&
          result.position_manifolds == 2 && result.position_passes > 0, "Two supports solve as one velocity and position network");
    check(near(b.linear_velocity, -up / 3, 2e-10) && near(b.angular_velocity, {-1.0 / 3, 0, 1.0 / 3}, 2e-10),
          "Positive-coupling supports match the simultaneous analytic velocity and spin");
    for (std::size_t i = 0; i < 2; ++i)
        check(near(deepest(world.body(i), world.body(2)), -slop, 2e-11), "Both fresh support gaps remain at slop");
    certify_geometry(world, slop, 1e-11);
}

PhysicsWorld chain(double depth, Vec3 gravity = {}) {
    PhysicsWorld world(gravity);
    world.add_body(box({2, 0.5, 2}, -0.5 * up));
    for (int i = 1; i <= 3; ++i) world.add_body(sphere(0.5, (i * (1 - depth) - 0.5) * up, 1));
    return world;
}

void vertical_chain() {
    auto impact = chain(0);
    impact.body(3).body.linear_velocity = -up;
    const auto r = step(impact, 0.01);
    check(r.status == Status::Stepped && r.velocity_manifolds == 3 && r.velocity_iterations > 2,
          "Top impact propagates through the entire three-interface chain");
    for (std::size_t i = 1; i <= 3; ++i)
        check(near(impact.body(i).body.linear_velocity, {}, 2e-10), "All three spheres stop after the top impact");

    constexpr double allowance = 1.0 / 8192;
    constexpr double dt = 0.001, g = 10;
    auto resting = chain(allowance, -g * up);
    for (int pass = 0; pass < 4; ++pass) {
        const std::array before{resting.body(1).body.linear_velocity.y, resting.body(2).body.linear_velocity.y,
                                resting.body(3).body.linear_velocity.y};
        const auto gravity = step(resting, dt, {.slop = allowance});
        check(gravity.status == Status::Stepped && gravity.velocity_manifolds == 3 &&
              gravity.position_passes == 0 && gravity.position_iterations == 0, "Settled stack needs only the gravity impulse solve");
        double impulse = 0;
        for (std::size_t i = 3; i > 0; --i) {
            impulse += resting.body(i).body.linear_velocity.y - before[i - 1] + g * dt;
            check(near(impulse, static_cast<double>(4 - i) * g * dt, 2e-10), "Inferred impulse matches static weight above the interface");
        }
        certify_geometry(resting, allowance, 0);
    }
}

void corner_and_mixing() {
    for (bool reverse : {false, true}) {
        PhysicsWorld world;
        auto floor = box({3, 0.5, 3}, -0.5 * up, 0, 1);
        auto wall = box({0.5, 3, 3}, -0.5 * x_axis, 0, 1);
        dummy_static(floor.body);
        dummy_static(wall.body);
        auto ball = sphere(1, x_axis + up, 1, 1);
        ball.body.linear_velocity = -x_axis - up;
        if (reverse) {
            world.add_body(ball);
            world.add_body(wall);
            world.add_body(floor);
        } else {
            world.add_body(floor);
            world.add_body(wall);
            world.add_body(ball);
        }
        const std::size_t id = reverse ? 0 : 2;
        const auto result = step(world, 0.01);
        const auto& solved = world.body(id).body;
        check(result.status == Status::Stepped && result.velocity_manifolds == 2 && result.velocity_iterations > 1 &&
              near(solved.linear_velocity, {}, 2e-10) && near(solved.angular_velocity, {}, 2e-10),
              "Both registration orders and static dummy states give the coupled corner rest solution");
        for (Vec3 n : {up, x_axis})
            check(near(solved.linear_velocity + cross(solved.angular_velocity, -n), {}, 4e-10),
                  "Both corner contact speeds satisfy the resting Coulomb law");
    }
    const auto slide = [](double floor_mu, double ball_mu) {
        PhysicsWorld world;
        world.add_body(box({3, 0.5, 3}, -0.5 * up, 0, floor_mu));
        auto b = sphere(0.5, 0.5 * up, 1, ball_mu);
        b.body.linear_velocity = 3 * x_axis - up;
        world.add_body(b);
        check(step(world, 0.01).status == Status::Stepped, "Friction mixing fixture steps");
        return world.body(1).body;
    };
    const auto zero = slide(1, 0), mixed = slide(0.2, 0.8), equal = slide(0.4, 0.4);
    check(near(zero.linear_velocity, 3 * x_axis) && near(zero.angular_velocity, {}),
          "Zero-dominant mixing leaves the tangent velocity and spin unchanged");
    check(near(mixed.linear_velocity, 2.6 * x_axis) && near(mixed.linear_velocity, equal.linear_velocity) &&
          near(mixed.angular_velocity, equal.angular_velocity), "Positive geometric mean 0.4 matches uniform friction");
}

PhysicsWorld falling_ball(Vec3 shift = {}) {
    PhysicsWorld world;
    world.add_body(box({3, 0.5, 3}, shift - 0.5 * up));
    auto ball = sphere(0.5, shift + 0.6 * up, 1);
    ball.body.linear_velocity = -10 * up;
    world.add_body(ball);
    return world;
}

void first_impact() {
    auto world = falling_ball();
    const auto first = step(world, 0.02);
    check(first.status == Status::Stepped && first.velocity_manifolds == 0 && first.velocity_iterations == 0 &&
          first.position_manifolds == 1 && first.position_passes == 1 && first.position_iterations == 1 &&
          near(world.body(1).body.position.y, 0.4999) && world.body(1).body.linear_velocity.y == -10,
          "First-frame impact corrects only penetration and preserves the incoming velocity");
    const auto second = step(world, 0.02);
    check(second.status == Status::Stepped && second.velocity_manifolds == 1 && second.velocity_iterations >= 1 &&
          near(world.body(1).body.linear_velocity, {}) && near(world.body(1).body.position.y, 0.4999),
          "The next step applies the first impact velocity response");
    certify_geometry(world, slop, 0);
}

PhysicsWorld stale_edge() {
    PhysicsWorld world;
    constexpr double radius = 0.25;
    auto b = box({1, 0.5, 0.5}, {}, 2, 0.4);
    b.body.orientation = rotation(z_axis, -std::asin(0.055));
    const Quat q = b.body.orientation;
    world.add_body(sphere(radius, rotate(q, {0.95, -0.5 - radius + 0.11, 0}), 0, 0.4));
    world.add_body(sphere(radius, rotate(q, {-0.95, -0.5 - radius - 0.01, 0}), 0, 0.4));
    world.add_body(b);
    return world;
}

void stale_geometry() {
    auto world = stale_edge(), limited = world;
    check(detect(world.body(1), world.body(2)).status == ContactManifoldStatus::Separated,
          "Opposite box edge is initially clear of its support");
    const auto right = detect(world.body(0), world.body(2));
    auto first_support = world.body(0);
    auto projected = world.body(2);
    const auto pair = physics::response::resolve_contact_manifold_penetration(
        first_support.body, projected.body, right.manifold.value());
    const double newly_penetrating = deepest(world.body(1), projected);
    check(pair.status == physics::response::ManifoldPositionStatus::Applied &&
          near(newly_penetrating, -0.031, 0.002), "First saved-anchor projection moves the opposite edge into penetration");
    const auto first = step(limited, 0.01, {.max_position_passes = 1});
    check(first.status == Status::NoConvergence && first.position_passes == 1,
          "One pass cannot certify newly penetrating features and rolls back");
    const auto converged = step(world, 0.01);
    check(converged.status == Status::Stepped && converged.position_passes >= 2,
          "Newly penetrating edge requires fresh position passes");
    if (converged.status == Status::Stepped) certify_geometry(world, slop, 1e-11);
    std::cout << "Fresh edge position passes " << converged.position_passes
              << ", gap exposed by first projection " << newly_penetrating << '\n';
}

PhysicsWorld box_stack(Vec3 shift = {}) {
    PhysicsWorld world(-9.8 * up);
    world.add_body(box({3, 0.5, 3}, shift - 0.5 * up, 0, 0.4));
    for (int i = 1; i <= 3; ++i) {
        auto b = box({0.5, 0.5, 0.5}, shift + (0.999 * i - 0.5) * up, 1, 0.4);
        b.body.linear_velocity = i * Vec3{0.18, -0.12, 0.07};
        world.add_body(b);
    }
    return world;
}

void world_coordinate_precision() {
    const Vec3 shift{1e7, -2e7, 3e7};
    auto origin = box_stack(), far = box_stack(shift);
    const auto original = step(origin, 0.001);
    const auto translated = step(far, 0.001);
    check(original.status == Status::Stepped && translated.status == Status::Stepped &&
          original.velocity_manifolds == 3 && translated.velocity_manifolds == 3,
          "Both normal-origin and resolvable far-origin frictional stacks step");
    for (std::size_t i = 1; i < origin.body_count(); ++i) {
        const auto& a = origin.body(i).body;
        const auto& b = far.body(i).body;
        check(near(a.linear_velocity, b.linear_velocity, 2e-8) && near(a.angular_velocity, b.angular_velocity, 2e-8) &&
              near(a.position - origin.body(0).body.position, b.position - far.body(0).body.position,
                   8 * eps * magnitude(shift)) &&
              angle_difference(a.orientation, b.orientation) <= 2e-8, "Far-origin relative pose and velocities agree");
    }
    if (original.status == Status::Stepped) certify_geometry(origin, slop, 1e-12);
    if (translated.status == Status::Stepped) certify_geometry(far, slop, 1e-12);

    for (const auto& [offset, allowed] : {std::pair{1e12, slop}, std::pair{1e7, 0.0}}) {
        auto world = falling_ball(offset * x_axis);
        const auto invalid_precision = step(world, 0.02, {.slop = allowed});
        check(invalid_precision.status == Status::NumericalFailure && invalid_precision.velocity_manifolds == 0 &&
              invalid_precision.position_manifolds == 1 && invalid_precision.position_iterations == 0,
              "Post-impact precision is insufficient at the requested slop and world origin");
    }
}

void exact_box_touch() {
    for (bool after_pose : {false, true}) {
        PhysicsWorld world;
        world.add_body(box({2, 0.5, 2}, -0.5 * up));
        auto cube = box({0.5, 0.5, 0.5}, (after_pose ? 0.625 : 0.5) * up, 1);
        cube.body.linear_velocity = -up;
        cube.body.accumulated_force = x_axis;
        world.add_body(cube);
        auto offstage = sphere(0.5, {3, 3, 3}, 1);
        offstage.body.accumulated_force = {1, -1, 2};
        offstage.body.accumulated_torque = {0.5, -0.5, 0.5};
        world.add_body(offstage);
        const auto result = step(world, 0.125);
        check(result.status == Status::IndeterminateGeometry && result.position_passes == 0,
              after_pose ? "Post-pose exact-touch Box-Box discards integrated poses and uncleared loads" :
                           "Pre-pose exact-touch Box-Box rejects indeterminate geometry");
    }
}

PhysicsWorld yawing_knife_edge() {
    constexpr Vec3 wide{0.4 + 0.5 * std::numbers::sqrt2 / 2, 0.5, 2}, thin{0.5, 0.2, 5e-16};
    PhysicsWorld world;
    auto top = sphere(0.25, {-0.5, 0.75, -1}, 1, 0.35);
    top.body.linear_velocity = -0.001 * up;
    world.add_body(top);
    world.add_body(box(wide, {}, 1, 0.35));
    auto blade = box(thin, {0.4, 0.69, 0.4}, 1, 0.35);
    blade.body.orientation = rotation(up, std::numbers::pi / 4);
    blade.body.linear_velocity = -up;
    blade.body.angular_velocity = 0.5 * up;
    world.add_body(blade);
    return world;
}

void budget_rollback() {
    for (int budget : {0, 1}) {
        auto velocity = chain(0);
        apply_force(velocity.body(3).body, -10 * up);
        const auto r = step(velocity, 0.1, {.max_velocity_iterations = budget});
        check(r.status == Status::NoConvergence && r.velocity_iterations == budget && r.position_manifolds == 0,
              "Velocity budget exhaustion rolls back the entire chain");
        auto position = stale_edge();
        const auto p = step(position, 0.01, {.max_position_iterations = budget});
        check(p.status == Status::NoConvergence && p.position_passes == 0 && p.position_iterations == budget,
              "Position sweep budget exhaustion rolls back the entire world");
        auto refresh = stale_edge();
        const auto f = step(refresh, 0.01, {.max_position_passes = budget});
        check(f.status == Status::NoConvergence && f.position_passes == budget, "Outer pass budget exhaustion rolls back");
    }
    auto knife = yawing_knife_edge();
    const auto pair = detect(knife.body(1), knife.body(2));
    check(pair.manifold && pair.manifold->count == 2, "Embedded yawing blade produces two saved contact points");
    const auto result = step(knife, 0.01);
    check(result.status == Status::NoConvergence && result.velocity_manifolds == 2 && result.velocity_iterations == 256,
          "Three-body yawing knife edge exhausts the default velocity budget");
    if (result.status != Status::NoConvergence)
        std::cerr << "Knife diagnostic " << static_cast<int>(result.status) << '/' << result.velocity_manifolds
                  << '/' << result.velocity_iterations << '\n';
}

void invalid_inputs() {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto entry = falling_ball();
    apply_torque(entry.body(1).body, {1, 2, 3});
    auto world = entry;
    for (double dt : {-0.1, 0.0, inf, nan})
        check(step(world, dt).status == Status::InvalidInput, "Nonpositive or nonfinite dt invalidates the step");
    for (double invalid : {-1.0, inf, nan}) {
        for (auto field : {&WorldStepOptions::slop, &WorldStepOptions::absolute_velocity_tolerance,
                           &WorldStepOptions::relative_velocity_tolerance, &WorldStepOptions::absolute_position_tolerance,
                           &WorldStepOptions::relative_position_tolerance}) {
            WorldStepOptions options;
            options.*field = invalid;
            check(step(world, 0.02, options).status == Status::InvalidInput, "Every invalid solver tolerance is rejected");
        }
        world.body(1).friction = invalid;
        check(step(world, 0.02).status == Status::InvalidInput, "Invalid friction is rejected");
        world.body(1).friction = 0;
    }
    for (auto field : {&WorldStepOptions::max_velocity_iterations, &WorldStepOptions::max_position_iterations,
                       &WorldStepOptions::max_position_passes}) {
        WorldStepOptions options;
        options.*field = -1;
        check(step(world, 0.02, options).status == Status::InvalidInput, "Negative iteration or pass budget is rejected");
    }
    for (auto field : {&RigidBody::position, &RigidBody::angular_velocity, &RigidBody::linear_velocity,
                       &RigidBody::accumulated_force, &RigidBody::accumulated_torque}) {
        world = entry;
        (world.body(1).body.*field).z = nan;
        check(step(world, 0.02).status == Status::InvalidInput, "Nonfinite dynamic body state or load is rejected");
    }
    world = entry;
    world.bodies()[1].body.orientation.w = 0.9;
    check(step(world, 0.02).status == Status::InvalidInput, "Non-unit quaternion is rejected");
    world = entry;
    world.body(0).body.linear_velocity.x = nan;
    check(step(world, 0.02).status == Status::InvalidInput, "Static stored physical fields are also validated");
    world = entry;
    world.set_gravity({inf, 0, 0});
    check(step(world, 0.02).status == Status::InvalidInput, "Nonfinite gravity is rejected with populated world");
    world = entry;
    world.add_body(WorldBody{.shape = Capsule{0.5, 1}});
    check(step(world, 0.02).status == Status::UnsupportedPair, "A dynamic sphere paired with Capsule is unsupported");
}

PhysicsWorld subnormal_contact(bool closing) {
    const double tiny = std::numeric_limits<double>::denorm_min();
    PhysicsWorld world;
    world.add_body(sphere(2.0625, {-2, 2, 0}));
    auto first = sphere(2.0625, {2, 2, 0}, 1);
    if (closing) first.body.linear_velocity = -x_axis;
    world.add_body(first);
    world.add_body(sphere(tiny, {}));
    // Keep inertia representable independently of the subnormal collision radius.
    auto last = sphere(tiny, {});
    last.body.mass_properties = MassProperties::sphere(1.0 / 3, 1).value();
    if (closing) last.body.linear_velocity = (-2 * tiny) * x_axis;
    world.add_body(last);
    return world;
}

void numerical_rollback() {
    constexpr double huge = std::numeric_limits<double>::max();
    auto velocity = falling_ball();
    auto b = sphere(0.5, {0, 10, 0}, 1);
    b.body.linear_velocity = huge * up;
    b.body.accumulated_force = huge * up;
    velocity.add_body(b);
    check(step(velocity, 1).status == Status::NumericalFailure, "Late trial velocity overflow rolls back all bodies");

    auto relative = chain(0);
    relative.body(2).body.linear_velocity = huge * up;
    relative.body(3).body.linear_velocity = -huge * up;
    check(step(relative, 1).status == Status::NumericalFailure, "Overflowing relative contact speed fails atomically");
    PhysicsWorld centers;
    centers.add_body(sphere(1, -huge * x_axis));
    centers.add_body(sphere(1, huge * x_axis, 1));
    check(step(centers, 1).status == Status::NumericalFailure, "Overflowing pair center difference fails atomically");

    auto impulse = subnormal_contact(true), position = subnormal_contact(false);
    const auto v = step(impulse, 0.01, {.slop = 0});
    const auto p = step(position, 0.01, {.slop = 0});
    check(v.status == Status::NumericalFailure && v.velocity_manifolds == 2 && v.velocity_iterations == 1,
          "Unrepresentable -2*denorm_min / 3 on a late velocity row rolls back the first row");
    check(p.status == Status::NumericalFailure && p.position_manifolds == 2 && p.position_iterations == 1,
          "Unrepresentable subnormal position multiplier on the late row rolls back the first row");
}

void preallocated_workspace() {
    const auto start = allocation_count;
    PhysicsWorld mixed;
    mixed.add_body(box({5, 0.5, 5}, -0.5 * up, 0, 0.4));
    auto middle = box({1, 0.5, 0.5}, {}, 2, 0.4);
    middle.body.orientation = rotation(z_axis, -std::asin(0.055));
    middle.body.position.y = -0.10 - rotate(middle.body.orientation, {1, -0.5, 0}).y;
    mixed.add_body(middle);
    mixed.add_body(sphere(0.25, {0.65, 1.18, 0}, 1, 0.4));
    const std::size_t setup = allocation_count - start;
    setup_allocations += setup;
    check(setup > 0, "Allocation counter observes mixed-world setup");
    bool multi_pass = false;
    for (int i = 0; i < 4; ++i) {
        const auto r = step(mixed, 0.001);
        multi_pass |= r.position_passes >= 2;
        check(r.status == Status::Stepped, "Repeated mixed Box/Sphere stack steps succeed without allocation");
    }
    check(multi_pass, "Allocation run exercised a multi-pass geometry refresh");

    PhysicsWorld changed;
    changed.add_body(box({2, 0.5, 2}, -0.5 * up, 0, 0.4));
    changed.add_body(sphere(0.5, 0.49 * up, 0, 0.4));
    check(step(changed, 0.01).status == Status::Stepped, "Initially all-static world steps");
    changed.bodies()[1].body.mass_properties = MassProperties::sphere(1, 0.5).value();
    changed.bodies()[1].body.linear_velocity = -up;
    const auto result = step(changed, 0.01);
    check(result.status == Status::Stepped && result.velocity_manifolds == 1 && result.position_passes == 1,
          "In-place mass edit uses the worst-case pair workspace");
    auto& edited = changed.bodies()[1];
    edited.shape = Box{{0.5, 0.5, 0.5}};
    edited.body.mass_properties = MassProperties::box(1, {1, 1, 1}).value();
    const auto expanded = detect(changed.body(0), changed.body(1));
    check(expanded.manifold && expanded.manifold->count == 4 && step(changed, 0.01).status == Status::Stepped,
          "In-place shape edit expands a one-point contact to four without allocation");
    auto copied = changed;
    auto moved = std::move(copied);
    check(step(moved, 0.01).status == Status::Stepped, "Copied and moved worlds retain allocation-free workspace");
}


} // namespace

int main() {
    try {
        empty_and_free_bodies();
        static_environment();
        two_supports();
        vertical_chain();
        corner_and_mixing();
        first_impact();
        exact_box_touch();
        stale_geometry();
        world_coordinate_precision();
        invalid_inputs();
        budget_rollback();
        numerical_rollback();
        preallocated_workspace();
    } catch (const std::exception& error) {
        check(false, error.what());
    }
    std::cout << checks - failures << '/' << checks << " PhysicsWorld checks passed\n"
              << "Allocations during measured setup " << setup_allocations
              << ", during " << measured_steps << " step calls " << allocations_in_steps << '\n';
    return failures == 0 ? 0 : 1;
}
