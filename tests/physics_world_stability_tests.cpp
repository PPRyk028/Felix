#include "physics/world/physics_world.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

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

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(std::max(size, std::size_t{1}))) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete[](p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    size = std::max(size, std::size_t{1});
#ifdef _WIN32
    if (void* p = _aligned_malloc(size, align)) return p;
#else
    const std::size_t pad = (align - size % align) % align;
    if (size <= std::numeric_limits<std::size_t>::max() - pad) {
        if (void* p = std::aligned_alloc(align, size + pad)) return p;
    }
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

constexpr Vec3 x_axis{1, 0, 0}, up{0, 1, 0}, z_axis{0, 0, 1};
constexpr double eps = std::numeric_limits<double>::epsilon(), roundoff = 64 * eps;
constexpr double g = 10, slop = WorldStepOptions{}.slop;
// Fixed absolute/roundoff position certification lets the test independently
// calculate the exact published bound without inspecting the final pass.
constexpr WorldStepOptions settings{.relative_velocity_tolerance = 1e-12, .max_velocity_iterations = 2048,
                                    .absolute_position_tolerance = 1e-12, .relative_position_tolerance = 0,
                                    .max_position_iterations = 1024};
constexpr double rest_speed = 2e-8; // Allows accumulation of solver residual over the repeated steps.
int checks = 0, failures = 0, step_calls = 0;
std::size_t step_allocations = 0;
std::string_view group;

void check(bool condition, std::string_view message) {
    ++checks;
    if (condition) return;
    if (++failures <= 40) std::cerr << "FAIL [" << group << "] " << message << '\n';
}

bool near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }
bool near(Vec3 a, Vec3 b, double tolerance) { return length(a - b) <= tolerance; }
double magnitude(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
Quat rotation(Vec3 axis, double angle) { return physics::math::from_axis_angle(axis, angle).value(); }

double angle_difference(Quat a, Quat b) {
    const Quat d = a * conjugate(b);
    return 2 * length(Vec3{d.x, d.y, d.z});
}

WorldBody box(Vec3 half, Vec3 center, double mass = 0, double friction = 0) {
    WorldBody b{.shape = Box{half}, .friction = friction};
    b.body.position = center;
    if (mass > 0) b.body.mass_properties = MassProperties::box(mass, 2 * half).value();
    return b;
}

WorldBody sphere(double radius, Vec3 center, double mass = 0, double friction = 0) {
    WorldBody b{.shape = Sphere{radius}, .friction = friction};
    b.body.position = center;
    if (mass > 0) b.body.mass_properties = MassProperties::sphere(mass, radius).value();
    return b;
}

WorldBody floor(double friction, Vec3 shift = {}) { return box({24, 0.5, 24}, shift - 0.5 * up, 0, friction); }

double rotational_energy(const RigidBody& b) {
    return 0.5 * dot(b.angular_velocity, world_inertia(b) * b.angular_velocity);
}

ContactManifoldResult fresh(const WorldBody& a, const WorldBody& b) {
    const Quat inverse = conjugate(a.body.orientation);
    return generate_contact_manifold(a.shape, b.shape,
        Transform{rotate(inverse, b.body.position - a.body.position), normalized(inverse * b.body.orientation).value()});
}

struct Frame {
    WorldStepResult step{};
    double kinetic{}, potential{}, penetration{};
    int separated{}, generated{};
};

struct Stats {
    int frames{}, peak_velocity{}, peak_passes{}, peak_position{};
    int velocity_iterations{}, position_passes{}, position_iterations{};
    std::size_t velocity_manifolds{}, position_manifolds{};
    int separated{}, generated{};
    double peak_kinetic{}, peak_penetration{};
    Frame last{};

    void record(const Frame& f) {
        ++frames;
        const auto& s = f.step;
        peak_velocity = std::max(peak_velocity, s.velocity_iterations);
        peak_passes = std::max(peak_passes, s.position_passes);
        peak_position = std::max(peak_position, s.position_iterations);
        velocity_iterations += s.velocity_iterations;
        position_passes += s.position_passes;
        position_iterations += s.position_iterations;
        velocity_manifolds += s.velocity_manifolds;
        position_manifolds += s.position_manifolds;
        separated += f.separated;
        generated += f.generated;
        peak_kinetic = std::max(peak_kinetic, f.kinetic);
        peak_penetration = std::max(peak_penetration, f.penetration);
        last = f;
    }
};

struct Simulation {
    PhysicsWorld world{-g * up};
    Stats stats{};
    WorldStepOptions options = settings;

    Frame advance(double dt, Status expected = Status::Stepped) {
        using Bytes = std::array<std::byte, sizeof(WorldBody)>;
        std::array<Bytes, 8> before{};
        if (world.body_count() > before.size()) throw std::runtime_error("Fixture exceeds byte snapshot capacity");
        for (std::size_t i = 0; i < world.body_count(); ++i)
            std::memcpy(before[i].data(), &world.body(i), sizeof(WorldBody));
        const auto start = allocations;
        Frame frame;
        frame.step = world.step(dt, options);
        const auto count = allocations - start;
        ++step_calls;
        step_allocations += count;
        check(count == 0, "World step allocated");
        for (std::size_t i = 0; i < world.body_count(); ++i) {
            if (frame.step.status != Status::Stepped || world.body(i).body.mass_properties.is_static())
                check(std::memcmp(before[i].data(), &world.body(i), sizeof(WorldBody)) == 0, "Body bytes changed on a rollback or static step");
        }
        if (frame.step.status != expected) {
            std::cerr << "Unexpected status [" << group << "] at step " << stats.frames + 1 << ": "
                      << static_cast<int>(frame.step.status) << ", velocity manifests/sweeps "
                      << frame.step.velocity_manifolds << '/' << frame.step.velocity_iterations
                      << ", position manifests/passes/sweeps " << frame.step.position_manifolds << '/'
                      << frame.step.position_passes << '/' << frame.step.position_iterations << '\n';
            throw std::runtime_error("Unexpected world step status");
        }
        if (expected != Status::Stepped) return frame;
        check(frame.step.velocity_iterations <= options.max_velocity_iterations &&
              frame.step.position_passes <= options.max_position_passes &&
              frame.step.position_iterations <= frame.step.position_passes * options.max_position_iterations,
              "Certified iteration counts respect configured budgets");
        for (std::size_t i = 0; i < world.body_count(); ++i) {
            const auto& a = world.body(i);
            const double mass = a.body.mass_properties.mass();
            if (mass > 0) {
                frame.kinetic += 0.5 * mass * length_squared(a.body.linear_velocity) + rotational_energy(a.body);
                frame.potential -= mass * dot(world.gravity(), a.body.position);
            }
            for (std::size_t j = i + 1; j < world.body_count(); ++j) {
                const auto& b = world.body(j);
                if (mass == 0 && b.body.mass_properties.is_static()) continue;
                const auto result = fresh(a, b);
                if (result.status == ContactManifoldStatus::Separated) {
                    ++frame.separated;
                    continue;
                }
                if (result.status != ContactManifoldStatus::Generated || !result.manifold)
                    throw std::runtime_error("Public narrowphase cannot certify the committed state");
                ++frame.generated;
                const auto& m = *result.manifold;
                const Vec3 n = normalized(rotate(a.body.orientation, m.normal_a)).value();
                const Vec3 centers = b.body.position - a.body.position;
                for (std::size_t k = 0; k < m.count; ++k) {
                    const auto& p = m.points[k];
                    const Vec3 ra = rotate(a.body.orientation, p.local_point_a);
                    const Vec3 rb = rotate(b.body.orientation, p.local_point_b);
                    const double gap = dot(centers + (rb - ra), n);
                    const double scale = std::max({magnitude(a.body.position), magnitude(b.body.position),
                        magnitude(centers), magnitude(ra), magnitude(rb), std::abs(gap)});
                    const double uncertainty = roundoff * scale;
                    check(-gap <= options.slop + options.absolute_position_tolerance + uncertainty,
                          "Fresh contact exceeded slop, residual tolerance and world representation allowance");
                    frame.penetration = std::max(frame.penetration, -gap);
                }
            }
        }
        check(std::isfinite(frame.kinetic) && std::isfinite(frame.potential), "World energy stays finite");
        check(frame.generated == static_cast<int>(frame.step.position_manifolds),
              "Committed fresh narrowphase matches final position diagnostics");
        stats.record(frame);
        return frame;
    }
};

bool quiescent(const RigidBody& b) {
    return length(b.linear_velocity) <= rest_speed && length(b.angular_velocity) <= rest_speed;
}

void drop_oracle(bool ball) {
    Simulation sim;
    const auto setup = allocations;
    sim.world.add_body(floor(0.6));
    constexpr double mass = 1.5, size = 0.5, y0 = 2.75, dt = 0.005;
    auto b = ball ? sphere(size, y0 * up, mass, 0.6) : box({0.7, size, 0.65}, y0 * up, mass, 0.6);
    const double initial_energy = mass * g * y0;
    sim.world.add_body(b);
    check(allocations > setup, "Allocation counter observes body setup outside the step guard");
    int impact = 0;
    double lift = 0, previous_energy = initial_energy, crossing_kinetic = 0;
    for (int n = 1; n <= 340; ++n) {
        const auto before = sim.world.body(1).body;
        const auto frame = sim.advance(dt);
        const auto& body = sim.world.body(1).body;
        const double y = y0 - 0.5 * n * (n + 1) * g * dt * dt;
        if (impact == 0 && frame.step.position_passes == 0) {
            const double tol = roundoff * n;
            check(frame.step.velocity_manifolds == 0, "Pure free-fall oracle never uses a contact impulse");
            check(near(body.position.y, y, tol * y0) && near(body.linear_velocity, (-n * g * dt) * up, tol * n * g * dt),
                  "Free fall follows the exact velocity-first discrete trajectory");
            check(near(frame.kinetic + frame.potential - initial_energy, -0.5 * n * mass * g * g * dt * dt,
                       tol * initial_energy), "Discrete free-fall mechanical energy loss matches the exact oracle");
        } else if (impact == 0) {
            impact = n;
            lift = body.position.y - (before.position.y + dt * (before.linear_velocity.y - g * dt));
            crossing_kinetic = frame.kinetic;
            check(frame.step.velocity_manifolds == 0 && frame.step.velocity_iterations == 0 && lift > 0,
                  "Gap-crossing frame applies a positive pose lift without a velocity impulse");
            check(near(frame.kinetic + frame.potential - previous_energy, -0.5 * mass * g * g * dt * dt + mass * g * lift,
                       roundoff * n * initial_energy), "Mechanical energy accounts separately for pose lift");
        } else if (impact + 1 == n) {
            check(frame.step.velocity_manifolds == 1 && frame.step.velocity_iterations > 0 && frame.kinetic < 0.1 * crossing_kinetic,
                  "Following step dissipates impact kinetic energy through the velocity network");
        }
        previous_energy = frame.kinetic + frame.potential;
    }
    check(impact > 100 && sim.stats.last.step.position_passes == 0 &&
          near(sim.world.body(1).body.position.y, size - slop, 2e-8), "Drop has a long discrete free-fall stage and settles at slop");
    check(sim.stats.last.kinetic < 1e-14 && quiescent(sim.world.body(1).body), "Impact kinetic energy decays to rest");
    std::cout << (ball ? "Sphere" : "Box") << " drop crossed on step " << impact << ", lift " << lift << '\n';
}

void gyroscopic_refinement() {
    Simulation isotropic;
    auto spin = sphere(0.5, 20 * up, 1.5);
    spin.body.angular_velocity = {0.3, 0.6, -0.4};
    const double rotational = rotational_energy(spin.body);
    isotropic.world.add_body(spin);
    for (int n = 1; n <= 125; ++n) {
        isotropic.advance(0.005);
        const auto& b = isotropic.world.body(0).body;
        check(near(b.angular_velocity, spin.body.angular_velocity, n * roundoff) &&
              near(rotational_energy(b), rotational, n * roundoff), "Isotropic torque-free spin and energy stay constant");
    }
    auto entry = box({0.5, 0.9, 1.3}, 20 * up, 1.5);
    entry.body.orientation = rotation({1, 2, 3}, 0.45);
    entry.body.angular_velocity = {0.7, -1.2, 0.8};
    const double energy = rotational_energy(entry.body);
    const auto final = [&](int frames) {
        Simulation sim;
        sim.world.add_body(entry);
        for (int i = 0; i < frames; ++i) sim.advance(0.8 / frames);
        return sim.world.body(0).body;
    };
    const auto coarse = final(125), half = final(250), fine = final(500);
    const auto error = [](const RigidBody& a, const RigidBody& b) {
        return length(a.angular_velocity - b.angular_velocity) + angle_difference(a.orientation, b.orientation);
    };
    const double ratio = error(half, fine) / error(coarse, half);
    const double energy_ratio = std::abs((rotational_energy(half) - energy) / (rotational_energy(coarse) - energy));
    check(near(ratio, 0.5, 0.025) && near(energy_ratio, 0.5, 0.025),
          "Off-axis spin trajectory difference and energy drift are first order under refinement");
    std::cout << "Gyroscopic refinement ratios: state " << ratio << ", energy drift " << energy_ratio << '\n';
}

void tilted_drop() {
    Simulation sim;
    sim.world.add_body(floor(0.6));
    auto b = box({1.8, 0.5, 0.5}, 1.3 * up, 1, 0.6);
    b.body.orientation = rotation(z_axis, 0.07) * rotation(x_axis, 0.04);
    sim.world.add_body(b);
    std::size_t impact_points = 0;
    for (int i = 1; i <= 350; ++i) {
        const auto f = sim.advance(0.006);
        if (impact_points == 0 && f.step.position_passes > 0)
            impact_points = fresh(sim.world.body(0), sim.world.body(1)).manifold.value().count;
    }
    const auto& state = sim.world.body(1).body;
    const auto settled = fresh(sim.world.body(0), sim.world.body(1));
    check(impact_points > 0 && impact_points < 4 && sim.stats.peak_passes >= 2,
          "Tilted box crosses through a corner or edge impact and multi-pass projection");
    check(settled.manifold && settled.manifold->count == 4 && quiescent(state) &&
          sim.stats.last.kinetic < 1e-14 && sim.stats.last.step.position_passes == 0 &&
          near(rotate(state.orientation, up), up, 2e-7), "Tilted box ends at quiescent flat-face rest");
    std::cout << "Tilted drop: first/final point counts " << impact_points << '/'
              << (settled.manifold ? settled.manifold->count : 0) << ", peak passes " << sim.stats.peak_passes
              << ", final kinetic energy " << sim.stats.last.kinetic << '\n';
}

void flat_slider() {
    Simulation sim;
    constexpr double mu = 0.4, dt = 1.0 / 240, speed = 1.03;
    const Vec3 direction{0.8, 0, 0.6};
    sim.world.add_body(floor(mu));
    auto b = box({1, 0.2, 0.7}, (0.2 - slop) * up, 1, mu);
    b.body.linear_velocity = speed * direction;
    sim.world.add_body(b);
    const int stop = static_cast<int>(std::ceil(speed / (mu * g * dt)));
    for (int k = 1; k <= 240; ++k) {
        sim.advance(dt);
        const auto& state = sim.world.body(1).body;
        const double expected = std::max(0.0, speed - k * mu * g * dt);
        check(near(state.linear_velocity, expected * direction, rest_speed) &&
              near(state.angular_velocity, {}, rest_speed) && near(rotate(state.orientation, up), up, rest_speed),
              "Wide oblique slider loses mu*g*h per step without lateral drift or tipping");
        if (k >= stop) check(quiescent(state), "The slider remains completely at rest after the ceiling step");
    }
    std::cout << "Oblique flat slider stopped on step " << stop << '\n';
}

void sphere_roll_refinement() {
    constexpr double mu = 0.37, radius = 0.5, mass = 1.25, speed = 2.25, duration = 2;
    constexpr double deceleration = mu * g, rolling_speed = 5 * speed / 7;
    constexpr double transition = (2 * speed / 7) / deceleration;
    constexpr double exact_x = speed * transition - 0.5 * deceleration * transition * transition +
                               rolling_speed * (duration - transition);
    double previous_error = 0, previous_timing_error = std::numeric_limits<double>::infinity();
    for (int denominator : {30, 60, 120, 240}) {
        const double dt = 1.0 / denominator;
        const int sample = static_cast<int>(duration * denominator);
        const int roll_step = static_cast<int>(std::ceil(transition / dt));
        Simulation sim;
        sim.world.add_body(floor(mu));
        auto ball = sphere(radius, (radius - slop) * up, mass, mu);
        ball.body.linear_velocity = speed * x_axis;
        sim.world.add_body(ball);
        double error = 0, energy_ratio = 0;
        int first_roll = 0;
        for (int k = 1; k <= std::max(120, sample); ++k) {
            const auto frame = sim.advance(dt);
            const auto& b = sim.world.body(1).body;
            const double speed_loss = std::min(k * deceleration * dt, 2 * speed / 7);
            const double contact_slip = b.linear_velocity.x + radius * b.angular_velocity.z;
            if (first_roll == 0 && std::abs(contact_slip) <= rest_speed) first_roll = k;
            check(near(b.linear_velocity, (speed - speed_loss) * x_axis, rest_speed) &&
                  near(b.angular_velocity, (-2.5 * speed_loss / radius) * z_axis, rest_speed),
                  "Sphere uses the sliding cone boundary then the exact interior rolling impulse");
            if (k == sample) {
                error = std::abs(b.position.x - exact_x);
                energy_ratio = frame.kinetic / (0.5 * mass * speed * speed);
                check(near(energy_ratio, 5.0 / 7, rest_speed) &&
                      near(b.linear_velocity.x, rolling_speed, rest_speed) &&
                      near(b.angular_velocity.z, -rolling_speed / radius, rest_speed),
                      "Pure rolling retains exactly 5/7 of the initial kinetic energy");
            }
        }
        const double timing_error = roll_step * dt - transition;
        check(first_roll == roll_step && timing_error > 0 && timing_error < dt && timing_error <= previous_timing_error,
              "Discrete rolling onset is the first step past the continuous transition time");
        check(error > 0 && error < 0.5 * deceleration * transition * dt &&
              (previous_error == 0 || near(error / previous_error, 0.5, 0.07)), "Rolling displacement converges at first order");
        previous_error = error;
        previous_timing_error = timing_error;
        std::cout << "Slip-to-roll h=1/" << denominator << ": transition step " << first_roll
                  << ", timing error " << timing_error << ", x error " << error << ", T/T0 " << energy_ratio << '\n';
    }
}

void inclined_plane() {
    constexpr double sine = 0.6, cosine = 0.8, radius = 0.5, dt = 0.005;
    const Quat q = rotation(z_axis, std::atan2(sine, cosine));
    const Vec3 n{-sine, cosine, 0}, downhill{-cosine, -sine, 0};
    for (int i = 0; i < 4; ++i) {
        constexpr std::array friction{0.90, 0.25, 0.40, 0.10};
        const double mu = friction[static_cast<std::size_t>(i)];
        const bool is_sphere = i >= 2;
        const double acceleration = i == 0 ? 0 : i == 2 ? (5 * g * sine) / 7 : g * (sine - mu * cosine);
        const double alpha = i == 2 ? acceleration / radius : i == 3 ? 2.5 * mu * g * cosine / radius : 0;
        Simulation sim;
        auto ramp = box({12, 0.5, 4}, -0.5 * n, 0, mu);
        ramp.body.orientation = q;
        sim.world.add_body(ramp);
        auto body = is_sphere ? sphere(radius, (radius - slop) * n, 1, mu) :
                                box({1, 0.2, 0.5}, (0.2 - slop) * n, 1, mu);
        if (!is_sphere) body.body.orientation = q;
        sim.world.add_body(body);
        for (int step = 1; step <= 240; ++step) {
            sim.advance(dt);
            const auto& b = sim.world.body(1).body;
            check(near(b.linear_velocity, (step * dt * acceleration) * downhill, rest_speed) &&
                  near(b.position - body.body.position, (0.5 * step * (step + 1) * dt * dt * acceleration) * downhill, rest_speed) &&
                  near(b.angular_velocity, (step * dt * alpha) * z_axis, rest_speed),
                  "Ramp trajectory matches the discrete Coulomb slide, stick or roll law");
            if (is_sphere) {
                const double slip = dot(b.linear_velocity, downhill) - radius * b.angular_velocity.z;
                check(i == 2 ? std::abs(slip) <= rest_speed : slip > 0, "Rolling threshold distinguishes sticking from downhill slip");
            } else {
                check(angle_difference(b.orientation, q) <= rest_speed, "Non-tipping block stays face-aligned");
            }
        }
        const auto& b = sim.world.body(1).body;
        std::cout << (is_sphere ? "Sphere" : "Block") << " ramp mu=" << mu << ": measured acceleration "
                  << dot(b.linear_velocity, downhill) / (240 * dt) << ", angular acceleration "
                  << b.angular_velocity.z / (240 * dt) << '\n';
    }
}

void positive_coupling_table() {
    Simulation sim;
    constexpr double radius = 0.25, lever = 0.6, dt = 0.004;
    const double half = std::sqrt(1.5);
    std::array<Vec3, 3> axes{};
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const double a = 2 * std::numbers::pi * static_cast<double>(i) / 3;
        const Vec3 radial{lever * std::cos(a), 0, lever * std::sin(a)};
        axes[i] = cross(radial, up);
        sim.world.add_body(sphere(radius, radial - (half + radius) * up));
    }
    check(dot(axes[0], axes[1]) + 1 > 0 && dot(axes[0], axes[2]) + 1 > 0 && dot(axes[1], axes[2]) + 1 > 0,
          "Three-pillar Jacobians have positive off-diagonal coupling");
    sim.world.add_body(box({half, half, half}, 0.025 * up, 1));
    bool landed = false;
    double load_error = 0;
    for (int k = 1; k <= 300; ++k) {
        const RigidBody before = sim.world.body(3).body;
        const auto f = sim.advance(dt);
        const auto& b = sim.world.body(3).body;
        landed |= f.step.velocity_manifolds == 3;
        if (landed) check(f.step.velocity_manifolds == 3 && f.generated == 3, "Every support stays loaded after touchdown");
        if (k > 100) {
            const double total = b.linear_velocity.y - before.linear_velocity.y + g * dt;
            const Vec3 angular = b.angular_velocity - before.angular_velocity;
            for (Vec3 axis : axes) {
                // Sum of the three outer products is (3/2)*lever^2 in
                // the tangent plane. The cube has unit isotropic inertia.
                const double impulse = total / 3 + (2 / (3 * lever * lever)) * dot(axis, angular);
                load_error = std::max(load_error, std::abs(impulse - g * dt / 3));
                check(impulse > 0 && near(impulse, g * dt / 3, rest_speed), "Inferred load is shared by all three supports");
            }
            check(f.step.position_passes == 0 && quiescent(b), "Table settles without support lift-off or projection cycling");
        }
    }
    check(landed && near(sim.world.body(3).body.position, -slop * up, rest_speed), "Table rests at the expected support height");
    std::cout << "Three-pillar table: max settled load error " << load_error
              << ", peak kinetic energy " << sim.stats.peak_kinetic << ", position passes "
              << sim.stats.position_passes << '\n';
}

template<std::size_t N>
struct Registered {
    Simulation sim{};
    std::array<std::size_t, N> index{};

    Registered() = default;
    Registered(const std::array<WorldBody, N>& bodies, const std::array<std::size_t, N>& order) {
        for (auto id : order) index[id] = sim.world.add_body(bodies[id]);
    }
    const RigidBody& body(std::size_t id) const { return sim.world.body(index[id]).body; }
};

template<std::size_t N>
Registered<N + 1> stack(const std::array<std::size_t, N + 1>& order, double top_mass, Vec3 shift = {}) {
    Registered<N + 1> result;
    for (auto id : order) {
        if (id == 0) {
            result.index[id] = result.sim.world.add_body(floor(0.45, shift));
            continue;
        }
        const double height = 0.5013 + 1.0013 * static_cast<double>(id - 1);
        auto b = box({0.5, 0.5, 0.5}, shift + height * up, id == N ? top_mass : 1, 0.45);
        b.body.linear_velocity = (id % 2 == 0 ? -1.0 : 1.0) * Vec3{0.012, 0, -0.007};
        result.index[id] = result.sim.world.add_body(b);
    }
    return result;
}

void print_stack(std::string_view name, const Stats& s) {
    std::cout << name << " over " << s.frames << " frames: velocity sweeps max/total "
              << s.peak_velocity << '/' << s.velocity_iterations << ", position passes max/total "
              << s.peak_passes << '/' << s.position_passes << ", position sweeps max/total "
              << s.peak_position << '/' << s.position_iterations << ", deepest " << s.peak_penetration
              << ", peak/final kinetic " << s.peak_kinetic << '/' << s.last.kinetic
              << ", final potential " << s.last.potential << ", manifold totals " << s.velocity_manifolds << '/'
              << s.position_manifolds << ", fresh separated/generated " << s.separated << '/' << s.generated << '\n';
}

template<std::size_t N>
void validate_stack_rest(const Registered<N>& world, double height_tolerance) {
    check(world.sim.stats.peak_kinetic > 0 && world.sim.stats.last.kinetic < 1e-14 &&
          world.sim.stats.last.step.position_passes == 0 && world.sim.stats.last.generated == static_cast<int>(N - 1),
          "Stack dissipates the landing energy and rests without position passes");
    for (std::size_t i = 1; i < N; ++i) {
        const double height = static_cast<double>(i);
        const double actual = world.body(i).position.y - world.body(0).position.y;
        check(quiescent(world.body(i)) && actual >= height * (1 - slop) - height_tolerance &&
              actual <= height + height_tolerance, "Each box settles within the cumulative slop window");
    }
}

void box_stacks() {
    constexpr double dt = 0.004;
    auto three = stack<3>({0, 1, 2, 3}, 1);
    // Exhaust the budget on the first velocity snapshot with a closing row.
    for (int k = 0; k < 6; ++k) {
        const auto& ground = three.sim.world.body(0);
        const auto& bottom = three.sim.world.body(1);
        if (fresh(ground, bottom).status == ContactManifoldStatus::Generated) break;
        three.sim.advance(dt);
    }
    auto limited = three.sim;
    limited.options.max_velocity_iterations = 1;
    const auto failed = limited.advance(dt, Status::NoConvergence);
    check(failed.step.velocity_iterations == 1, "Under-budgeted impact exhausts exactly one velocity sweep");
    auto four = stack<4>({0, 1, 2, 3, 4}, 4);
    // The heavier stack relaxes more slowly. These tolerances still resolve
    // rest and bound penetration below a nanometre beyond physical slop.
    four.sim.options.max_velocity_iterations = 9000;
    four.sim.options.relative_velocity_tolerance = 1e-8;
    four.sim.options.absolute_position_tolerance = 1e-9;
    for (auto& body : four.sim.world.bodies()) {
        body.friction = 0.5;
        if (!body.body.mass_properties.is_static()) body.body.linear_velocity = {0.006, 0, -0.004};
    }
    while (three.sim.stats.frames < 300) three.sim.advance(dt);
    for (int k = 0; k < 260; ++k) four.sim.advance(dt);
    validate_stack_rest(three, 3e-7);
    validate_stack_rest(four, 3e-7);
    print_stack("Equal-mass three-box stack", three.sim.stats);
    print_stack("4:1 top-heavy four-box stack", four.sim.stats);
}

template<std::size_t N>
void compare_determinate(Registered<N>& a, Registered<N>& b, double dt, int frames) {
    for (int k = 0; k < frames; ++k) {
        a.sim.advance(dt);
        b.sim.advance(dt);
        for (std::size_t i = 0; i < N; ++i) {
            const auto& p = a.body(i);
            const auto& q = b.body(i);
            check(near(p.position, q.position, rest_speed) && near(p.linear_velocity, q.linear_velocity, rest_speed) &&
                  near(p.angular_velocity, q.angular_velocity, rest_speed) &&
                  angle_difference(p.orientation, q.orientation) <= rest_speed,
                  "Determinate physical trajectory is invariant under registration permutation");
        }
    }
}

void permutation_trajectories() {
    constexpr double dt = 0.004;
    // Start at slop so both orders use the same contact set. A signed
    // roundoff-sized gap at exact touch can change the next snapshot.
    auto spheres = std::array{floor(0), sphere(0.5, (0.5 - slop) * up, 1), sphere(0.5, (1.5 - 2 * slop) * up, 1),
                              sphere(0.5, (2.5 - 3 * slop) * up, 1)};
    spheres[3].body.linear_velocity = -up;
    Registered<4> chain_a(spheres, {0, 1, 2, 3}), chain_b(spheres, {3, 2, 0, 1});
    compare_determinate(chain_a, chain_b, dt, 180);
    check(quiescent(chain_a.body(3)) && quiescent(chain_b.body(3)), "Both sphere-chain trajectories settle");

    auto orthogonal = std::array{floor(1), box({0.5, 3, 3}, -0.5 * x_axis, 0, 1),
                                 sphere(1, (1 - slop) * (x_axis + up), 1, 1)};
    orthogonal[2].body.linear_velocity = -x_axis - up;
    Registered<3> corner_a(orthogonal, {0, 1, 2}), corner_b(orthogonal, {2, 1, 0});
    compare_determinate(corner_a, corner_b, dt, 180);
    check(quiescent(corner_a.body(2)) && quiescent(corner_b.body(2)), "Both corner trajectories settle");

    // box_stacks already checks this fixture in physical registration order.
    auto shuffled = stack<3>({2, 0, 3, 1}, 1);
    for (int i = 0; i < 280; ++i) shuffled.sim.advance(dt);
    validate_stack_rest(shuffled, 3e-7);
    print_stack("Permuted frictional three-box stack", shuffled.sim.stats);
}

void far_origin_trajectory() {
    constexpr Vec3 shift{1e7, -2e7, 3e7};
    constexpr double dt = 0.004;
    const double coordinate_ulp = std::nextafter(magnitude(shift), std::numeric_limits<double>::infinity()) - magnitude(shift);
    auto near_world = stack<3>({0, 1, 2, 3}, 1);
    auto far_world = stack<3>({0, 1, 2, 3}, 1, shift);
    double position_error = 0, angle_error = 0, velocity_error = 0, spin_error = 0, settled_drift = 0;
    std::array<Vec3, 3> rest{};
    for (int k = 1; k <= 280; ++k) {
        near_world.sim.advance(dt);
        const auto f = far_world.sim.advance(dt);
        for (std::size_t i = 1; i <= 3; ++i) {
            const auto& a = near_world.body(i);
            const auto& b = far_world.body(i);
            position_error = std::max(position_error, length((a.position - near_world.body(0).position) -
                                                            (b.position - far_world.body(0).position)));
            angle_error = std::max(angle_error, angle_difference(a.orientation, b.orientation));
            velocity_error = std::max(velocity_error, length(a.linear_velocity - b.linear_velocity));
            spin_error = std::max(spin_error, length(a.angular_velocity - b.angular_velocity));
            if (k == 201) rest[i - 1] = b.position;
            if (k >= 201) settled_drift = std::max(settled_drift, length(b.position - rest[i - 1]));
        }
        if (k >= 201) check(f.step.position_passes == 0, "Far-origin resting stack needs no repeated projection");
    }
    // A relative pose uses two rounded positions. Velocities are compared on
    // the scale of a coordinate ULP traversed in one timestep.
    const double pose_bound = roundoff * magnitude(shift);
    const double speed_bound = 8 * coordinate_ulp / dt;
    check(position_error <= pose_bound && angle_error <= pose_bound &&
          velocity_error <= speed_bound && spin_error <= speed_bound, "Far-origin physical trajectories agree within ULP-aware bounds");
    check(settled_drift < 0.5 * coordinate_ulp, "Far-origin settled positions show no ULP ping-pong");
    validate_stack_rest(near_world, pose_bound);
    validate_stack_rest(far_world, pose_bound);
    std::cout << "Far-origin maxima: relative position " << position_error << " (bound " << pose_bound
              << "), orientation " << angle_error << ", speed " << velocity_error << ", spin " << spin_error
              << " (bound " << speed_bound << "), settled displacement " << settled_drift << '\n';
}

void run(std::string_view name, void (*test)()) {
    group = name;
    try {
        test();
    } catch (const std::exception& e) {
        check(false, e.what());
    }
}

} // namespace

int main() {
    run("A: sphere drop", [] { drop_oracle(true); });
    run("A: box drop", [] { drop_oracle(false); });
    run("A: torque-free spin", gyroscopic_refinement);
    run("A: tilted box drop", tilted_drop);
    run("B: flat slider", flat_slider);
    run("B: slip-to-roll", sphere_roll_refinement);
    run("B: incline", inclined_plane);
    run("C: positive-coupling table", positive_coupling_table);
    run("C: vertical stacks", box_stacks);
    run("D: permutation trajectories", permutation_trajectories);
    run("D: far-origin trajectories", far_origin_trajectory);
    std::cout << checks - failures << '/' << checks << " stability checks passed, "
              << step_allocations << " allocations in " << step_calls << " step calls\n";
    return failures == 0 ? 0 : 1;
}
