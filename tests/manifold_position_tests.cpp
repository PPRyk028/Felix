#include "physics/response/manifold_position.h"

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
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {

using physics::dynamics::MassProperties;
using physics::dynamics::RigidBody;
using physics::geometry::Box;
using physics::geometry::ContactManifold;
using physics::geometry::ContactManifoldStatus;
using physics::geometry::ContactPoint;
using physics::geometry::ConvexShape;
using physics::geometry::Sphere;
using physics::geometry::generate_contact_manifold;
using physics::math::Quat;
using physics::math::Transform;
using physics::math::Vec3;
using physics::response::ManifoldPositionOptions;
using physics::response::ManifoldPositionResult;
using physics::response::resolve_contact_manifold_penetration;
using Status = physics::response::ManifoldPositionStatus;

constexpr Vec3 up{0, 1, 0}, z_axis{0, 0, 1};
constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
constexpr ManifoldPositionOptions zero_slop{.slop = 0};
constexpr ManifoldPositionOptions roundoff_only{.slop = 0, .relative_position_tolerance = 0};
int checks = 0;
int failures = 0;

void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

struct Fixture {
    RigidBody a{}, b{};
    ContactManifold manifold{};
};

using BodyBytes = std::array<std::byte, sizeof(RigidBody)>;

void verify_isolation(BodyBytes before, const RigidBody& after, bool pose_updates) {
    if (pose_updates) {
        std::memcpy(before.data() + offsetof(RigidBody, position), &after.position, sizeof(after.position));
        std::memcpy(before.data() + offsetof(RigidBody, orientation), &after.orientation, sizeof(after.orientation));
    }
    check(std::memcmp(before.data(), &after, sizeof(after)) == 0,
          "Only an Applied dynamic pose may change any stored bytes");
}

ManifoldPositionResult solve(Fixture& f, const ManifoldPositionOptions& options = {}) {
    BodyBytes a{}, b{};
    std::memcpy(a.data(), &f.a, sizeof(f.a));
    std::memcpy(b.data(), &f.b, sizeof(f.b));
    const auto result = resolve_contact_manifold_penetration(f.a, f.b, f.manifold, options);
    verify_isolation(a, f.a, result.status == Status::Applied && !f.a.mass_properties.is_static());
    verify_isolation(b, f.b, result.status == Status::Applied && !f.b.mass_properties.is_static());
    return result;
}

Quat rotation(Vec3 axis, double angle) {
    return physics::math::from_axis_angle(axis, angle).value();
}

bool near(double a, double b, double tol = roundoff) { return std::abs(a - b) <= tol; }
bool near(Vec3 a, Vec3 b, double tol = roundoff) { return length(a - b) <= tol; }

double orientation_distance(Quat a, Quat b) {
    const Quat difference = a * conjugate(b);
    return 2 * length(Vec3{difference.x, difference.y, difference.z});
}

Transform relative_pose(const Fixture& f) {
    const Quat inv = conjugate(f.a.orientation);
    return {rotate(inv, f.b.position - f.a.position), inv * f.b.orientation};
}

ContactManifold detect(const Fixture& f, const ConvexShape& a, const ConvexShape& b) {
    const auto result = generate_contact_manifold(a, b, relative_pose(f));
    if (!result.manifold) throw std::runtime_error("Test fixture did not generate a manifold");
    return *result.manifold;
}

Vec3 normal(const Fixture& f) { return rotate(f.a.orientation, f.manifold.normal_a); }

double saved_gap(const Fixture& f, std::size_t i, Vec3 n) {
    const auto& p = f.manifold.points[i];
    return dot((f.b.position - f.a.position) +
               (rotate(f.b.orientation, p.local_point_b) - rotate(f.a.orientation, p.local_point_a)), n);
}

void single(Fixture& f, Vec3 a, Vec3 b, double gap) {
    f.b.position = f.a.position + (rotate(f.a.orientation, a) - rotate(f.b.orientation, b)) + gap * up;
    f.manifold = {rotate(conjugate(f.a.orientation), up), {ContactPoint{a, b, gap}}, 1};
}

Fixture box_pair(Box box, Vec3 centers, Quat qb = {}) {
    Fixture f;
    const Vec3 sides = 2 * box.half_extents();
    f.a.mass_properties = MassProperties::box(1.5, sides).value();
    f.b.mass_properties = MassProperties::box(2, sides).value();
    f.b.position = centers;
    f.b.orientation = qb;
    f.manifold = detect(f, box, box);
    return f;
}

Fixture swapped(const Fixture& f) {
    Fixture result{f.b, f.a, f.manifold};
    result.manifold.normal_a = rotate(conjugate(f.b.orientation), -normal(f));
    for (std::size_t i = 0; i < f.manifold.count; ++i) {
        const auto& p = f.manifold.points[i];
        result.manifold.points[i] = {p.local_point_b, p.local_point_a, p.separation};
    }
    return result;
}

void sphere_cases() {
    constexpr double depth = 0.125;
    for (bool ground : {true, false}) {
        Fixture entry;
        entry.b.mass_properties = MassProperties::sphere(3, 0.5).value();
        entry.b.position = (0.5 - depth) * up;
        if (ground) {
            entry.a.position = -0.5 * up;
            entry.manifold = detect(entry, Box{{2, 0.5, 2}}, Sphere{0.5});
        } else {
            entry.a.mass_properties = MassProperties::sphere(1, 0.5).value();
            entry.b.position.y += 0.5;
            entry.manifold = detect(entry, Sphere{0.5}, Sphere{0.5});
        }
        check(entry.manifold.count == 1, "Analytic pair generates a single anchor");
        for (const auto options : {ManifoldPositionOptions{}, zero_slop, ManifoldPositionOptions{.slop = depth},
                                   ManifoldPositionOptions{.slop = 2 * depth}}) {
            auto f = entry;
            const auto result = solve(f, options);
            const double correction = std::max(0.0, depth - options.slop);
            const double share_a = ground ? 0 : 0.75;
            check(result.status == (correction > 0 ? Status::Applied : Status::NoCorrection) &&
                  result.iterations == (correction > 0 ? 1 : 0), "Analytic sphere status and sweep count");
            check(near(f.a.position, entry.a.position - (share_a * correction) * up) &&
                  near(f.b.position, entry.b.position + ((1 - share_a) * correction) * up),
                  "Analytic inverse-mass split");
            check(near(orientation_distance(f.a.orientation, entry.a.orientation), 0) &&
                  near(orientation_distance(f.b.orientation, entry.b.orientation), 0),
                  "Radial sphere anchors cause no rotation");
        }
    }
}

struct PoseDelta {
    Vec3 dc_a{}, dc_b{}, phi_a{}, phi_b{};
};

Quat advanced(Quat q, Vec3 phi) {
    const double angle = length(phi);
    return angle == 0 ? q : rotation(phi / angle, angle) * q;
}

Fixture linear_pose(Fixture f, const PoseDelta& d) {
    f.a.position = f.a.position + d.dc_a;
    f.b.position = f.b.position + d.dc_b;
    f.a.orientation = advanced(f.a.orientation, d.phi_a);
    f.b.orientation = advanced(f.b.orientation, d.phi_b);
    return f;
}

// Solve the small convex linearized position QP independently by enumerating
// active constraints. The oracle fixtures have well-scaled Gram matrices.
PoseDelta linear_oracle(const Fixture& f) {
    using Vector = std::array<double, 4>;
    using Matrix = std::array<Vector, 4>;
    const Vec3 n = normal(f);
    const auto ia = world_inverse_inertia(f.a), ib = world_inverse_inertia(f.b);
    const double inverse_mass = f.a.mass_properties.inverse_mass() + f.b.mass_properties.inverse_mass();
    std::array<Vec3, 4> ja{}, jb{};
    Matrix k{};
    for (std::size_t i = 0; i < f.manifold.count; ++i) {
        const auto& p = f.manifold.points[i];
        ja[i] = cross(rotate(f.a.orientation, p.local_point_a), n);
        jb[i] = cross(rotate(f.b.orientation, p.local_point_b), n);
        for (std::size_t j = 0; j <= i; ++j) {
            k[i][j] = k[j][i] = inverse_mass + dot(ja[i], ia * ja[j]) + dot(jb[i], ib * jb[j]);
        }
    }
    for (unsigned mask = 0; mask < (1u << f.manifold.count); ++mask) {
        std::array<std::size_t, 4> active{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < f.manifold.count; ++i)
            if (mask & (1u << i)) active[count++] = i;
        Matrix lower{};
        Vector rhs{}, lambda{};
        bool positive_definite = true;
        for (std::size_t i = 0; i < count && positive_definite; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double value = k[active[i]][active[j]];
                for (std::size_t m = 0; m < j; ++m) value -= lower[i][m] * lower[j][m];
                if (i == j) {
                    positive_definite = value > roundoff * k[active[i]][active[i]];
                    if (!positive_definite) break;
                    lower[i][i] = std::sqrt(value);
                } else {
                    lower[i][j] = value / lower[j][j];
                }
            }
            if (!positive_definite) break;
            double value = -f.manifold.points[active[i]].separation;
            for (std::size_t j = 0; j < i; ++j) value -= lower[i][j] * rhs[j];
            rhs[i] = value / lower[i][i];
        }
        if (!positive_definite) continue;
        for (std::size_t i = count; i-- > 0;) {
            double value = rhs[i];
            for (std::size_t j = i + 1; j < count; ++j) value -= lower[j][i] * lambda[active[j]];
            lambda[active[i]] = value / lower[i][i];
        }
        bool complementarity = true;
        for (std::size_t i = 0; i < f.manifold.count; ++i) {
            double gap = f.manifold.points[i].separation;
            for (std::size_t j = 0; j < f.manifold.count; ++j) gap += k[i][j] * lambda[j];
            complementarity &= lambda[i] >= -roundoff && gap >= -roundoff &&
                               (!(mask & (1u << i)) || std::abs(gap) <= roundoff);
        }
        if (!complementarity) continue;
        PoseDelta d;
        for (std::size_t i = 0; i < f.manifold.count; ++i) {
            d.dc_a = d.dc_a - (f.a.mass_properties.inverse_mass() * lambda[i]) * n;
            d.dc_b = d.dc_b + (f.b.mass_properties.inverse_mass() * lambda[i]) * n;
            d.phi_a = d.phi_a - lambda[i] * (ia * ja[i]);
            d.phi_b = d.phi_b + lambda[i] * (ib * jb[i]);
        }
        return d;
    }
    throw std::runtime_error("No certified active set on the linear QP fixture");
}

Fixture eccentric(double depth, bool dynamic_pair, bool edge = false) {
    Fixture f;
    if (dynamic_pair) f.a.mass_properties = MassProperties::box(3, {3, 1, 3}).value();
    f.b.mass_properties = MassProperties::box(2, {2, 1, 1}).value();
    f.b.orientation = edge ? rotation(z_axis, -0.2) : rotation({1, 2, -3}, 0.37);
    const Vec3 b = edge ? Vec3{1, -0.5, -0.5} : Vec3{1, -0.5, 0.5};
    single(f, {0.6, 0.5, -0.5}, b, -depth);
    if (edge) {
        f.manifold.count = 2;
        f.manifold.points[1] = {{0.6, 0.5, 0.5}, {1, -0.5, 0.5}, -depth};
    }
    return f;
}

void nonlinear_cases() {
    for (bool moving_a : {false, true}) {
        const auto entry = eccentric(0.1, moving_a);
        const auto linear = linear_pose(entry, linear_oracle(entry));
        auto f = entry;
        const auto result = solve(f, roundoff_only);
        const double gap = std::abs(saved_gap(f, 0, up));
        check(result.status == Status::Applied && result.iterations > 1, "Eccentric anchor needs nonlinear sweeps");
        check(gap <= 2 * roundoff && gap < std::abs(saved_gap(linear, 0, up)),
              "Nonlinear saved-gap residual improves on the linearized pose");
        check(orientation_distance(f.b.orientation, entry.b.orientation) > 1e-3 &&
              length(world_inverse_inertia(f.b) * up - world_inverse_inertia(entry.b) * up) > 1e-3,
              "Eccentric correction rotates the pose and world inverse inertia");
        if (moving_a) check(orientation_distance(f.a.orientation, entry.a.orientation) > 1e-3,
                            "Dynamic partner rotates as well");
    }
    const auto deep = eccentric(1.5, true);
    const auto d = linear_oracle(deep);
    check(std::max(length(d.phi_a), length(d.phi_b)) > 0.25, "Deep fixture activates the joint angle cap");
    auto capped = deep;
    const auto first = solve(capped, {.slop = 0, .absolute_position_tolerance = 1.5, .max_iterations = 1});
    check(first.status == Status::NoConvergence && first.iterations == 1,
          "A capped sweep cannot certify even with a loose residual tolerance");
    const auto converged = solve(capped, roundoff_only);
    check(converged.status == Status::Applied && converged.iterations > 1 &&
          std::abs(saved_gap(capped, 0, up)) <= 3 * roundoff, "Deep correction converges after the capped sweep");
}

void qp_limit() {
    for (bool edge : {false, true}) {
        double previous = 0;
        for (double depth : {0.1, 0.01, 0.001, 0.0001}) {
            auto ngs = eccentric(depth, edge, edge);
            const auto qp = linear_pose(ngs, linear_oracle(ngs));
            check(solve(ngs, roundoff_only).status == Status::Applied, "QP comparison converges");
            const double error = std::max({length(ngs.a.position - qp.a.position), length(ngs.b.position - qp.b.position),
                                          orientation_distance(ngs.a.orientation, qp.a.orientation),
                                          orientation_distance(ngs.b.orientation, qp.b.orientation)});
            check(error > 0 && error <= depth * depth, "Nonlinear pose is O(depth squared) from linear QP pose");
            if (previous > 0) check(error / previous > 0.005 && error / previous < 0.02,
                                    "Pose difference drops about 100x per decade");
            previous = error;
        }
    }
}

void face_cases() {
    const Box box{{1, 0.5, 1}};
    // At this depth, higher-order rotation effects are below roundoff.
    const auto shallow = box_pair(box, {0, 1 - 1e-8, 0});
    check(shallow.manifold.count == 4, "Four corners have one dependent normal Jacobian row");
    auto reference = shallow;
    check(solve(reference, roundoff_only).status == Status::Applied, "Rank-deficient face converges");
    for (const auto order : {std::array{0u, 1u, 2u, 3u}, std::array{3u, 2u, 1u, 0u},
                             std::array{0u, 2u, 1u, 3u}, std::array{1u, 3u, 0u, 2u}}) {
        auto f = shallow;
        for (std::size_t i = 0; i < order.size(); ++i) f.manifold.points[i] = shallow.manifold.points[order[i]];
        check(solve(f, roundoff_only).status == Status::Applied, "Permuted face converges");
        check(near(f.a.position, reference.a.position, 3 * roundoff) &&
              near(f.b.position, reference.b.position, 3 * roundoff) &&
              orientation_distance(f.a.orientation, reference.a.orientation) <= 3 * roundoff &&
              orientation_distance(f.b.orientation, reference.b.orientation) <= 3 * roundoff,
              "Symmetric shallow face agrees to roundoff for all four orders");
    }
    auto with_slop = box_pair(box, {0, 1 - 1e-4 - 1e-8, 0});
    auto touching = shallow;
    check(solve(touching, roundoff_only).status == Status::Applied, "Zero slop solves the face to roundoff");
    check(generate_contact_manifold(box, box, relative_pose(touching)).status == ContactManifoldStatus::Indeterminate,
          "Zero slop can enter the SAT roundoff envelope");
    check(solve(with_slop).status == Status::Applied, "Default slop solves a penetrating face");
    const auto refresh = detect(with_slop, box, box);
    for (std::size_t i = 0; i < refresh.count; ++i)
        check(near(refresh.points[i].separation, -1e-4, 2e-11), "Default slop keeps a generated Box-Box contact");
}

void field_diagnostics() {
    Fixture f;
    f.b.mass_properties = MassProperties::box(2, {2, 4, 2}).value();
    f.b.angular_velocity = {1, 1, 0};
    f.b.accumulated_force = {2, -3, 4};
    f.b.accumulated_torque = {-0.0, 6, -2};
    single(f, {}, {1, -2, 0.3}, -0.1);
    const auto energy = [](const RigidBody& b) {
        return 0.5 * dot(b.angular_velocity, world_inertia(b) * b.angular_velocity);
    };
    const auto before = f;
    check(solve(f, zero_slop).status == Status::Applied, "Spinning anisotropic box is corrected");
    check(std::abs(energy(f.b) - energy(before.b)) > 1e-4, "Constant world spin permits rotational energy change");

    Fixture pair;
    pair.a.mass_properties = MassProperties::sphere(1, 1).value();
    pair.b.mass_properties = MassProperties::sphere(2, 1).value();
    pair.a.linear_velocity = {1, 0.3, 3};
    pair.b.linear_velocity = {4, -0.2, -1};
    single(pair, up, -up, -0.125);
    const auto momentum = [](const Fixture& trial) {
        return cross(trial.a.position, trial.a.mass_properties.mass() * trial.a.linear_velocity) +
               cross(trial.b.position, trial.b.mass_properties.mass() * trial.b.linear_velocity);
    };
    const Vec3 l0 = momentum(pair);
    const Vec3 expected = (0.125 / 1.5) * cross(up, pair.b.linear_velocity - pair.a.linear_velocity);
    check(solve(pair, zero_slop).status == Status::Applied, "Translating pair is corrected");
    check(near(momentum(pair) - l0, expected) && length(expected) > 0.1,
          "Orbital angular momentum changes by the analytic displacement term");
}

void failure_cases() {
    auto valid = eccentric(0.1, true);
    const auto expect = [](Fixture f, Status status, ManifoldPositionOptions options = {}, int iterations = 0) {
        const auto result = solve(f, options);
        check(result.status == status && result.iterations == iterations, "Boundary status and iteration count");
    };
    BodyBytes bytes{};
    std::memcpy(bytes.data(), &valid.a, sizeof(valid.a));
    const auto alias = resolve_contact_manifold_penetration(valid.a, valid.a, valid.manifold);
    check(alias.status == Status::InvalidInput && alias.iterations == 0, "Aliased rigid body rejected");
    verify_isolation(bytes, valid.a, false);
    for (std::size_t count : {0u, 5u}) {
        auto f = valid;
        f.manifold.count = count;
        expect(f, Status::InvalidInput);
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (double invalid : {2.0, nan, inf}) {
        auto f = valid;
        f.manifold.normal_a.y = invalid;
        expect(f, Status::InvalidInput);
        f = valid;
        f.b.orientation.w = invalid;
        expect(f, Status::InvalidInput);
    }
    for (double invalid : {nan, inf}) {
        for (auto field : {&RigidBody::position, &RigidBody::linear_velocity, &RigidBody::angular_velocity}) {
            auto f = valid;
            (f.b.*field).x = invalid;
            expect(f, Status::InvalidInput);
        }
        auto f = valid;
        f.manifold.points[0].local_point_a.x = invalid;
        expect(f, Status::InvalidInput);
        f = valid;
        f.manifold.points[0].local_point_b.z = invalid;
        expect(f, Status::InvalidInput);
        f = valid;
        f.manifold.points[0].separation = invalid;
        expect(f, Status::InvalidInput);
    }
    for (double invalid : {-1.0, nan, inf}) {
        expect(valid, Status::InvalidInput, {.slop = invalid});
        expect(valid, Status::InvalidInput, {.absolute_position_tolerance = invalid});
        expect(valid, Status::InvalidInput, {.relative_position_tolerance = invalid});
    }
    expect(valid, Status::InvalidInput, {.max_iterations = -1});
    auto wrong = valid;
    wrong.manifold.points[0].separation -= 0.01;
    expect(wrong, Status::InvalidInput);
    wrong = valid;
    wrong.manifold.points[0].local_point_a.x += 0.01;
    expect(wrong, Status::InvalidInput);
    auto trailing = valid;
    for (std::size_t i = 1; i < trailing.manifold.points.size(); ++i)
        trailing.manifold.points[i] = {{nan, inf, nan}, {inf, nan, inf}, nan};
    check(solve(trailing).status == Status::Applied, "Trailing invalid slots are ignored");

    for (unsigned dynamic_bodies : {0u, 1u, 2u}) {
        auto f = valid;
        if (dynamic_bodies < 2) f.a.mass_properties = {};
        if (dynamic_bodies < 1) f.b.mass_properties = {};
        for (double gap : {0.01, 0.0, -5e-5}) {
            single(f, {}, {}, gap);
            expect(f, Status::NoCorrection);
        }
        single(f, {}, {}, -0.01);
        if (dynamic_bodies == 0) expect(f, Status::NoConvergence);
    }
    expect(valid, Status::NoConvergence, {.max_iterations = 0});
    expect(valid, Status::NoConvergence, {.max_iterations = 1}, 1);
    Fixture tiny;
    tiny.b.mass_properties = MassProperties::sphere(1.0 / 3, 1).value();
    single(tiny, {}, {}, -2 * std::numeric_limits<double>::denorm_min());
    expect(tiny, Status::NumericalFailure, zero_slop);
    auto huge = valid;
    huge.a.position.x = -std::numeric_limits<double>::max();
    huge.b.position.x = std::numeric_limits<double>::max();
    expect(huge, Status::NumericalFailure);
    tiny.b.mass_properties = MassProperties::box(1e-300, {2, 2, 2}).value();
    single(tiny, {}, {1e10, -1, 0}, -0.05);
    expect(tiny, Status::NumericalFailure, zero_slop);
}

void symmetry_cases() {
    const auto entry = eccentric(0.1, true, true);
    auto base = entry;
    const auto expected = solve(base);
    check(expected.status == Status::Applied, "Reference for symmetry converges");
    auto reverse = swapped(entry);
    const auto reversed = solve(reverse);
    check(reversed.status == Status::Applied && reversed.iterations == expected.iterations &&
          near(reverse.a.position, base.b.position) && near(reverse.b.position, base.a.position) &&
          orientation_distance(reverse.a.orientation, base.b.orientation) <= roundoff &&
          orientation_distance(reverse.b.orientation, base.a.orientation) <= roundoff, "A/B swap equivariance");
    auto moved = entry;
    const Quat q = rotation({1, -2, 3}, 0.71);
    const Vec3 shift{1, -3, 2};
    const auto transform = [&](Vec3 v) { return shift + rotate(q, v); };
    for (auto* body : {&moved.a, &moved.b}) {
        body->position = transform(body->position);
        body->orientation = q * body->orientation;
    }
    const auto transformed = solve(moved);
    check(transformed.status == Status::Applied && transformed.iterations == expected.iterations &&
          near(moved.a.position, transform(base.a.position)) && near(moved.b.position, transform(base.b.position)) &&
          orientation_distance(moved.a.orientation, q * base.a.orientation) <= roundoff &&
          orientation_distance(moved.b.orientation, q * base.b.orientation) <= roundoff, "3D rigid-frame equivariance");

    auto clean = eccentric(0.1, false), dummy = clean;
    dummy.a.angular_velocity = {1e12, -1e12, 1e12};
    dummy.a.linear_velocity = {-1e12, 1e12, 1e12};
    const auto clean_result = solve(clean);
    const auto dummy_result = solve(dummy);
    check(clean_result.status == Status::Applied && dummy_result.status == Status::Applied &&
          clean_result.iterations == dummy_result.iterations &&
          std::memcmp(&clean.b.position, &dummy.b.position, sizeof(Vec3)) == 0 &&
          std::memcmp(&clean.b.orientation, &dummy.b.orientation, sizeof(Quat)) == 0,
          "Static dummy velocities do not affect the dynamic correction");
}

void translation_and_scale() {
    const Quat yaw = rotation(up, 37 * std::numbers::pi / 180);
    const Box box{{1, 0.5, 1}};
    const auto entry = box_pair(box, {0.125, 0.875, -0.0625}, yaw);
    check(entry.manifold.count == 4, "Far-origin fixture is a skewed four-point patch");
    auto base = entry;
    const auto expected = solve(base);
    check(expected.status == Status::Applied, "Origin patch converges");
    for (Vec3 shift : {Vec3{1e7, -2e7, 3e7}, Vec3{1e9, -0.7e9, 1.1e9}}) {
        auto f = entry;
        f.a.position = f.a.position + shift;
        f.b.position = f.b.position + shift;
        const auto result = solve(f);
        check(result.status == Status::Applied && result.iterations == expected.iterations &&
              std::memcmp(&f.a.orientation, &base.a.orientation, sizeof(Quat)) == 0 &&
              std::memcmp(&f.b.orientation, &base.b.orientation, sizeof(Quat)) == 0,
              "Far-origin sweep count and orientations are bit-identical");
        check(near(f.b.position - f.a.position, base.b.position - base.a.position,
                   2 * std::numeric_limits<double>::epsilon() * length(shift)),
              "Far-origin relative center shift agrees within world-coordinate roundoff");
    }

    auto scaled = [&](double length_scale) {
        const Box scaled_box{length_scale * box.half_extents()};
        return box_pair(scaled_box, length_scale * Vec3{0.125, 0.95, -0.0625}, yaw);
    };
    auto unit = scaled(1);
    check(solve(unit).status == Status::Applied, "Unit-scale patch converges");
    for (double length_scale : {1e-3, 1e3}) {
        auto f = scaled(length_scale);
        check(solve(f, {.slop = 1e-4 * length_scale}).status == Status::Applied &&
              near(f.a.position / length_scale, unit.a.position, 2e-11) &&
              near(f.b.position / length_scale, unit.b.position, 2e-11) &&
              orientation_distance(f.a.orientation, unit.a.orientation) < 2e-11 &&
              orientation_distance(f.b.orientation, unit.b.orientation) < 2e-11,
              "Geometrically scaled slop preserves normalized corrections");
    }
    auto small = scaled(1e-3);
    const auto fixed_slop = solve(small);
    check(fixed_slop.status == Status::NoCorrection && fixed_slop.iterations == 0,
          "Fixed slop is an absolute length and covers the smallest penetration");
}

double plane_gap(Box shape, const RigidBody& body) {
    const auto n = rotate(conjugate(body.orientation), up);
    const auto h = shape.half_extents();
    return body.position.y - (h.x * std::abs(n.x) + h.y * std::abs(n.y) + h.z * std::abs(n.z));
}

void stale_anchors() {
    const Box ground{{5, 0.5, 5}}, box{{1, 0.5, 0.5}};
    Fixture entry;
    entry.a.position = -0.5 * up;
    entry.b.mass_properties = MassProperties::box(2, 2 * box.half_extents()).value();
    entry.b.orientation = rotation(z_axis, -std::asin(0.055));
    entry.b.position.y = -0.1 - rotate(entry.b.orientation, {1, -0.5, 0}).y;
    entry.manifold = detect(entry, ground, box);
    auto stale = entry;
    stale.manifold.count = 0;
    for (std::size_t i = 0; i < entry.manifold.count; ++i) {
        const auto& p = entry.manifold.points[i];
        if (p.separation < -0.09) stale.manifold.points[stale.manifold.count++] = p;
    }
    check(stale.manifold.count == 2, "Only the penetrating right-edge anchors are saved");
    check(solve(stale, roundoff_only).status == Status::Applied, "Saved right-edge correction converges");
    for (std::size_t i = 0; i < stale.manifold.count; ++i)
        check(near(saved_gap(stale, i, up), 0, 8 * roundoff), "Corrected saved edge is feasible");
    const double actual = plane_gap(box, stale.b);
    check(near(actual, -0.0311, 1e-4), "Previously untracked left edge penetrates after the rotation");

    auto mixed = entry;
    mixed.manifold = {up, {}, 4};
    std::size_t i = 0;
    for (double x : {1.0, -1.0}) {
        for (double z : {-0.5, 0.5}) {
            const Vec3 local{x, -0.5, z};
            const Vec3 world = entry.b.position + rotate(entry.b.orientation, local);
            mixed.manifold.points[i++] = {{world.x, 0.5, world.z}, local, world.y};
        }
    }
    auto unprotected = stale;
    unprotected.manifold = mixed.manifold;
    check(mixed.manifold.points[2].separation > 0 && saved_gap(unprotected, 2, up) < -0.03,
          "An initially separated corner would rotate into penetration");
    check(solve(mixed, roundoff_only).status == Status::Applied, "Mixed-gap patch converges");
    for (std::size_t j = 0; j < mixed.manifold.count; ++j)
        check(saved_gap(mixed, j, up) >= -8 * roundoff, "Every mixed-gap anchor remains protected");

    const auto deepest = [](const ContactManifold& m) {
        double gap = m.points[0].separation;
        for (std::size_t j = 1; j < m.count; ++j) gap = std::min(gap, m.points[j].separation);
        return gap;
    };
    stale.manifold = detect(stale, ground, box);
    check(near(deepest(stale.manifold), actual, 8 * roundoff), "Fresh detection agrees with analytical support gap");
    check(solve(stale).status == Status::Applied, "One outer refresh corrects the other edge");
    check(near(plane_gap(box, stale.b), -1e-4, 1e-11) &&
          near(deepest(detect(stale, ground, box)), -1e-4, 1e-11),
          "Refreshed anchors recover the requested physical slop");
}

} // namespace

int main() {
    try {
        sphere_cases();
        nonlinear_cases();
        face_cases();
        qp_limit();
        field_diagnostics();
        failure_cases();
        symmetry_cases();
        translation_and_scale();
        stale_anchors();
    } catch (const std::exception& error) {
        check(false, error.what());
    }
    std::cout << checks - failures << '/' << checks << " manifold position checks passed\n";
    return failures == 0 ? 0 : 1;
}
