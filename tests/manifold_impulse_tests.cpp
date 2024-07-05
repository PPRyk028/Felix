#include "physics/response/manifold_impulse.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"
#include "physics/response/normal_impulse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string_view>
#include <variant>

namespace {
using namespace physics::dynamics;
using namespace physics::geometry;
using namespace physics::math;
using namespace physics::response;
using Status = ManifoldImpulseStatus;

constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double roundoff = 64 * eps;
constexpr double pi = std::numbers::pi;
constexpr Vec3 up{0, 1, 0}, x_axis{1, 0, 0}, z_axis{0, 0, 1};
int checks = 0;

void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

double magnitude(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
bool near(double a, double b, double tol = roundoff) { return std::abs(a - b) <= tol; }
bool near(Vec3 a, Vec3 b, double tol = roundoff) {
    return near(a.x, b.x, tol) && near(a.y, b.y, tol) && near(a.z, b.z, tol);
}

struct Fixture { RigidBody a{}, b{}; ContactManifold manifold{}; };
using Bytes = std::array<unsigned char, sizeof(RigidBody)>;

Bytes bytes(const RigidBody& body) {
    Bytes copy;
    std::memcpy(copy.data(), &body, copy.size());
    return copy;
}

void verify_state(const RigidBody& body, const Bytes& original, bool may_change_velocity) {
    auto after = bytes(body);
    if (may_change_velocity && !body.mass_properties.is_static()) {
        std::memcpy(after.data() + offsetof(RigidBody, linear_velocity),
                    original.data() + offsetof(RigidBody, linear_velocity), sizeof(Vec3));
        std::memcpy(after.data() + offsetof(RigidBody, angular_velocity),
                    original.data() + offsetof(RigidBody, angular_velocity), sizeof(Vec3));
    }
    check(std::memcmp(after.data(), original.data(), after.size()) == 0, "Body bytes change only for applied dynamic velocities");
}

ManifoldImpulseResult apply(Fixture& f, double mu, ManifoldImpulseOptions options = {}) {
    const auto a = bytes(f.a), b = bytes(f.b);
    const auto result = apply_contact_manifold_impulse(f.a, f.b, f.manifold, mu, options);
    const bool applied = result.status == Status::Applied;
    verify_state(f.a, a, applied);
    verify_state(f.b, b, applied);
    for (std::size_t i = 0; i < result.impulses.size(); ++i) {
        if (!applied || i >= f.manifold.count) {
            check(result.impulses[i].normal == 0 && near(result.impulses[i].tangent, {}, 0),
                  "Nonapplied and trailing impulses are exactly zero");
        }
    }
    return result;
}

Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    check(q.has_value(), "Fixture rotation is valid");
    return *q;
}

MassProperties box_mass(Vec3 half, double mass = 1) {
    const auto value = MassProperties::box(mass, 2 * half);
    check(value.has_value(), "Representable box inertia");
    return *value;
}

MassProperties sphere_mass(double mass = 1) {
    const auto value = MassProperties::sphere(mass, 1);
    check(value.has_value(), "Representable sphere inertia");
    return *value;
}

MassProperties mass_for(const ConvexShape& shape, double mass) {
    if (const auto* box = std::get_if<Box>(&shape)) return box_mass(box->half_extents(), mass);
    return sphere_mass(mass); // These fixtures use unit spheres.
}

Fixture generated(const ConvexShape& a, const ConvexShape& b, const Transform& pose, double mass_b = 1) {
    Fixture f;
    const auto patch = generate_contact_manifold(a, b, pose);
    check(patch.status == ContactManifoldStatus::Generated && patch.manifold, "Production geometry yields a manifold");
    f.manifold = *patch.manifold;
    f.a.mass_properties = mass_for(a, 1);
    f.b.mass_properties = mass_for(b, mass_b);
    f.b.position = pose.translation;
    f.b.orientation = pose.rotation;
    f.b.linear_velocity = -f.manifold.normal_a;
    return f;
}

Fixture box_patch(Vec3 half_a, Vec3 half_b, Transform pose, std::size_t count, double mass_b = 1) {
    auto f = generated(Box{half_a}, Box{half_b}, pose, mass_b);
    check(f.manifold.count == count, "Expected production box manifold size");
    return f;
}

Fixture edge_patch() {
    return box_patch({1, 0.25, 0.35}, {0.9, 0.3, 0.23},
                     {{-0.4, 0.8, -0.3}, rotation({0, 0.3, -0.8}, 0.9)}, 1);
}

Fixture line_patch() {
    return box_patch({0.4 + 0.5 * std::sqrt(0.5), 0.5, 2}, {0.5, 0.2, 5e-16},
                     {{0.4, 0.69, 0.4}, rotation(up, pi / 4)}, 2);
}

Fixture face_patch(double yaw = 0, double mass_b = 1) {
    const Vec3 h{0.5, 0.5, 0.5};
    // These offsets remain representable after translating by tens of millions.
    return box_patch(h, h, {{0.125, 0.875, -0.0625}, rotation(up, yaw)}, 4, mass_b);
}

Fixture edge_on_ground(Vec3 half, Vec3 arm, Vec3 velocity, Quat q = {}) {
    Fixture f;
    f.b.mass_properties = box_mass(half);
    f.b.orientation = q;
    f.b.position = -rotate(q, arm);
    f.b.linear_velocity = velocity;
    f.manifold = {up, {ContactPoint{{}, arm, 0}}, 1};
    return f;
}

Vec3 world_normal(const Fixture& f) { return *normalized(rotate(f.a.orientation, f.manifold.normal_a)); }
Vec3 point_speed(const RigidBody& body, Vec3 arm) {
    return body.mass_properties.is_static() ? Vec3{} : body.linear_velocity + cross(body.angular_velocity, arm);
}

double kinetic_change(const RigidBody& a, const RigidBody& b) {
    if (a.mass_properties.is_static()) return 0;
    const Vec3 dv = b.linear_velocity - a.linear_velocity, dw = b.angular_velocity - a.angular_velocity;
    return dot(a.mass_properties.mass() * (a.linear_velocity + 0.5 * dv), dv) +
           dot(world_inertia(a) * (a.angular_velocity + 0.5 * dw), dw);
}

struct Audit { double work{}, energy{}, tolerance{}; };

// Independent world-space recomputation: use the world inertia trace for the
// moderate-scale fixtures and an arbitrary orthonormal basis for the diagonal.
Audit verify_contact_law(const Fixture& before, const Fixture& after, const ManifoldImpulseResult& result,
                         double mu, double energy_tol = 8 * roundoff) {
    check(result.status == Status::Applied, "Contact-law audit requires an applied solution");
    const Vec3 n = world_normal(before);
    const Vec3 t1 = *normalized(cross(n, std::abs(n.z) < 0.8 ? z_axis : x_axis)), t2 = cross(n, t1);
    const Mat3 ia = world_inverse_inertia(before.a), ib = world_inverse_inertia(before.b);
    const auto compliance = [&](Mat3 i) { return i(0, 0) + i(1, 1) + i(2, 2) - dot(n, i * n); };
    const double ca = compliance(ia), cb = compliance(ib);
    const double theta = cb / (ca + cb);
    const double inv_mass = before.a.mass_properties.inverse_mass() + before.b.mass_properties.inverse_mass();
    double physical = 0, arithmetic = 0, residual = 0, work = 0, normal_work = 0, total = 0;
    const auto operands = [&](const RigidBody& body, Vec3 arm) {
        if (body.mass_properties.is_static()) return;
        const Vec3 w = body.angular_velocity;
        arithmetic = std::max({arithmetic, magnitude(body.linear_velocity), magnitude(cross(w, arm)),
            magnitude(point_speed(body, arm)), std::abs(w.x * arm.y), std::abs(w.x * arm.z),
            std::abs(w.y * arm.x), std::abs(w.y * arm.z), std::abs(w.z * arm.x), std::abs(w.z * arm.y)});
    };
    for (std::size_t i = 0; i < before.manifold.count; ++i) {
        const auto& p = before.manifold.points[i];
        const Vec3 a = rotate(before.a.orientation, p.local_point_a), b = rotate(before.b.orientation, p.local_point_b);
        const Vec3 delta = (before.b.position - before.a.position) + (b - a);
        const auto& lambda = result.impulses[i];
        if (dot(delta, n) > 0) {
            check(lambda.normal == 0 && near(lambda.tangent, {}, 0), "Positive-gap impulse is exactly zero");
            continue;
        }
        const Vec3 ra = a + theta * delta, rb = b - (1 - theta) * delta;
        const auto k = [&](Vec3 d) {
            const Vec3 qa = cross(ra, d), qb = cross(rb, d);
            return inv_mass + dot(qa, ia * qa) + dot(qb, ib * qb);
        };
        const Vec3 u = point_speed(before.b, rb) - point_speed(before.a, ra);
        const Vec3 w = point_speed(after.b, rb) - point_speed(after.a, ra);
        const double un = dot(u, n), wn = dot(w, n);
        const Vec3 ut = u - un * n, wt = w - wn * n;
        const double normal_speed = k(n) * lambda.normal;
        const double radius = mu * lambda.normal;
        check(lambda.normal >= 0 && std::abs(dot(lambda.tangent, n)) <= roundoff * length(lambda.tangent) &&
              length(lambda.tangent) <= radius * (1 + 2 * roundoff), "Feasible world friction impulse");
        if (mu == 0) check(near(lambda.tangent, {}, 0), "Frictionless tangent is exactly zero");
        residual = std::max(residual, std::abs(std::min(wn, normal_speed)));
        physical = std::max(physical, std::abs(un));
        arithmetic = std::max(arithmetic, normal_speed);
        if (mu > 0) {
            const double kt = 0.5 * (k(t1) + k(t2));
            const Vec3 scaled = kt * lambda.tangent, trial = scaled - wt;
            const double h = length(trial);
            const Vec3 projection = radius == 0 ? Vec3{} : h <= kt * radius ? trial : (kt * radius / h) * trial;
            residual = std::max(residual, length(scaled - projection));
            physical = std::max(physical, length(ut));
            arithmetic = std::max(arithmetic, length(scaled));
        }
        operands(before.a, ra);
        operands(before.b, rb);
        operands(after.a, ra);
        operands(after.b, rb);
        work += 0.5 * (lambda.normal * (un + wn) + dot(lambda.tangent, ut + wt));
        if (mu == 0) normal_work += 0.5 * lambda.normal * un;
        total += std::hypot(lambda.normal, length(lambda.tangent));
    }
    const double tol = 1e-10 * physical + roundoff * arithmetic;
    check(residual <= tol + 2 * roundoff * physical, "Independent full-manifold Coulomb residual meets the velocity tolerance");
    const double energy = kinetic_change(before.a, after.a) + kinetic_change(before.b, after.b);
    check(work <= tol * total && near(energy, work, energy_tol), "Stored incremental kinetic change matches nonpositive contact work");
    if (mu == 0) check(near(energy, normal_work, energy_tol + tol * total),
                       "Frictionless impact energy equals half impulse times incoming normal speed");
    return {work, energy, tol};
}

void verify_momentum(const Fixture& before, const Fixture& after, double tol = 8 * roundoff) {
    if (before.a.mass_properties.is_static() || before.b.mass_properties.is_static()) return;
    const Vec3 da = before.a.mass_properties.mass() * (after.a.linear_velocity - before.a.linear_velocity);
    const Vec3 db = before.b.mass_properties.mass() * (after.b.linear_velocity - before.b.linear_velocity);
    check(near(da + db, {}, tol), "Total linear momentum conserved");
    const Vec3 spin = world_inertia(before.a) * (after.a.angular_velocity - before.a.angular_velocity) +
                      world_inertia(before.b) * (after.b.angular_velocity - before.b.angular_velocity);
    const Vec3 local = spin + cross(before.b.position - before.a.position, db);
    const Vec3 world = local + cross(before.a.position, da + db);
    check(near(local, {}, tol) &&
          near(world, {}, tol + 8 * roundoff * magnitude(before.a.position) * (magnitude(da) + magnitude(db))),
          "Common application point conserves total angular momentum about the world origin");
}

void compare_normal(Fixture before, double tolerance = 8 * roundoff) {
    auto actual = before;
    const auto result = apply(actual, 0);
    const auto legacy = apply_normal_contact_impulse(before.a, before.b, {before.manifold.normal_a, before.manifold.points[0]});
    const bool same_status = (result.status == Status::Applied && legacy.status == NormalImpulseStatus::Applied) ||
        (result.status == Status::NoImpulse && legacy.status == NormalImpulseStatus::NoImpulse) ||
        (result.status == Status::InvalidInput && legacy.status == NormalImpulseStatus::InvalidInput) ||
        (result.status == Status::NumericalFailure && legacy.status == NormalImpulseStatus::NumericalFailure);
    check(same_status && near(result.impulses[0].tangent, {}, 0), "One frictionless row matches the legacy normal status and zero tangent");
    if (result.status == Status::Applied) {
        check(near(result.impulses[0].normal, legacy.impulse, tolerance) &&
              near(actual.a.linear_velocity, before.a.linear_velocity, tolerance) &&
              near(actual.a.angular_velocity, before.a.angular_velocity, tolerance) &&
              near(actual.b.linear_velocity, before.b.linear_velocity, tolerance) &&
              near(actual.b.angular_velocity, before.b.angular_velocity, tolerance), "Normal impulse and both velocities agree with legacy");
    }
}

void frictionless_compatibility() {
    const Box box{{0.5, 0.5, 0.5}};
    const Sphere sphere{1};
    for (bool touching : {false, true}) {
        for (bool fixed : {false, true}) {
            auto ss = generated(sphere, sphere, {(touching ? 2.0 : 1.8) * up, {}});
            auto bs = generated(box, sphere, {(touching ? 1.5 : 1.3) * up, {}});
            auto sb = generated(sphere, box, {(touching ? 1.5 : 1.3) * up, {}});
            auto edge = edge_patch();
            if (touching) {
                // Box-Box SAT intentionally gives Indeterminate at exact
                // touching. Move the already generated edge anchors together.
                auto& p = edge.manifold.points[0];
                edge.b.position = -(rotate(edge.b.orientation, p.local_point_b) - p.local_point_a);
                p.separation = 0;
            }
            for (auto* f : {&ss, &bs, &sb, &edge}) {
                if (fixed) f->a.mass_properties = {};
                compare_normal(*f);
                f->b.linear_velocity = world_normal(*f);
                compare_normal(*f);
            }
        }
    }
    for (bool both_dynamic : {false, true}) {
        for (bool axial : {false, true}) {
            const Quat q = rotation({1, 2, -3}, 0.35);
            Fixture f;
            f.a.mass_properties = box_mass({0.5, 0.5, 0.5}, 1.5);
            if (both_dynamic) f.b.mass_properties = sphere_mass();
            f.a.orientation = f.b.orientation = q;
            f.b.position = rotate(q, {1, 0.2, 0});
            const auto contact = generate_contact_manifold(box, Sphere{0.65}, relative_transform({{}, q}, {f.b.position, q}));
            check(contact.status == ContactManifoldStatus::Generated && contact.manifold, "Cancellation fixture has a current contact");
            f.manifold = *contact.manifold;
            const Vec3 arm = rotate(q, f.manifold.points[0].local_point_a);
            f.a.angular_velocity = axial ? 1e10 * arm : rotate(q, {0, 0, 5e8});
            f.a.linear_velocity = axial ? rotate(q, x_axis) : rotate(q, {1e8 + 1, -2.5e8, 0});
            check(magnitude(f.a.angular_velocity) > 1e8 && magnitude(point_speed(f.a, arm)) < 2, "Point speed cancels large operands");
            compare_normal(f, 8 * roundoff * magnitude(f.a.angular_velocity));
        }
    }
    Fixture long_arm;
    long_arm.b.mass_properties = sphere_mass(1.0 / 3.0);
    long_arm.b.linear_velocity = -x_axis;
    long_arm.b.angular_velocity = {1e200, 0, 0};
    long_arm.a.linear_velocity = {1e12, -2e12, 3e12};
    const Vec3 r{1e200, 0, 0};
    long_arm.manifold = {x_axis, {ContactPoint{r, r, 0}}, 1};
    compare_normal(long_arm);
    auto actual = long_arm;
    check(apply(actual, 0).status == Status::Applied && near(actual.b.linear_velocity, {}) &&
          near(actual.b.angular_velocity, long_arm.b.angular_velocity, 0), "Parallel long arm skips unused tangential inertia");
}

void analytical_regimes() {
    for (std::size_t i = 0; i < 3; ++i) {
        auto f = i == 0 ? edge_on_ground({1, 2, 1}, {1, -2, 0}, {-20, -1, 0}) :
                 i == 1 ? edge_on_ground({1, 1, 1}, {1, -1, 0}, {10, -1, 0}) :
                          edge_on_ground({1.5, 2.5, 2.5}, {1.5, -2.5, -2.5}, {20, -1, -8},
                                         rotation(z_axis, -0.01) * rotation(x_axis, -1.2));
        constexpr std::array coefficients{1.5, 5.0 / 3, 1.2};
        const double mu = coefficients[i];
        const auto before = f;
        const auto result = apply(f, mu);
        check(result.status == Status::Applied && result.iterations == 1, "Coupled edge, plateau and physical corner converge in one iteration");
        check(verify_contact_law(before, f, result, mu, 128 * roundoff).energy < 0, "Each analytical closing contact dissipates energy");
        const auto impulse = result.impulses[0];
        if (i == 0) {
            check(near(impulse.normal, 5.0 / 17) && near(impulse.tangent, (15.0 / 34) * x_axis),
                  "Coupled block resolves the known split-PGS limit cycle");
        } else if (i == 1) {
            check(near(impulse.normal, 35.0 / 8) && near(impulse.tangent, -(53.0 / 8) * x_axis),
                  "Self-wedging plateau selects the certified stick root");
        } else {
            check(near(impulse.normal, 4.228310090, 5e-9) &&
                  near(point_speed(f.b, rotate(f.b.orientation, f.manifold.points[0].local_point_b)),
                                                          {}, 64 * roundoff), "Three-root box selects the sticking solution");
        }
    }
    const Sphere sphere{1};
    for (double mu : {1.0, 0.2}) {
        auto f = generated(Box{{5, 0.5, 5}}, sphere, {{0, 1.3, 0}, {}});
        f.a.mass_properties = {};
        f.b.linear_velocity = {1, -1, 0};
        const auto before = f;
        const auto result = apply(f, mu);
        check(result.status == Status::Applied && result.iterations == 1 && near(result.impulses[0].normal, 1), "Penetrating sphere resolves in one sweep");
        const double tangential = mu == 1 ? -2.0 / 7 : -0.2;
        check(near(result.impulses[0].tangent, tangential * x_axis) && near(f.b.linear_velocity, (1 + tangential) * x_axis) &&
              near(f.b.angular_velocity, (2.5 * tangential) * z_axis), "Static partner selects the dynamic sphere's exact rolling radius");
        verify_contact_law(before, f, result, mu);
    }
    auto f = generated(sphere, sphere, {1.8 * up, {}});
    f.b.linear_velocity = {1, -1, 0};
    const auto before = f;
    const auto result = apply(f, 1);
    check(result.status == Status::Applied && near(result.impulses[0].normal, 0.5) &&
          near(result.impulses[0].tangent, (-20.0 / 121) * x_axis), "Penetrating dynamic spheres use the shorter common lever arms");
    verify_momentum(before, f);
    verify_contact_law(before, f, result, 1);
    auto touching = generated(sphere, sphere, {2 * up, {}});
    touching.b.linear_velocity = {1, -1, 0};
    const auto exact = apply(touching, 1);
    check(exact.status == Status::Applied && near(exact.impulses[0].tangent, (-1.0 / 7) * x_axis) &&
          !near(exact.impulses[0].tangent, result.impulses[0].tangent), "Dynamic sphere sticking impulse varies with penetration");

    Fixture continuum;
    continuum.b.mass_properties = box_mass({0.5, 0.5, 0.5});
    continuum.b.position = 0.5 * up;
    continuum.b.linear_velocity = -up;
    continuum.b.angular_velocity.y = 4;
    continuum.manifold.normal_a = up;
    continuum.manifold.count = 3;
    for (std::size_t i = 0; i < 3; ++i) {
        const double x = (static_cast<double>(i) - 1) / 2;
        continuum.manifold.points[i] = {{x, 0, 0}, {x, -0.5, 0}, 0};
    }
    for (double mu : {0.0, 1.0}) {
        auto solved = continuum;
        const auto selected = apply(solved, mu);
        verify_contact_law(continuum, solved, selected, mu, 128 * roundoff);
        if (mu > 0) {
            const double alpha = selected.impulses[0].normal;
            check(near(alpha, 2.0 / 9, 1e-9) && near(selected.impulses[2].normal, alpha, 1e-9) &&
                  near(selected.impulses[1].normal, 1 - 2 * alpha, 1e-9) &&
                  near(solved.b.angular_velocity, (4 - 6 * alpha) * up, 1e-9),
                  "Fixed sweep order selects a certified member of the three-row velocity continuum");
        }
    }
}

void multi_contact_regimes() {
    auto difficult_line = line_patch();
    difficult_line.b.angular_velocity.y = 0.5;
    const auto exhausted = apply(difficult_line, 0.35);
    check(exhausted.status == Status::NoConvergence && exhausted.iterations == 256,
          "Thin yawing two-point manifold can exhaust the default sweep budget atomically");
    for (auto base : {line_patch(), face_patch(), face_patch(37 * pi / 180)}) {
        for (int regime = 0; regime < 4; ++regime) {
            auto f = base;
            constexpr std::array<double, 4> coefficients{0, 0.8, 0.15, 0.35};
            const double mu = regime == 3 && f.manifold.count == 2 ? 0.002 : coefficients[static_cast<std::size_t>(regime)];
            if (regime == 1) f.b.linear_velocity = {0.05, -1, 0.02};
            if (regime == 2) f.b.linear_velocity = {1.4, -1, 0.3};
            if (regime == 3) f.b.angular_velocity.y = 0.5;
            const auto before = f;
            const auto result = apply(f, mu);
            if (result.status != Status::Applied) {
                std::cerr << "Regime " << regime << ", " << f.manifold.count << " points, status "
                          << static_cast<int>(result.status) << ", iterations " << result.iterations << '\n';
            }
            check(result.status == Status::Applied, "Production two- and four-point regimes converge");
            const auto audit = verify_contact_law(before, f, result, mu, 128 * roundoff);
            check(audit.energy < 0, "Production contact regimes dissipate energy");
            if (regime == 1) {
                bool interior = false;
                for (std::size_t i = 0; i < f.manifold.count; ++i) {
                    const auto& p = result.impulses[i];
                    interior |= p.normal > 0 && length(p.tangent) < 0.8 * p.normal - roundoff;
                }
                check(interior, "Slow oblique impact has a resolved interior sticking impulse");
            }
            if (regime == 2) {
                bool slipping = false;
                for (std::size_t i = 0; i < f.manifold.count; ++i) {
                    const auto& p = result.impulses[i];
                    slipping |= p.normal > 0 && near(length(p.tangent), 0.15 * p.normal);
                }
                check(slipping, "Fast oblique impact reaches the friction disk boundary");
            }
            if (regime == 3) {
                check(std::abs(f.b.angular_velocity.y - f.a.angular_velocity.y) < 0.4999,
                      "Friction reduces relative yaw");
            }
            verify_momentum(before, f);
        }
    }
    auto f = face_patch();
    auto& p = f.manifold.points[0];
    p.local_point_a = p.local_point_a - 0.25 * up;
    p.separation += 0.25;
    f.b.linear_velocity.x = 1;
    const auto before = f;
    const auto result = apply(f, 0.2);
    verify_contact_law(before, f, result, 0.2);
    check(p.separation > 0 && result.impulses[0].normal == 0 && near(result.impulses[0].tangent, {}, 0),
          "Mixed gaps resolve while the positive-gap row stays zero");
}

Fixture transformed(Fixture f, Quat q, Vec3 t) {
    for (RigidBody* body : {&f.a, &f.b}) {
        body->position = t + rotate(q, body->position);
        body->orientation = q * body->orientation;
        body->linear_velocity = rotate(q, body->linear_velocity);
        body->angular_velocity = rotate(q, body->angular_velocity);
    }
    return f;
}

Fixture swapped(Fixture f) {
    const Vec3 n = world_normal(f);
    std::swap(f.a, f.b);
    f.manifold.normal_a = rotate(conjugate(f.a.orientation), -n);
    for (std::size_t i = 0; i < f.manifold.count; ++i) {
        std::swap(f.manifold.points[i].local_point_a, f.manifold.points[i].local_point_b);
    }
    return f;
}

void conservation_and_symmetry() {
    auto before = face_patch(37 * pi / 180, 4);
    before.b.linear_velocity = {1.25, -1, 0.5};
    before.b.angular_velocity = {0.04, 0.14, -0.03};
    constexpr double mu = 0.25;
    auto result_state = before;
    const auto base = apply(result_state, mu);
    const auto audit = verify_contact_law(before, result_state, base, mu);
    verify_momentum(before, result_state);
    const Vec3 far{1e7, -2e7, 3e7};
    const auto distant = transformed(before, {}, far);
    auto distant_after = distant;
    const auto distant_result = apply(distant_after, mu);
    verify_contact_law(distant, distant_after, distant_result, mu);
    verify_momentum(distant, distant_after);
    check(near(distant_after.b.linear_velocity, result_state.b.linear_velocity, 0) &&
          near(distant_after.b.angular_velocity, result_state.b.angular_velocity, 0),
          "Far translation does not change relative-delta response");
    const Quat q = rotation({1, 2, -3}, 0.71);
    const auto moved = transformed(before, q, {0.4, 1.2, -2});
    auto moved_after = moved;
    const auto moved_result = apply(moved_after, mu);
    const auto moved_audit = verify_contact_law(moved, moved_after, moved_result, mu);
    const auto expected = transformed(result_state, q, {0.4, 1.2, -2});
    const double drift = 8 * roundoff * (base.iterations + 1);
    check(near(moved_after.a.linear_velocity, expected.a.linear_velocity, drift) &&
          near(moved_after.a.angular_velocity, expected.a.angular_velocity, drift) &&
          near(moved_after.b.linear_velocity, expected.b.linear_velocity, drift) &&
          near(moved_after.b.angular_velocity, expected.b.angular_velocity, drift) &&
          near(moved_audit.energy, audit.energy, drift), "Rigid-frame rotation preserves velocities and energy");
    const auto reverse = swapped(moved);
    auto reverse_after = reverse;
    const auto reversed = apply(reverse_after, mu);
    verify_contact_law(reverse, reverse_after, reversed, mu);
    check(near(reverse_after.a.linear_velocity, moved_after.b.linear_velocity, drift) &&
          near(reverse_after.b.linear_velocity, moved_after.a.linear_velocity, drift) &&
          near(reverse_after.a.angular_velocity, moved_after.b.angular_velocity, drift) &&
          near(reverse_after.b.angular_velocity, moved_after.a.angular_velocity, drift), "Body swap exchanges final velocities");
    for (std::size_t i = 0; i < before.manifold.count; ++i) {
        check(near(moved_result.impulses[i].normal, base.impulses[i].normal, drift) &&
              near(moved_result.impulses[i].tangent, rotate(q, base.impulses[i].tangent), drift) &&
              near(reversed.impulses[i].normal, moved_result.impulses[i].normal, drift) &&
              near(reversed.impulses[i].tangent, -moved_result.impulses[i].tangent, drift),
              "Frame rotation and swap transform individual world impulses");
    }

    // Equal masses and velocity offsets on the same binary grid separate
    // contact-space work from cancellation in the two absolute energies.
    before.a.mass_properties = before.b.mass_properties;
    result_state = before;
    const auto unboosted = apply(result_state, mu);
    verify_contact_law(before, result_state, unboosted, mu);
    const Vec3 boost{1e8, -2e8, 3e8};
    auto incoming = before;
    incoming.a.linear_velocity = incoming.a.linear_velocity + boost;
    incoming.b.linear_velocity = incoming.b.linear_velocity + boost;
    auto outgoing = incoming;
    const auto boosted = apply(outgoing, mu);
    check(boosted.iterations > 1 && unboosted.iterations > 1, "Boost regression exercises multiple increment-space sweeps");
    const double boost_tol = 8 * roundoff * magnitude(boost);
    const auto boosted_audit = verify_contact_law(incoming, outgoing, boosted, mu, boost_tol);
    check(boosted_audit.energy < 0 && boosted_audit.work < 0, "Boosted stored velocities still dissipate contact work");
    verify_momentum(incoming, outgoing, boost_tol);
    check(near(outgoing.a.linear_velocity - incoming.a.linear_velocity,
               result_state.a.linear_velocity - before.a.linear_velocity, boost_tol) &&
          near(outgoing.b.linear_velocity - incoming.b.linear_velocity,
               result_state.b.linear_velocity - before.b.linear_velocity, boost_tol) &&
          near(outgoing.a.angular_velocity, result_state.a.angular_velocity, boost_tol) &&
          near(outgoing.b.angular_velocity, result_state.b.angular_velocity, boost_tol), "Co-moving boost preserves velocity increments");
    for (std::size_t i = 0; i < incoming.manifold.count; ++i) {
        check(near(boosted.impulses[i].normal, unboosted.impulses[i].normal, boost_tol) &&
              near(boosted.impulses[i].tangent, unboosted.impulses[i].tangent, boost_tol), "Co-moving boost preserves each impulse");
    }
}

void randomized_regression() {
    const Box box{{0.65, 0.65, 0.65}};
    const Sphere sphere{1};
    constexpr int samples = 128;
    std::mt19937 engine(0xB048A);
    const auto rand = [&]() { return static_cast<double>(engine()) / std::mt19937::max(); };
    int applied = 0, unavailable = 0, no_convergence = 0, numerical = 0;
    for (int i = 0; i < samples; ++i) {
        const ConvexShape a = i % 4 < 2 ? ConvexShape{sphere} : ConvexShape{box};
        const ConvexShape b = i % 2 == 0 ? ConvexShape{sphere} : ConvexShape{box};
        const Transform pose{{0.5 * rand() - 0.25, 0.90 + 0.25 * rand(), 0.5 * rand() - 0.25},
                             rotation({1, 2 * rand() - 1, 2 * rand() - 1}, 2 * rand())};
        const auto geometry = generate_contact_manifold(a, b, pose);
        if (geometry.status != ContactManifoldStatus::Generated) {
            ++unavailable;
            continue;
        }
        Fixture f;
        f.manifold = *geometry.manifold;
        f.a.mass_properties = i % 3 == 0 ? MassProperties{} : mass_for(a, 0.7 + rand());
        f.b.mass_properties = mass_for(b, 0.7 + rand());
        f.b.position = pose.translation;
        f.b.orientation = pose.rotation;
        f.b.linear_velocity = -world_normal(f) + Vec3{0.5 * rand(), 0, 0.5 * rand()};
        f.b.angular_velocity = {0.2 * rand(), 0.2 * rand(), -0.2 * rand()};
        f = transformed(f, rotation({1, -2, 3}, 2 * rand()), {0.3, -0.4, 0.08});
        const auto before = f;
        const double mu = 2 * rand();
        const auto result = apply(f, mu);
        check(result.status == Status::Applied || result.status == Status::NoConvergence ||
              result.status == Status::NumericalFailure, "Valid approaching random fixtures have a solver outcome");
        if (result.status == Status::Applied) {
            const double drift = 8 * roundoff * (result.iterations + 1);
            verify_contact_law(before, f, result, mu, drift);
            verify_momentum(before, f, drift);
            ++applied;
        } else if (result.status == Status::NoConvergence) ++no_convergence;
        else ++numerical;
        if (before.manifold.count == 1) compare_normal(before);
    }
    check(applied >= 104, "Seeded stress suite exercises applied responses across shape pairs");
    std::cout << "Random impacts applied/not generated/no convergence/numerical failure: "
              << applied << '/' << unavailable << '/' << no_convergence << '/' << numerical << '\n';
}

void isolation_and_failures() {
    auto baseline = face_patch();
    baseline.a.mass_properties = {};
    baseline.b.linear_velocity = {1.2, -1, 0.3};
    auto clean = baseline;
    const auto base = apply(clean, 0.25);
    auto loaded = baseline;
    loaded.a.linear_velocity = {1e12, -2e12, 3e12};
    loaded.a.angular_velocity = {2e12, 3e12, -1e12};
    loaded.a.accumulated_force = {1, 2, 3};
    loaded.a.accumulated_torque = {4, 5, -6};
    loaded.b.accumulated_force = {7, 8, 9};
    loaded.b.accumulated_torque = {-2, 1, 8};
    const auto dummy = apply(loaded, 0.25);
    check(base.status == Status::Applied && dummy.status == base.status && dummy.iterations == base.iterations &&
          near(loaded.b.linear_velocity, clean.b.linear_velocity, 0) && near(loaded.b.angular_velocity, clean.b.angular_velocity, 0),
          "Static stored velocities and either body's loads do not enter the solver");
    for (std::size_t i = 0; i < base.impulses.size(); ++i) {
        check(dummy.impulses[i].normal == base.impulses[i].normal && near(dummy.impulses[i].tangent, base.impulses[i].tangent, 0),
              "Stored static motion and loads preserve all impulse bits");
    }

    const auto invalid = [](Fixture f, double mu = 0.25, ManifoldImpulseOptions o = {}) {
        check(apply(f, mu, o).status == Status::InvalidInput, "Invalid input is byte-exact and zero impulse");
    };
    auto f = baseline;
    const auto snapshot = bytes(f.b);
    const auto alias = apply_contact_manifold_impulse(f.b, f.b, f.manifold, 0);
    check(alias.status == Status::InvalidInput && alias.impulses[0].normal == 0 && near(alias.impulses[0].tangent, {}, 0),
          "Aliased dynamic body is invalid");
    verify_state(f.b, snapshot, false);
    for (std::size_t count : {0u, 5u}) {
        f = baseline;
        f.manifold.count = count;
        invalid(f);
    }
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {-1.0, nan, inf}) {
        invalid(baseline, bad);
        invalid(baseline, 0, {.absolute_velocity_tolerance = bad});
        invalid(baseline, 0, {.relative_velocity_tolerance = bad});
    }
    invalid(baseline, 0.25, {.max_iterations = -1});
    for (Vec3 normal : {2 * up, Vec3{nan, 1, 0}, Vec3{0, 1, inf}}) {
        f = baseline;
        f.manifold.normal_a = normal;
        invalid(f);
    }
    f = baseline;
    f.b.orientation.w *= 2;
    invalid(f);
    for (double bad : {nan, inf}) {
        f = baseline;
        f.b.position.x = bad;
        invalid(f);
        f = baseline;
        f.b.linear_velocity.y = bad;
        invalid(f);
        f = baseline;
        f.b.angular_velocity.z = bad;
        invalid(f);
        f = baseline;
        f.manifold.points[0].local_point_b.x = bad;
        invalid(f);
    }
    f = baseline;
    f.manifold.points[0].separation -= 0.01;
    invalid(f);
    f = baseline;
    f.manifold.points[0].local_point_a.x += 0.01;
    invalid(f);
    f = edge_patch();
    f.manifold.points[1] = {{nan, inf, 0}, {}, inf};
    check(apply(f, 0.2).status == Status::Applied, "Trailing slots are ignored");
    f = baseline;
    f.b.mass_properties = {};
    check(apply(f, 0.25).status == Status::NoImpulse, "Two static bodies return no impulse");
    f = baseline;
    f.b.position.y += 0.25;
    for (auto& p : f.manifold.points) p.separation += 0.25;
    check(apply(f, 0.25).status == Status::NoImpulse, "Positive gaps are inactive");
    for (double speed : {0.0, 0.5}) {
        f = baseline;
        f.b.linear_velocity = {1, speed, 0};
        check(apply(f, 0.25).status == Status::NoImpulse, "Separating and grazing contact do not activate friction");
    }
    for (int iterations : {0, 1}) {
        f = face_patch(37 * pi / 180, 4);
        f.b.linear_velocity = {1, -1, 0.4};
        const auto result = apply(f, 0.25, {.max_iterations = iterations});
        check(result.status == Status::NoConvergence && result.iterations == iterations, "Sweep exhaustion is atomic");
    }

    const double tiny = std::numeric_limits<double>::denorm_min();
    for (double closing : {tiny, 2 * tiny}) {
        Fixture subnormal;
        subnormal.b.mass_properties = sphere_mass(1.0 / 3);
        subnormal.b.linear_velocity = -closing * up;
        subnormal.manifold = {up, {}, 1};
        compare_normal(subnormal);
        check(apply(subnormal, 0).status == Status::NumericalFailure, "Subnormal normal correction cannot be represented");
    }
    f = face_patch();
    f.a.linear_velocity = std::numeric_limits<double>::max() * up;
    f.b.linear_velocity = -f.a.linear_velocity;
    check(apply(f, 0.25).status == Status::NumericalFailure, "Overflowing relative speed is atomic");
    f = edge_on_ground({1e-150, 1e-150, 1e-150}, {1e-150, -1e-150, 0}, -1e160 * up);
    check(apply(f, 0).status == Status::NumericalFailure, "Overflowing angular update is atomic");
    f = {};
    f.b.mass_properties = sphere_mass();
    f.b.linear_velocity = {1, -2, 0};
    f.manifold = {up, {}, 1};
    check(apply(f, std::numeric_limits<double>::max()).status == Status::NumericalFailure, "Overflowing friction radius is atomic");
}

} // namespace

int main() {
    frictionless_compatibility();
    analytical_regimes();
    multi_contact_regimes();
    conservation_and_symmetry();
    randomized_regression();
    isolation_and_failures();
    std::cout << "manifold_impulse_tests: " << checks << " checks passed\n";
}
