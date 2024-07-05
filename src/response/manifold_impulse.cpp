#include "physics/response/manifold_impulse.h"

#include "coulomb_block.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <numeric>

namespace physics::response {
namespace {

using dynamics::RigidBody;
using math::Mat3;
using math::Vec3;
using Status = ManifoldImpulseStatus;

using detail::Block;
using detail::Frame;
using detail::compliance;
using detail::cone_feasible;
using detail::contact_frame;
using detail::dot;
using detail::finite;
using detail::natural_residual;
using detail::next_contact_impulse;
using detail::norm;
using detail::roundoff;
using detail::solve2;
using detail::tangent;

constexpr std::size_t capacity = 4;

double magnitude(Vec3 a) { return std::max({std::abs(a.x), std::abs(a.y), std::abs(a.z)}); }

struct Velocity { Vec3 linear{}, angular{}; };
struct PairVelocity { Velocity a{}, b{}; };

Velocity velocity(const RigidBody& body, bool fixed) {
    return fixed ? Velocity{} : Velocity{body.linear_velocity, body.angular_velocity};
}

bool finite(Velocity v) { return finite(v.linear) && finite(v.angular); }
bool valid_body(const RigidBody& b, bool fixed) {
    return finite(b.position) && std::abs(norm_squared(b.orientation) - 1) <= roundoff && finite(velocity(b, fixed));
}
bool nonnegative(double x) { return std::isfinite(x) && x >= 0; }

struct Row {
    Vec3 a{}, b{}, initial{}, lambda{};
    Block k{};
    bool active{};
};

struct InverseMass { double linear; Mat3 angular; };

bool assemble(Row& row, const Frame& frame, const InverseMass& a, const InverseMass& b, bool frictional) {
    const std::array directions{frame.n, frame.t1, frame.t2};
    std::array<Vec3, 3> qa{}, qb{}, ia{}, ib{};
    const std::size_t dimensions = frictional ? 3 : 1;
    for (std::size_t i = 0; i < dimensions; ++i) {
        if (a.linear != 0) {
            qa[i] = cross(row.a, directions[i]);
            ia[i] = a.angular * qa[i];
        }
        if (b.linear != 0) {
            qb[i] = cross(row.b, directions[i]);
            ib[i] = b.angular * qb[i];
        }
        if (!(dot(qa[i], ia[i]) >= 0) || !(dot(qb[i], ib[i]) >= 0)) return false;
    }
    const auto entry = [&](std::size_t i, std::size_t j) {
        return (i == j ? a.linear + b.linear : 0.0) + dot(qa[i], ia[j]) + dot(qb[i], ib[j]);
    };
    auto& k = row.k;
    k.nn = entry(0, 0);
    if (!(k.nn > 0) || !std::isfinite(k.nn)) return false;
    if (!frictional) return true;
    k.nt = {entry(1, 0), entry(2, 0)};
    k.tt = {entry(1, 1), entry(2, 1), entry(2, 2)};
    if (!finite(k.nt) || !std::isfinite(k.tt.a) || !std::isfinite(k.tt.c) || !std::isfinite(k.tt.d) ||
        k.tt.a <= 0 || k.tt.d <= 0) return false;
    const auto coupling = solve2(k.tt, k.nt);
    if (!coupling) return false;
    k.coupling = *coupling;
    k.schur = k.nn - dot(k.nt, k.coupling);
    return k.schur > 0 && std::isfinite(k.schur);
}

double cross_product_scale(Vec3 w, Vec3 r) {
    return std::max({std::abs(w.y * r.z), std::abs(w.z * r.y), std::abs(w.z * r.x),
                     std::abs(w.x * r.z), std::abs(w.x * r.y), std::abs(w.y * r.x)});
}

Vec3 point_velocity(Velocity v, Vec3 r, double* scale) {
    const Vec3 spin = cross(v.angular, r), point = v.linear + spin;
    if (scale) {
        *scale = std::max({*scale, magnitude(v.linear), magnitude(spin), magnitude(point),
                           cross_product_scale(v.angular, r)});
    }
    return point;
}

Vec3 contact_speed(const PairVelocity& v, const Row& row, const Frame& frame, bool frictional, double* scale = nullptr) {
    const Vec3 a = point_velocity(v.a, row.a, scale), b = point_velocity(v.b, row.b, scale);
    return frame.coordinates(b - a, frictional);
}

void accumulate(Velocity& dv, const InverseMass& mass, Vec3 arm, Vec3 impulse) {
    if (mass.linear == 0) return;
    dv.linear = dv.linear + mass.linear * impulse;
    dv.angular = dv.angular + mass.angular * cross(arm, impulse);
}

Velocity with_increment(Velocity before, Velocity dv) {
    return {before.linear + dv.linear, before.angular + dv.angular};
}

} // namespace

ManifoldImpulseResult apply_contact_manifold_impulse(
    RigidBody& a, RigidBody& b, const geometry::ContactManifold& manifold, double friction,
    const ManifoldImpulseOptions& options) {
    const bool fixed_a = a.mass_properties.is_static(), fixed_b = b.mass_properties.is_static();
    if (&a == &b || !valid_body(a, fixed_a) || !valid_body(b, fixed_b) ||
        manifold.count == 0 || manifold.count > capacity ||
        !(std::abs(length_squared(manifold.normal_a) - 1) <= roundoff) || !nonnegative(friction) ||
        !nonnegative(options.absolute_velocity_tolerance) || !nonnegative(options.relative_velocity_tolerance) ||
        options.max_iterations < 0) return {Status::InvalidInput};
    const auto normal = normalized(rotate(a.orientation, manifold.normal_a));
    const Vec3 centers = b.position - a.position;
    if (!normal || !finite(centers)) return {};
    const Vec3 n = *normal;
    std::array<Row, capacity> rows{};
    bool active = false;
    for (std::size_t i = 0; i < manifold.count; ++i) {
        const auto& p = manifold.points[i];
        if (!finite(p.local_point_a) || !finite(p.local_point_b) || !std::isfinite(p.separation)) return {Status::InvalidInput};
        auto& row = rows[i];
        row.a = rotate(a.orientation, p.local_point_a);
        row.b = rotate(b.orientation, p.local_point_b);
        const Vec3 delta = centers + (row.b - row.a);
        const double gap = dot(delta, n);
        if (!finite(delta) || !std::isfinite(gap)) return {};
        const double scale = std::max({magnitude(centers), magnitude(row.a), magnitude(row.b), std::abs(p.separation)});
        const Vec3 tangent_offset = delta - gap * n;
        if (std::abs(gap - p.separation) > roundoff * scale || magnitude(tangent_offset) > roundoff * scale) {
            return {Status::InvalidInput};
        }
        row.active = gap <= 0;
        active |= row.active;
    }
    if ((fixed_a && fixed_b) || !active) return {Status::NoImpulse};

    // Shift both anchors to one compliance-weighted point so equal-and-opposite impulses conserve pair
    // angular momentum; higher compliance gets more weight, selecting the dynamic anchor against a static body.
    const double ca = compliance(a, fixed_a, n), cb = compliance(b, fixed_b, n);
    if (!std::isfinite(ca) || !std::isfinite(cb)) return {};
    const double scale_c = std::max(ca, cb);
    double theta = 0.5;
    if (scale_c > 0) {
        const double b_scaled = cb / scale_c;
        theta = b_scaled / (ca / scale_c + b_scaled);
    }
    const bool frictional = friction > 0;
    const Frame frame = contact_frame(n, frictional);
    const PairVelocity before{velocity(a, fixed_a), velocity(b, fixed_b)};
    double physical_scale = 0, initial_arithmetic = 0;
    bool closing = false;
    for (auto& row : rows) {
        if (!row.active) continue;
        const Vec3 delta = centers + (row.b - row.a);
        row.a = row.a + theta * delta;
        row.b = row.b - (1 - theta) * delta;
        if (!finite(row.a) || !finite(row.b)) return {};
        row.initial = contact_speed(before, row, frame, frictional, &initial_arithmetic);
        if (!finite(row.initial) || !std::isfinite(initial_arithmetic)) return {};
        closing |= row.initial.x < 0;
        physical_scale = std::max(physical_scale, std::abs(row.initial.x));
        if (frictional) physical_scale = std::max(physical_scale, norm(tangent(row.initial)));
    }
    if (!closing) return {Status::NoImpulse};
    const InverseMass mass_a{a.mass_properties.inverse_mass(), dynamics::world_inverse_inertia(a)};
    const InverseMass mass_b{b.mass_properties.inverse_mass(), dynamics::world_inverse_inertia(b)};
    for (auto& row : rows) {
        if (row.active && !assemble(row, frame, mass_a, mass_b, frictional)) return {};
    }
    const double fixed_tolerance = options.absolute_velocity_tolerance + options.relative_velocity_tolerance * physical_scale;
    if (!std::isfinite(fixed_tolerance)) return {};

    PairVelocity dv{};
    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        for (auto& row : rows) {
            if (!row.active) continue;
            const Vec3 w = row.initial + contact_speed(dv, row, frame, frictional);
            const auto next = next_contact_impulse(row.k, w, row.lambda, friction);
            if (!next) return {};
            // Apply the impulse increment so decreasing normal load can retract prior impulse.
            const Vec3 change = *next - row.lambda;
            Vec3 impulse = change.x * n;
            if (frictional) impulse = impulse + frame.tangential(change);
            accumulate(dv.a, mass_a, row.a, -impulse);
            accumulate(dv.b, mass_b, row.b, impulse);
            if (!finite(dv.a) || !finite(dv.b)) return {};
            row.lambda = *next;
        }
        const PairVelocity after{with_increment(before.a, dv.a), with_increment(before.b, dv.b)};
        if (!finite(after.a) || !finite(after.b)) return {};
        std::array<Vec3, capacity> actual{};
        double arithmetic = initial_arithmetic, residual = 0;
        bool has_impulse = false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            if (!row.active) continue;
            actual[i] = contact_speed(after, row, frame, frictional, &arithmetic);
            const auto metrics = natural_residual(row.k, row.lambda, actual[i], friction);
            if (!metrics) return {};
            residual = std::max(residual, metrics->value);
            arithmetic = std::max(arithmetic, metrics->impulse_speed);
            has_impulse |= row.lambda.x > 0;
        }
        const double tolerance = fixed_tolerance + roundoff * arithmetic;
        if (!std::isfinite(tolerance)) return {};
        if (residual > tolerance) continue;
        if (!has_impulse) return {Status::NoImpulse, iteration + 1};

        ManifoldImpulseResult result{Status::Applied, iteration + 1};
        // Discrete kinetic-energy change is lambda dot midpoint(w_initial, w_actual);
        // reject net positive contact work exceeding the velocity tolerance.
        double work = 0, total_impulse = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            if (!row.active) continue; // All inactive and tail result slots stay zero.
            if (!cone_feasible(row.lambda, friction)) return {};
            work += row.lambda.x * std::midpoint(row.initial.x, actual[i].x);
            if (frictional) {
                work += dot(tangent(row.lambda), {std::midpoint(row.initial.y, actual[i].y),
                                                  std::midpoint(row.initial.z, actual[i].z)});
            }
            total_impulse += length(row.lambda);
            const Vec3 tangent_impulse = frictional && row.lambda.x > 0 ? frame.tangential(row.lambda) : Vec3{};
            if (!finite(tangent_impulse)) return {};
            result.impulses[i] = {row.lambda.x, tangent_impulse};
        }
        if (!std::isfinite(work) || !std::isfinite(total_impulse) ||
            (work > 0 && work / total_impulse > tolerance)) return {};
        if (!fixed_a) {
            a.linear_velocity = after.a.linear;
            a.angular_velocity = after.a.angular;
        }
        if (!fixed_b) {
            b.linear_velocity = after.b.linear;
            b.angular_velocity = after.b.angular;
        }
        return result;
    }
    return {Status::NoConvergence, options.max_iterations};
}

} // namespace physics::response
