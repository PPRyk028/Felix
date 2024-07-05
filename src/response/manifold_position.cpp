#include "physics/response/manifold_position.h"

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
#include <limits>
#include <optional>

namespace physics::response {
namespace {

using dynamics::RigidBody;
using geometry::ContactPoint;
using math::Quat;
using math::Vec3;
using Status = ManifoldPositionStatus;

constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
// Cap per-contact angular steps [rad] to keep linearized Jacobians valid; clamped sweeps cannot converge.
constexpr double max_step_angle = 0.25;
constexpr std::size_t capacity = 4;

bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
double magnitude(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
bool nonnegative(double x) { return x >= 0 && std::isfinite(x); }

bool valid_body(const RigidBody& b, bool fixed) {
    return finite(b.position) && std::abs(norm_squared(b.orientation) - 1) <= roundoff &&
           (fixed || (finite(b.linear_velocity) && finite(b.angular_velocity)));
}

struct Candidate {
    Quat orientation;
    Vec3 displacement{};
    double inverse_mass;
    Vec3 local_inverse_inertia;
};

Vec3 angular_response(const Candidate& body, Vec3 axis) {
    if (body.inverse_mass == 0) return {};
    const auto rotation = math::to_mat3(body.orientation);
    return (rotation * math::Mat3::diagonal(body.local_inverse_inertia) * transpose(rotation)) * axis;
}

struct Row {
    Vec3 angular_a, angular_b;
    double gap, diagonal, arm_scale;
};

std::optional<Row> evaluate(const Candidate& a, const Candidate& b, Vec3 centers, const ContactPoint& point, Vec3 n) {
    const Vec3 ra = rotate(a.orientation, point.local_point_a), rb = rotate(b.orientation, point.local_point_b);
    const Vec3 delta = (centers + (b.displacement - a.displacement)) + (rb - ra);
    const double gap = dot(delta, n);
    if (!finite(delta) || !std::isfinite(gap)) return {};
    const Vec3 axis_a = a.inverse_mass == 0 ? Vec3{} : cross(ra, n);
    const Vec3 axis_b = b.inverse_mass == 0 ? Vec3{} : cross(rb, n);
    const Vec3 angular_a = angular_response(a, axis_a), angular_b = angular_response(b, axis_b);
    const double term_a = dot(axis_a, angular_a), term_b = dot(axis_b, angular_b);
    const double diagonal = a.inverse_mass + b.inverse_mass + term_a + term_b;
    if (!(term_a >= 0) || !(term_b >= 0) || !(diagonal > 0) || !std::isfinite(diagonal)) return {};
    return Row{angular_a, angular_b, gap, diagonal, std::max(magnitude(ra), magnitude(rb))};
}

bool apply_step(Candidate& body, double multiplier, Vec3 n, Vec3 phi, double angle) {
    if (body.inverse_mass == 0) return true;
    const Vec3 displacement = body.displacement + (body.inverse_mass * multiplier) * n;
    if (!finite(displacement)) return false;
    Quat increment{};
    if (angle != 0) {
        const Vec3 imaginary = (std::sin(0.5 * angle) / angle) * phi;
        increment = {std::cos(0.5 * angle), imaginary.x, imaginary.y, imaginary.z};
    }
    const auto orientation = normalized(increment * body.orientation);
    if (!orientation) return false;
    body.orientation = *orientation;
    body.displacement = displacement;
    return true;
}

} // namespace

ManifoldPositionResult resolve_contact_manifold_penetration(
    RigidBody& a, RigidBody& b, const geometry::ContactManifold& manifold, const ManifoldPositionOptions& options) {
    const bool fixed_a = a.mass_properties.is_static(), fixed_b = b.mass_properties.is_static();
    if (&a == &b || !valid_body(a, fixed_a) || !valid_body(b, fixed_b) ||
        manifold.count == 0 || manifold.count > capacity ||
        !(std::abs(length_squared(manifold.normal_a) - 1) <= roundoff) ||
        !nonnegative(options.slop) || !nonnegative(options.absolute_position_tolerance) ||
        !nonnegative(options.relative_position_tolerance) || options.max_iterations < 0) return {Status::InvalidInput};
    const auto normal = normalized(rotate(a.orientation, manifold.normal_a));
    const Vec3 centers = b.position - a.position;
    if (!normal || !finite(centers)) return {};
    const Vec3 n = *normal;
    const double center_scale = magnitude(centers);
    double local_scale = options.slop, initial_violation = 0;
    for (std::size_t i = 0; i < manifold.count; ++i) {
        const auto& p = manifold.points[i];
        if (!finite(p.local_point_a) || !finite(p.local_point_b) || !std::isfinite(p.separation)) return {Status::InvalidInput};
        const Vec3 ra = rotate(a.orientation, p.local_point_a), rb = rotate(b.orientation, p.local_point_b);
        const Vec3 delta = centers + (rb - ra);
        const double gap = dot(delta, n);
        if (!finite(delta) || !std::isfinite(gap)) return {};
        const double point_scale = std::max({center_scale, magnitude(ra), magnitude(rb), std::abs(p.separation)});
        if (std::abs(gap - p.separation) > roundoff * point_scale ||
            magnitude(delta - gap * n) > roundoff * point_scale) return {Status::InvalidInput};
        const double violation = -gap - options.slop;
        if (!std::isfinite(violation)) return {};
        initial_violation = std::max(initial_violation, violation);
        local_scale = std::max(local_scale, point_scale);
    }
    if (initial_violation == 0) return {Status::NoCorrection};
    if (fixed_a && fixed_b) return {Status::NoConvergence};
    const double fixed_tol = options.absolute_position_tolerance + options.relative_position_tolerance * initial_violation;
    if (!std::isfinite(fixed_tol)) return {};

    Candidate ca{a.orientation, {}, a.mass_properties.inverse_mass(), a.mass_properties.local_inverse_inertia_diagonal()};
    Candidate cb{b.orientation, {}, b.mass_properties.inverse_mass(), b.mass_properties.local_inverse_inertia_diagonal()};
    // Re-evaluate from the entry center difference throughout the solve.
    std::array<double, capacity> lambda{};
    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        bool step_clamped = false;
        for (std::size_t i = 0; i < manifold.count; ++i) {
            const auto row = evaluate(ca, cb, centers, manifold.points[i], n);
            if (!row) return {};
            const double violation = row->gap + options.slop;
            const double quotient = violation / row->diagonal;
            if (!std::isfinite(quotient)) return {};
            // Reject an active correction that makes no forward progress or has excessive division roundoff
            // on a subnormal penetration violation.
            if (violation < 0 && lambda[i] == 0 &&
                (!(-quotient > 0) || (std::fpclassify(violation) == FP_SUBNORMAL &&
                 std::abs(std::fma(row->diagonal, -quotient, violation)) > roundoff * std::abs(violation)))) return {};
            double next = std::max(0.0, lambda[i] - quotient);
            if (!std::isfinite(next)) return {};
            double delta = next - lambda[i];
            if (delta == 0) continue;
            Vec3 phi_a = -delta * row->angular_a, phi_b = delta * row->angular_b;
            double angle_a = length(phi_a), angle_b = length(phi_b);
            if (!std::isfinite(angle_a) || !std::isfinite(angle_b)) return {};
            const double max_angle = std::max(angle_a, angle_b);
            if (max_angle > max_step_angle) {
                const double scale = max_step_angle / max_angle;
                delta *= scale;
                phi_a = scale * phi_a;
                phi_b = scale * phi_b;
                angle_a *= scale;
                angle_b *= scale;
                next = lambda[i] + delta;
                step_clamped = true;
            }
            if (!apply_step(ca, -delta, n, phi_a, angle_a) ||
                !apply_step(cb, delta, n, phi_b, angle_b)) return {};
            lambda[i] = next;
        }

        double residual = 0;
        double arithmetic = std::max({local_scale, magnitude(ca.displacement), magnitude(cb.displacement)});
        bool has_positive_lambda = false;
        for (std::size_t i = 0; i < manifold.count; ++i) {
            const auto row = evaluate(ca, cb, centers, manifold.points[i], n);
            if (!row) return {};
            const double primal = row->gap + options.slop, dual = row->diagonal * lambda[i];
            if (!std::isfinite(primal) || !std::isfinite(dual)) return {};
            residual = std::max(residual, std::abs(std::min(primal, dual)));
            arithmetic = std::max({arithmetic, row->arm_scale, dual});
            has_positive_lambda |= lambda[i] > 0;
        }
        const double tolerance = fixed_tol + roundoff * arithmetic;
        if (!std::isfinite(tolerance)) return {};
        if (step_clamped || residual > tolerance) continue;
        // Rotations are path dependent even when every multiplier returns to zero.
        if (!has_positive_lambda) return {};

        const Vec3 next_a = fixed_a ? a.position : a.position + ca.displacement;
        const Vec3 next_b = fixed_b ? b.position : b.position + cb.displacement;
        if (!finite(next_a) || !finite(next_b)) return {};
        if (!fixed_a) {
            a.position = next_a;
            a.orientation = ca.orientation;
        }
        if (!fixed_b) {
            b.position = next_b;
            b.orientation = cb.orientation;
        }
        return {Status::Applied, iteration + 1};
    }
    return {Status::NoConvergence, options.max_iterations};
}

} // namespace physics::response
