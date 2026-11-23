#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"
#include "physics/response/normal_impulse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>

namespace {
using namespace physics::math;
using physics::dynamics::MassProperties;
using physics::dynamics::RigidBody;
using physics::dynamics::world_inertia;
using physics::dynamics::world_inverse_inertia;
using physics::geometry::ContactPoint;
using physics::response::NormalImpulseStatus;
using physics::response::apply_normal_contact_impulse;

constexpr std::size_t capacity = 4;
constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
using Vector = std::array<double, capacity>;
using Matrix = std::array<Vector, capacity>;
using Order = std::array<std::size_t, capacity>;

struct ManifoldInput {
    Vec3 normal_a{};
    std::array<ContactPoint, capacity> points{};
    std::size_t count = 0;
};

struct SolverOptions {
    double absolute_velocity_tolerance = 0.0;
    double relative_velocity_tolerance = 1e-10;
    int max_iterations = 256;
    Order order{0, 1, 2, 3};
};

enum class SolverStatus { Applied, NoImpulse, NoConvergence, InvalidInput, NumericalFailure };

struct Velocity { Vec3 linear{}, angular{}; };

struct SolverResult {
    SolverStatus status = SolverStatus::NumericalFailure;
    int iterations = 0;
    Vector impulses{};
    double residual = 0.0;
    Velocity candidate_a{}, candidate_b{};
};

double magnitude(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finite(Velocity v) {
    return finite(v.linear) && finite(v.angular);
}

bool valid_body(const RigidBody& body) {
    return finite(body.position) && std::abs(norm_squared(body.orientation) - 1.0) <= roundoff &&
           (body.mass_properties.is_static() || (finite(body.linear_velocity) && finite(body.angular_velocity)));
}

Velocity physical_velocity(const RigidBody& body) {
    return body.mass_properties.is_static() ? Velocity{} : Velocity{body.linear_velocity, body.angular_velocity};
}

bool valid_options(const SolverOptions& options, std::size_t count) {
    if (!(options.absolute_velocity_tolerance >= 0.0 && options.relative_velocity_tolerance >= 0.0) ||
        !std::isfinite(options.absolute_velocity_tolerance) ||
        !std::isfinite(options.relative_velocity_tolerance) || options.max_iterations < 0) {
        return false;
    }
    unsigned seen = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t index = options.order[i];
        if (index >= count || (seen & (1u << index))) return false;
        seen |= 1u << index;
    }
    return true;
}

double cross_product_scale(Vec3 angular, Vec3 arm) {
    return std::max({std::abs(angular.y * arm.z), std::abs(angular.z * arm.y),
                     std::abs(angular.z * arm.x), std::abs(angular.x * arm.z),
                     std::abs(angular.x * arm.y), std::abs(angular.y * arm.x)});
}

double point_velocity_scale(Velocity velocity, Vec3 arm, Vec3 rotational, Vec3 combined) {
    return std::max({magnitude(velocity.linear), magnitude(rotational),
                     cross_product_scale(velocity.angular, arm), magnitude(combined)});
}

double velocity_tolerance(const SolverOptions& options, double contact_scale, double arithmetic_scale) {
    return options.absolute_velocity_tolerance + options.relative_velocity_tolerance * contact_scale +
           roundoff * arithmetic_scale;
}

struct ContactRow {
    Vec3 arm_a{}, arm_b{}, ang_a{}, ang_b{};
    double diagonal = 0.0;
    bool active = false;
};

// Update only temporary velocities until the full manifold satisfies complementarity.
SolverResult velocity_pgs(RigidBody& a, RigidBody& b, const ManifoldInput& manifold,
                          const SolverOptions& options = {}) {
    constexpr SolverResult invalid{SolverStatus::InvalidInput};
    const std::size_t count = manifold.count;
    if (&a == &b || count == 0 || count > capacity || !valid_options(options, count) ||
        !valid_body(a) || !valid_body(b) ||
        !(std::abs(length_squared(manifold.normal_a) - 1.0) <= roundoff)) {
        return invalid;
    }
    const Vec3 normal = rotate(a.orientation, manifold.normal_a);
    const Vec3 centers = b.position - a.position;
    std::array<ContactRow, capacity> rows{};
    for (std::size_t i = 0; i < count; ++i) {
        const auto& point = manifold.points[i];
        if (!finite(point.local_point_a) || !finite(point.local_point_b) ||
            !std::isfinite(point.separation)) return invalid;
        auto& row = rows[i];
        row.arm_a = rotate(a.orientation, point.local_point_a);
        row.arm_b = rotate(b.orientation, point.local_point_b);
        const Vec3 delta = centers + (row.arm_b - row.arm_a);
        const double gap = dot(delta, normal);
        if (!finite(delta) || !std::isfinite(gap)) return {};
        const double scale = std::max({magnitude(centers), magnitude(row.arm_a),
                                       magnitude(row.arm_b), std::abs(point.separation)});
        if (std::abs(gap - point.separation) > roundoff * scale ||
            magnitude(delta - gap * normal) > roundoff * scale) return invalid;
        row.active = gap <= 0.0;
    }

    const bool fixed_a = a.mass_properties.is_static(), fixed_b = b.mass_properties.is_static();
    constexpr SolverResult no_impulse{SolverStatus::NoImpulse};
    if (fixed_a && fixed_b) return no_impulse;
    const Velocity before_a = physical_velocity(a), before_b = physical_velocity(b);
    Velocity cur_a = before_a, cur_b = before_b;
    const auto evaluate_speed = [&](const ContactRow& row, double* scale = nullptr) {
        const Vec3 rot_a = cross(cur_a.angular, row.arm_a), rot_b = cross(cur_b.angular, row.arm_b);
        const Vec3 va = cur_a.linear + rot_a, vb = cur_b.linear + rot_b;
        if (scale != nullptr) {
            *scale = std::max({*scale, point_velocity_scale(cur_a, row.arm_a, rot_a, va),
                               point_velocity_scale(cur_b, row.arm_b, rot_b, vb)});
        }
        return dot(vb - va, normal);
    };
    double contact_scale = 0.0, initial_arithmetic_scale = 0.0, residual = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!rows[i].active) continue;
        const double speed = evaluate_speed(rows[i], &initial_arithmetic_scale);
        if (!std::isfinite(speed) || !std::isfinite(initial_arithmetic_scale)) return {};
        contact_scale = std::max(contact_scale, std::abs(speed));
        residual = std::max(residual, -speed);
    }
    if (residual == 0.0) return no_impulse;

    const double inv_a = a.mass_properties.inverse_mass(), inv_b = b.mass_properties.inverse_mass();
    const Mat3 inertia_a = world_inverse_inertia(a), inertia_b = world_inverse_inertia(b);
    for (std::size_t i = 0; i < count; ++i) {
        auto& row = rows[i];
        if (!row.active) continue;
        const Vec3 qa = fixed_a ? Vec3{} : cross(row.arm_a, normal);
        const Vec3 qb = fixed_b ? Vec3{} : cross(row.arm_b, normal);
        row.ang_a = inertia_a * qa;
        row.ang_b = inertia_b * qb;
        const double term_a = dot(qa, row.ang_a), term_b = dot(qb, row.ang_b);
        row.diagonal = inv_a + inv_b + term_a + term_b;
        if (term_a < 0.0 || term_b < 0.0 || !std::isfinite(row.diagonal) || row.diagonal <= 0.0) return {};
    }

    SolverResult result{SolverStatus::NoConvergence};
    while (result.iterations < options.max_iterations) {
        ++result.iterations;
        for (std::size_t step = 0; step < count; ++step) {
            const std::size_t i = options.order[step];
            const auto& row = rows[i];
            if (!row.active) continue;
            const double next = result.impulses[i] - evaluate_speed(row) / row.diagonal;
            if (!std::isfinite(next)) return {};
            const double projected = std::max(0.0, next);
            const double delta = projected - result.impulses[i];
            result.impulses[i] = projected;
            cur_a.linear = cur_a.linear - (delta * inv_a) * normal;
            cur_a.angular = cur_a.angular - delta * row.ang_a;
            cur_b.linear = cur_b.linear + (delta * inv_b) * normal;
            cur_b.angular = cur_b.angular + delta * row.ang_b;
            if (!finite(cur_a) || !finite(cur_b)) return {};
        }
        residual = 0.0;
        double arithmetic_scale = initial_arithmetic_scale;
        for (std::size_t i = 0; i < count; ++i) {
            if (!rows[i].active) continue;
            const double speed = evaluate_speed(rows[i], &arithmetic_scale);
            const double impulse_speed = rows[i].diagonal * result.impulses[i];
            if (!std::isfinite(speed) || !std::isfinite(impulse_speed)) return {};
            residual = std::max(residual, std::abs(std::min(speed, impulse_speed)));
        }
        const double tolerance = velocity_tolerance(options, contact_scale, arithmetic_scale);
        if (!std::isfinite(tolerance)) return {};
        if (residual <= tolerance) {
            result.status = result.impulses == Vector{} ? SolverStatus::NoImpulse : SolverStatus::Applied;
            if (result.status == SolverStatus::Applied) {
                if (!fixed_a) {
                    a.linear_velocity = cur_a.linear;
                    a.angular_velocity = cur_a.angular;
                }
                if (!fixed_b) {
                    b.linear_velocity = cur_b.linear;
                    b.angular_velocity = cur_b.angular;
                }
            }
            break;
        }
    }
    result.residual = residual;
    result.candidate_a = cur_a;
    result.candidate_b = cur_b;
    return result;
}

struct MatrixSystem {
    Matrix k{};
    Vector u{};
    std::size_t count = 0;
    unsigned eligible = 0;
};

// Independent Jacobian assembly for valid fixtures. Speed here uses Jv.
MatrixSystem make_system(const RigidBody& a, const RigidBody& b, const ManifoldInput& manifold) {
    MatrixSystem system{{}, {}, manifold.count};
    const Vec3 n = rotate(a.orientation, manifold.normal_a);
    const auto va = physical_velocity(a), vb = physical_velocity(b);
    const Mat3 ia = world_inverse_inertia(a), ib = world_inverse_inertia(b);
    const double inverse_mass = a.mass_properties.inverse_mass() + b.mass_properties.inverse_mass();
    std::array<Vec3, capacity> qa{}, qb{};
    for (std::size_t i = 0; i < system.count; ++i) {
        const auto& point = manifold.points[i];
        const Vec3 ra = rotate(a.orientation, point.local_point_a);
        const Vec3 rb = rotate(b.orientation, point.local_point_b);
        if (dot((b.position - a.position) + (rb - ra), n) > 0.0) continue;
        system.eligible |= 1u << i;
        qa[i] = cross(ra, n);
        qb[i] = cross(rb, n);
        system.u[i] = dot(vb.linear - va.linear, n) + (dot(qb[i], vb.angular) - dot(qa[i], va.angular));
    }
    for (std::size_t i = 0; i < system.count; ++i) {
        if (!(system.eligible & (1u << i))) continue;
        for (std::size_t j = 0; j <= i; ++j) {
            if (!(system.eligible & (1u << j))) continue;
            system.k[j][i] = system.k[i][j] =
                inverse_mass + dot(qa[i], ia * qa[j]) + dot(qb[i], ib * qb[j]);
        }
    }
    return system;
}

struct MatrixResidual {
    double residual = 0, arithmetic_scale = 0;
};

double initial_speed_scale(const MatrixSystem& system) {
    double scale = 0.0;
    for (std::size_t i = 0; i < system.count; ++i) {
        if (system.eligible & (1u << i)) scale = std::max(scale, std::abs(system.u[i]));
    }
    return scale;
}

MatrixResidual matrix_residual(const MatrixSystem& system, const Vector& lambda) {
    MatrixResidual result;
    for (std::size_t i = 0; i < system.count; ++i) {
        if (!(system.eligible & (1u << i))) continue;
        double speed = system.u[i], operands = std::abs(speed);
        for (std::size_t j = 0; j < system.count; ++j) {
            const double term = system.k[i][j] * lambda[j];
            speed += term;
            operands += std::abs(term);
        }
        if (!std::isfinite(speed) || !std::isfinite(operands)) {
            return {std::numeric_limits<double>::infinity(), 0.0};
        }
        result.residual = std::max(result.residual, std::abs(std::min(speed, system.k[i][i] * lambda[i])));
        result.arithmetic_scale = std::max(result.arithmetic_scale, operands);
    }
    return result;
}

// Set stop_on_convergence to false to inspect an exact number of sweeps.
SolverResult matrix_pgs_reference(const MatrixSystem& system, const SolverOptions& options,
                                  bool stop_on_convergence = true) {
    SolverResult result{SolverStatus::NoConvergence};
    auto metrics = matrix_residual(system, result.impulses);
    if (!std::isfinite(metrics.residual)) return {};
    if (stop_on_convergence && metrics.residual == 0.0) return {SolverStatus::NoImpulse};
    const double contact_scale = initial_speed_scale(system);
    while (result.iterations < options.max_iterations) {
        ++result.iterations;
        for (std::size_t step = 0; step < system.count; ++step) {
            const std::size_t i = options.order[step];
            if (!(system.eligible & (1u << i))) continue;
            double speed = system.u[i];
            for (std::size_t j = 0; j < system.count; ++j) speed += system.k[i][j] * result.impulses[j];
            const double next = result.impulses[i] - speed / system.k[i][i];
            if (!std::isfinite(next)) return {};
            result.impulses[i] = std::max(0.0, next);
        }
        metrics = matrix_residual(system, result.impulses);
        const double tolerance = velocity_tolerance(options, contact_scale, metrics.arithmetic_scale);
        if (!std::isfinite(metrics.residual) || !std::isfinite(tolerance)) return {};
        result.status = metrics.residual > tolerance ? SolverStatus::NoConvergence :
            result.impulses == Vector{} ? SolverStatus::NoImpulse : SolverStatus::Applied;
        if (stop_on_convergence && result.status != SolverStatus::NoConvergence) break;
    }
    result.residual = metrics.residual;
    return result;
}

struct Factor {
    Matrix ld{};
    Order indices{};
    Vector scale{};
    std::size_t size = 0, rank = 0;
};

// Diagonals of each selected PSD principal submatrix must be finite and positive.
Factor equilibrated_ldlt(const Matrix& k, std::size_t count, unsigned mask) {
    Factor factor;
    for (std::size_t i = 0; i < count; ++i) {
        if (!(mask & (1u << i))) continue;
        factor.indices[factor.size++] = i;
        factor.scale[i] = std::sqrt(k[i][i]);
    }
    auto& ld = factor.ld;
    for (std::size_t i = 0; i < factor.size; ++i) {
        const std::size_t a = factor.indices[i];
        ld[i][i] = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            const std::size_t b = factor.indices[j];
            const auto scales = std::minmax(factor.scale[a], factor.scale[b]);
            ld[j][i] = ld[i][j] = (k[a][b] / scales.second) / scales.first;
        }
    }
    for (std::size_t i = 0; i < factor.size; ++i) {
        std::size_t pivot = i;
        for (std::size_t j = i + 1; j < factor.size; ++j) {
            if (ld[j][j] > ld[pivot][pivot]) pivot = j;
        }
        std::swap(ld[i], ld[pivot]);
        for (auto& row : ld) std::swap(row[i], row[pivot]);
        std::swap(factor.indices[i], factor.indices[pivot]);
        const double d = ld[i][i];
        if (d <= roundoff) break;
        ++factor.rank;
        for (std::size_t j = i + 1; j < factor.size; ++j) ld[j][i] /= d;
        for (std::size_t j = i + 1; j < factor.size; ++j) {
            for (std::size_t l = j; l < factor.size; ++l) {
                ld[j][l] = ld[l][j] = ld[l][j] - ld[l][i] * d * ld[j][i];
            }
        }
    }
    return factor;
}

Vector equilibrated_pivots(const Matrix& k, std::size_t count) {
    const auto factor = equilibrated_ldlt(k, count, (1u << count) - 1u);
    Vector pivots{};
    for (std::size_t i = 0; i < factor.size && i <= factor.rank; ++i) pivots[i] = factor.ld[i][i];
    return pivots;
}

std::optional<Vector> active_set_reference(const MatrixSystem& system) {
    // Prefer including independent weak rows before testing their omission
    // against a global velocity tolerance.
    const double contact_scale = initial_speed_scale(system);
    for (unsigned next = 1u << system.count; next > 0;) {
        const unsigned mask = --next;
        if (mask & ~system.eligible) continue;
        const auto factor = equilibrated_ldlt(system.k, system.count, mask);
        if (factor.rank != factor.size) continue;
        Vector solution{}, lambda{};
        for (std::size_t i = 0; i < factor.size; ++i) {
            const std::size_t index = factor.indices[i];
            solution[i] = -system.u[index] / factor.scale[index];
            for (std::size_t j = 0; j < i; ++j) solution[i] -= factor.ld[i][j] * solution[j];
        }
        for (std::size_t i = 0; i < factor.size; ++i) solution[i] /= factor.ld[i][i];
        for (std::size_t i = factor.size; i-- > 0;) {
            for (std::size_t j = i + 1; j < factor.size; ++j) solution[i] -= factor.ld[j][i] * solution[j];
            const std::size_t index = factor.indices[i];
            lambda[index] = solution[i] / factor.scale[index];
        }
        if (!std::all_of(lambda.begin(), lambda.end(), [](double v) { return v >= 0.0 && std::isfinite(v); })) continue;
        const auto metrics = matrix_residual(system, lambda);
        if (metrics.residual <= roundoff * std::max(contact_scale, metrics.arithmetic_scale)) return lambda;
    }
    // PSD permits reducing a complementary solution along a null direction to
    // a basic feasible support; singular active subsets need not be inverted.
    return std::nullopt;
}

double kinetic_change(const RigidBody& before, Velocity after) {
    if (before.mass_properties.is_static()) return 0.0;
    const Vec3 dv = after.linear - before.linear_velocity, dw = after.angular - before.angular_velocity;
    return dot(before.mass_properties.mass() * (before.linear_velocity + 0.5 * dv), dv) +
           dot(world_inertia(before) * (before.angular_velocity + 0.5 * dw), dw);
}

int checks = 0;

void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool near(double a, double b, double tolerance) {
    return std::abs(a - b) <= tolerance;
}

bool near(Vec3 a, Vec3 b, double tolerance) {
    return finite(a - b) && magnitude(a - b) <= tolerance;
}

bool near(Velocity a, Velocity b, double tolerance) {
    return near(a.linear, b.linear, tolerance) && near(a.angular, b.angular, tolerance);
}

bool near(const Vector& a, const Vector& b, double tolerance) {
    for (std::size_t i = 0; i < capacity; ++i) {
        if (!near(a[i], b[i], tolerance)) return false;
    }
    return true;
}

// Copy the representation before calls so padding does not depend on memberwise copies.
using BodyBytes = std::array<unsigned char, sizeof(RigidBody)>;

BodyBytes snapshot(const RigidBody& body) {
    BodyBytes bytes;
    std::memcpy(bytes.data(), &body, bytes.size());
    return bytes;
}

bool unchanged(const RigidBody& body, const BodyBytes& bytes) {
    return std::memcmp(&body, bytes.data(), bytes.size()) == 0;
}

constexpr Vec3 up{0, 1, 0};
constexpr double solve_tolerance = 1e-9; // Order-one fixtures with 1e-10 stopping tolerance.
constexpr std::array<Vec3, capacity> corners{{{-0.5, -0.5, -0.5}, {0.5, -0.5, -0.5},
                                               {0.5, -0.5, 0.5}, {-0.5, -0.5, 0.5}}};

MassProperties box_mass(double mass, Vec3 lengths) {
    const auto properties = MassProperties::box(mass, lengths);
    check(properties.has_value(), "Fixture box has representable inertia");
    return *properties;
}

Quat rotation(Vec3 axis, double angle) {
    const auto value = from_axis_angle(axis, angle);
    check(value.has_value(), "Fixture rotation is valid");
    return *value;
}

struct Fixture { RigidBody a, b; ManifoldInput manifold; };

// Start from stipulated B-local anchors and signed gaps. Place the A anchors
// on their corresponding world normal lines using center-relative arithmetic.
ManifoldInput contact_patch(const RigidBody& a, const RigidBody& b, Vec3 n, std::size_t count,
                            const std::array<Vec3, capacity>& anchors, const Vector& gaps) {
    ManifoldInput result{rotate(conjugate(a.orientation), n), {}, count};
    for (std::size_t i = 0; i < count; ++i) {
        const Vec3 arm_a = (b.position - a.position) + rotate(b.orientation, anchors[i]) - gaps[i] * n;
        result.points[i] = {rotate(conjugate(a.orientation), arm_a), anchors[i], gaps[i]};
    }
    return result;
}

Fixture flat_patch(std::size_t count, double mass = 1.0, double length = 1.0) {
    Fixture result{};
    result.b.mass_properties = box_mass(mass, {length, length, length});
    result.b.position = 0.45 * length * up;
    result.b.linear_velocity = -up;
    auto anchors = corners;
    for (auto& point : anchors) point = length * point;
    const double gap = -0.05 * length;
    result.manifold = contact_patch(result.a, result.b, up, count, anchors, {gap, gap, gap, gap});
    return result;
}

Fixture tilted_patch(std::size_t count) {
    Fixture result{};
    result.a.mass_properties = box_mass(1.7, {1.4, 0.8, 1.1});
    result.b.mass_properties = box_mass(0.9, {1, 1, 1});
    result.a.position = {-0.12, 0.0, 0.17};
    result.b.position = {0.08, 0.72, -0.1};
    result.a.orientation = rotation({0, 1, 0}, 0.19);
    result.b.orientation = rotation({1, 0, -0.4}, 0.16);
    result.a.linear_velocity = {0.13, 0.08, -0.3};
    result.b.linear_velocity = {-0.2, -1.0, 0.15};
    result.a.angular_velocity = {0.06, 0.09, 0.15};
    result.b.angular_velocity = {-0.12, 0.21, 0.27};
    Vector gaps{};
    for (std::size_t i = 0; i < count; ++i) {
        gaps[i] = dot(result.b.position - result.a.position + rotate(result.b.orientation, corners[i]), up) - 0.4;
    }
    result.manifold = contact_patch(result.a, result.b, up, count, corners, gaps);
    return result;
}

// Reconstruct via total impulse and torque, independently of incremental PGS.
struct NetImpulse { Vec3 linear{}, torque_a{}, torque_b{}; };

NetImpulse net_impulse(const Fixture& fixture, const Vector& lambda) {
    const Vec3 n = rotate(fixture.a.orientation, fixture.manifold.normal_a);
    NetImpulse total;
    for (std::size_t i = 0; i < fixture.manifold.count; ++i) {
        const Vec3 impulse = lambda[i] * n;
        const auto& point = fixture.manifold.points[i];
        total.linear = total.linear + impulse;
        total.torque_a = total.torque_a - cross(rotate(fixture.a.orientation, point.local_point_a), impulse);
        total.torque_b = total.torque_b + cross(rotate(fixture.b.orientation, point.local_point_b), impulse);
    }
    return total;
}

Velocity velocity_increment(const RigidBody& body, Vec3 impulse, Vec3 torque) {
    return {body.mass_properties.inverse_mass() * impulse, world_inverse_inertia(body) * torque};
}

Velocity reconstruct(const RigidBody& body, Vec3 impulse, Vec3 torque) {
    const auto before = physical_velocity(body), delta = velocity_increment(body, impulse, torque);
    return {before.linear + delta.linear, before.angular + delta.angular};
}

Vec3 momentum(const RigidBody& body, Velocity velocity) {
    return body.mass_properties.mass() * velocity.linear;
}

Vec3 angular_momentum(const RigidBody& body, Velocity velocity) {
    return cross(body.position, momentum(body, velocity)) + world_inertia(body) * velocity.angular;
}

void verify_momenta(const Fixture& f, Velocity a, Velocity b, double tolerance) {
    const auto va = physical_velocity(f.a), vb = physical_velocity(f.b);
    check(near(momentum(f.a, a) + momentum(f.b, b), momentum(f.a, va) + momentum(f.b, vb), tolerance),
          "Total linear momentum is conserved");
    check(near(angular_momentum(f.a, a) + angular_momentum(f.b, b),
               angular_momentum(f.a, va) + angular_momentum(f.b, vb), tolerance),
          "Total angular momentum is conserved about the origin");
}

double verify_energy(const Fixture& f, const MatrixSystem& system, const SolverResult& result,
                     bool complementary, double tolerance) {
    double linear = 0.0, quadratic = 0.0, impulse_sum = 0.0;
    for (std::size_t i = 0; i < system.count; ++i) {
        const double impulse = result.impulses[i];
        impulse_sum += impulse;
        linear += system.u[i] * impulse;
        for (std::size_t j = 0; j < system.count; ++j) {
            quadratic += impulse * system.k[i][j] * result.impulses[j];
        }
    }
    const double change = kinetic_change(f.a, result.candidate_a) + kinetic_change(f.b, result.candidate_b);
    check(near(change, linear + 0.5 * quadratic, tolerance),
          "Incremental kinetic change equals general quadratic work");
    if (complementary) {
        // The fixtures' positive impulses are well above the residual in speed units.
        // Thus their natural residual bounds |w| and consequently |lambda^T w|.
        const double residual = matrix_residual(system, result.impulses).residual;
        for (std::size_t i = 0; i < system.count; ++i) {
            check(result.impulses[i] == 0.0 || system.k[i][i] * result.impulses[i] > residual,
                  "Positive support permits a work bound from the natural residual");
        }
        check(change <= 0.0 && near(change, -0.5 * quadratic, tolerance + residual * impulse_sum),
              "Complementary contact dissipates half the quadratic impulse work");
    }
    return change;
}

SolverResult solve_fixture(const Fixture& f, const SolverOptions& options = {}) {
    auto a = f.a, b = f.b;
    const auto before_a = snapshot(a), before_b = snapshot(b);
    const auto result = velocity_pgs(a, b, f.manifold, options);
    if (result.status == SolverStatus::Applied) {
        check(near(physical_velocity(a), result.candidate_a, 0.0) &&
              near(physical_velocity(b), result.candidate_b, 0.0), "Applied velocities equal the candidate");
    }
    check((result.status == SolverStatus::Applied && !a.mass_properties.is_static()) || unchanged(a, before_a),
          "A is untouched on failure, no impulse, or static participation");
    check((result.status == SolverStatus::Applied && !b.mass_properties.is_static()) || unchanged(b, before_b),
          "B is untouched on failure, no impulse, or static participation");
    return result;
}

Vector oracle_solution(const MatrixSystem& system) {
    const auto lambda = active_set_reference(system);
    check(lambda.has_value(), "Equilibrated active-set oracle finds a complementary solution");
    return *lambda;
}

void verify_reconstruction(const Fixture& fixture, const SolverResult& result, double tolerance) {
    const auto impulse = net_impulse(fixture, result.impulses);
    check(near(result.candidate_a, reconstruct(fixture.a, -impulse.linear, impulse.torque_a), tolerance) &&
          near(result.candidate_b, reconstruct(fixture.b, impulse.linear, impulse.torque_b), tolerance),
          "Incremental velocities match a direct total impulse reconstruction");
}

void single_contact_matches_production() {
    const auto compare = [](Fixture fixture, SolverStatus expected, NormalImpulseStatus production_expected) {
        auto a = fixture.a, b = fixture.b;
        const auto result = solve_fixture(fixture);
        const auto production = apply_normal_contact_impulse(a, b, {fixture.manifold.normal_a, fixture.manifold.points[0]});
        check(result.status == expected && production.status == production_expected, "Single-contact statuses correspond");
        if (expected == SolverStatus::Applied) {
            check(near(result.impulses[0], production.impulse, roundoff * std::abs(production.impulse)),
                  "Single-contact impulse agrees with production");
            check(near(result.candidate_a, physical_velocity(a), roundoff) &&
                  near(result.candidate_b, physical_velocity(b), roundoff),
                  "Single-contact post-impulse velocities agree with production");
        }
    };
    auto centered = flat_patch(1);
    std::array<Vec3, capacity> anchors{{{0, -0.5, 0}}};
    centered.manifold = contact_patch(centered.a, centered.b, up, 1, anchors, {-0.05});
    compare(centered, SolverStatus::Applied, NormalImpulseStatus::Applied);
    centered.a.mass_properties = box_mass(3, {1, 1, 1});
    compare(centered, SolverStatus::Applied, NormalImpulseStatus::Applied);
    compare(tilted_patch(1), SolverStatus::Applied, NormalImpulseStatus::Applied);
    centered.b.linear_velocity = up;
    compare(centered, SolverStatus::NoImpulse, NormalImpulseStatus::NoImpulse);
    centered.manifold.normal_a = 2 * up;
    compare(centered, SolverStatus::InvalidInput, NormalImpulseStatus::InvalidInput);
    auto overflow = flat_patch(1, 4.0, 1.0);
    overflow.manifold = contact_patch(overflow.a, overflow.b, up, 1, anchors, {-0.05});
    overflow.b.linear_velocity = -std::numeric_limits<double>::max() * up;
    compare(overflow, SolverStatus::NumericalFailure, NormalImpulseStatus::NumericalFailure);
}

void two_and_three_contact_cases() {
    const auto verify = [](const Fixture& fixture, std::size_t support) {
        const auto system = make_system(fixture.a, fixture.b, fixture.manifold);
        const auto result = solve_fixture(fixture);
        const auto matrix = matrix_pgs_reference(system, {});
        const auto exact = oracle_solution(system);
        const auto expected = support == 0 ? SolverStatus::NoImpulse : SolverStatus::Applied;
        check(result.status == expected && matrix.status == expected, "Both PGS forms reach the expected active regime");
        check(near(result.impulses, exact, solve_tolerance) && near(matrix.impulses, exact, solve_tolerance),
              "Both PGS forms agree with the unique active-set solution");
        check(static_cast<std::size_t>(std::count_if(exact.begin(), exact.end(), [](double v) { return v > 0; })) == support,
              "Oracle support size matches the fixture");
        if (support != 0) {
            verify_energy(fixture, system, result, true, roundoff);
            verify_reconstruction(fixture, result, roundoff * (result.iterations + 1));
        }
        return result;
    };
    auto two = flat_patch(2);
    two.b.linear_velocity = up;
    verify(two, 0);
    two.b.linear_velocity = -up;
    verify(two, 2);
    auto tripod = flat_patch(3);
    // Give the three legs prescribed speeds (-0.2, -1, 0.6) via an affine velocity field.
    // Tilt the geometry, keeping all three gaps penetrating. The first leg
    // lifts after PGS retracts its initially positive impulse.
    tripod.b.orientation = rotation({1, 0, 0}, 0.1);
    tripod.manifold = contact_patch(tripod.a, tripod.b, up, 3, corners, {-0.05, -0.05, -0.1});
    const Vec3 arm0 = rotate(tripod.b.orientation, corners[0]);
    tripod.b.angular_velocity = {-1.6 / std::cos(0.1), 0, -0.8};
    tripod.b.linear_velocity = (-0.2 - dot(cross(tripod.b.angular_velocity, arm0), up)) * up;
    const auto system = make_system(tripod.a, tripod.b, tripod.manifold);
    check(near(system.u, Vector{-0.2, -1, 0.6}, roundoff), "Tilted tripod initially closes at two legs");
    SolverOptions one;
    one.max_iterations = 1;
    const auto first = solve_fixture(tripod, one);
    check(first.status == SolverStatus::NoConvergence && first.impulses[0] > 0,
          "First sweep temporarily loads the lifting tripod leg");
    verify_energy(tripod, system, first, false, roundoff);
    const auto final = verify(tripod, 1);
    check(final.impulses[0] == 0 && final.impulses[1] > 0 && final.impulses[2] == 0,
          "Tripod retracts an accumulated impulse to zero");
    tripod = flat_patch(3);
    tripod.b.linear_velocity = -0.6 * up;
    tripod.b.angular_velocity = {-0.6, 0, -0.6};
    verify(tripod, 3);
}

void four_legged_table_cases() {
    const auto verify_rank = [](const Fixture& fixture, const MatrixSystem& system) {
        check(system.eligible == 15u, "All four table corners participate");
        const Vec3 n = rotate(fixture.a.orientation, fixture.manifold.normal_a);
        const Vec3 offset = cross(fixture.b.position - fixture.a.position, n);
        for (const auto& point : fixture.manifold.points) {
            const Vec3 qa = cross(rotate(fixture.a.orientation, point.local_point_a), n);
            const Vec3 qb = cross(rotate(fixture.b.orientation, point.local_point_b), n);
            check(near(qb, qa - offset, roundoff), "Tangential matching makes the Jacobian affine in two coordinates");
        }
        const auto pivots = equilibrated_pivots(system.k, 4);
        check(pivots[0] > roundoff && pivots[1] > roundoff && pivots[2] > roundoff && pivots[3] <= roundoff,
              "Tangentially matched four-corner Jacobian has rank three");
    };
    const auto flat = flat_patch(4);
    const auto system = make_system(flat.a, flat.b, flat.manifold);
    verify_rank(flat, system);
    for (double alpha : {-0.25, -0.1, 0.0, 0.1, 0.25}) {
        const Vector lambda{0.25 + alpha, 0.25 - alpha, 0.25 + alpha, 0.25 - alpha};
        const auto metrics = matrix_residual(system, lambda);
        check(std::all_of(lambda.begin(), lambda.end(), [](double impulse) { return impulse >= 0; }) &&
              metrics.residual <= roundoff, "Every analytical impulse split is complementary");
        const auto net = net_impulse(flat, lambda);
        const auto stopped = reconstruct(flat.b, net.linear, net.torque_b);
        check(near(stopped, Velocity{}, roundoff), "Every analytical split fully stops the table");
        check(near(kinetic_change(flat.b, stopped), -0.5, roundoff), "Every analytical split loses half a joule");
    }
    constexpr std::array orders{Order{0, 2, 1, 3}, Order{1, 3, 0, 2}, Order{0, 1, 2, 3}};
    const auto verify_orders = [&](const Fixture& fixture, const MatrixSystem& matrix) {
        const auto exact = net_impulse(fixture, oracle_solution(matrix));
        const auto exact_a = reconstruct(fixture.a, -exact.linear, exact.torque_a);
        const auto exact_b = reconstruct(fixture.b, exact.linear, exact.torque_b);
        const double exact_energy = kinetic_change(fixture.a, exact_a) + kinetic_change(fixture.b, exact_b);
        std::array<SolverResult, orders.size()> results{};
        for (std::size_t i = 0; i < orders.size(); ++i) {
            SolverOptions options;
            options.order = orders[i];
            auto& result = results[i];
            result = solve_fixture(fixture, options);
            const auto reference = matrix_pgs_reference(matrix, options);
            check(result.status == SolverStatus::Applied && reference.status == SolverStatus::Applied &&
                  near(reference.impulses, result.impulses, solve_tolerance), "Same-order table PGS agrees in both spaces");
            const auto net = net_impulse(fixture, result.impulses);
            check(near(net.linear, exact.linear, solve_tolerance) && near(net.torque_b, exact.torque_b, solve_tolerance) &&
                  near(net.torque_a, exact.torque_a, solve_tolerance), "Table splits deliver the oracle impulse and torques");
            check(near(result.candidate_a, exact_a, solve_tolerance) && near(result.candidate_b, exact_b, solve_tolerance),
                  "Table orderings reach the unique dynamic velocities");
            const double change = verify_energy(fixture, matrix, result, true, 4 * roundoff);
            check(near(change, exact_energy, solve_tolerance), "Table orderings deliver the same energy loss");
            if (!fixture.a.mass_properties.is_static()) {
                verify_momenta(fixture, result.candidate_a, result.candidate_b, roundoff * (result.iterations + 1));
            }
        }
        return results;
    };
    const auto splits = verify_orders(flat, system);
    check(!near(splits[0].impulses, splits[1].impulses, 1e-3), "Changing order produces substantially different impulse splits");
    const auto tilted = tilted_patch(4);
    const auto tilted_system = make_system(tilted.a, tilted.b, tilted.manifold);
    verify_rank(tilted, tilted_system);
    const auto tilted_solutions = verify_orders(tilted, tilted_system);

    const Quat common = rotation({1, -2, 3}, 0.71);
    const Vec3 translation{0.31, -0.63, 0.87};
    const auto transform_body = [&](RigidBody body) {
        body.position = translation + rotate(common, body.position);
        body.orientation = common * body.orientation;
        body.linear_velocity = rotate(common, body.linear_velocity);
        body.angular_velocity = rotate(common, body.angular_velocity);
        return body;
    };
    const auto rotate_velocity = [&](Velocity v) {
        return Velocity{rotate(common, v.linear), rotate(common, v.angular)};
    };
    const Fixture moved{transform_body(tilted.a), transform_body(tilted.b), tilted.manifold};
    const auto moved_system = make_system(moved.a, moved.b, moved.manifold);
    verify_rank(moved, moved_system);
    const auto moved_solutions = verify_orders(moved, moved_system);
    for (std::size_t i = 0; i < orders.size(); ++i) {
        check(near(moved_solutions[i].candidate_a, rotate_velocity(tilted_solutions[i].candidate_a), solve_tolerance) &&
              near(moved_solutions[i].candidate_b, rotate_velocity(tilted_solutions[i].candidate_b), solve_tolerance),
              "Tilted table post-impact velocities are rigid-frame equivariant");
    }
    Fixture swapped{moved.b, moved.a, moved.manifold};
    const Vec3 normal = rotate(moved.a.orientation, moved.manifold.normal_a);
    swapped.manifold.normal_a = rotate(conjugate(swapped.a.orientation), -normal);
    for (auto& point : swapped.manifold.points) std::swap(point.local_point_a, point.local_point_b);
    const auto swapped_system = make_system(swapped.a, swapped.b, swapped.manifold);
    verify_rank(swapped, swapped_system);
    const auto swapped_solutions = verify_orders(swapped, swapped_system);
    for (std::size_t i = 0; i < orders.size(); ++i) {
        check(near(swapped_solutions[i].candidate_a, moved_solutions[i].candidate_b, solve_tolerance) &&
              near(swapped_solutions[i].candidate_b, moved_solutions[i].candidate_a, solve_tolerance),
              "Swapping bodies and reversing the normal preserves tilted table velocities");
    }
    auto separating = flat;
    separating.b.linear_velocity = up;
    const auto separated_system = make_system(separating.a, separating.b, separating.manifold);
    check(separated_system.u == Vector{1, 1, 1, 1} && oracle_solution(separated_system) == Vector{},
          "Strictly positive initial speeds imply unique zero impulse even at rank three");
    const auto none = solve_fixture(separating);
    check(none.status == SolverStatus::NoImpulse && none.impulses == Vector{}, "Separating table returns NoImpulse");
}

void pgs_equivalence_and_drift() {
    constexpr int convergence_budget = 256;
    for (std::size_t count : {3u, 4u}) {
        const auto fixture = tilted_patch(count);
        const auto system = make_system(fixture.a, fixture.b, fixture.manifold);
        for (int sweeps : {1, 2, 5, convergence_budget}) {
            SolverOptions options;
            options.max_iterations = sweeps;
            const auto result = solve_fixture(fixture, options);
            const bool converge = sweeps == convergence_budget;
            const auto matrix = matrix_pgs_reference(system, options, converge);
            const auto expected = converge ? SolverStatus::Applied : SolverStatus::NoConvergence;
            check(result.status == expected && matrix.status == expected && result.iterations == matrix.iterations &&
                  (expected == SolverStatus::Applied || result.iterations == sweeps), "Both PGS forms complete the same sweeps");
            const double drift_budget = roundoff * (result.iterations + 1);
            check(near(result.impulses, matrix.impulses, drift_budget) &&
                  near(result.residual, matrix.residual, drift_budget), "Sweeps agree in impulse and natural residual");
            verify_reconstruction(fixture, result, drift_budget);
            verify_energy(fixture, system, result, expected == SolverStatus::Applied, drift_budget);
        }
    }
    MatrixSystem single{{}, {-1}, 1, 1u};
    single.k[0][0] = 1;
    SolverOptions five;
    five.max_iterations = 5;
    const auto fixed = matrix_pgs_reference(single, five, false);
    check(fixed.status == SolverStatus::Applied && fixed.iterations == 5 && fixed.impulses == Vector{1},
          "Fixed-sweep matrix mode records the requested iteration even after convergence");
}

void convergence_scale_and_cancellation() {
    MatrixSystem negative{{}, {-1, -1}, 2, 3u};
    const double coupling = -(1 - 1e-8);
    negative.k[0] = {1, coupling};
    negative.k[1] = {coupling, 1};
    const Vector intermediate{1e8 - 1e5, 1e8 - 1e5};
    const auto metrics = matrix_residual(negative, intermediate);
    const SolverOptions options;
    const double contact_scale = initial_speed_scale(negative);
    check(contact_scale == 1 && near(metrics.residual, 1e-3, 1e-7), "Negative coupling creates a small but real residual");
    check(metrics.residual > velocity_tolerance(options, contact_scale, metrics.arithmetic_scale) &&
          metrics.residual < velocity_tolerance(options, intermediate[0], metrics.arithmetic_scale),
          "Putting accumulated impulse speeds into the relative scale falsely accepts the iterate");
    const auto exact = oracle_solution(negative);
    const double analytical = 1 / (1 + coupling);
    check(near(exact, Vector{analytical, analytical}, 2e-8 * analytical), "Equilibrated oracle resolves the negative coupling");

    auto fixture = flat_patch(2);
    // This inertia and geometry give dyadic PGS updates through the required
    // sweeps, keeping the small velocity increments representable at 2^27.
    const double side = 0.5 / std::sqrt(1.0 / 12.0);
    fixture.a.mass_properties = fixture.b.mass_properties = box_mass(1, {side, side, side});
    check(near(fixture.b.mass_properties.local_inertia_diagonal(), {0.5, 0.5, 0.5}, 0.0),
          "Cancellation fixture uses exactly representable inertia");
    constexpr double speed = 0x1p26;
    fixture.b.linear_velocity = -(speed + 1) * up;
    fixture.b.angular_velocity = {2 * speed, 0, 0};
    const auto system = make_system(fixture.a, fixture.b, fixture.manifold);
    check(system.u == Vector{-1, -1} && system.k[0][0] == 4 && system.k[0][1] == 2,
          "Large translation and spin cancel to order-one initial contact speeds");
    const double tolerance = velocity_tolerance(options, 1, speed + 1);
    SolverOptions one = options;
    one.max_iterations = 1;
    const auto first = solve_fixture(fixture, one);
    check(first.status == SolverStatus::NoConvergence && first.residual > tolerance,
          "Operand-scaled convergence still rejects the first sweep");
    const auto result = solve_fixture(fixture, options);
    check(result.status == SolverStatus::Applied && result.iterations > 1 && result.residual <= tolerance &&
          result.residual > options.relative_velocity_tolerance,
          "Cancellation fixture converges within the independently bounded arithmetic tolerance");
    check(near(result.impulses, oracle_solution(system), tolerance), "Cancellation impulses agree with the active-set oracle");
    verify_reconstruction(fixture, result, roundoff * speed);
    verify_momenta(fixture, result.candidate_a, result.candidate_b, roundoff * speed);
    // Incremental work has O(speed) operands, even though its final sum is O(1).
    verify_energy(fixture, system, result, true, roundoff * speed);
}

void ldlt_equilibration_checks() {
    MatrixSystem diagonal{{}, {-2, -3e-30}, 2, 3u};
    diagonal.k[0][0] = 1.0;
    diagonal.k[1][1] = 1e-30;
    check(equilibrated_pivots(diagonal.k, 2) == Vector{1, 1}, "Equilibration preserves two disparate independent axes");
    check(near(oracle_solution(diagonal), Vector{2, 3}, roundoff), "Equilibrated diagonal solve matches analytical impulses");
    for (double d : {1.0, 1e-30}) {
        auto matrix = diagonal.k;
        matrix[1][1] = d;
        matrix[0][1] = matrix[1][0] = std::sqrt(d) * (1 - 1e-15);
        const auto pivots = equilibrated_pivots(matrix, 2);
        check(pivots[0] == 1.0 && pivots[1] <= roundoff, "Nearly dependent axes are singular with or without scaling disparity");
    }
}

void gating_scales_and_failures() {
    auto fixture = flat_patch(2);
    const auto reference = solve_fixture(fixture);
    check(reference.status == SolverStatus::Applied, "Zero-stored-velocity static baseline applies an impulse");
    fixture.a.linear_velocity = {1e12, -2e12, 3e12};
    fixture.a.angular_velocity = {-1e12, 2e12, -3e12};
    const auto stored = solve_fixture(fixture);
    check(stored.status == reference.status && stored.iterations == reference.iterations &&
          stored.residual == reference.residual && stored.impulses == reference.impulses &&
          near(stored.candidate_b, reference.candidate_b, 0.0), "Static stored velocities cannot affect impulses or convergence");
    SolverOptions one;
    one.max_iterations = 1;
    const auto stopped = solve_fixture(fixture, one);
    check(stopped.status == SolverStatus::NoConvergence && stopped.iterations == 1, "One sweep exhausts the iteration budget");
    one.max_iterations = 0;
    const auto zero = solve_fixture(fixture, one);
    check(zero.status == SolverStatus::NoConvergence && zero.iterations == 0 && zero.residual == 1 &&
          zero.impulses == Vector{}, "Zero sweeps report the original residual without writing");
    auto mixed = flat_patch(4);
    mixed.manifold = contact_patch(mixed.a, mixed.b, up, 4, corners, {-0.05, -0.01, 0.02, 0.03});
    const auto gated = solve_fixture(mixed);
    check(gated.status == SolverStatus::Applied && gated.impulses[0] > 0 && gated.impulses[1] > 0 &&
          gated.impulses[2] == 0 && gated.impulses[3] == 0, "Separating gaps keep their impulses exactly zero");
    check(near(gated.impulses, oracle_solution(make_system(mixed.a, mixed.b, mixed.manifold)), solve_tolerance),
          "Oracle agrees on the penetrating subset of mixed gaps");
    mixed.manifold = contact_patch(mixed.a, mixed.b, up, 4, corners, {0.05, 0.02, 0.01, 0.03});
    check(solve_fixture(mixed).status == SolverStatus::NoImpulse, "All positive gaps give NoImpulse even with approaching speed");
    fixture.b.mass_properties = {};
    check(solve_fixture(fixture).status == SolverStatus::NoImpulse, "Two static bodies give NoImpulse without writes");

    for (double mass : {1e-40, 1e40}) {
        for (double length : {1e-40, 1e40}) {
            const auto scaled = flat_patch(2, mass, length);
            const auto system = make_system(scaled.a, scaled.b, scaled.manifold);
            const auto inertia = scaled.b.mass_properties.local_inertia_diagonal();
            check(std::isnormal(inertia.x) && std::isnormal(system.k[0][0]), "Extreme fixture keeps inertia and effective mass normal");
            const auto result = solve_fixture(scaled);
            check(result.status == SolverStatus::Applied && near(result.impulses, oracle_solution(system), mass * solve_tolerance),
                  "Representable extreme mass and length preserve the normalized impulse");
            check(result.residual <= solve_tolerance, "Extreme fixture reaches physical contact speed tolerance");
        }
    }

    const auto base = flat_patch(2);
    const auto invalid = [](const Fixture& f, const SolverOptions& options = {}) {
        check(solve_fixture(f, options).status == SolverStatus::InvalidInput, "Invalid manifold or options fail atomically");
    };
    auto bad = base;
    bad.manifold.normal_a = 2 * up;
    invalid(bad);
    bad = base;
    bad.manifold.points[1].separation = -0.2;
    invalid(bad);
    bad = base;
    bad.manifold.points[1].local_point_b.x += 0.2;
    invalid(bad);
    bad = base;
    bad.b.linear_velocity.x = std::numeric_limits<double>::quiet_NaN();
    invalid(bad);
    bad = base;
    bad.b.position.x = std::numeric_limits<double>::infinity();
    invalid(bad);
    bad = base;
    bad.b.orientation.w = 2;
    invalid(bad);
    bad = base;
    bad.manifold.points[0].local_point_a.z = std::numeric_limits<double>::infinity();
    invalid(bad);
    bad = base;
    for (std::size_t count : {0u, 5u}) {
        bad.manifold.count = count;
        invalid(bad);
    }
    SolverOptions bad_options;
    bad_options.order = {0, 0, 2, 3};
    invalid(base, bad_options);
    bad_options.order = {0, 2, 1, 3};
    invalid(base, bad_options);
    bad_options = {};
    bad_options.relative_velocity_tolerance = -1;
    invalid(base, bad_options);
    bad_options = {};
    bad_options.absolute_velocity_tolerance = std::numeric_limits<double>::infinity();
    invalid(base, bad_options);
    bad_options = {};
    bad_options.max_iterations = -1;
    invalid(base, bad_options);
    auto self = base.b;
    const auto bytes = snapshot(self);
    check(velocity_pgs(self, self, base.manifold).status == SolverStatus::InvalidInput && unchanged(self, bytes),
          "Self contact fails without changing any bytes");

    auto overflow = flat_patch(1, 1.0, 1e-150);
    overflow.b.linear_velocity = -1e200 * up;
    const auto failure = [](const Fixture& f) {
        check(solve_fixture(f).status == SolverStatus::NumericalFailure, "Unrepresentable response fails atomically");
    };
    const auto angular_system = make_system(overflow.a, overflow.b, overflow.manifold);
    const double angular_impulse = -angular_system.u[0] / angular_system.k[0][0];
    check(std::isfinite(angular_system.k[0][0]) && std::isfinite(angular_impulse),
          "Angular overflow fixture has representable effective mass and impulse");
    const auto net = net_impulse(overflow, Vector{angular_impulse});
    check(!finite(velocity_increment(overflow.b, net.linear, net.torque_b).angular),
          "Angular overflow fixture has unrepresentable angular increment");
    failure(overflow);
    overflow.a.linear_velocity = fixture.a.linear_velocity;
    overflow.a.angular_velocity = fixture.a.angular_velocity;
    failure(overflow);
    overflow.b.linear_velocity = -up;
    overflow.manifold = contact_patch(overflow.a, overflow.b, up, 1, {{{1e10, 0, 0}}}, {0});
    check(!std::isfinite(make_system(overflow.a, overflow.b, overflow.manifold).k[0][0]),
          "Effective-mass overflow fixture actually overflows the diagonal");
    failure(overflow);
    overflow = flat_patch(1, 4.0);
    overflow.b.linear_velocity = -std::numeric_limits<double>::max() * up;
    overflow.manifold = contact_patch(overflow.a, overflow.b, up, 1, {{{0, -0.5, 0}}}, {-0.05});
    const auto impulse_system = make_system(overflow.a, overflow.b, overflow.manifold);
    check(std::isfinite(impulse_system.k[0][0]) && !std::isfinite(-impulse_system.u[0] / impulse_system.k[0][0]),
          "Impulse overflow fixture has finite effective mass and unrepresentable impulse");
    failure(overflow);
}

} // namespace

int main() {
    single_contact_matches_production();
    two_and_three_contact_cases();
    four_legged_table_cases();
    pgs_equivalence_and_drift();
    convergence_scale_and_cancellation();
    ldlt_equilibration_checks();
    gating_scales_and_failures();
    std::cout << "multi_contact_experiment: " << checks << " checks passed\n";
}
