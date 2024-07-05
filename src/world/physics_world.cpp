#include "physics/world/physics_world.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"
#include "response/coulomb_block.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

namespace physics::world {
namespace {

namespace coulomb = response::detail;
using geometry::ContactManifold;
using geometry::ContactManifoldStatus;
using math::Mat3;
using math::Quat;
using math::Vec3;
using Status = WorldStepStatus;
using coulomb::finite;
using coulomb::roundoff;

constexpr double max_step_angle = 0.25;
constexpr std::size_t points_per_manifold = ContactManifold{}.points.size();

double magnitude(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
bool nonnegative(double x) { return x >= 0 && std::isfinite(x); }

bool valid(const WorldBody& wb) {
    const auto& b = wb.body;
    return !wb.shape.valueless_by_exception() && nonnegative(wb.friction) && finite(b.position) &&
           std::abs(norm_squared(b.orientation) - 1) <= roundoff && finite(b.linear_velocity) &&
           finite(b.angular_velocity) && finite(b.accumulated_force) && finite(b.accumulated_torque);
}

bool valid(const WorldStepOptions& o) {
    return nonnegative(o.slop) && nonnegative(o.absolute_velocity_tolerance) &&
           nonnegative(o.relative_velocity_tolerance) && nonnegative(o.absolute_position_tolerance) &&
           nonnegative(o.relative_position_tolerance) && o.max_velocity_iterations >= 0 &&
           o.max_position_iterations >= 0 && o.max_position_passes >= 0;
}

// Exact equality avoids sqrt(a)*sqrt(a) roundoff when both bodies share one friction coefficient.
double mix_friction(double a, double b) { return a == b ? a : std::sqrt(a) * std::sqrt(b); }

struct Velocity {
    Vec3 linear{}, angular{};
};

Velocity operator+(Velocity a, Velocity b) {
    return {a.linear + b.linear, a.angular + b.angular};
}

bool finite(Velocity v) { return finite(v.linear) && finite(v.angular); }

struct InverseMass {
    double linear{};
    Mat3 angular = Mat3::zero();
};

void apply_impulse(Velocity& dv, const InverseMass& mass, Vec3 arm, Vec3 impulse) {
    if (mass.linear == 0) return;
    dv.linear = dv.linear + mass.linear * impulse;
    dv.angular = dv.angular + mass.angular * cross(arm, impulse);
}

Vec3 point_speed(Velocity v, Vec3 r, double* scale) {
    const Vec3 w = v.angular, spin = cross(w, r), point = v.linear + spin;
    if (scale) {
        *scale = std::max({*scale, magnitude(v.linear), magnitude(spin), magnitude(point),
                           std::abs(w.y * r.z), std::abs(w.z * r.y), std::abs(w.z * r.x),
                           std::abs(w.x * r.z), std::abs(w.x * r.y), std::abs(w.y * r.x)});
    }
    return point;
}

std::optional<Quat> rotated(Quat q, Vec3 phi, double angle) {
    Quat increment{};
    if (angle != 0) {
        const Vec3 v = (std::sin(0.5 * angle) / angle) * phi;
        increment = {std::cos(0.5 * angle), v.x, v.y, v.z};
    }
    return normalized(increment * q);
}

bool lost_subnormal(double violation, double diagonal, double step) {
    return std::fpclassify(violation) == FP_SUBNORMAL &&
           std::abs(std::fma(diagonal, step, violation)) > roundoff * std::abs(violation);
}

} // namespace

struct PhysicsWorld::Candidate {
    Vec3 position{}, displacement{};
    Quat orientation{};
    Velocity velocity{}, dv{}, after{};
    InverseMass inverse_mass{};

    Vec3 angular_response(Vec3 axis, Vec3 local_inverse_inertia) const {
        if (inverse_mass.linear == 0) return {};
        const auto rotation = math::to_mat3(orientation);
        return (rotation * Mat3::diagonal(local_inverse_inertia) * transpose(rotation)) * axis;
    }

    bool advance(double multiplier, Vec3 n, Vec3 phi, double angle) {
        if (inverse_mass.linear == 0) return true;
        displacement = displacement + (inverse_mass.linear * multiplier) * n;
        const auto q = rotated(orientation, phi, angle);
        if (!q || !finite(displacement)) return false;
        orientation = *q;
        return true;
    }
};

struct PhysicsWorld::Snapshot {
    std::size_t a{}, b{};
    Vec3 centers{}, normal{};
    ContactManifold manifold{};
    double friction{};
};

struct PhysicsWorld::VelocityRow {
    std::size_t pair{};
    Vec3 arm_a{}, arm_b{}, initial{}, lambda{}, actual{};
    coulomb::Frame frame{};
    coulomb::Block block{};

    Vec3 speed(Velocity a, Velocity b, bool frictional, double* scale = nullptr) const {
        const Vec3 va = point_speed(a, arm_a, scale), vb = point_speed(b, arm_b, scale);
        return frame.coordinates(vb - va, frictional);
    }

    bool assemble(const InverseMass& a, const InverseMass& b, bool frictional) {
        const std::array directions{frame.n, frame.t1, frame.t2};
        const std::size_t dimensions = frictional ? 3 : 1;
        std::array<Vec3, 3> ja{}, jb{}, ia{}, ib{};
        for (std::size_t i = 0; i < dimensions; ++i) {
            if (a.linear != 0) {
                ja[i] = cross(arm_a, directions[i]);
                ia[i] = a.angular * ja[i];
            }
            if (b.linear != 0) {
                jb[i] = cross(arm_b, directions[i]);
                ib[i] = b.angular * jb[i];
            }
            if (!(dot(ja[i], ia[i]) >= 0) || !(dot(jb[i], ib[i]) >= 0)) return false;
        }
        const auto entry = [&](std::size_t i, std::size_t j) {
            return (i == j ? a.linear + b.linear : 0.0) + dot(ja[i], ia[j]) + dot(jb[i], ib[j]);
        };
        block.nn = entry(0, 0);
        // Movable pairs have a positive translational inverse mass.
        if (!std::isfinite(block.nn)) return false;
        if (!frictional) return true;
        block.nt = {entry(1, 0), entry(2, 0)};
        block.tt = {entry(1, 1), entry(2, 1), entry(2, 2)};
        if (!coulomb::finite(block.nt) || !std::isfinite(block.tt.a) || !std::isfinite(block.tt.c) ||
            !std::isfinite(block.tt.d)) return false;
        const auto coupling = coulomb::solve2(block.tt, block.nt);
        if (!coupling) return false;
        block.coupling = *coupling;
        block.schur = block.nn - coulomb::dot(block.nt, *coupling);
        return block.schur > 0 && std::isfinite(block.schur);
    }
};

struct PhysicsWorld::PositionRow {
    std::size_t pair{}, point{};
    double lambda{};

    struct Evaluation {
        Vec3 angular_a, angular_b;
        double primal, diagonal, arm_scale;
    };

    std::optional<Evaluation> evaluate(const Snapshot& s, const Candidate& a, const Candidate& b,
                                       Vec3 inertia_a, Vec3 inertia_b, double slop) const {
        const auto& p = s.manifold.points[point];
        const Vec3 ra = rotate(a.orientation, p.local_point_a), rb = rotate(b.orientation, p.local_point_b);
        const Vec3 delta = (s.centers + (b.displacement - a.displacement)) + (rb - ra);
        const double primal = dot(delta, s.normal) + slop;
        if (!finite(delta) || !std::isfinite(primal)) return {};
        const Vec3 ja = a.inverse_mass.linear == 0 ? Vec3{} : cross(ra, s.normal);
        const Vec3 jb = b.inverse_mass.linear == 0 ? Vec3{} : cross(rb, s.normal);
        const Vec3 aa = a.angular_response(ja, inertia_a), ab = b.angular_response(jb, inertia_b);
        const double ka = dot(ja, aa), kb = dot(jb, ab);
        const double diagonal = a.inverse_mass.linear + b.inverse_mass.linear + ka + kb;
        // The pair enumeration skipped static-static pairs, so a finite sum
        // with nonnegative rotational terms is strictly positive.
        if (!(ka >= 0) || !(kb >= 0) || !std::isfinite(diagonal)) return {};
        return Evaluation{aa, ab, primal, diagonal, std::max(magnitude(ra), magnitude(rb))};
    }
};

PhysicsWorld::PhysicsWorld(Vec3 gravity) : gravity_(gravity) {}
PhysicsWorld::~PhysicsWorld() = default;
PhysicsWorld::PhysicsWorld(const PhysicsWorld&) = default;
PhysicsWorld::PhysicsWorld(PhysicsWorld&&) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&&) noexcept = default;

PhysicsWorld& PhysicsWorld::operator=(const PhysicsWorld& other) {
    if (this != &other) {
        PhysicsWorld copy(other);
        *this = std::move(copy);
    }
    return *this;
}

Vec3 PhysicsWorld::gravity() const noexcept { return gravity_; }
void PhysicsWorld::set_gravity(Vec3 gravity) noexcept { gravity_ = gravity; }
std::size_t PhysicsWorld::body_count() const noexcept { return bodies_.size(); }
std::span<WorldBody> PhysicsWorld::bodies() noexcept { return bodies_; }
std::span<const WorldBody> PhysicsWorld::bodies() const noexcept { return bodies_; }
WorldBody& PhysicsWorld::body(std::size_t index) { return bodies_.at(index); }
const WorldBody& PhysicsWorld::body(std::size_t index) const { return bodies_.at(index); }

std::size_t PhysicsWorld::add_body(const WorldBody& body) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const std::size_t index = bodies_.size();
    if (index == limit) throw std::length_error("PhysicsWorld body count overflow");
    const std::size_t n = index + 1;
    const std::size_t a = n % 2 == 0 ? n / 2 : n;
    const std::size_t b = n % 2 == 0 ? index : index / 2;
    if (b != 0 && a > (limit / points_per_manifold) / b)
        throw std::length_error("PhysicsWorld contact capacity overflow");
    const std::size_t pairs = a * b, rows = pairs * points_per_manifold;
    // Size scratch before publishing the body. Even if an allocation fails,
    // the workspace remains large enough for the previously installed world.
    candidate_.resize(n);
    snapshot_.resize(pairs);
    velocity_rows_.resize(rows);
    position_rows_.resize(rows);
    bodies_.push_back(body);
    return index;
}

void PhysicsWorld::clear() noexcept { bodies_.clear(); }

Status PhysicsWorld::snapshot(std::size_t& count) {
    count = 0;
    for (std::size_t a = 0; a < bodies_.size(); ++a) {
        for (std::size_t b = a + 1; b < bodies_.size(); ++b) {
            const auto& ca = candidate_[a];
            const auto& cb = candidate_[b];
            if (ca.inverse_mass.linear == 0 && cb.inverse_mass.linear == 0) continue;
            const auto& sa = bodies_[a].shape;
            const auto& sb = bodies_[b].shape;
            if (std::holds_alternative<geometry::Capsule>(sa) || std::holds_alternative<geometry::Capsule>(sb))
                return Status::UnsupportedPair;
            const Vec3 centers = cb.position - ca.position;
            if (!finite(centers)) return Status::NumericalFailure;
            const Quat inv_a = conjugate(ca.orientation);
            const Vec3 translation = rotate(inv_a, centers);
            const auto orientation = normalized(inv_a * cb.orientation);
            if (!finite(translation) || !orientation) return Status::NumericalFailure;
            const auto result = generate_contact_manifold(sa, sb, math::Transform{translation, *orientation});
            switch (result.status) {
                case ContactManifoldStatus::Separated: continue;
                case ContactManifoldStatus::UnsupportedPair: return Status::UnsupportedPair;
                case ContactManifoldStatus::Indeterminate: return Status::IndeterminateGeometry;
                case ContactManifoldStatus::InvalidInput:
                case ContactManifoldStatus::NumericalFailure: return Status::NumericalFailure;
                case ContactManifoldStatus::Generated: break;
            }
            // On Generated, geometry supplies a populated manifold of 1-4 points.
            const auto& manifold = *result.manifold;
            const auto normal = normalized(rotate(ca.orientation, manifold.normal_a));
            const double friction = mix_friction(bodies_[a].friction, bodies_[b].friction);
            if (!normal || !std::isfinite(friction)) return Status::NumericalFailure;
            snapshot_[count++] = {a, b, centers, *normal, manifold, friction};
        }
    }
    return Status::Stepped;
}

Status PhysicsWorld::solve_velocities(std::size_t count, const WorldStepOptions& options, int& iterations) {
    std::size_t row_count = 0;
    double physical_scale = 0, initial_arithmetic = 0;
    bool closing = false;
    for (std::size_t m = 0; m < count; ++m) {
        const auto& s = snapshot_[m];
        const auto& a = candidate_[s.a];
        const auto& b = candidate_[s.b];
        const double ca = coulomb::compliance(bodies_[s.a].body, a.inverse_mass.linear == 0, s.normal);
        const double cb = coulomb::compliance(bodies_[s.b].body, b.inverse_mass.linear == 0, s.normal);
        if (!std::isfinite(ca) || !std::isfinite(cb)) return Status::NumericalFailure;
        const double scale = std::max(ca, cb);
        // Common compliance-weighted contact point preserves pair angular momentum.
        const double theta = scale == 0 ? 0.5 : (cb / scale) / (ca / scale + cb / scale);
        const bool frictional = s.friction > 0;
        const auto frame = coulomb::contact_frame(s.normal, frictional);
        for (const auto& p : std::span(s.manifold.points).first(s.manifold.count)) {
            const Vec3 ra = rotate(a.orientation, p.local_point_a), rb = rotate(b.orientation, p.local_point_b);
            const Vec3 delta = s.centers + (rb - ra);
            const double gap = dot(delta, s.normal);
            if (!finite(delta) || !std::isfinite(gap)) return Status::NumericalFailure;
            if (gap > 0) continue;
            auto& row = velocity_rows_[row_count++];
            row = {m, ra + theta * delta, rb - (1 - theta) * delta};
            row.frame = frame;
            if (!finite(row.arm_a) || !finite(row.arm_b)) return Status::NumericalFailure;
            row.initial = row.speed(a.velocity, b.velocity, frictional, &initial_arithmetic);
            if (!finite(row.initial) || !std::isfinite(initial_arithmetic)) return Status::NumericalFailure;
            closing |= row.initial.x < 0;
            physical_scale = std::max(physical_scale, std::abs(row.initial.x));
            if (frictional) physical_scale = std::max(physical_scale, coulomb::norm(coulomb::tangent(row.initial)));
        }
    }
    if (!closing) return Status::Stepped;

    const double fixed_tolerance = options.absolute_velocity_tolerance + options.relative_velocity_tolerance * physical_scale;
    if (!std::isfinite(fixed_tolerance)) return Status::NumericalFailure;
    const auto rows = std::span(velocity_rows_).first(row_count);
    const auto candidates = std::span(candidate_).first(bodies_.size());
    for (auto& row : rows) {
        const auto& s = snapshot_[row.pair];
        if (!row.assemble(candidate_[s.a].inverse_mass, candidate_[s.b].inverse_mass, s.friction > 0))
            return Status::NumericalFailure;
    }
    while (iterations < options.max_velocity_iterations) {
        ++iterations;
        for (auto& row : rows) {
            const auto& s = snapshot_[row.pair];
            auto& a = candidate_[s.a];
            auto& b = candidate_[s.b];
            const bool frictional = s.friction > 0;
            const Vec3 w = row.initial + row.speed(a.dv, b.dv, frictional);
            const auto next = coulomb::next_contact_impulse(row.block, w, row.lambda, s.friction);
            if (!next) return Status::NumericalFailure;
            const Vec3 change = *next - row.lambda;
            Vec3 impulse = change.x * s.normal;
            if (frictional) impulse = impulse + row.frame.tangential(change);
            apply_impulse(a.dv, a.inverse_mass, row.arm_a, -impulse);
            apply_impulse(b.dv, b.inverse_mass, row.arm_b, impulse);
            if (!finite(a.dv) || !finite(b.dv)) return Status::NumericalFailure;
            row.lambda = *next;
        }

        for (auto& b : candidates) {
            b.after = b.velocity + b.dv;
            if (!finite(b.after)) return Status::NumericalFailure;
        }
        double arithmetic = initial_arithmetic, residual = 0;
        bool has_impulse = false;
        for (auto& row : rows) {
            const auto& s = snapshot_[row.pair];
            row.actual = row.speed(candidate_[s.a].after, candidate_[s.b].after, s.friction > 0, &arithmetic);
            const auto r = coulomb::natural_residual(row.block, row.lambda, row.actual, s.friction);
            if (!r) return Status::NumericalFailure;
            residual = std::max(residual, r->value);
            arithmetic = std::max(arithmetic, r->impulse_speed);
            has_impulse |= row.lambda.x > 0;
        }
        const double tolerance = fixed_tolerance + roundoff * arithmetic;
        if (!std::isfinite(tolerance)) return Status::NumericalFailure;
        if (residual > tolerance) continue;

        // Certify nonpositive discrete contact work within the velocity tolerance.
        double work = 0, total_impulse = 0;
        for (const auto& row : rows) {
            const double friction = snapshot_[row.pair].friction;
            if (!coulomb::cone_feasible(row.lambda, friction)) return Status::NumericalFailure;
            work += row.lambda.x * std::midpoint(row.initial.x, row.actual.x);
            if (friction > 0) {
                work += coulomb::dot(coulomb::tangent(row.lambda), {std::midpoint(row.initial.y, row.actual.y),
                                                                 std::midpoint(row.initial.z, row.actual.z)});
            }
            total_impulse += length(row.lambda);
        }
        if (!std::isfinite(work) || !std::isfinite(total_impulse) ||
            (has_impulse && work > 0 && work / total_impulse > tolerance)) return Status::NumericalFailure;
        if (has_impulse) {
            for (auto& b : candidates) b.velocity = b.after;
        }
        return Status::Stepped;
    }
    return Status::NoConvergence;
}

Status PhysicsWorld::position_pass(std::size_t row_count, double local_scale, double fixed_tolerance,
                                   const WorldStepOptions& options, int& iterations) {
    const auto candidates = std::span(candidate_).first(bodies_.size());
    const auto rows = std::span(position_rows_).first(row_count);
    for (auto& body : candidates) body.displacement = {};
    // The caller populated new rows with zero multipliers for this snapshot.
    const auto evaluate = [&](const PositionRow& row, const Snapshot& s) {
        return row.evaluate(s, candidate_[s.a], candidate_[s.b],
                            bodies_[s.a].body.mass_properties.local_inverse_inertia_diagonal(),
                            bodies_[s.b].body.mass_properties.local_inverse_inertia_diagonal(), options.slop);
    };
    for (int sweep = 0; sweep < options.max_position_iterations; ++sweep) {
        if (iterations == std::numeric_limits<int>::max()) return Status::NumericalFailure;
        ++iterations;
        bool capped = false;
        for (auto& row : rows) {
            const auto& s = snapshot_[row.pair];
            const auto current = evaluate(row, s);
            if (!current) return Status::NumericalFailure;
            const double quotient = current->primal / current->diagonal;
            if (!std::isfinite(quotient)) return Status::NumericalFailure;
            if (current->primal < 0 && row.lambda == 0 &&
                (!(-quotient > 0) || lost_subnormal(current->primal, current->diagonal, -quotient)))
                return Status::NumericalFailure;
            double total = std::max(0.0, row.lambda - quotient);
            if (!std::isfinite(total)) return Status::NumericalFailure;
            double change = total - row.lambda;
            if (change == 0) continue;
            Vec3 phi_a = -change * current->angular_a, phi_b = change * current->angular_b;
            double angle_a = length(phi_a), angle_b = length(phi_b);
            if (!std::isfinite(angle_a) || !std::isfinite(angle_b)) return Status::NumericalFailure;
            const double angle = std::max(angle_a, angle_b);
            if (angle > max_step_angle) {
                const double scale = max_step_angle / angle;
                change *= scale;
                phi_a = scale * phi_a;
                phi_b = scale * phi_b;
                angle_a *= scale;
                angle_b *= scale;
                total = row.lambda + change;
                capped = true;
            }
            if (!candidate_[s.a].advance(-change, s.normal, phi_a, angle_a) ||
                !candidate_[s.b].advance(change, s.normal, phi_b, angle_b)) return Status::NumericalFailure;
            row.lambda = total;
        }

        double residual = 0, arithmetic = local_scale;
        bool has_multiplier = false;
        for (const auto& row : rows) {
            const auto& s = snapshot_[row.pair];
            const auto current = evaluate(row, s);
            if (!current) return Status::NumericalFailure;
            const double dual = current->diagonal * row.lambda;
            if (!std::isfinite(dual)) return Status::NumericalFailure;
            residual = std::max(residual, std::abs(std::min(current->primal, dual)));
            arithmetic = std::max({arithmetic, current->arm_scale, dual, magnitude(candidate_[s.a].displacement),
                                   magnitude(candidate_[s.b].displacement)});
            has_multiplier |= row.lambda > 0;
        }
        const double tolerance = fixed_tolerance + roundoff * arithmetic;
        if (!std::isfinite(tolerance)) return Status::NumericalFailure;
        if (capped || residual > tolerance) continue;
        // Noncommuting rotations can drift even if all multipliers retract.
        if (!has_multiplier) return Status::NumericalFailure;
        for (auto& b : candidates) {
            if (b.inverse_mass.linear == 0) continue;
            b.position = b.position + b.displacement;
            if (!finite(b.position)) return Status::NumericalFailure;
        }
        return Status::Stepped;
    }
    return Status::NoConvergence;
}

Status PhysicsWorld::correct_positions(const WorldStepOptions& options, WorldStepResult& result) {
    double certificate_tolerance = options.absolute_position_tolerance;
    for (;;) {
        std::size_t count = 0;
        if (const auto status = snapshot(count); status != Status::Stepped) return status;
        result.position_manifolds = count;
        bool needs_correction = false;
        double initial_violation = 0, local_scale = options.slop;
        std::size_t rows = 0;
        for (std::size_t m = 0; m < count; ++m) {
            const auto& s = snapshot_[m];
            const auto& a = candidate_[s.a];
            const auto& b = candidate_[s.b];
            const double world_positions = std::max(magnitude(a.position), magnitude(b.position));
            for (std::size_t i = 0; i < s.manifold.count; ++i) {
                const auto& p = s.manifold.points[i];
                const Vec3 ra = rotate(a.orientation, p.local_point_a), rb = rotate(b.orientation, p.local_point_b);
                const Vec3 delta = s.centers + (rb - ra);
                const double gap = dot(delta, s.normal);
                const double violation = -gap - options.slop;
                if (!finite(delta) || !std::isfinite(violation)) return Status::NumericalFailure;
                const double local = std::max({magnitude(s.centers), magnitude(ra), magnitude(rb), std::abs(gap)});
                const double local_uncertainty = roundoff * local;
                const double world_uncertainty = roundoff * std::max(world_positions, local);
                // Fail if large world coordinates make position roundoff exceed the physical gap allowance.
                if (world_uncertainty > options.slop + options.absolute_position_tolerance + local_uncertainty)
                    return Status::NumericalFailure;
                needs_correction |= violation > certificate_tolerance + world_uncertainty;
                initial_violation = std::max(initial_violation, violation);
                local_scale = std::max(local_scale, local);
                position_rows_[rows++] = {m, i, 0};
            }
        }
        if (!needs_correction) return Status::Stepped;
        if (result.position_passes == options.max_position_passes) return Status::NoConvergence;
        certificate_tolerance = options.absolute_position_tolerance + options.relative_position_tolerance * initial_violation;
        if (!std::isfinite(certificate_tolerance)) return Status::NumericalFailure;
        const auto status = position_pass(rows, local_scale, certificate_tolerance, options, result.position_iterations);
        if (status != Status::Stepped) return status;
        ++result.position_passes;
    }
}

WorldStepResult PhysicsWorld::step(double dt, const WorldStepOptions& options) {
    if (!(dt > 0) || !std::isfinite(dt) || !finite(gravity_) || !valid(options)) return {Status::InvalidInput};
    for (const auto& wb : bodies_) if (!valid(wb)) return {Status::InvalidInput};
    if (bodies_.empty()) return {Status::Stepped};
    const auto candidates = std::span(candidate_).first(bodies_.size());
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const auto& body = bodies_[k].body;
        auto& b = candidates[k];
        b = {};
        b.position = body.position;
        b.orientation = body.orientation;
        if (body.mass_properties.is_static()) continue;
        b.inverse_mass = {body.mass_properties.inverse_mass(), world_inverse_inertia(body)};
        const Vec3 momentum = world_inertia(body) * body.angular_velocity;
        const Vec3 torque = body.accumulated_torque - cross(body.angular_velocity, momentum);
        b.velocity = {body.linear_velocity + (gravity_ + b.inverse_mass.linear * body.accumulated_force) * dt,
                      body.angular_velocity + (b.inverse_mass.angular * torque) * dt};
        if (!finite(b.velocity)) return {};
    }

    WorldStepResult result;
    std::size_t count = 0;
    result.status = snapshot(count);
    if (result.status != Status::Stepped) return result;
    result.velocity_manifolds = count;
    result.status = solve_velocities(count, options, result.velocity_iterations);
    if (result.status != Status::Stepped) return result;
    result.status = Status::NumericalFailure;
    // Advance trial poses with post-impulse velocities; dynamic state publishes only after position certification.
    for (auto& b : candidates) {
        if (b.inverse_mass.linear == 0) continue;
        b.position = b.position + b.velocity.linear * dt;
        const Vec3 phi = b.velocity.angular * dt;
        const double angle = length(phi);
        if (!finite(b.position) || !std::isfinite(angle)) return result;
        const auto orientation = rotated(b.orientation, phi, angle);
        if (!orientation) return result;
        b.orientation = *orientation;
    }
    result.status = correct_positions(options, result);
    if (result.status != Status::Stepped) return result;
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const auto& b = candidates[k];
        if (b.inverse_mass.linear == 0) continue;
        auto& out = bodies_[k].body;
        out.position = b.position;
        out.orientation = b.orientation;
        out.linear_velocity = b.velocity.linear;
        out.angular_velocity = b.velocity.angular;
        clear_forces(out);
    }
    return result;
}

} // namespace physics::world
