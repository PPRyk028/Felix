#include "physics/coupling/rigid_soft_coupler.h"

#include "coupling_kernel.h"
#include "softbody/fem_kernel.h"

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace physics::coupling {
namespace {

using namespace detail;
using dynamics::RigidBody;

struct Node {
    bool free = false;
    Mat3 inertia = Mat3::zero(), factor = Mat3::zero();
    Vec3 applied{}, predictor{}, displacement{}, residual{}, product{};
    Vec3 direction{}, cg_r{}, cg_z{}, cg_p{}, change{}, rounded{};
};

struct ElementWork {
    Mat3 entry{};
    Strain strain{};
    Matrix9 projected{};
};

struct Scratch {
    std::vector<Node> nodes;
    std::vector<ElementWork> elements;
    std::vector<Solid> solids;
    std::vector<Vec3> saved_positions, saved_velocities, saved_forces, positions, velocities;
    Geometry entry, trial;
    std::vector<CornerExit> corner_exits;

    void size_for(const Mesh& mesh, std::size_t row_capacity) {
        const auto n = mesh.rest.size();
        // Slots [0, n) are FEM vertices; slots n and n + 1 hold rigid translation and world spin.
        nodes.resize(n + 2);
        elements.resize(mesh.tets.size());
        solids.resize(mesh.tets.size());
        saved_positions.resize(n);
        saved_velocities.resize(n);
        saved_forces.resize(n);
        positions.resize(n);
        velocities.resize(n);
        entry.storage.resize(row_capacity);
        trial.storage.resize(row_capacity);
        if (mesh.box_manifold_boundary) corner_exits.resize(mesh.boundary.size());
    }
};

bool valid_arguments(const RigidBody& rigid, double friction, double dt, const RigidSoftStepOptions& o) {
    return positive(dt) && nonnegative(friction) && finite(rigid.position) && finite(rigid.linear_velocity) &&
           finite(rigid.angular_velocity) && finite(rigid.accumulated_force) && finite(rigid.accumulated_torque) &&
           std::abs(norm_squared(rigid.orientation) - 1) <= roundoff && nonnegative(o.absolute_force_tolerance) &&
           nonnegative(o.relative_force_tolerance) && nonnegative(o.gap_tolerance) &&
           positive(o.friction_smoothing_velocity) && o.max_outer_iterations >= 0 && o.max_cg_iterations >= 0 &&
           o.max_line_search_trials >= 0 && o.max_contact_passes >= 0 && o.max_geometry_passes >= 0;
}

struct Solve {
    const Mesh& mesh;
    Scratch& w;
    SoftBody& soft;
    RigidBody& rigid;
    const RigidSoftStepOptions& opt;
    const double mu, dt, characteristic_length;
    const geometry::Box* box;
    // Sphere normals pass through the rigid center of mass, so only Box normal forces apply rigid torque.
    const bool rotational_normal = box != nullptr;
    RigidSoftStepResult result{};
    RigidBody trial{};
    double band = 0, smoothing = 0, reference = 0, tolerance = 0;
    const bool dynamic = !rigid.mass_properties.is_static();

    std::size_t translation() const { return mesh.rest.size(); }
    std::size_t spin() const { return translation() + 1; }
    Node& linear() { return w.nodes[translation()]; }
    Node& angular() { return w.nodes[spin()]; }

    Vec3 relative_translation(const Row& r, Vec3 Node::* field) const {
        Vec3 value = -(w.nodes[translation()].*field);
        for (std::size_t i = 0; i < r.arity; ++i)
            value = value + r.weights[i] * (w.nodes[r.ids[i]].*field);
        return value;
    }
    Vec3 relative_normal(const Row& r, Vec3 Node::* field) const {
        const auto translation = relative_translation(r, field);
        return rotational_normal ? translation - cross(w.nodes[spin()].*field, r.arm) : translation;
    }
    Vec3 slip(const Row& r, Vec3 Node::* field) const {
        return tangent(relative_translation(r, field) - cross(w.nodes[spin()].*field, r.arm), r.normal);
    }
    void scatter_translation(const Row& r, Vec3 v, Vec3 Node::* field) {
        for (std::size_t i = 0; i < r.arity; ++i) {
            auto& node = w.nodes[r.ids[i]];
            if (node.free) node.*field = (node.*field) + r.weights[i] * v;
        }
        if (dynamic) w.nodes[translation()].*field = (w.nodes[translation()].*field) - v;
    }
    void scatter_tangent(const Row& r, Vec3 v, Vec3 Node::* field) {
        scatter_translation(r, v, field);
        if (dynamic) w.nodes[spin()].*field = (w.nodes[spin()].*field) - cross(r.arm, v);
    }
    void scatter_normal(const Row& r, Vec3 v, Vec3 Node::* field) {
        if (rotational_normal)
            scatter_tangent(r, v, field);
        else
            scatter_translation(r, v, field);
    }
    Mat3 gradient(std::size_t e, Vec3 Node::* field) const {
        const auto& t = mesh.tets[e];
        const Vec3 a = w.nodes[t[0]].*field;
        return columns((w.nodes[t[1]].*field) - a, (w.nodes[t[2]].*field) - a, (w.nodes[t[3]].*field) - a) *
               mesh.elements[e].inverse;
    }
    double norm(Vec3 Node::* field) const {
        double n = 0;
        for (std::size_t i = 0; i < w.nodes.size(); ++i) {
            const Vec3 v = w.nodes[i].*field;
            if (!finite(v)) return std::numeric_limits<double>::infinity();
            n = std::max(n, i == spin() ? magnitude(v) / characteristic_length : magnitude(v));
        }
        return n;
    }
    double dot_fields(Vec3 Node::* lhs, Vec3 Node::* rhs) const {
        double d = 0;
        for (const auto& n : w.nodes)
            d += dot(n.*lhs, n.*rhs);
        return d;
    }

    bool initialize() {
        const double dt2 = dt * dt;
        smoothing = mu > 0 ? dt * opt.friction_smoothing_velocity : 1;
        if (!positive(smoothing)) return false;
        double motion = 0, applied = 0;
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            auto& n = w.nodes[i];
            n = {};
            n.free = mesh.pinned[i] == 0;
            if (!n.free) continue;
            const double mass = mesh.masses[i];
            n.inertia = diagonal(mass / dt2);
            n.applied = mass * soft.gravity() + soft.forces()[i];
            n.predictor = dt * soft.velocities()[i] + dt2 * (soft.gravity() + soft.forces()[i] / mass);
            if (!positive(n.inertia(0, 0)) || !finite(n.predictor) || !finite(n.applied)) return false;
            applied = std::max(applied, magnitude(n.applied));
            motion = std::max(motion, length(n.predictor));
        }
        linear() = {};
        angular() = {};
        if (dynamic) {
            auto& x = linear();
            auto& a = angular();
            x.free = a.free = true;
            x.inertia = diagonal(rigid.mass_properties.mass() / dt2);
            a.inertia = divide(dynamics::world_inertia(rigid), dt2);
            x.applied = rigid.accumulated_force;
            a.applied = rigid.accumulated_torque;
            x.predictor = dt * rigid.linear_velocity + dt2 * dynamics::linear_acceleration(rigid);
            a.predictor = dt * rigid.angular_velocity + dt2 * dynamics::angular_acceleration(rigid);
            if (!positive(x.inertia(0, 0)) || !finite(a.inertia) || !finite(x.predictor) || !finite(a.predictor))
                return false;
            applied = std::max({applied, magnitude(x.applied), magnitude(a.applied) / characteristic_length});
            motion += length(x.predictor);
        }
        band = std::max(16 * opt.gap_tolerance + roundoff * (mesh.length_scale + characteristic_length),
                        std::min(.25 * (box ? minimum(box->half_extents()) : characteristic_length), motion));
        if (!std::isfinite(band)) return false;
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto a = mesh.elements[e].pose_strain(mesh.tets[e], mesh.rest, soft.positions());
            if (!a) return false;
            w.elements[e].entry = *a;
        }
        for (auto& n : w.nodes)
            n.displacement = n.predictor;
        if (!residual({}, Residual::Physical)) return false;
        reference = std::max(applied, result.force_residual);
        tolerance = opt.absolute_force_tolerance + opt.relative_force_tolerance * reference;
        return std::isfinite(reference) && std::isfinite(tolerance);
    }

    bool immovable(const Row& r) const {
        return !dynamic && std::all_of(r.ids.begin(), r.ids.begin() + static_cast<std::ptrdiff_t>(r.arity),
                                       [&](std::size_t i) { return mesh.pinned[i] != 0; });
    }
    double gap(const Row& r) const { return r.offset + dot(relative_normal(r, &Node::displacement), r.normal); }
    Status linearize(Geometry& frame, Vec3 Node::* at) {
        for (auto& r : frame.rows()) {
            if (immovable(r)) {
                if (r.gap < -opt.gap_tolerance) return Status::InvalidInput;
                continue;
            }
            double compliance = 0;
            for (std::size_t a = 0; a < r.arity; ++a) {
                const auto i = r.ids[a];
                if (w.nodes[i].free)
                    compliance += r.weights[a] * r.weights[a] / (w.nodes[i].inertia(0, 0) + mesh.stiffness[i]);
            }
            if (dynamic) {
                const Vec3 arm = cross(r.arm, r.normal);
                compliance +=
                    dt * dt *
                    (rigid.mass_properties.inverse_mass() + dot(arm, dynamics::world_inverse_inertia(rigid) * arm));
            }
            r.penalty = 10 / compliance;
            r.offset = r.gap - dot(relative_normal(r, at), r.normal);
            if (!positive(r.penalty) || !std::isfinite(r.offset)) return Status::NumericalFailure;
        }
        return Status::Stepped;
    }

    enum class Residual { Augmented, Physical, Published };

    bool residual(std::span<const Row> rows, Residual mode) {
        const bool published = mode == Residual::Published;
        const auto field = published ? &Node::rounded : &Node::displacement;
        for (auto& n : w.nodes)
            n.residual = n.inertia * ((n.*field) - n.predictor);
        if (published) {
            for (std::size_t i = 0; i < mesh.rest.size(); ++i)
                if (w.nodes[i].free)
                    w.nodes[i].residual =
                        (mesh.masses[i] / dt) * (w.velocities[i] - soft.velocities()[i]) - w.nodes[i].applied;
            if (dynamic) {
                linear().residual =
                    (rigid.mass_properties.mass() / dt) * (trial.linear_velocity - rigid.linear_velocity) -
                    rigid.accumulated_force;
                const Mat3 inertia = dynamics::world_inertia(rigid);
                // Discrete Newton-Euler torque residual using the frozen entry world inertia tensor.
                angular().residual = (inertia * (trial.angular_velocity - rigid.angular_velocity)) / dt +
                                     cross(rigid.angular_velocity, inertia * rigid.angular_velocity) -
                                     rigid.accumulated_torque;
            }
        }
        const auto& material = mesh.moduli;
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& elem = mesh.elements[e];
            const auto& tet = mesh.tets[e];
            auto& work = w.elements[e];
            const auto a = published ? elem.pose_strain(tet, mesh.rest, w.positions)
                                     : std::optional{plus(work.entry, gradient(e, field))};
            if (!a) return false;
            const auto s = strain(*a);
            if (!s) return false;
            work.strain = *s;
            const Mat3 p = times(elem.volume, stress(*s, material.mu, material.mu_bar, material.lambda_bar));
            if (!finite(p)) return false;
            for (std::size_t j = 0; j < 4; ++j) {
                auto& n = w.nodes[tet[j]];
                if (n.free) n.residual = n.residual + p * elem.shape_gradient[j];
            }
        }
        for (const auto& r : rows) {
            if (r.penalty == 0 && !published) continue; // Stationary row.
            double force = r.lambda;
            if (mode == Residual::Augmented) {
                const double d = gap(r);
                if (!std::isfinite(d)) return false;
                force = reaction(r.penalty, r.lambda, d);
            }
            if (!std::isfinite(force)) return false;
            scatter_normal(r, -force * r.normal, &Node::residual);
            const double friction = mu * r.lambda;
            if (friction != 0) {
                const Vec3 t = slip(r, field);
                const double rho = slip_radius(t, smoothing);
                if (!positive(rho)) return false;
                scatter_tangent(r, friction * (t / rho), &Node::residual);
            }
        }
        result.force_residual = norm(&Node::residual);
        return std::isfinite(result.force_residual);
    }

    bool project_operator(Geometry& g) {
        for (auto& n : w.nodes)
            n.factor = n.inertia;
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            auto& work = w.elements[e];
            const auto& m = mesh.moduli;
            bool clamped;
            if (!project(physical_hessian(work.strain, m.mu, m.mu_bar, m.lambda_bar), work.projected, clamped) ||
                (clamped && !increment(result.clamped_hessian_evaluations)))
                return false;
            const auto& elem = mesh.elements[e];
            for (std::size_t a = 0; a < 4; ++a) {
                auto& n = w.nodes[mesh.tets[e][a]];
                if (n.free)
                    n.factor = plus(n.factor, diagonal_block(work.projected, elem.shape_gradient[a], elem.volume));
            }
        }
        for (auto& r : g.rows()) {
            r.hessian = Mat3::zero();
            const double k = reaction(r.penalty, r.lambda, gap(r)) > 0 ? r.penalty : 0;
            if (k == 0 && r.lambda == 0) continue;
            const double friction = mu * r.lambda;
            if (friction != 0) {
                const Vec3 t = slip(r, &Node::displacement);
                const double rho = slip_radius(t, smoothing);
                if (!positive(rho)) return false;
                auto block = Mat3::identity();
                add_dyad(block, -1, r.normal);
                add_dyad(block, -1, t / rho);
                r.hessian = times(friction / rho, block);
            }
            auto translational = r.hessian;
            add_dyad(translational, k, r.normal);
            for (std::size_t a = 0; a < r.arity; ++a) {
                auto& n = w.nodes[r.ids[a]];
                if (n.free) n.factor = plus(n.factor, times(r.weights[a] * r.weights[a], translational));
            }
            if (dynamic) {
                const Vec3 a = r.arm;
                const Mat3 cross_arm = columns({0, a.z, -a.y}, {-a.z, 0, a.x}, {a.y, -a.x, 0});
                linear().factor = plus(linear().factor, translational);
                angular().factor =
                    plus(angular().factor,
                         transpose(cross_arm) * (rotational_normal ? translational : r.hessian) * cross_arm);
            }
        }
        for (auto& n : w.nodes) {
            if (!n.free) continue;
            const auto factor = cholesky(n.factor);
            if (!factor) return false;
            n.factor = *factor;
        }
        return true;
    }

    void apply_operator(const Geometry& geometry, Vec3 Node::* field) {
        for (auto& n : w.nodes)
            n.product = n.inertia * (n.*field);
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& elem = mesh.elements[e];
            const Mat3 p = apply_projected_hessian(w.elements[e].projected, gradient(e, field), elem.volume);
            for (std::size_t j = 0; j < 4; ++j) {
                auto& n = w.nodes[mesh.tets[e][j]];
                if (n.free) n.product = n.product + p * elem.shape_gradient[j];
            }
        }
        for (const auto& r : geometry.rows()) {
            if (reaction(r.penalty, r.lambda, gap(r)) > 0)
                scatter_normal(r, (r.penalty * dot(relative_normal(r, field), r.normal)) * r.normal, &Node::product);
            if (mu * r.lambda != 0) scatter_tangent(r, r.hessian * slip(r, field), &Node::product);
        }
    }

    Status cg(const Geometry& g, double target) {
        for (auto& n : w.nodes) {
            n.direction = {};
            n.cg_r = -n.residual;
        }
        double previous = 0;
        for (int i = 0; i < opt.max_cg_iterations; ++i) {
            for (auto& n : w.nodes)
                n.cg_z = n.free ? substitute(n.factor, n.cg_r) : Vec3{};
            const double rz = dot_fields(&Node::cg_r, &Node::cg_z);
            if (!positive(rz)) return Status::NumericalFailure;
            for (auto& n : w.nodes)
                n.cg_p = previous == 0 ? n.cg_z : n.cg_z + (rz / previous) * n.cg_p;
            apply_operator(g, &Node::cg_p);
            const double curvature = dot_fields(&Node::cg_p, &Node::product);
            if (!positive(curvature) || !increment(result.cg_iterations)) return Status::NumericalFailure;
            const double alpha = rz / curvature;
            if (!positive(alpha)) return Status::NumericalFailure;
            for (auto& n : w.nodes) {
                n.direction = n.direction + alpha * n.cg_p;
                n.cg_r = n.cg_r - alpha * n.product;
            }
            const double error = norm(&Node::cg_r);
            if (!std::isfinite(error) || !std::isfinite(norm(&Node::direction))) return Status::NumericalFailure;
            previous = rz;
            if (error <= target) {
                apply_operator(g, &Node::direction);
                for (auto& n : w.nodes)
                    n.cg_r = -n.residual - n.product;
                const double actual = norm(&Node::cg_r);
                if (!std::isfinite(actual)) return Status::NumericalFailure;
                if (actual <= target) return Status::Stepped;
                previous = 0;
            }
        }
        return Status::NoConvergence;
    }

    Status line_search(const Geometry& g, double slope) {
        constexpr double armijo = 1e-4;
        double scale = 1;
        for (int i = 0; i < opt.max_line_search_trials; ++i, scale *= .5) {
            double change = 0;
            for (auto& n : w.nodes) {
                n.change = (n.displacement + scale * n.direction) - n.displacement;
                change += dot(n.inertia * ((n.displacement - n.predictor) + .5 * n.change), n.change);
            }
            const auto& m = mesh.moduli;
            for (std::size_t e = 0; e < mesh.tets.size(); ++e)
                change += mesh.elements[e].volume * elastic_change(w.elements[e].strain, gradient(e, &Node::change),
                                                                   m.mu, m.mu_bar, m.lambda_bar);
            for (const auto& r : g.rows()) {
                if (r.penalty == 0) continue;
                const double delta = dot(relative_normal(r, &Node::change), r.normal), g0 = gap(r);
                const double g1 = g0 + delta;
                if (!std::isfinite(g1)) {
                    change = std::numeric_limits<double>::infinity();
                    break;
                }
                const double f0 = reaction(r.penalty, r.lambda, g0), f1 = reaction(r.penalty, r.lambda, g1);
                if (f0 > 0 && f1 > 0)
                    change -= (.5 * f0 + .5 * f1) * delta;
                else if (f0 != f1)
                    change += (.5 * f0 + .5 * f1) * ((f1 - f0) / r.penalty);
                if (mu * r.lambda != 0) {
                    const Vec3 t = slip(r, &Node::displacement), d = slip(r, &Node::change);
                    const auto radius_change = slip_radius_change(t, d, smoothing);
                    if (!radius_change) {
                        change = std::numeric_limits<double>::infinity();
                        break;
                    }
                    change += (mu * r.lambda) * *radius_change;
                }
            }
            if (std::isfinite(change) && change < 0 && change <= armijo * scale * slope) {
                for (auto& n : w.nodes)
                    n.displacement = n.displacement + n.change;
                return Status::Stepped;
            }
            if (!increment(result.line_search_backtracks)) return Status::NumericalFailure;
        }
        return Status::NoConvergence;
    }

    Status newton(Geometry& g, double target) {
        if (!residual(g.rows(), Residual::Augmented)) return Status::NumericalFailure;
        const double initial = std::max(reference, result.force_residual);
        for (int i = 0; result.force_residual > target; ++i) {
            if (i == opt.max_outer_iterations) return Status::NoConvergence;
            if (!increment(result.outer_iterations) || !project_operator(g)) return Status::NumericalFailure;
            const double r = result.force_residual;
            const double cg_target =
                std::min(.5 * r, std::max(.1 * target, std::min(.1, std::sqrt(r / initial)) * r));
            const auto cg_status = cg(g, cg_target);
            if (cg_status != Status::Stepped) return cg_status;
            const double slope = dot_fields(&Node::residual, &Node::direction);
            if (!(slope < 0) || !std::isfinite(slope)) return Status::NumericalFailure;
            const auto search = line_search(g, slope);
            if (search != Status::Stepped) return search;
            if (!residual(g.rows(), Residual::Augmented)) return Status::NumericalFailure;
        }
        return Status::Stepped;
    }

    Status inner(Geometry& g) {
        // Reserve part of the mechanical tolerance for the unlagged friction
        // and rounded geometry/velocity certificates.
        for (int pass = 0; pass < opt.max_contact_passes; ++pass) {
            if (!increment(result.contact_passes)) return Status::NumericalFailure;
            const auto status = newton(g, .2 * tolerance);
            if (status != Status::Stepped) return status;
            double gap_error = 0;
            for (auto& r : g.rows()) {
                const double value = gap(r);
                if (!std::isfinite(value)) return Status::NumericalFailure;
                r.lambda = reaction(r.penalty, r.lambda, value);
                if (!std::isfinite(r.lambda)) return Status::NumericalFailure;
                gap_error = std::max(gap_error, r.lambda > 0 ? std::abs(value) : -value);
            }
            // Test the true regularized friction force after the AL update.
            if (gap_error <= opt.gap_tolerance) {
                if (!residual(g.rows(), Residual::Physical)) return Status::NumericalFailure;
                if (result.force_residual <= .5 * tolerance) return Status::Stepped;
            }
        }
        return Status::NoConvergence;
    }

    bool make_candidate() {
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            auto& n = w.nodes[i];
            w.positions[i] = n.free ? soft.positions()[i] + n.displacement : soft.positions()[i];
            n.rounded = w.positions[i] - soft.positions()[i];
            w.velocities[i] = n.rounded / dt;
            if (!finite(w.positions[i]) || !finite(w.velocities[i])) return false;
        }
        trial = rigid;
        if (dynamic) {
            trial.position = rigid.position + linear().displacement;
            linear().rounded = trial.position - rigid.position;
            angular().rounded = angular().displacement;
            trial.linear_velocity = linear().rounded / dt;
            trial.angular_velocity = angular().rounded / dt;
            const auto orientation = rotate_by(rigid.orientation, angular().rounded);
            if (!orientation || !finite(trial.position) || !finite(trial.linear_velocity) ||
                !finite(trial.angular_velocity))
                return false;
            trial.orientation = *orientation;
        } else {
            trial.linear_velocity = {};
            trial.angular_velocity = {};
        }
        dynamics::clear_forces(trial);
        return true;
    }

    // Warm-start multipliers across geometry passes; settle only when every active row maps uniquely 1-to-1.
    bool transfer(const Geometry& frame, Geometry& fresh) const {
        bool settled = true;
        const auto count = [](std::span<const Row> rows, const Row& r) {
            return std::count_if(rows.begin(), rows.end(), [&](const Row& x) { return same_key(r, x); });
        };
        for (const auto& r : frame.rows()) {
            if (r.lambda == 0) continue;
            const auto j =
                std::find_if(fresh.rows().begin(), fresh.rows().end(), [&](const Row& x) { return same_key(r, x); });
            if (j == fresh.rows().end() || count(frame.rows(), r) != 1 || count(fresh.rows(), r) != 1) {
                settled = false;
                continue;
            }
            j->lambda = r.lambda;
        }
        return settled;
    }

    void publish() {
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            if (mesh.pinned[i]) continue;
            soft.positions()[i] = w.positions[i];
            soft.velocities()[i] = w.velocities[i];
        }
        std::fill(soft.forces().begin(), soft.forces().end(), Vec3{});
        rigid = trial;
    }
    Status unresolved_precision(const Geometry& g) const {
        // A full ULP beyond the gap allowance matters only when the actual
        // rounded state failed certification. Never enlarge the allowance.
        const auto spacing = [](Vec3 x) {
            const double a = magnitude(x);
            return std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
        };
        for (const auto& r : g.rows()) {
            if (r.gap >= -opt.gap_tolerance && (r.lambda == 0 || std::abs(r.gap) <= opt.gap_tolerance)) continue;
            double ulp = dynamic ? spacing(trial.position) : 0;
            for (std::size_t j = 0; j < r.arity; ++j)
                if (w.nodes[r.ids[j]].free) ulp = std::max(ulp, spacing(w.positions[r.ids[j]]));
            if (ulp > opt.gap_tolerance && opt.gap_tolerance > 0) return Status::NumericalFailure;
        }
        // Force resolution is set by the local mass block times a position
        // ULP. Restrict this diagnostic to failed rounded mechanical balance.
        if (result.force_residual > tolerance) {
            for (std::size_t i = 0; i < mesh.rest.size(); ++i)
                if (w.nodes[i].free && magnitude(w.nodes[i].residual) > tolerance &&
                    w.nodes[i].inertia(0, 0) * spacing(w.positions[i]) > tolerance)
                    return Status::NumericalFailure;
            if (dynamic && magnitude(w.nodes[translation()].residual) > tolerance &&
                w.nodes[translation()].inertia(0, 0) * spacing(trial.position) > tolerance)
                return Status::NumericalFailure;
            const auto& rotation = w.nodes[spin()];
            if (rotational_normal && dynamic && magnitude(rotation.residual) / characteristic_length > tolerance &&
                (frobenius_norm(rotation.inertia) * spacing(rotation.rounded)) / characteristic_length > tolerance)
                return Status::NumericalFailure;
        }
        return Status::NoConvergence;
    }

    Status assemble_pose(std::span<const Vec3> x, const RigidBody& pose, double proximity, Geometry& out) {
        if (box) return assemble_box({mesh, w.solids, x, pose, box->half_extents()}, proximity, w.corner_exits, out);
        return assemble_sphere(mesh, w.solids, x, pose.position, characteristic_length, proximity, out);
    }
    Status certify_published(std::span<const Vec3> x, const RigidBody& pose) {
        if (!box) return Status::Stepped;
        return certify_box_published({mesh, w.solids, x, pose, box->half_extents()}, opt.gap_tolerance);
    }

    Status solve(bool endpoint) {
        Geometry* frame = &w.entry;
        Geometry* fresh = &w.trial;
        if (endpoint && frame->count == 0) {
            std::swap(frame, fresh);
            const auto status = linearize(*frame, &Node::displacement);
            if (status != Status::Stepped) return status;
        } else {
            // Rounded is zero at entry, so the initial frame is anchored at entry.
            const auto status = linearize(*frame, &Node::rounded);
            if (status != Status::Stepped) return status;
        }
        Status failure = Status::NoConvergence;
        for (int pass = 0; pass < opt.max_geometry_passes; ++pass) {
            ++result.geometry_passes;
            const auto status = inner(*frame);
            if (status != Status::Stepped) return status;
            if (!make_candidate()) return Status::NumericalFailure;
            const auto geometry = assemble_pose(w.positions, trial, band, *fresh);
            if (geometry != Status::Stepped) return geometry;
            const bool settled = transfer(*frame, *fresh);
            result.max_penetration = 0;
            result.active_contacts = 0;
            double active_gap = 0;
            for (const auto& r : fresh->rows()) {
                if (immovable(r) && r.gap < -opt.gap_tolerance) return Status::InvalidInput;
                result.max_penetration = std::max(result.max_penetration, -r.gap);
                if (r.lambda > 0) {
                    ++result.active_contacts;
                    active_gap = std::max(active_gap, std::abs(r.gap));
                }
            }
            if (!residual(fresh->rows(), Residual::Published)) return Status::NumericalFailure;
            if (settled && std::max(result.max_penetration, active_gap) <= opt.gap_tolerance &&
                result.force_residual <= tolerance) {
                const auto certificate = certify_published(w.positions, trial);
                if (certificate != Status::Stepped) return certificate;
                publish();
                return Status::Stepped;
            }
            failure = settled ? unresolved_precision(*fresh) : Status::NoConvergence;
            std::swap(frame, fresh);
            const auto next_status = linearize(*frame, &Node::rounded);
            if (next_status != Status::Stepped) return next_status;
        }
        return failure;
    }

    RigidSoftStepResult run() {
        if (!positive(dt * dt)) return result;
        // Validate geometry before evaluating the constitutive predictor.
        const auto entry_status = assemble_pose(soft.positions(), rigid, 0, w.entry);
        if (entry_status != Status::Stepped) return {entry_status};
        for (const auto& r : w.entry.rows())
            if (immovable(r) && r.gap < -opt.gap_tolerance) return {Status::InvalidInput};
        if (!dynamic && std::all_of(mesh.pinned.begin(), mesh.pinned.end(), [](auto pin) { return pin != 0; })) {
            for (const auto& r : w.entry.rows()) {
                result.max_penetration = std::max(result.max_penetration, -r.gap);
            }
            const auto certificate = certify_published(soft.positions(), rigid);
            if (certificate != Status::Stepped) return {certificate};
            if (!dynamics::integrate(rigid, dt)) return result;
            std::fill(soft.forces().begin(), soft.forces().end(), Vec3{});
            result.status = Status::Stepped;
            return result;
        }

        // The free predictor can overflow even when the standalone ordered
        // update is representable. Delegate first on separated entry.
        bool endpoint = false;
        bool ambiguous_endpoint = false;
        if (!w.entry.contact) {
            std::copy(soft.positions().begin(), soft.positions().end(), w.saved_positions.begin());
            std::copy(soft.velocities().begin(), soft.velocities().end(), w.saved_velocities.begin());
            std::copy(soft.forces().begin(), soft.forces().end(), w.saved_forces.begin());
            trial = rigid;
            const softbody::SoftBodyStepOptions options{.absolute_force_tolerance = opt.absolute_force_tolerance,
                                                        .relative_force_tolerance = opt.relative_force_tolerance,
                                                        .max_outer_iterations = opt.max_outer_iterations,
                                                        .max_cg_iterations = opt.max_cg_iterations,
                                                        .max_line_search_trials = opt.max_line_search_trials};
            const auto unbound = soft.step(dt, options);
            result.outer_iterations = unbound.outer_iterations;
            result.cg_iterations = unbound.cg_iterations;
            result.line_search_backtracks = unbound.line_search_backtracks;
            result.clamped_hessian_evaluations = unbound.clamped_hessian_evaluations;
            result.force_residual = unbound.force_residual;
            if (unbound.status != softbody::SoftBodyStepStatus::Stepped) {
                result.status = map_soft_status(unbound.status);
                return result;
            }
            const bool integrated = dynamics::integrate(trial, dt);
            Status fresh_status = Status::NumericalFailure;
            if (integrated) fresh_status = assemble_pose(soft.positions(), trial, 0, w.trial);
            if (fresh_status == Status::Stepped && !w.trial.contact) {
                fresh_status = certify_published(soft.positions(), trial);
                if (fresh_status == Status::Stepped) {
                    rigid = trial;
                    result.status = Status::Stepped;
                    return result;
                }
            }
            if (fresh_status == Status::Stepped) {
                std::copy(soft.positions().begin(), soft.positions().end(), w.positions.begin());
                endpoint = true;
            }
            std::copy(w.saved_positions.begin(), w.saved_positions.end(), soft.positions().begin());
            std::copy(w.saved_velocities.begin(), w.saved_velocities.end(), soft.velocities().begin());
            std::copy(w.saved_forces.begin(), w.saved_forces.end(), soft.forces().begin());
            if (fresh_status == Status::IndeterminateGeometry)
                ambiguous_endpoint = true;
            else if (fresh_status != Status::Stepped) {
                result.status = fresh_status;
                return result;
            }
        }

        if (!initialize()) return result;
        const auto geometry = assemble_pose(soft.positions(), rigid, band, w.entry);
        if (geometry != Status::Stepped) {
            result.status = geometry;
            return result;
        }
        if (ambiguous_endpoint) {
            if (w.entry.count == 0) return {Status::IndeterminateGeometry};
            // A genuine proactive row can resolve an invalid free trial.
            // Restart the coupled search at the valid entry configuration.
            for (auto& n : w.nodes)
                n.displacement = {};
        }
        if (endpoint) {
            for (std::size_t i = 0; i < mesh.rest.size(); ++i)
                w.nodes[i].displacement = w.positions[i] - soft.positions()[i];
            if (dynamic) {
                linear().displacement = trial.position - rigid.position;
                if (rotational_normal) angular().displacement = dt * trial.angular_velocity;
            }
            const auto fresh = assemble_pose(w.positions, trial, band, w.trial);
            if (fresh != Status::Stepped) {
                result.status = fresh;
                return result;
            }
        }
        result.status = solve(endpoint);
        return result;
    }
};

} // namespace

struct RigidSoftCoupler::Workspace {
    Mesh mesh;
    Scratch scratch;
};

RigidSoftCoupler::RigidSoftCoupler(std::unique_ptr<Workspace> workspace) noexcept
    : workspace_(std::move(workspace)) {}
RigidSoftCoupler::~RigidSoftCoupler() = default;
RigidSoftCoupler::RigidSoftCoupler(RigidSoftCoupler&&) noexcept = default;
RigidSoftCoupler& RigidSoftCoupler::operator=(RigidSoftCoupler&&) noexcept = default;
RigidSoftCoupler::RigidSoftCoupler(const RigidSoftCoupler& other)
    : workspace_(other.workspace_ ? std::make_unique<Workspace>(*other.workspace_) : nullptr) {}
RigidSoftCoupler& RigidSoftCoupler::operator=(const RigidSoftCoupler& other) {
    if (this != &other) workspace_ = other.workspace_ ? std::make_unique<Workspace>(*other.workspace_) : nullptr;
    return *this;
}

std::size_t RigidSoftCoupler::node_count() const noexcept {
    return workspace_ ? workspace_->mesh.rest.size() : 0;
}
std::size_t RigidSoftCoupler::element_count() const noexcept {
    return workspace_ ? workspace_->mesh.tets.size() : 0;
}
std::size_t RigidSoftCoupler::boundary_triangle_count() const noexcept {
    return workspace_ ? workspace_->mesh.boundary.size() : 0;
}

RigidSoftCouplerCreateResult create_rigid_soft_coupler(const SoftBody& soft) try {
    if (soft.node_count() == 0 || soft.element_count() == 0) return {CreateStatus::InvalidMesh};
    auto workspace = std::make_unique<RigidSoftCoupler::Workspace>();
    auto& m = workspace->mesh;
    const auto status = prepare_mesh(m, soft);
    if (status != CreateStatus::Created) return {status};
    workspace->scratch.size_for(m, prepare_box_boundary(m));
    return {CreateStatus::Created, RigidSoftCoupler(std::move(workspace))};
} catch (const std::bad_alloc&) {
    return {CreateStatus::NumericalFailure};
} catch (const std::length_error&) {
    return {CreateStatus::NumericalFailure};
}

RigidSoftStepResult RigidSoftCoupler::step(SoftBody& soft, RigidBody& rigid, const geometry::ConvexShape& shape,
                                           double friction, double dt, const RigidSoftStepOptions& options) {
    if (!workspace_ || shape.valueless_by_exception() || !valid_arguments(rigid, friction, dt, options) ||
        !workspace_->mesh.matches(soft) || !finite(soft.gravity()))
        return {Status::InvalidInput};
    const auto& mesh = workspace_->mesh;
    for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
        if (!finite(soft.positions()[i]) || !finite(soft.velocities()[i]) || !finite(soft.forces()[i]) ||
            (mesh.pinned[i] && (!same(soft.positions()[i], mesh.rest[i]) || !same(soft.velocities()[i], {}))))
            return {Status::InvalidInput};
    }
    const auto* sphere = std::get_if<geometry::Sphere>(&shape);
    const auto* box = std::get_if<geometry::Box>(&shape);
    if (soft.plane_count() != 0 || (!sphere && !box) || (box && !mesh.box_manifold_boundary))
        return {Status::UnsupportedConfiguration};
    const double characteristic_length = box ? magnitude(box->half_extents()) : sphere->radius();
    Solve solve{mesh, workspace_->scratch, soft, rigid, options, friction, dt, characteristic_length, box};
    return solve.run();
}

} // namespace physics::coupling
