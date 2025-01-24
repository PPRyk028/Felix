#include "physics/softbody/soft_body.h"

#include "fem_kernel.h"

#include "physics/math/mat3.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace physics::softbody {
namespace {

using math::Mat3;
using math::Vec3;
using CreateStatus = SoftBodyCreateStatus;
using StepStatus = SoftBodyStepStatus;
using namespace fem;

constexpr double armijo = 1e-4;

bool increment(int& count) {
    if (count == std::numeric_limits<int>::max()) return false;
    ++count;
    return true;
}

std::optional<double> plane_gap(const SoftBodyPlane& plane, Vec3 position) {
    const Vec3 offset = position - plane.point;
    const double gap = dot(offset, plane.normal);
    return finite(offset) && std::isfinite(gap) ? std::optional{gap} : std::nullopt;
}

} // namespace

struct SoftBody::Element : fem::ReferenceElement {
    Mat3 gradient(const TetrahedronIndices&, std::span<const NodeWork>, Vec3 NodeWork::*field) const;
};

struct SoftBody::ElementWork {
    Mat3 entry_strain{};
    Strain current{};
    Matrix9 projected{};
};

struct SoftBody::NodeWork {
    double weight = 0, penalty = 0;
    Vec3 applied{}, predictor{}, displacement{}, residual{};
    Vec3 direction{}, cg_r{}, cg_p{}, cg_z{}, product{};
    Vec3 trial{}, change{};
    Mat3 inertia_contact = Mat3::zero(), factor = Mat3::zero();
};

Mat3 SoftBody::Element::gradient(const TetrahedronIndices& tet, std::span<const NodeWork> work,
                                 Vec3 NodeWork::*field) const {
    const Vec3 base = work[tet[0]].*field;
    return columns(work[tet[1]].*field - base, work[tet[2]].*field - base, work[tet[3]].*field - base) * inverse;
}

SoftBody::SoftBody() = default;
SoftBody::~SoftBody() = default;
SoftBody::SoftBody(SoftBody&&) noexcept = default;
SoftBody& SoftBody::operator=(SoftBody&&) noexcept = default;

std::size_t SoftBody::node_count() const noexcept { return positions_.size(); }
std::size_t SoftBody::element_count() const noexcept { return tetrahedra_.size(); }
SoftBodyMaterial SoftBody::material() const noexcept { return material_; }
Vec3 SoftBody::gravity() const noexcept { return gravity_; }
void SoftBody::set_gravity(Vec3 gravity) noexcept { gravity_ = gravity; }
std::span<const Vec3> SoftBody::rest_positions() const noexcept { return rest_; }
std::span<const TetrahedronIndices> SoftBody::tetrahedra() const noexcept { return tetrahedra_; }
std::span<const double> SoftBody::masses() const noexcept { return masses_; }
bool SoftBody::is_pinned(std::size_t node) const { return pinned_.at(node) != 0; }
std::span<Vec3> SoftBody::positions() noexcept { return positions_; }
std::span<const Vec3> SoftBody::positions() const noexcept { return positions_; }
std::span<Vec3> SoftBody::velocities() noexcept { return velocities_; }
std::span<const Vec3> SoftBody::velocities() const noexcept { return velocities_; }
std::span<Vec3> SoftBody::forces() noexcept { return forces_; }
std::span<const Vec3> SoftBody::forces() const noexcept { return forces_; }

std::size_t SoftBody::plane_count() const noexcept { return planes_.size(); }
std::span<const SoftBodyPlane> SoftBody::planes() const noexcept { return planes_; }

bool SoftBody::add_plane(const SoftBodyPlane& plane) {
    if (!finite(plane.point) || !finite(plane.normal) ||
        !(std::abs(math::length_squared(plane.normal) - 1) <= roundoff) || !nonnegative(plane.friction))
        return false;
    constexpr auto max_count = std::numeric_limits<std::size_t>::max();
    if (plane_count() == max_count || (node_count() != 0 && plane_count() + 1 > max_count / node_count()))
        throw std::length_error("SoftBody plane workspace size overflow");
    const auto slots = node_count() * (plane_count() + 1);
    // Size scratch before mutating planes_ for strong exception safety; step() cold-starts active multipliers.
    entry_gaps_.resize(slots);
    multipliers_.resize(slots);
    next_multipliers_.resize(slots);
    planes_.push_back(plane);
    return true;
}

void SoftBody::clear_planes() noexcept { planes_.clear(); }

SoftBodyCreateResult create_soft_body(std::span<const Vec3> rest, std::span<const TetrahedronIndices> tetrahedra,
                                     const SoftBodyMaterial& material, std::span<const bool> pinned) {
    fem::Material moduli{};
    const auto material_status = fem::prepare_material(material, moduli);
    if (material_status == fem::MaterialStatus::Invalid) return {CreateStatus::InvalidMaterial};
    if (material_status != fem::MaterialStatus::Valid) return {CreateStatus::NumericalFailure};
    const auto [mu, bulk, mu_bar, lambda_bar] = moduli;
    const double density = material.density;

    if (rest.empty() || tetrahedra.empty() || (!pinned.empty() && pinned.size() != rest.size()))
        return {CreateStatus::InvalidMesh};
    for (Vec3 x : rest) if (!finite(x)) return {CreateStatus::InvalidMesh};
    std::vector<std::uint8_t> referenced(rest.size());
    for (const auto& tet : tetrahedra) {
        for (std::size_t i = 0; i < tet.size(); ++i) {
            if (tet[i] >= rest.size()) return {CreateStatus::InvalidMesh};
            for (std::size_t j = 0; j < i; ++j) if (tet[i] == tet[j]) return {CreateStatus::InvalidMesh};
            referenced[tet[i]] = 1;
        }
    }
    if (std::find(referenced.begin(), referenced.end(), 0) != referenced.end()) return {CreateStatus::InvalidMesh};

    SoftBody body;
    body.material_ = material;
    body.mu_ = mu;
    body.regularized_mu_ = mu_bar;
    body.regularized_lambda_ = lambda_bar;
    body.masses_.resize(rest.size());
    body.rest_stiffness_.resize(rest.size());
    const double modulus_scale = std::max(mu, bulk);
    // (lambda + 4 mu) / 3, evaluated relative to a common modulus scale.
    const double scaled_trace = (bulk / modulus_scale + (10.0 / 3.0) * (mu / modulus_scale)) / 3;
    body.elements_.reserve(tetrahedra.size());
    for (const auto& tet : tetrahedra) {
        fem::ReferenceElement element{};
        const auto element_status = fem::prepare_element(tet, rest, element);
        if (element_status == fem::ElementStatus::Degenerate) return {CreateStatus::DegenerateElement};
        if (element_status != fem::ElementStatus::Valid) return {CreateStatus::NumericalFailure};
        const double volume = element.volume, inverse_norm = frobenius_norm(element.inverse);
        const double stiffness = positive_product({volume, std::max(mu_bar, lambda_bar), inverse_norm, inverse_norm});
        const double lump = positive_product({0.25, density, volume});
        if (!positive(stiffness) || !positive(lump)) return {CreateStatus::NumericalFailure};
        body.elements_.push_back({element});
        for (std::size_t j = 0; j < tet.size(); ++j) {
            body.masses_[tet[j]] += lump;
            const double b = length(element.shape_gradient[j]);
            body.rest_stiffness_[tet[j]] += positive_product({scaled_trace, modulus_scale, volume, b, b});
        }
    }
    for (double m : body.masses_)
        if (!positive(m) || !std::isfinite(1 / m)) return {CreateStatus::NumericalFailure};

    body.rest_.assign(rest.begin(), rest.end());
    body.positions_ = body.rest_;
    body.tetrahedra_.assign(tetrahedra.begin(), tetrahedra.end());
    body.velocities_.resize(rest.size());
    body.forces_.resize(rest.size());
    body.pinned_.assign(pinned.begin(), pinned.end());
    body.pinned_.resize(rest.size());
    body.node_work_.resize(rest.size());
    body.element_work_.resize(tetrahedra.size());
    body.trial_positions_.resize(rest.size());
    body.trial_velocities_.resize(rest.size());
    return {CreateStatus::Created, std::move(body)};
}

bool SoftBody::evaluate_residual(double dt, bool published, bool contact, double smoothing, double& norm) {
    // Publication may fail the tolerance. Keep the Newton residual and
    // constitutive cache available for the following iteration.
    const auto field = published ? &NodeWork::product : &NodeWork::residual;
    for (std::size_t i = 0; i < node_count(); ++i) {
        auto& n = node_work_[i];
        n.*field = {};
        if (!pinned_[i]) {
            n.*field = published ? (masses_[i] / dt) * (trial_velocities_[i] - velocities_[i]) - n.applied
                                 : n.weight * (n.displacement - n.predictor);
            if (!contact) continue;
            const Vec3 displacement = published ? trial_positions_[i] - positions_[i] : n.displacement;
            for (std::size_t p = 0; p < plane_count(); ++p) {
                const auto slot = i * plane_count() + p;
                const auto& plane = planes_[p];
                const Vec3 normal = plane.normal;
                double force = next_multipliers_[slot];
                if (!published) {
                    const double gap = entry_gaps_[slot] + dot(displacement, normal);
                    if (!std::isfinite(gap)) return false;
                    force = reaction(n.penalty, multipliers_[slot], gap);
                }
                n.*field = n.*field - force * normal;
                // Inner Newton minimizes a symmetric lagged-Tresca potential at fixed pass multipliers;
                // publication certifies unlagged regularized Coulomb balance at next_multipliers_.
                const double lagged = published ? force : multipliers_[slot];
                if (plane.friction > 0 && lagged > 0) {
                    const Vec3 slip = tangent(displacement, normal);
                    const double rho = slip_radius(slip, smoothing);
                    if (!positive(rho)) return false;
                    n.*field = n.*field + (plane.friction * lagged) * (slip / rho);
                }
            }
        }
    }
    for (std::size_t e = 0; e < element_count(); ++e) {
        const auto& elem = elements_[e];
        const auto& tet = tetrahedra_[e];
        auto& work = element_work_[e];
        const auto a = published ? elem.pose_strain(tet, rest_, trial_positions_)
                                 : std::optional{plus(work.entry_strain, elem.gradient(tet, node_work_,
                                                                                      &NodeWork::displacement))};
        if (!a) return false;
        const auto s = strain(*a);
        if (!s || !std::isfinite(energy(*s, mu_, regularized_mu_, regularized_lambda_))) return false;
        const Mat3 p = times(elem.volume, stress(*s, mu_, regularized_mu_, regularized_lambda_));
        if (!finite(p)) return false;
        if (!published) work.current = *s;
        for (std::size_t j = 0; j < tet.size(); ++j) {
            if (pinned_[tet[j]]) continue;
            auto& residual = node_work_[tet[j]].*field;
            residual = residual + p * elem.shape_gradient[j];
        }
    }
    norm = 0;
    for (const auto& n : node_work_) {
        if (!finite(n.*field)) return false;
        norm = std::max(norm, magnitude(n.*field));
    }
    return true;
}

bool SoftBody::project_operator(double smoothing, SoftBodyStepResult& result) {
    for (std::size_t i = 0; i < node_count(); ++i) {
        auto& n = node_work_[i];
        n.inertia_contact = diagonal(n.weight);
        if (pinned_[i]) continue;
        for (std::size_t p = 0; p < plane_count(); ++p) {
            const auto slot = i * plane_count() + p;
            const auto& plane = planes_[p];
            const Vec3 normal = plane.normal;
            // The current residual already checked this gap and slip radius
            // using this same displacement and the fixed pass multipliers.
            const double gap = entry_gaps_[slot] + dot(n.displacement, normal);
            const double lagged = multipliers_[slot];
            if (reaction(n.penalty, lagged, gap) > 0) add_dyad(n.inertia_contact, n.penalty, normal);
            if (plane.friction > 0 && lagged > 0) {
                const Vec3 slip = tangent(n.displacement, normal);
                const double rho = slip_radius(slip, smoothing);
                const double coefficient = (plane.friction * lagged) / rho;
                // Tangential stiffness (mu * lambda / rho) * (I - n n^T - s s^T) of the smoothed Tresca potential.
                auto projected = Mat3::identity();
                add_dyad(projected, -1, normal);
                add_dyad(projected, -1, slip / rho);
                n.inertia_contact = plus(n.inertia_contact, times(coefficient, projected));
            }
        }
        n.factor = n.inertia_contact;
    }
    for (std::size_t e = 0; e < element_count(); ++e) {
        const auto& elem = elements_[e];
        const auto& tet = tetrahedra_[e];
        auto& work = element_work_[e];
        bool clamped;
        if (!project(physical_hessian(work.current, mu_, regularized_mu_, regularized_lambda_),
                     work.projected, clamped) ||
            (clamped && !increment(result.clamped_hessian_evaluations))) return false;
        for (std::size_t j = 0; j < tet.size(); ++j) {
            const auto i = tet[j];
            if (pinned_[i]) continue;
            auto& block = node_work_[i].factor;
            block = plus(block, diagonal_block(work.projected, elem.shape_gradient[j], elem.volume));
        }
    }
    for (std::size_t i = 0; i < node_count(); ++i) {
        if (pinned_[i]) continue;
        auto& block = node_work_[i].factor;
        const auto lower = cholesky(block);
        if (!lower) return false;
        block = *lower;
    }
    return true;
}

void SoftBody::apply_operator(Vec3 NodeWork::*input) {
    for (auto& n : node_work_) n.product = planes_.empty() ? n.weight * (n.*input) : n.inertia_contact * (n.*input);
    for (std::size_t e = 0; e < element_count(); ++e) {
        const auto& elem = elements_[e];
        const auto& tet = tetrahedra_[e];
        const Mat3 p = apply_projected_hessian(element_work_[e].projected,
                                               elem.gradient(tet, node_work_, input), elem.volume);
        for (std::size_t j = 0; j < tet.size(); ++j) {
            if (pinned_[tet[j]]) continue;
            auto& product_at_node = node_work_[tet[j]].product;
            product_at_node = product_at_node + p * elem.shape_gradient[j];
        }
    }
}

StepStatus SoftBody::solve_direction(double target, const SoftBodyStepOptions& options, SoftBodyStepResult& result) {
    for (auto& n : node_work_) {
        n.direction = {};
        n.cg_r = -n.residual;
    }
    double previous_rz = 0;
    for (int iter = 0; iter < options.max_cg_iterations; ++iter) {
        double rz = 0;
        for (std::size_t i = 0; i < node_count(); ++i) {
            if (pinned_[i]) continue;
            auto& n = node_work_[i];
            n.cg_z = substitute(n.factor, n.cg_r);
            rz += dot(n.cg_r, n.cg_z);
        }
        if (!positive(rz)) return StepStatus::NumericalFailure;
        const double beta = previous_rz == 0 ? 0 : rz / previous_rz;
        for (auto& n : node_work_) n.cg_p = previous_rz == 0 ? n.cg_z : n.cg_z + beta * n.cg_p;
        apply_operator(&NodeWork::cg_p);
        double curvature = 0;
        for (const auto& n : node_work_) curvature += dot(n.cg_p, n.product);
        if (!positive(curvature) || !increment(result.cg_iterations)) return StepStatus::NumericalFailure;
        const double alpha = rz / curvature;
        if (!positive(alpha)) return StepStatus::NumericalFailure;
        double residual = 0;
        for (auto& n : node_work_) {
            n.direction = n.direction + alpha * n.cg_p;
            n.cg_r = n.cg_r - alpha * n.product;
            if (!finite(n.cg_r) || !finite(n.direction)) return StepStatus::NumericalFailure;
            residual = std::max(residual, magnitude(n.cg_r));
        }
        previous_rz = rz;
        if (residual <= target) {
            // Recurrence drift cannot certify the linear stopping target.
            apply_operator(&NodeWork::direction);
            double actual = 0;
            for (auto& n : node_work_) {
                n.cg_r = -n.residual - n.product;
                if (!finite(n.cg_r)) return StepStatus::NumericalFailure;
                actual = std::max(actual, magnitude(n.cg_r));
            }
            if (actual <= target) return StepStatus::Stepped;
            previous_rz = 0;
        }
    }
    return StepStatus::NoConvergence;
}

StepStatus SoftBody::line_search(double slope, double smoothing, const SoftBodyStepOptions& options,
                                 SoftBodyStepResult& result) {
    double scale = 1;
    for (int iter = 0; iter < options.max_line_search_trials; ++iter, scale *= 0.5) {
        double change = 0;
        for (std::size_t i = 0; i < node_count(); ++i) {
            auto& n = node_work_[i];
            n.trial = n.displacement + scale * n.direction;
            n.change = n.trial - n.displacement;
            change += dot(n.weight * ((n.displacement - n.predictor) + 0.5 * n.change), n.change);
            if (pinned_[i]) continue;
            for (std::size_t p = 0; p < plane_count(); ++p) {
                const auto slot = i * plane_count() + p;
                const auto& plane = planes_[p];
                const Vec3 normal = plane.normal;
                const double lagged = multipliers_[slot];
                const double old_gap = entry_gaps_[slot] + dot(n.displacement, normal);
                const double new_gap = entry_gaps_[slot] + dot(n.trial, normal);
                if (!std::isfinite(new_gap)) {
                    // +infinity poisons change across remaining accumulations so the Armijo finite check rejects the trial.
                    change = std::numeric_limits<double>::infinity();
                    break;
                }
                const double f0 = reaction(n.penalty, lagged, old_gap);
                const double f1 = reaction(n.penalty, lagged, new_gap);
                // Exact penalty-energy difference both within the active branch and across the zero-reaction kink.
                if (f0 > 0 && f1 > 0)
                    change -= (0.5 * f0 + 0.5 * f1) * dot(n.change, normal);
                else if (f0 != f1)
                    change += (0.5 * f0 + 0.5 * f1) * ((f1 - f0) / n.penalty);
                if (plane.friction > 0 && lagged > 0) {
                    const Vec3 t = tangent(n.displacement, normal);
                    const Vec3 delta = tangent(n.change, normal);
                    const auto radius_change = slip_radius_change(t, delta, smoothing);
                    if (!radius_change) {
                        change = std::numeric_limits<double>::infinity();
                        break;
                    }
                    change += (plane.friction * lagged) * *radius_change;
                }
            }
        }
        for (std::size_t e = 0; e < element_count(); ++e) {
            const auto& elem = elements_[e];
            const Mat3 delta = elem.gradient(tetrahedra_[e], node_work_, &NodeWork::change);
            change += elem.volume * elastic_change(element_work_[e].current, delta, mu_,
                                                   regularized_mu_, regularized_lambda_);
        }
        if (std::isfinite(change) && change < 0 && change <= armijo * scale * slope) {
            for (auto& n : node_work_) n.displacement = n.trial;
            return StepStatus::Stepped;
        }
        if (!increment(result.line_search_backtracks)) return StepStatus::NumericalFailure;
    }
    return StepStatus::NoConvergence;
}

bool SoftBody::make_candidate(double dt) {
    for (std::size_t i = 0; i < node_count(); ++i) {
        trial_positions_[i] = pinned_[i] ? rest_[i] : positions_[i] + node_work_[i].displacement;
        trial_velocities_[i] = pinned_[i] ? Vec3{} : (trial_positions_[i] - positions_[i]) / dt;
        if (!finite(trial_positions_[i]) || !finite(trial_velocities_[i])) return false;
    }
    return true;
}

bool SoftBody::certify_gaps(double& penetration, double* active_gap) {
    for (std::size_t i = 0; i < node_count(); ++i) {
        if (pinned_[i]) continue;
        for (std::size_t p = 0; p < plane_count(); ++p) {
            const auto gap = plane_gap(planes_[p], trial_positions_[i]);
            if (!gap) return false;
            penetration = std::max(penetration, -*gap);
            if (!active_gap) continue;
            const auto slot = i * plane_count() + p;
            const double value = reaction(node_work_[i].penalty, multipliers_[slot], *gap);
            if (!std::isfinite(value)) return false;
            next_multipliers_[slot] = value;
            if (value > 0) *active_gap = std::max(*active_gap, std::abs(*gap));
        }
    }
    return true;
}

void SoftBody::commit_candidate() {
    for (std::size_t i = 0; i < node_count(); ++i) {
        if (pinned_[i]) continue;
        positions_[i] = trial_positions_[i];
        velocities_[i] = trial_velocities_[i];
    }
    std::fill(forces_.begin(), forces_.end(), Vec3{});
}

StepStatus SoftBody::solve_inner(double dt, double tolerance, double reference, bool contact, double smoothing,
                                  const SoftBodyStepOptions& options, SoftBodyStepResult& result) {
    for (int iteration = 0;; ++iteration) {
        const double residual = result.force_residual;
        if (residual <= tolerance) {
            if (contact) return StepStatus::Stepped;
            // Without planes, certify rounded balance directly here; an already balanced
            // state can succeed even when max_outer_iterations == 0.
            double published;
            if (!make_candidate(dt) || !evaluate_residual(dt, true, false, 0, published))
                return StepStatus::NumericalFailure;
            if (published <= tolerance) {
                commit_candidate();
                result.force_residual = published;
                return StepStatus::Stepped;
            }
        }
        if (residual == 0 || iteration == options.max_outer_iterations) return StepStatus::NoConvergence;
        if (!increment(result.outer_iterations) || !project_operator(smoothing, result))
            return StepStatus::NumericalFailure;
        // The reference bounds the initial residual, so both are positive
        // on any path from that residual to a CG iteration.
        const double target = std::min(0.5 * residual, std::max(0.1 * tolerance,
            std::min(0.1, std::sqrt(residual / reference)) * residual));
        const StepStatus cg = solve_direction(target, options, result);
        if (cg != StepStatus::Stepped) return cg;
        double slope = 0;
        for (const auto& n : node_work_) slope += dot(n.residual, n.direction);
        if (!(slope < 0) || !std::isfinite(slope)) return StepStatus::NumericalFailure;
        const StepStatus search = line_search(slope, smoothing, options, result);
        if (search != StepStatus::Stepped) return search;
        if (!evaluate_residual(dt, false, contact, smoothing, result.force_residual))
            return StepStatus::NumericalFailure;
    }
}

SoftBodyStepResult SoftBody::step(double dt, const SoftBodyStepOptions& options) {
    if (positions_.empty() || !positive(dt) || !finite(gravity_) ||
        !nonnegative(options.absolute_force_tolerance) || !nonnegative(options.relative_force_tolerance) ||
        !nonnegative(options.gap_tolerance) || !positive(options.friction_smoothing_velocity) ||
        options.max_outer_iterations < 0 || options.max_cg_iterations < 0 ||
        options.max_line_search_trials < 0 || options.max_contact_passes < 0)
        return {StepStatus::InvalidInput};
    bool has_free_node = false;
    for (std::size_t i = 0; i < node_count(); ++i) {
        if (!finite(positions_[i]) || !finite(velocities_[i]) || !finite(forces_[i]) ||
            (pinned_[i] && (!same(positions_[i], rest_[i]) || !same(velocities_[i], {}))))
            return {StepStatus::InvalidInput};
        has_free_node |= !pinned_[i];
    }
    double pinned_penetration = 0;
    if (!planes_.empty()) {
        for (std::size_t i = 0; i < node_count(); ++i) {
            if (!pinned_[i]) continue;
            for (const auto& plane : planes_) {
                const auto gap = plane_gap(plane, rest_[i]);
                if (!gap) return {};
                if (*gap < -options.gap_tolerance) return {StepStatus::InvalidInput};
                pinned_penetration = std::max(pinned_penetration, -*gap);
            }
        }
    }
    if (!has_free_node) {
        std::fill(forces_.begin(), forces_.end(), Vec3{});
        return {.status = StepStatus::Stepped, .max_penetration = pinned_penetration};
    }
    const double dt2 = dt * dt;
    if (!positive(dt2)) return {};
    double smoothing = 0;
    if (std::any_of(planes_.begin(), planes_.end(), [](const auto& plane) { return plane.friction > 0; })) {
        smoothing = dt * options.friction_smoothing_velocity;
        if (!positive(smoothing)) return {};
    }
    if (!planes_.empty()) {
        // Fresh multipliers, including zero slots for the stationary pins.
        const auto slots = node_count() * plane_count();
        std::fill_n(multipliers_.begin(), slots, 0.0);
        std::fill_n(next_multipliers_.begin(), slots, 0.0);
    }
    double applied_norm = 0;
    bool separated = true;
    for (std::size_t i = 0; i < node_count(); ++i) {
        auto& n = node_work_[i];
        n = {};
        if (pinned_[i]) continue;
        n.weight = masses_[i] / dt2;
        n.applied = masses_[i] * gravity_ + forces_[i];
        n.predictor = dt * velocities_[i] + dt2 * (gravity_ + forces_[i] / masses_[i]);
        if (!positive(n.weight) || !finite(n.applied) || !finite(n.predictor)) return {};
        n.displacement = n.predictor;
        applied_norm = std::max(applied_norm, magnitude(n.applied));
        if (planes_.empty()) continue;
        // The empirical factor 10 scales a local diagonal estimate.
        // Global elastic compliance still couples the contact nodes.
        n.penalty = 10 * (n.weight + rest_stiffness_[i]);
        if (!positive(n.penalty)) return {};
        for (std::size_t p = 0; p < plane_count(); ++p) {
            const auto gap = plane_gap(planes_[p], positions_[i]);
            if (!gap) return {};
            entry_gaps_[i * plane_count() + p] = *gap;
            const double predictor_gap = *gap + dot(n.predictor, planes_[p].normal);
            if (!std::isfinite(predictor_gap)) return {};
            separated &= predictor_gap >= 0;
        }
    }
    for (std::size_t e = 0; e < element_count(); ++e) {
        const auto a = elements_[e].pose_strain(tetrahedra_[e], rest_, positions_);
        if (!a) return {};
        element_work_[e].entry_strain = *a;
    }
    SoftBodyStepResult result;
    if (!evaluate_residual(dt, false, false, 0, result.force_residual)) return result;
    const double reference = std::max(applied_norm, result.force_residual);
    const double tolerance = options.absolute_force_tolerance + options.relative_force_tolerance * reference;
    if (!std::isfinite(tolerance)) return result;
    if (planes_.empty()) {
        result.status = solve_inner(dt, tolerance, reference, false, 0, options, result);
        return result;
    }
    if (separated && result.force_residual <= tolerance) {
        double free_penetration = 0, published;
        if (!make_candidate(dt) || !certify_gaps(free_penetration)) return result;
        if (free_penetration == 0) {
            if (!evaluate_residual(dt, true, false, 0, published)) return result;
            if (published <= tolerance) {
                commit_candidate();
                result.status = StepStatus::Stepped;
                result.force_residual = published;
                result.max_penetration = pinned_penetration;
                return result;
            }
        }
    }
    if (options.max_contact_passes == 0) return {StepStatus::NoConvergence};
    for (int pass = 0; pass < options.max_contact_passes; ++pass) {
        if (!increment(result.contact_passes) ||
            !evaluate_residual(dt, false, true, smoothing, result.force_residual)) return result;
        const double inner_reference = std::max(reference, result.force_residual);
        // Solve the lagged inner subproblem tighter than tolerance to leave margin for rounded, unlagged certification.
        const StepStatus inner = solve_inner(dt, 0.2 * tolerance, inner_reference, true, smoothing, options, result);
        if (inner != StepStatus::Stepped) {
            result.status = inner;
            return result;
        }
        double penetration = pinned_penetration, active_gap = 0;
        if (!make_candidate(dt) || !certify_gaps(penetration, &active_gap) ||
            !evaluate_residual(dt, true, true, smoothing, result.force_residual)) return result;
        result.max_penetration = penetration;
        if (result.force_residual <= tolerance && std::max(penetration, active_gap) <= options.gap_tolerance) {
            commit_candidate();
            result.status = StepStatus::Stepped;
            return result;
        }
        multipliers_.swap(next_multipliers_);
    }
    result.status = StepStatus::NoConvergence;
    return result;
}

} // namespace physics::softbody
