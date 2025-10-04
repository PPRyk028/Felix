#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/softbody/soft_body.h"

#include <cstddef>
#include <memory>
#include <optional>

namespace physics::coupling {

enum class RigidSoftCouplerCreateStatus { Created, InvalidMesh, NonconformingMesh, NumericalFailure };

struct RigidSoftStepOptions {
    double absolute_force_tolerance = 1e-8;
    double relative_force_tolerance = 1e-7;
    int max_outer_iterations = 64;
    int max_cg_iterations = 256;
    int max_line_search_trials = 24;
    double gap_tolerance = 1e-6;               // Nonnegative Signorini gap allowance [m].
    double friction_smoothing_velocity = 1e-3; // Positive tangential regularization scale [m/s].
    int max_contact_passes = 32;
    int max_geometry_passes = 8;
};

enum class RigidSoftStepStatus {
    Stepped,
    InvalidInput,
    UnsupportedConfiguration,
    IndeterminateGeometry,
    NoConvergence,
    NumericalFailure
};

struct RigidSoftStepResult {
    RigidSoftStepStatus status = RigidSoftStepStatus::NumericalFailure;
    int geometry_passes = 0;
    int contact_passes = 0;
    int outer_iterations = 0;
    int cg_iterations = 0;
    int line_search_backtracks = 0;
    int clamped_hessian_evaluations = 0;
    std::size_t active_contacts = 0;
    double force_residual = 0.0;
    double max_penetration = 0.0;
};

struct RigidSoftCouplerCreateResult;

// Owns a reference-mesh snapshot and scratch independent of either body.
// Copies have independent scratch. Each instance supports one step at a time.
class RigidSoftCoupler {
  public:
    ~RigidSoftCoupler();
    RigidSoftCoupler(const RigidSoftCoupler&);
    RigidSoftCoupler& operator=(const RigidSoftCoupler&);
    RigidSoftCoupler(RigidSoftCoupler&&) noexcept;
    RigidSoftCoupler& operator=(RigidSoftCoupler&&) noexcept;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t element_count() const noexcept;
    [[nodiscard]] std::size_t boundary_triangle_count() const noexcept;

    // InvalidInput covers a mismatched mesh/rest/material/mass/pin snapshot,
    // invalid options, nonfinite fields or stored rigid loads, inconsistent
    // stationary pins, and a rigid quaternion outside 64 eps of unit squared
    // norm. dt and smoothing velocity must be positive, and friction,
    // tolerances and iteration budgets must be nonnegative.
    // Infeasible penetration between stationary pins and a static Sphere or Box
    // is InvalidInput. Supported shapes are Sphere and Box. Registered planes,
    // Capsule, and Box on a mesh with a non-2-manifold exterior boundary edge
    // are UnsupportedConfiguration.
    // Degenerate or inverted tets, whole-solid enclosure, a Sphere centered
    // inside and intersecting multiple exterior planes, buried Box face/center
    // ties, deep or non-coplanar tied Box corners, and uncertified overlaps
    // are IndeterminateGeometry. Exhausted solver budgets give NoConvergence.
    // Nonrepresentable arithmetic or rounded final states can give NumericalFailure.
    //
    // Stepped certifies rounded mechanical balance using the frozen rigid
    // discrete Newton-Euler torque equation, Signorini gap and complementarity
    // bounds, and independent Box exterior triangle/corner/vertex penetration
    // bounds. It preserves pin and gravity fields and consumes loads.
    // A static rigid body keeps its pose and clears its stored velocities and
    // loads as in integrate(). Every other status preserves all observable bytes.
    // Checks use discrete configurations and can miss within-step tunneling.
    // General multi-normal manifolds for buried creases are outside this scope.
    // No heap allocations occur during step, including after copy or move.
    [[nodiscard]] RigidSoftStepResult step(softbody::SoftBody& soft, dynamics::RigidBody& rigid,
                                           const geometry::ConvexShape& rigid_shape, double friction, double dt,
                                           const RigidSoftStepOptions& options = {});

  private:
    struct Workspace;
    explicit RigidSoftCoupler(std::unique_ptr<Workspace>) noexcept;
    friend RigidSoftCouplerCreateResult create_rigid_soft_coupler(const softbody::SoftBody&);
    std::unique_ptr<Workspace> workspace_;
};

struct RigidSoftCouplerCreateResult {
    RigidSoftCouplerCreateStatus status = RigidSoftCouplerCreateStatus::NumericalFailure;
    std::optional<RigidSoftCoupler> coupler{};
};

// Rejects empty and invalid reference meshes, nonmanifold shared faces, and
// shared faces whose two parent tetrahedra lie on the same side. Boundary
// edge incidence other than two leaves Sphere support available and disables Box.
[[nodiscard]] RigidSoftCouplerCreateResult create_rigid_soft_coupler(const softbody::SoftBody& soft);

} // namespace physics::coupling
