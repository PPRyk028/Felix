#pragma once

#include "physics/coupling/rigid_soft_coupler.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>

namespace physics::coupling {

enum class RigidSoftNetworkCreateStatus { Created, InvalidMesh, NonconformingMesh, NumericalFailure };

struct CoupledRigidBody {
    dynamics::RigidBody body{};
    geometry::ConvexShape shape;
    double soft_friction = 0.0;
    double rigid_friction = 0.0;
};

struct RigidPlane {
    math::Vec3 point{};
    math::Vec3 normal{0.0, 1.0, 0.0}; // Unit outward normal into the admissible half-space.
    double friction = 0.0;             // Finite, nonnegative Coulomb coefficient.
};

struct RigidSoftNetworkCreateResult;

// Owns the rigid bodies, rigid planes, reference mesh snapshot and independent
// scratch. Setup and copying may allocate. Use one step at a time per instance.
// Adding or clearing items can invalidate their spans and references.
class RigidSoftNetwork {
  public:
    ~RigidSoftNetwork();
    RigidSoftNetwork(const RigidSoftNetwork&);
    RigidSoftNetwork& operator=(const RigidSoftNetwork&);
    RigidSoftNetwork(RigidSoftNetwork&&) noexcept;
    RigidSoftNetwork& operator=(RigidSoftNetwork&&) noexcept;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t element_count() const noexcept;
    [[nodiscard]] std::size_t boundary_triangle_count() const noexcept;

    [[nodiscard]] math::Vec3 rigid_gravity() const noexcept;
    void set_rigid_gravity(math::Vec3 gravity) noexcept;

    [[nodiscard]] std::size_t soft_plane_capacity() const noexcept;
    // Grow only. Capacity or allocation failure leaves registration unchanged.
    [[nodiscard]] bool reserve_soft_planes(std::size_t capacity);

    // Registration accepts any body. Every step revalidates mutable bodies,
    // including shape, pose, velocities, loads and friction. Mass and inertia
    // are read from the current mass properties on every step.
    // Returns the new index or nullopt on capacity/allocation failure.
    [[nodiscard]] std::optional<std::size_t> add_rigid_body(const CoupledRigidBody& body);
    void clear_rigid_bodies() noexcept;
    [[nodiscard]] std::size_t rigid_body_count() const noexcept;
    [[nodiscard]] std::span<CoupledRigidBody> rigid_bodies() noexcept;
    [[nodiscard]] std::span<const CoupledRigidBody> rigid_bodies() const noexcept;
    // Both overloads throw std::out_of_range for an invalid index.
    [[nodiscard]] CoupledRigidBody& rigid_body(std::size_t index);
    [[nodiscard]] const CoupledRigidBody& rigid_body(std::size_t index) const;

    // Finite point, unit normal (squared norm within 64 eps) and finite
    // nonnegative friction. Invalid input or setup failure returns false.
    [[nodiscard]] bool add_rigid_plane(const RigidPlane& plane);
    void clear_rigid_planes() noexcept;
    [[nodiscard]] std::size_t rigid_plane_count() const noexcept;
    [[nodiscard]] std::span<const RigidPlane> rigid_planes() const noexcept;

    // Requires matching rest mesh, material, masses and stationary pins, finite
    // state, gravity and loads, unit quaternions (squared norm within 64 eps),
    // positive dt and smoothing velocity, nonnegative tolerances, friction and
    // budgets. Violations and infeasible pinned contacts give InvalidInput.
    // Supports Sphere and Box. Capsule, excess soft planes or any Box with
    // a non-2-manifold exterior mesh edge give UnsupportedConfiguration.
    // Soft planes affect nodes only, rigid planes affect dynamic bodies only.
    // Rigid friction uses the geometric mean.
    //
    // Every static body byte is preserved, and stored static velocities and
    // loads are ignored. RigidSoftCoupler clears those fields instead.
    // Static-static and static body versus rigid plane pairs are omitted.
    // Static bodies still constrain soft vertices, including pins.
    //
    // Stepped certifies rounded discrete gaps, complementarity and regularized
    // frictional balance with separate force tolerances for the soft body and
    // each dynamic body, scaled by own and incident loads. Divide torque by
    // sphere radius or the infinity norm of Box half-extents. Checks include
    // exterior triangle/corner/vertex completeness for Box/mesh, all eight
    // corners for Box/plane, interior/exterior Sphere/Box clearance and
    // independent unshifted 15-axis Box/Box SAT.
    // Simultaneous projected Jacobi AL updates use deterministic geometric
    // keys. Redundant multipliers need not be unique or nullspace-orthogonal.
    // Certification concerns total wrench, gaps and frictional balance.
    // force_residual is the maximum across subsystems. active_contacts
    // counts positive multipliers. Consumes soft and dynamic loads.
    // Discrete endpoints only, no CCD.
    // Ambiguous contact geometry gives IndeterminateGeometry, exhausted budgets
    // NoConvergence, and unrepresentable arithmetic can give NumericalFailure.
    // No step allocates. Every failure preserves all bodies byte-for-byte.
    [[nodiscard]] RigidSoftStepResult step(softbody::SoftBody& soft, double dt,
                                           const RigidSoftStepOptions& options = {});

  private:
    struct Workspace;
    explicit RigidSoftNetwork(std::unique_ptr<Workspace>) noexcept;
    friend RigidSoftNetworkCreateResult create_rigid_soft_network(const softbody::SoftBody&, std::size_t);
    std::unique_ptr<Workspace> workspace_;
};

struct RigidSoftNetworkCreateResult {
    RigidSoftNetworkCreateStatus status = RigidSoftNetworkCreateStatus::NumericalFailure;
    std::optional<RigidSoftNetwork> network{};
};

// Same reference mesh requirements as the pair coupler. Initial capacity
// covers at least the currently registered soft planes. Rigid gravity starts at zero.
[[nodiscard]] RigidSoftNetworkCreateResult create_rigid_soft_network(
    const softbody::SoftBody& soft, std::size_t initial_soft_plane_capacity = 8);

} // namespace physics::coupling
