#pragma once

#include "physics/math/vec3.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace physics::softbody {

using TetrahedronIndices = std::array<std::size_t, 4>;

struct SoftBodyMaterial {
    double youngs_modulus = 0.0;
    double poisson_ratio = 0.0;
    double density = 0.0;
};

enum class SoftBodyCreateStatus { Created, InvalidMaterial, InvalidMesh, DegenerateElement, NumericalFailure };

struct SoftBodyPlane {
    math::Vec3 point{};
    math::Vec3 normal{0.0, 1.0, 0.0}; // Unit outward normal into the admissible half-space.
    double friction = 0.0;             // Finite, nonnegative Coulomb coefficient.
};

struct SoftBodyStepOptions {
    double absolute_force_tolerance = 1e-8;
    double relative_force_tolerance = 1e-7;
    int max_outer_iterations = 64;
    int max_cg_iterations = 256;
    int max_line_search_trials = 24;
    double gap_tolerance = 1e-6;                // Signorini gap allowance [m].
    double friction_smoothing_velocity = 1e-3; // Positive tangential regularization scale [m/s].
    int max_contact_passes = 32;
};

enum class SoftBodyStepStatus { Stepped, InvalidInput, NoConvergence, NumericalFailure };

struct SoftBodyStepResult {
    SoftBodyStepStatus status = SoftBodyStepStatus::NumericalFailure;
    int outer_iterations = 0;
    int cg_iterations = 0;
    int line_search_backtracks = 0;
    // Cumulative element Hessian evaluations with a negative eigenvalue
    // before PSD projection. This count can exceed element_count().
    int clamped_hessian_evaluations = 0;
    double force_residual = 0.0;
    int contact_passes = 0;
    double max_penetration = 0.0;
};

struct SoftBodyCreateResult;

class SoftBody {
public:
    ~SoftBody();
    SoftBody(const SoftBody&) = delete;
    SoftBody& operator=(const SoftBody&) = delete;
    SoftBody(SoftBody&&) noexcept;
    SoftBody& operator=(SoftBody&&) noexcept;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t element_count() const noexcept;
    [[nodiscard]] SoftBodyMaterial material() const noexcept;

    [[nodiscard]] math::Vec3 gravity() const noexcept;
    void set_gravity(math::Vec3 gravity) noexcept;

    [[nodiscard]] std::span<const math::Vec3> rest_positions() const noexcept;
    [[nodiscard]] std::span<const TetrahedronIndices> tetrahedra() const noexcept;
    [[nodiscard]] std::span<const double> masses() const noexcept;
    // Throws std::out_of_range if node >= node_count().
    [[nodiscard]] bool is_pinned(std::size_t node) const;

    [[nodiscard]] std::span<math::Vec3> positions() noexcept;
    [[nodiscard]] std::span<const math::Vec3> positions() const noexcept;
    [[nodiscard]] std::span<math::Vec3> velocities() noexcept;
    [[nodiscard]] std::span<const math::Vec3> velocities() const noexcept;
    [[nodiscard]] std::span<math::Vec3> forces() noexcept;
    [[nodiscard]] std::span<const math::Vec3> forces() const noexcept;

    [[nodiscard]] std::size_t plane_count() const noexcept;
    [[nodiscard]] std::span<const SoftBodyPlane> planes() const noexcept;
    // Requires a finite point and normal, |normal squared length - 1| <=
    // 64 * double epsilon, and finite nonnegative friction. Invalid input
    // returns false without changes. Contact scratch is sized before insertion.
    [[nodiscard]] bool add_plane(const SoftBodyPlane& plane);
    void clear_planes() noexcept;

    // Advances Eq. 14 hyperelasticity by variational Backward Euler and
    // projected Newton-CG. dt must be positive and finite. Tolerances and
    // budgets must be nonnegative, and gravity and all nodal fields finite.
    // Pins require exact rest positions and zero velocities. Pending forces
    // on pinned nodes are permitted and are absorbed by the supports.
    // Stepped certifies the free-node force residual on the actual rounded
    // positions and velocities, and consumes all pending nodal forces.
    // Every other outcome preserves the bytes of all three nodal arrays.
    // The signed gap (position - point) dot normal must be >= -gap_tolerance
    // for every vertex and plane. Affinity extends this bound throughout each
    // deformed tetrahedron, including inversions and convex rooms. This is a
    // discrete final-pose contract, with no CCD, self-collision prevention,
    // nonconvex solid-obstacle exteriors, or continuum pressure accuracy.
    // A stationary pin violating the bound gives InvalidInput, even when all
    // nodes are pinned. Positive friction uses lagged-Tresca inner potentials
    // with a true unlagged regularized Coulomb force certificate. Sub-threshold
    // loads can cause O(friction_smoothing_velocity) steady creep.
    // Multipliers start fresh each step. Iteration diagnostics accumulate over
    // attempted contact passes. Creation and add_plane size all scratch, so
    // step() performs no heap allocations, including after moving the body.
    [[nodiscard]] SoftBodyStepResult step(double dt, const SoftBodyStepOptions& options = {});

private:
    SoftBody();
    friend SoftBodyCreateResult create_soft_body(
        std::span<const math::Vec3> rest_positions,
        std::span<const TetrahedronIndices> tetrahedra,
        const SoftBodyMaterial& material,
        std::span<const bool> pinned);

    struct Element;
    struct ElementWork;
    struct NodeWork;

    bool evaluate_residual(double dt, bool published, bool contact, double smoothing, double& magnitude);
    bool make_candidate(double dt);
    bool certify_gaps(double& penetration, double* active_gap = nullptr);
    void commit_candidate();
    bool project_operator(double smoothing, SoftBodyStepResult&);
    void apply_operator(math::Vec3 NodeWork::*input);
    SoftBodyStepStatus solve_direction(double target, const SoftBodyStepOptions&, SoftBodyStepResult&);
    SoftBodyStepStatus line_search(double slope, double smoothing, const SoftBodyStepOptions&, SoftBodyStepResult&);
    SoftBodyStepStatus solve_inner(double dt, double tolerance, double reference, bool contact, double smoothing,
                                   const SoftBodyStepOptions&, SoftBodyStepResult&);

    SoftBodyMaterial material_{};
    math::Vec3 gravity_{};
    double mu_ = 0.0, regularized_mu_ = 0.0, regularized_lambda_ = 0.0;
    std::vector<math::Vec3> rest_, positions_, velocities_, forces_;
    std::vector<TetrahedronIndices> tetrahedra_;
    std::vector<double> masses_, rest_stiffness_;
    std::vector<std::uint8_t> pinned_;
    std::vector<Element> elements_;
    std::vector<ElementWork> element_work_;
    std::vector<NodeWork> node_work_;
    std::vector<math::Vec3> trial_positions_, trial_velocities_;
    std::vector<SoftBodyPlane> planes_;
    std::vector<double> entry_gaps_, multipliers_, next_multipliers_;
};

struct SoftBodyCreateResult {
    SoftBodyCreateStatus status = SoftBodyCreateStatus::NumericalFailure;
    std::optional<SoftBody> body{}; // Populated only when status == Created.
};

// Requires finite positive Young's modulus and density, and -1 < nu < 0.5.
// The mesh must be nonempty, use finite vertices, and reference every vertex.
// Each tet must have four distinct valid indices and positive orientation.
// Pin flags are empty (no pins) or one per vertex. All-pinned meshes are valid.
//
// With r = 64 * double epsilon, det(Dm / longest_edge) must exceed r.
// The Frobenius condition number kappa must satisfy r * kappa^2 < 1
// (kappa < 2^23), and both inverse-product errors must be at most r * kappa.
// This rotation-invariant conditioning policy limits quadratic amplification
// through the shape gradients. It does not bound individual stiffness modes.
// Creation also requires representable positive mass and stiffness scales,
// and r times the rest material's positive-spectrum condition number < 1.
[[nodiscard]] SoftBodyCreateResult create_soft_body(
    std::span<const math::Vec3> rest_positions,
    std::span<const TetrahedronIndices> tetrahedra,
    const SoftBodyMaterial& material,
    std::span<const bool> pinned = {});

} // namespace physics::softbody
