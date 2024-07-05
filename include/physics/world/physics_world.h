#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"

#include <cstddef>
#include <span>
#include <vector>

namespace physics::world {

struct WorldBody {
    dynamics::RigidBody body{};
    geometry::ConvexShape shape;
    double friction = 0.0;
};

struct WorldStepOptions {
    double slop = 1e-4; // Physical penetration allowance in world length units.
    double absolute_velocity_tolerance = 0.0;
    double relative_velocity_tolerance = 1e-10;
    int max_velocity_iterations = 256;
    double absolute_position_tolerance = 0.0;
    double relative_position_tolerance = 1e-10;
    int max_position_iterations = 256;
    int max_position_passes = 4;
};

enum class WorldStepStatus { Stepped, InvalidInput, UnsupportedPair, IndeterminateGeometry, NoConvergence, NumericalFailure };

struct WorldStepResult {
    WorldStepStatus status = WorldStepStatus::NumericalFailure;
    std::size_t velocity_manifolds = 0;
    int velocity_iterations = 0;
    std::size_t position_manifolds = 0;
    int position_passes = 0;
    int position_iterations = 0;
};

class PhysicsWorld {
public:
    explicit PhysicsWorld(math::Vec3 gravity = {});
    ~PhysicsWorld();
    PhysicsWorld(const PhysicsWorld&);
    PhysicsWorld& operator=(const PhysicsWorld&);
    PhysicsWorld(PhysicsWorld&&) noexcept;
    PhysicsWorld& operator=(PhysicsWorld&&) noexcept;

    [[nodiscard]] math::Vec3 gravity() const noexcept;
    void set_gravity(math::Vec3 gravity) noexcept;

    // Appends a body and sizes the scratch workspace for all possible pairs
    // (quadratic in body count).
    // Adding or clearing bodies can invalidate spans and references.
    std::size_t add_body(const WorldBody& body);
    void clear() noexcept;

    [[nodiscard]] std::size_t body_count() const noexcept;
    [[nodiscard]] std::span<WorldBody> bodies() noexcept;
    [[nodiscard]] std::span<const WorldBody> bodies() const noexcept;
    [[nodiscard]] WorldBody& body(std::size_t index);
    [[nodiscard]] const WorldBody& body(std::size_t index) const;

    // dt must be finite and positive. Gravity (default zero), body poses,
    // velocities and loads must be finite. Squared orientation norms must be
    // within r = 64 * double epsilon of one. Friction, slop, tolerances and
    // iteration budgets must be finite and nonnegative.
    //
    // Sphere and Box pairs use zero restitution and symmetric pair friction.
    // Pair friction uses the shared coefficient if equal, otherwise the
    // product of their square roots. Capsule pairs with a dynamic body return
    // UnsupportedPair. Static-static pairs are skipped, and static stored
    // velocities and loads are ignored in all physical calculations.
    //
    // External loads and gravity update trial velocities before the contact
    // velocity solve. It certifies the global Coulomb residual, cone feasibility
    // and nonpositive contact work within tolerance on the entry geometry.
    // Poses then advance, followed by pose-only correction with fresh geometry
    // passes. This discrete step can tunnel. A contact
    // first formed during pose integration receives velocity response on the
    // next step, so its final normal velocity may still be closing.
    //
    // On Stepped, each movable pair is separated or every fresh contact gap
    // g satisfies -g <= slop + tau_pos + u_world. Here tau_pos is the absolute
    // position tolerance plus the relative tolerance times the initial excess
    // penetration of the final position pass (zero excess if no pass ran).
    // u_world is r times the largest absolute component of either position,
    // their difference, either world lever arm, or g. u_local excludes the
    // absolute positions. A position-stage contact with u_world larger than
    // slop + absolute_position_tolerance + u_local yields NumericalFailure.
    //
    // Multipliers accumulate within a snapshot and reset for each fresh
    // position pass and every step. Stepped updates dynamic poses and
    // velocities and clears dynamic loads. Static bodies and all bodies on
    // failure remain byte-identical. Diagnostics count completed snapshots
    // and attempted sweeps. step() performs no heap allocations, including
    // after in-place edits through bodies().
    [[nodiscard]] WorldStepResult step(double dt, const WorldStepOptions& options = {});

private:
    struct Candidate;
    struct Snapshot;
    struct VelocityRow;
    struct PositionRow;

    WorldStepStatus snapshot(std::size_t& count);
    WorldStepStatus solve_velocities(std::size_t count, const WorldStepOptions&, int& iterations);
    WorldStepStatus correct_positions(const WorldStepOptions&, WorldStepResult&);
    WorldStepStatus position_pass(std::size_t rows, double local_scale, double fixed_tolerance,
                                  const WorldStepOptions&, int& iterations);

    math::Vec3 gravity_;
    std::vector<WorldBody> bodies_;
    std::vector<Candidate> candidate_;
    std::vector<Snapshot> snapshot_;
    std::vector<VelocityRow> velocity_rows_;
    std::vector<PositionRow> position_rows_;
};

} // namespace physics::world
