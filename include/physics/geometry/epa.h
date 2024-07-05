#pragma once

#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <optional>

namespace physics::geometry {

struct PenetrationOptions {
    GJKOptions gjk{};
    int seed_max_support_queries = 64;
    int seed_max_vertices = 32;      // Nonnegative, at most 32.
    int seed_max_faces = 64;         // Nonnegative, at most 64.
    double absolute_tolerance = 0.0; // Physical depth units.
    double relative_tolerance = 0.01;
    int max_support_queries = 1024; // EPA queries additional to GJK and seed.
    int max_vertices = 512;         // Workspace capacities, each at least four.
    int max_faces = 1024;
};

enum class PenetrationStatus {
    Penetrating,
    Separated,
    NoEnclosingSeed,
    NoConvergence,
    CapacityExceeded,
    NumericalFailure,
    InvalidOptions,
    InvalidSeed,
    InvalidStageContract
};

enum class PenetrationStage { Input, GJK, Seed, Expansion, Reconstruction };

struct PenetrationGeometry {
    // All vectors are A-local; C = A - B. This unit normal is the POSITIVE
    // direction to move B to separate from A, the outward Minkowski normal.
    math::Vec3 normal{};
    // Approximate convex combinations of support witnesses. Smooth-shape
    // witnesses can lie slightly inside the shapes; these are not a manifold.
    math::Vec3 point_a{};
    math::Vec3 point_b{};
    // Final face offset, NOT the midpoint of the global interval:
    // point_a - point_b ~= estimated_depth * normal, within uncertainty below.
    double estimated_depth = 0.0;
    // Padded estimates of the MINIMUM translation depth. The best upper bound
    // may come from an earlier direction; it need not suffice along normal.
    double minimum_depth_lower_bound = 0.0;
    double minimum_depth_upper_bound = 0.0;
    // Final same-normal padded support distance. Moving B farther than this
    // along normal provides separation under the documented numerical model.
    double normal_separation_upper_bound = 0.0;
    // Physical length allowance for output consistency, including barycentric
    // arithmetic. Neither a requested accuracy relaxation nor a formal interval.
    double uncertainty = 0.0;
};

struct PenetrationResult {
    PenetrationStatus status = PenetrationStatus::InvalidStageContract;
    PenetrationStage stage = PenetrationStage::Input;
    // Present ONLY on validated Penetrating. All other statuses have no geometry.
    std::optional<PenetrationGeometry> geometry{};
};

// b_to_a maps B-local points to A-local space. Unit rotation and value-holding
// shape variants are caller contracts, as for gjk_distance. Nonfinite transforms
// are numerical failure at GJK; invalid options fail at Input. NoEnclosingSeed
// is unresolved, NEVER separation. GJK WithinTolerance alone does not establish
// penetration.
// Requested depth accuracy is absolute_tolerance + relative_tolerance * the
// minimum-depth upper bound, with the unchanged EPA uncertainty/local-gap tests.
// Workspace allocation occurs only after seed success, outside numerical loops;
// allocation exceptions propagate. Use gjk_distance for separated witnesses.
// World normal = rotate(world_from_a.rotation, geometry->normal).
[[nodiscard]] PenetrationResult epa_penetration(const ConvexShape &a, const ConvexShape &b,
                                                const math::Transform &b_to_a, const PenetrationOptions &options = {});

} // namespace physics::geometry
