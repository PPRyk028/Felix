#pragma once

#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <limits>
#include <optional>

namespace physics::geometry {

struct GJKSimplex {
    std::array<SupportPoint, 4> vertices{};
    std::array<double, 4> weights{};
    int count = 0;
};

struct SimplexClosest {
    math::Vec3 point;
    bool origin_enclosed = false;
};

// Reduces a 1..4 vertex simplex in place. Input weights are ignored. Active
// vertices must be finite and preserve w = a - b. On success weights are
// nonnegative, sum to one, and reconstruct point. Strict enclosure retains all
// four vertices. Exact ties select the first feature in vertex/edge/face order.
// Returns nullopt without mutation for invalid count or numerical failure.
[[nodiscard]] std::optional<SimplexClosest> reduce_simplex(GJKSimplex& simplex);

enum class GJKStatus {
    Separated,
    WithinTolerance,
    OriginEnclosed,
    NoConvergence,
    NumericalFailure
};

struct GJKOptions {
    // Length units. Zero imposes no universal minimum physical size.
    double absolute_distance_tolerance = 0.0;
    double relative_distance_tolerance = 1e-8;
    double absolute_proximity_tolerance = 0.0;
    double relative_proximity_tolerance = 1024.0 * std::numeric_limits<double>::epsilon();
    // Maximum number of support queries, including initialization. Zero is a
    // valid request returning NoConvergence without querying either shape.
    int max_iterations = 128;
};

struct GJKResult {
    GJKStatus status = GJKStatus::NoConvergence;
    GJKSimplex simplex{};
    int iterations = 0;
    double distance = std::numeric_limits<double>::quiet_NaN();
    double lower_bound = std::numeric_limits<double>::quiet_NaN();
    double upper_bound = std::numeric_limits<double>::quiet_NaN();
    math::Vec3 point_a{};
    math::Vec3 point_b{};
    std::optional<math::Vec3> normal{};
};

// All coordinates, including witnesses and normal, are A-local. b_to_a maps
// B-local points into A-local space; its rotation must be unit. Shape variants
// must hold values. The transform must be finite; numerical options are checked.
//
// Separated: distance = |point_b-point_a|, normal points A->B, and finite bounds
// certify convergence to the effective accuracy documented in README.
// WithinTolerance: distance is reported as zero, upper_bound is within the
// proximity tolerance; touching, small gaps, and overlap are indistinguishable.
// OriginEnclosed: distance and bounds are zero; a reliable full tetrahedron is
// retained. Zero-distance witnesses are convex combinations, NOT contact points.
// NoConvergence: finite bounds/estimates, when present, are best available only;
// no accurate distance or separation is certified. No normal is returned.
// NumericalFailure: distance/bounds are NaN and witnesses are invalid. The last
// simplex and support-query count remain available for diagnosis.
// Never infer overlap, separation, or an EPA-ready tetrahedron from failure.
[[nodiscard]] GJKResult gjk_distance(const ConvexShape& a, const ConvexShape& b,
                                     const math::Transform& b_to_a,
                                     const GJKOptions& options = {});

} // namespace physics::geometry
