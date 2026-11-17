#pragma once

#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <optional>
#include <span>

namespace physics::geometry::detail {

inline constexpr int seed_vertex_capacity = 32;
inline constexpr int seed_face_capacity = 64;

struct SeedFace {
    std::array<int, 3> vertices{};
    math::Vec3 normal{};
    double offset = 0.0; // Signed physical length, not penetration depth.
};

struct SeedHull {
    std::array<SupportPoint, seed_vertex_capacity> vertices{};
    std::array<SeedFace, seed_face_capacity> faces{};
    int vertex_count = 0;
    int face_count = 0;
    math::Vec3 interior{}; // Initial tetrahedron centroid, NOT the Minkowski origin.
    double scale = 0.0;    // Coordinate/witness scale for normalized predicates.
};

struct SeedEdge {
    int start = 0;
    int end = 0;
};

enum class SeedStatus {
    Success,
    IneligibleGJK,
    NoEnclosingSeed,
    NoConvergence,
    CapacityExceeded,
    NumericalFailure
};

struct SeedLimits {
    int max_support_queries = 64;
    int max_vertices = seed_vertex_capacity;
    int max_faces = seed_face_capacity;
};

struct SeedResult {
    SeedStatus status = SeedStatus::NoEnclosingSeed;
    int support_queries = 0;
    // Present ONLY on Success. No partially built hull is certified on failure.
    std::optional<SeedHull> seed{};
};

// Internal geometric primitives. A successful tetrahedron or insertion is a
// verified closed convex hull, but need not enclose the origin. Mutating
// operations are transactional: output is unchanged on any non-Success status.
// Candidates must come from the same support geometry; provenance is a caller
// contract, while finiteness and witness consistency are checked here.
[[nodiscard]] SeedStatus make_seed_tetrahedron(std::span<const SupportPoint> candidates,
                                              SeedHull& output, const SeedLimits& limits = {});
[[nodiscard]] SeedStatus insert_seed_vertex(SeedHull& hull, const SupportPoint& point,
                                           const SeedLimits& limits = {});
[[nodiscard]] bool validate_seed_hull(const SeedHull& hull, bool require_origin_enclosure);
// Orders one closed directed horizon loop, preserving its first edge. Rejects
// open, branching, disconnected, or invalid input without modifying it.
[[nodiscard]] bool order_seed_horizon(std::span<SeedEdge> edges);

// Same shapes, relative transform, and A-local witness convention as the GJK
// result. Shape variants must hold values and relative rotation must be unit.
// Only WithinTolerance/OriginEnclosed are eligible, neither is accepted as proof
// without independent hull validation. Success certifies strict origin enclosure
// within documented double-precision margins; it is NOT a penetration query.
[[nodiscard]] SeedResult build_epa_seed(const ConvexShape& a, const ConvexShape& b,
                                       const math::Transform& b_to_a, const GJKResult& gjk,
                                       const SeedLimits& limits = {});

} // namespace physics::geometry::detail
