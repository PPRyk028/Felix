#pragma once

#include "epa_seed.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <limits>
#include <optional>
#include <vector>

namespace physics::geometry::detail {

inline constexpr int epa_default_vertices = 512;
inline constexpr int epa_default_faces = 1024;

struct EPAOptions {
    double absolute_tolerance = 0.0; // Physical length units.
    double relative_tolerance = 0.01;
    int max_support_queries = 1024; // Additional to seed construction.
    int max_vertices = epa_default_vertices;
    int max_faces = epa_default_faces;
};

// Allocates all primary and scratch storage once. Capacities must be >=4;
// invalid constructor capacities throw invalid_argument outside iteration.
// Active geometry is the counted prefix. Vertices include one extra inactive
// transaction slot beyond the configured active limit. Do not resize buffers.
// Inactive scratch/slots may change on failure; active geometry is transactional.
struct EPAWorkspace {
    explicit EPAWorkspace(int vertex_capacity = epa_default_vertices, int face_capacity = epa_default_faces);

    std::vector<SupportPoint> vertices;
    std::vector<SeedFace> faces;
    int vertex_count = 0;
    int face_count = 0;
    math::Vec3 interior{};
    double scale = 0.0;

    std::vector<SeedFace> candidate_faces;
    std::vector<unsigned char> visible;
    std::vector<unsigned char> referenced;
    std::vector<SeedEdge> horizon;
    std::vector<SeedEdge> ordered;
    std::vector<unsigned char> used;
    std::vector<int> remap;
    std::vector<std::array<int, 3>> neighbors;
    std::vector<int> queue;
};

enum class EPAHullStatus { Success, InvalidSeed, CapacityExceeded, NoProgress, NumericalFailure };

struct EPAFeature {
    int face_index = -1;
    math::Vec3 normal{};
    double face_offset = 0.0;
    math::Vec3 closest_point{};
    std::array<double, 3> weights{};
    double lower_bound = 0.0;
    double uncertainty = 0.0; // Physical length allowance, not requested accuracy.
};

// No allocation. Import fully validates the seed and copies its active records
// exactly, without support queries, regenerated faces, or transform changes.
[[nodiscard]] EPAHullStatus import_epa_seed(EPAWorkspace& workspace, const SeedHull& seed);
[[nodiscard]] bool validate_epa_workspace(EPAWorkspace& workspace);

// Requires an imported/maintained valid strictly enclosing workspace. Finds an
// actual closest triangle, not just the first minimum-offset coplanar triangle.
// Returns nullopt on unresolved geometric inconsistency; no heap allocation.
[[nodiscard]] std::optional<EPAFeature> closest_epa_feature(const EPAWorkspace& workspace);

[[nodiscard]] EPAHullStatus insert_epa_vertex(EPAWorkspace& workspace, const SupportPoint& point,
                                             int max_vertices, int max_faces);

enum class EPAStatus { Converged, InvalidSeed, NoConvergence, CapacityExceeded, NumericalFailure, InvalidOptions };

struct EPAResult {
    EPAStatus status = EPAStatus::NoConvergence;
    int support_queries = 0;
    int vertex_count = 0;
    int face_count = 0;
    double lower_bound = std::numeric_limits<double>::quiet_NaN();
    double upper_bound = std::numeric_limits<double>::quiet_NaN();
    // Final same-normal padded support distance; set only on Converged.
    // Historical upper_bound may be smaller and refer to another direction.
    double normal_separation_upper_bound = std::numeric_limits<double>::quiet_NaN();
    double uncertainty = std::numeric_limits<double>::quiet_NaN();
    // Only Converged certifies this local feature and its three full supports.
    std::optional<EPAFeature> feature{};
    std::array<SupportPoint, 3> supports{};
};

// Internal interval/feature query only: no public EPA or interpolated contacts.
// The shapes and transform must be exactly those which produced seed. Unit
// rotation and value-holding shape variants are established caller contracts.
// Reuses workspace allocation and imports seed once. Failure leaves a valid
// active hull after each completed insertion; no final feature is certified.
// Finite diagnostic bounds on failure are not a converged penetration result.
[[nodiscard]] EPAResult expand_epa(EPAWorkspace& workspace, const SeedHull& seed,
                                  const ConvexShape& a, const ConvexShape& b,
                                  const math::Transform& b_to_a, const EPAOptions& options = {});

} // namespace physics::geometry::detail
