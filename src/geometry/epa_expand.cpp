#include "epa_expand.h"
#include "epa_hull.h"
#include "epa_seed.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

namespace physics::geometry::detail {
namespace {

using math::Vec3;

std::size_t checked_capacity(int capacity, int maximum) {
    if (capacity < 4 || capacity > maximum) {
        throw std::invalid_argument("EPA workspace capacity is outside representable storage limits");
    }
    return static_cast<std::size_t>(capacity);
}

HullView view(const EPAWorkspace& workspace) {
    return {{workspace.vertices.data(), static_cast<std::size_t>(workspace.vertex_count)},
            {workspace.faces.data(), static_cast<std::size_t>(workspace.face_count)}, workspace.interior, workspace.scale};
}

bool active_counts_valid(const EPAWorkspace& workspace) {
    return workspace.vertex_count >= 4 && workspace.face_count >= 4 &&
           static_cast<std::size_t>(workspace.vertex_count) < workspace.vertices.size() &&
           static_cast<std::size_t>(workspace.face_count) <= workspace.faces.size();
}

} // namespace

EPAWorkspace::EPAWorkspace(int vertex_capacity, int face_capacity)
    : vertices(checked_capacity(vertex_capacity, std::numeric_limits<int>::max() / 2) + 1),
      faces(checked_capacity(face_capacity, std::numeric_limits<int>::max() / 3)),
      candidate_faces(faces.size()), visible(faces.size()), referenced(vertices.size()),
      horizon(3 * faces.size()), ordered(3 * faces.size()), used(3 * faces.size()),
      remap(vertices.size()), neighbors(faces.size()), queue(faces.size()) {}

EPAHullStatus import_epa_seed(EPAWorkspace& workspace, const SeedHull& seed) {
    if (!validate_seed_hull(seed, true)) {
        return EPAHullStatus::InvalidSeed;
    }
    if (static_cast<std::size_t>(seed.vertex_count) > workspace.vertices.size() - 1 ||
        static_cast<std::size_t>(seed.face_count) > workspace.faces.size()) {
        return EPAHullStatus::CapacityExceeded;
    }
    std::copy_n(seed.vertices.begin(), seed.vertex_count, workspace.vertices.begin());
    std::copy_n(seed.faces.begin(), seed.face_count, workspace.faces.begin());
    workspace.vertex_count = seed.vertex_count;
    workspace.face_count = seed.face_count;
    workspace.interior = seed.interior;
    workspace.scale = seed.scale;
    return EPAHullStatus::Success;
}

bool validate_epa_workspace(EPAWorkspace& workspace) {
    if (!active_counts_valid(workspace)) {
        return false;
    }
    return validate_hull(view(workspace), {workspace.referenced, workspace.neighbors,
                         workspace.used, workspace.queue}, true);
}

std::optional<EPAFeature> closest_epa_feature(const EPAWorkspace& workspace) {
    if (!active_counts_valid(workspace) || !std::isfinite(workspace.scale) || workspace.scale <= 0.0) {
        return std::nullopt;
    }
    const HullView hull = view(workspace);
    double min_plane = std::numeric_limits<double>::infinity();
    double max_margin = 0.0;
    for (const SeedFace& face : hull.faces) {
        FaceGeometry geometry;
        if (!hull_face_geometry(hull, face.vertices, geometry)) {
            return std::nullopt;
        }
        min_plane = std::min(min_plane, face.offset / hull.scale);
        max_margin = std::max(max_margin, geometry.margin);
    }
    // Four plane-error allowances cover plane/triangle comparison, barycentric
    // reconstruction, and normal renormalization. This is uncertainty, never an
    // addition to the user's requested accuracy.
    const double error = 4.0 * max_margin;
    const double uncertainty = error * hull.scale;
    if (!std::isfinite(min_plane) || !std::isfinite(uncertainty) || !(uncertainty > 0.0)) {
        return std::nullopt;
    }
    double min_triangle = std::numeric_limits<double>::infinity();
    double selected_distance = std::numeric_limits<double>::infinity();
    std::optional<EPAFeature> selected;
    for (int f = 0; f < workspace.face_count; ++f) {
        const SeedFace& face = hull.faces[f];
        GJKSimplex triangle;
        triangle.count = 3;
        for (int i = 0; i < 3; ++i) {
            triangle.vertices[i] = hull.vertices[face.vertices[i]];
        }
        const auto closest = reduce_simplex(triangle);
        if (!closest) {
            return std::nullopt;
        }
        const Vec3 normalized_point = closest->point / hull.scale;
        const double distance = math::length(normalized_point);
        min_triangle = std::min(min_triangle, distance);
        const double normal_length = math::length(face.normal);
        const Vec3 normal = face.normal / normal_length;
        const double offset = face.offset / normal_length;
        if (face.offset / hull.scale > min_plane + error ||
            math::length(normalized_point - normal * (offset / hull.scale)) > error ||
            distance >= selected_distance) {
            continue;
        }
        EPAFeature feature;
        feature.face_index = f;
        feature.normal = normal;
        feature.face_offset = offset;
        feature.closest_point = closest->point;
        feature.lower_bound = std::max(0.0, min_plane - error) * hull.scale;
        feature.uncertainty = uncertainty;
        for (int i = 0; i < triangle.count; ++i) {
            bool found = false;
            for (int j = 0; j < 3; ++j) {
                const Vec3 a = triangle.vertices[i].w, b = hull.vertices[face.vertices[j]].w;
                if (a.x == b.x && a.y == b.y && a.z == b.z) {
                    feature.weights[j] = triangle.weights[i];
                    found = true;
                    break;
                }
            }
            if (!found) {
                return std::nullopt;
            }
        }
        selected = feature;
        selected_distance = distance;
    }
    if (!selected || !std::isfinite(min_triangle) || std::abs(min_triangle - min_plane) > error ||
        std::abs(selected_distance - min_triangle) > error) {
        return std::nullopt;
    }
    return selected;
}

EPAHullStatus insert_epa_vertex(EPAWorkspace& workspace, const SupportPoint& point, int max_vertices, int max_faces) {
    if (!active_counts_valid(workspace)) {
        return EPAHullStatus::NumericalFailure;
    }
    if (max_vertices < 4 || max_faces < 4) {
        return EPAHullStatus::CapacityExceeded;
    }
    const int vertex_limit = std::min(max_vertices, static_cast<int>(workspace.vertices.size() - 1));
    const int face_limit = std::min(max_faces, static_cast<int>(workspace.faces.size()));
    if (workspace.vertex_count > vertex_limit || workspace.face_count > face_limit) {
        return EPAHullStatus::CapacityExceeded;
    }
    const double scale = std::max(workspace.scale, point_scale(point));
    if (!valid_point(point, scale)) {
        return EPAHullStatus::NumericalFailure;
    }
    for (int i = 0; i < workspace.vertex_count; ++i) {
        if (!distinct(point.w, workspace.vertices[i].w, scale)) {
            return EPAHullStatus::NoProgress;
        }
    }
    int visible_count = 0;
    const HullView old = view(workspace);
    const HullView rescaled{old.vertices, old.faces, old.interior, scale};
    for (int f = 0; f < workspace.face_count; ++f) {
        FaceGeometry geometry;
        if (!hull_face_geometry(rescaled, workspace.faces[f].vertices, geometry)) {
            return EPAHullStatus::NumericalFailure;
        }
        const double distance = math::dot(workspace.faces[f].normal, point.w / scale) - workspace.faces[f].offset / scale;
        workspace.visible[f] = distance > geometry.margin;
        visible_count += workspace.visible[f] ? 1 : 0;
    }
    if (visible_count == 0) {
        return EPAHullStatus::NoProgress;
    }
    int horizon_count = 0;
    const auto horizon_status = collect_horizon(old, workspace.visible, workspace.horizon, workspace.ordered, workspace.used, horizon_count);
    if (horizon_status != SeedStatus::Success) {
        return horizon_status == SeedStatus::CapacityExceeded ? EPAHullStatus::CapacityExceeded : EPAHullStatus::NumericalFailure;
    }
    const int face_count = workspace.face_count - visible_count + horizon_count;
    if (face_count > face_limit) {
        return EPAHullStatus::CapacityExceeded;
    }
    // One preallocated inactive vertex slot permits transactional construction
    // and compaction even when an old extreme point will become interior.
    const int new_index = workspace.vertex_count;
    workspace.vertices[new_index] = point;
    const HullView proposed{{workspace.vertices.data(), static_cast<std::size_t>(new_index + 1)}, {}, workspace.interior, scale};
    int next_face = 0;
    for (int f = 0; f < workspace.face_count; ++f) {
        if (!workspace.visible[f]) {
            SeedFace face = workspace.faces[f];
            if (scale != workspace.scale && !hull_make_face(proposed, face.vertices, face)) {
                return EPAHullStatus::NumericalFailure;
            }
            workspace.candidate_faces[next_face++] = face;
        }
    }
    const int retained_faces = next_face;
    for (int e = 0; e < horizon_count; ++e) {
        const SeedEdge edge = workspace.horizon[e];
        SeedFace face;
        if (!hull_make_face(proposed, {edge.start, edge.end, new_index}, face) ||
            face.vertices[0] != edge.start || face.vertices[1] != edge.end) {
            return EPAHullStatus::NumericalFailure; // Winding must oppose the retained neighbor.
        }
        workspace.candidate_faces[next_face++] = face;
    }
    std::fill_n(workspace.referenced.begin(), new_index + 1, 0);
    for (int f = 0; f < face_count; ++f) {
        const SeedFace& face = workspace.candidate_faces[f];
        for (int index : face.vertices) {
            workspace.referenced[index] = true;
        }
        if (f < retained_faces && scale == workspace.scale) {
            // Old convexity/enclosure is unchanged. The visibility test already
            // proved the new point lies within this retained plane's allowance.
            continue;
        }
        FaceGeometry geometry;
        if (!hull_face_geometry(proposed, face.vertices, geometry) || !(geometry.offset > geometry.margin)) {
            return EPAHullStatus::NumericalFailure;
        }
        // New faces must support every old vertex, proving that insertion
        // contains the previous hull. Rescaled retained planes are also checked
        // against all vertices because their numerical construction has changed.
        for (int i = 0; i <= new_index; ++i) {
            if (math::dot(face.normal, workspace.vertices[i].w / scale) - geometry.offset > geometry.margin) {
                return EPAHullStatus::NumericalFailure;
            }
        }
    }
    int vertex_count = 0;
    for (int i = 0; i <= new_index; ++i) {
        vertex_count += workspace.referenced[i] ? 1 : 0;
    }
    if (vertex_count > vertex_limit) {
        return EPAHullStatus::CapacityExceeded;
    }
    if (face_count != 2 * vertex_count - 4) {
        return EPAHullStatus::NumericalFailure;
    }
    // All fallible checks are complete. Closed old topology + one directed
    // horizon + consistently wound fan preserves manifold edge opposition.
    workspace.vertex_count = compact_hull_vertices(
        {workspace.vertices.data(), static_cast<std::size_t>(new_index + 1)},
        {workspace.candidate_faces.data(), static_cast<std::size_t>(face_count)}, workspace.referenced, workspace.remap);
    workspace.faces.swap(workspace.candidate_faces);
    workspace.face_count = face_count;
    workspace.scale = scale;
    return EPAHullStatus::Success;
}

EPAResult expand_epa(EPAWorkspace& workspace, const SeedHull& seed,
                      const ConvexShape& a, const ConvexShape& b,
                      const math::Transform& b_to_a, const EPAOptions& options) {
    EPAResult result;
    const auto valid_tolerance = [](double value) { return std::isfinite(value) && value >= 0.0; };
    if (!valid_tolerance(options.absolute_tolerance) || !valid_tolerance(options.relative_tolerance) ||
        options.max_support_queries < 0 || options.max_vertices < 0 || options.max_faces < 0) {
        result.status = EPAStatus::InvalidOptions;
        return result;
    }
    if (!finite(b_to_a.translation) || !std::isfinite(b_to_a.rotation.w) || !std::isfinite(b_to_a.rotation.x) ||
        !std::isfinite(b_to_a.rotation.y) || !std::isfinite(b_to_a.rotation.z)) {
        result.status = EPAStatus::NumericalFailure;
        return result;
    }
    const auto imported = import_epa_seed(workspace, seed);
    if (imported != EPAHullStatus::Success) {
        result.status = imported == EPAHullStatus::CapacityExceeded ? EPAStatus::CapacityExceeded : EPAStatus::InvalidSeed;
        return result;
    }
    result.lower_bound = 0.0;
    double lower_error = 0.0; // Exact initial nonnegative-depth bound.
    double upper_error = 0.0;
    const auto finish = [&result, &workspace](EPAStatus status) {
        result.status = status;
        result.vertex_count = workspace.vertex_count;
        result.face_count = workspace.face_count;
        return result;
    };
    if (workspace.vertex_count > options.max_vertices || workspace.face_count > options.max_faces) {
        return finish(EPAStatus::CapacityExceeded);
    }

    for (;;) {
        const auto feature = closest_epa_feature(workspace);
        if (!feature) {
            return finish(EPAStatus::NumericalFailure);
        }
        if (feature->lower_bound > result.lower_bound) {
            result.lower_bound = feature->lower_bound;
            lower_error = feature->uncertainty;
        }
        result.uncertainty = std::max({lower_error, upper_error, feature->uncertainty});
        if (result.support_queries >= options.max_support_queries) {
            return finish(EPAStatus::NoConvergence);
        }
        ++result.support_queries;
        const SupportPoint support = support_minkowski(a, b, b_to_a, feature->normal);
        const double query_scale = std::max(workspace.scale, point_scale(support));
        if (!valid_point(support, query_scale)) {
            return finish(EPAStatus::NumericalFailure);
        }
        const double query_error = std::max(feature->uncertainty, 4.0 * position_error * query_scale);
        const double plane = math::dot(feature->normal, support.w / query_scale) * query_scale;
        const double upper = plane + query_error;
        const double local_gap = upper - (feature->face_offset - feature->uncertainty);
        if (!std::isfinite(upper) || !(upper > 0.0) || !std::isfinite(local_gap) ||
            plane - feature->face_offset < -(query_error + feature->uncertainty)) {
            return finish(EPAStatus::NumericalFailure);
        }
        if (std::isnan(result.upper_bound) || upper < result.upper_bound) {
            result.upper_bound = upper;
            upper_error = query_error;
        }
        result.uncertainty = std::max({lower_error, upper_error, query_error});
        if (result.lower_bound > result.upper_bound) {
            // Bounds already include conservative allowances. A residual small
            // reversal is unresolved, not clamped to equality. A larger one is
            // numerical failure. Neither leaves trustworthy diagnostic bounds.
            const bool large = result.lower_bound - result.upper_bound > lower_error + upper_error;
            result.lower_bound = result.upper_bound = std::numeric_limits<double>::quiet_NaN();
            return finish(large ? EPAStatus::NumericalFailure : EPAStatus::NoConvergence);
        }
        // Requested accuracy uses a DEPTH upper bound, never world magnitude.
        // No roundoff term is added to this requested tolerance.
        const double requested = options.absolute_tolerance + options.relative_tolerance * result.upper_bound;
        if (!std::isfinite(requested)) {
            return finish(EPAStatus::NumericalFailure);
        }
        const bool local_compatible = feature->face_offset + feature->uncertainty >= result.lower_bound &&
                                      feature->face_offset - feature->uncertainty <= result.upper_bound;
        if (result.upper_bound - result.lower_bound <= requested && local_gap <= requested &&
            2.0 * result.uncertainty <= requested && local_compatible) {
            result.normal_separation_upper_bound = upper;
            result.feature = *feature;
            const SeedFace& face = workspace.faces[feature->face_index];
            for (int i = 0; i < 3; ++i) {
                result.supports[i] = workspace.vertices[face.vertices[i]];
            }
            return finish(EPAStatus::Converged);
        }
        if (requested < 2.0 * query_error) {
            return finish(EPAStatus::NoConvergence); // Precision request is not resolvable.
        }
        const auto inserted = insert_epa_vertex(workspace, support, options.max_vertices, options.max_faces);
        if (inserted != EPAHullStatus::Success) {
            return finish(inserted == EPAHullStatus::CapacityExceeded ? EPAStatus::CapacityExceeded :
                          (inserted == EPAHullStatus::NoProgress ? EPAStatus::NoConvergence : EPAStatus::NumericalFailure));
        }
    }
}

} // namespace physics::geometry::detail
