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
#include <span>
#include <utility>
#include <variant>

namespace physics::geometry::detail {
namespace {

using math::Vec3;

// All predicates operate on coordinates divided by hull.scale. Position error
// is a length allowance in that space, area/volume factors are dimensionless.
constexpr double position_error = 256.0 * std::numeric_limits<double>::epsilon();
constexpr double area_relative = 128.0 * std::numeric_limits<double>::epsilon();
constexpr double volume_relative = 1024.0 * std::numeric_limits<double>::epsilon();

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double coordinate_scale(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

double point_scale(const SupportPoint& p) {
    return std::max({coordinate_scale(p.a), coordinate_scale(p.b), coordinate_scale(p.w)});
}

bool valid_point(const SupportPoint& p, double scale) {
    if (!finite(p.a) || !finite(p.b) || !finite(p.w)) {
        return false;
    }
    if (scale == 0.0) {
        return true; // All coordinates are exactly zero.
    }
    return math::length(p.a / scale - p.b / scale - p.w / scale) <= position_error;
}

bool valid_limits(const SeedLimits& limits) {
    return limits.max_support_queries >= 0 && limits.max_vertices >= 0 && limits.max_faces >= 0 &&
           limits.max_vertices <= seed_vertex_capacity && limits.max_faces <= seed_face_capacity;
}

struct FaceGeometry {
    Vec3 normal;
    double offset; // Normalized signed length.
    double margin; // Normalized length, including normal conditioning.
};

bool face_geometry(const SeedHull& hull, const std::array<int, 3>& indices, FaceGeometry& geometry) {
    const Vec3 a = hull.vertices[indices[0]].w / hull.scale;
    const Vec3 b = hull.vertices[indices[1]].w / hull.scale;
    const Vec3 c = hull.vertices[indices[2]].w / hull.scale;
    const Vec3 ab = b - a, ac = c - a;
    const double edge = std::max({math::length(ab), math::length(ac), math::length(c - b)});
    const Vec3 cross = math::cross(ab, ac);
    const double area = math::length(cross);
    // Relative area error plus error from subtracting rounded coordinates.
    if (!(area > area_relative * edge * edge + 4.0 * position_error * edge)) {
        return false;
    }
    geometry.normal = cross / area;
    geometry.offset = math::dot(geometry.normal, a);
    // Thin triangles amplify normal error. Carry that conditioning into EVERY
    // plane-side test instead of treating a normalized normal as exact.
    geometry.margin = position_error * (1.0 + 8.0 * edge * edge / area);
    return finite(geometry.normal) && std::isfinite(geometry.offset) && std::isfinite(geometry.margin);
}

bool make_face(const SeedHull& hull, std::array<int, 3> indices, SeedFace& face) {
    FaceGeometry geometry;
    if (!face_geometry(hull, indices, geometry)) {
        return false;
    }
    double inside = math::dot(geometry.normal, hull.interior / hull.scale) - geometry.offset;
    if (inside > 0.0) {
        std::swap(indices[1], indices[2]);
        geometry.normal = -geometry.normal;
        geometry.offset = -geometry.offset;
        inside = -inside;
    }
    if (!(inside < -geometry.margin)) {
        return false;
    }
    const double offset = geometry.offset * hull.scale;
    if (!std::isfinite(offset)) {
        return false;
    }
    face = {indices, geometry.normal, offset};
    return true;
}

bool distinct(Vec3 a, Vec3 b, double scale) {
    return math::length(a / scale - b / scale) > position_error;
}

} // namespace

bool validate_seed_hull(const SeedHull& hull, bool require_origin_enclosure) {
    if (hull.vertex_count < 4 || hull.vertex_count > seed_vertex_capacity ||
        hull.face_count < 4 || hull.face_count > seed_face_capacity ||
        !std::isfinite(hull.scale) || hull.scale <= 0.0 || !finite(hull.interior) ||
        hull.face_count != 2 * hull.vertex_count - 4) {
        return false;
    }
    for (int i = 0; i < hull.vertex_count; ++i) {
        if (point_scale(hull.vertices[i]) > hull.scale || !valid_point(hull.vertices[i], hull.scale)) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (!distinct(hull.vertices[i].w, hull.vertices[j].w, hull.scale)) {
                return false;
            }
        }
    }
    std::array<bool, seed_vertex_capacity> referenced{};
    std::array<std::array<int, 3>, seed_face_capacity> neighbors{};
    for (int f = 0; f < hull.face_count; ++f) {
        const SeedFace& face = hull.faces[f];
        for (int index : face.vertices) {
            if (index < 0 || index >= hull.vertex_count) {
                return false;
            }
            referenced[index] = true;
        }
        if (face.vertices[0] == face.vertices[1] || face.vertices[1] == face.vertices[2] ||
            face.vertices[2] == face.vertices[0] || !finite(face.normal) || !std::isfinite(face.offset)) {
            return false;
        }
        FaceGeometry geometry;
        if (!face_geometry(hull, face.vertices, geometry) ||
            math::length(face.normal - geometry.normal) > position_error ||
            std::abs(math::length(face.normal) - 1.0) > position_error ||
            std::abs(face.offset / hull.scale - geometry.offset) > geometry.margin ||
            !(math::dot(face.normal, hull.interior / hull.scale) - geometry.offset < -geometry.margin) ||
            (require_origin_enclosure && !(geometry.offset > geometry.margin))) {
            return false;
        }
        for (int i = 0; i < hull.vertex_count; ++i) {
            if (math::dot(face.normal, hull.vertices[i].w / hull.scale) - geometry.offset > geometry.margin) {
                return false;
            }
        }
        for (int e = 0; e < 3; ++e) {
            const int start = face.vertices[e], end = face.vertices[(e + 1) % 3];
            int same = 0, reverse = 0, neighbor = -1;
            for (int g = 0; g < hull.face_count; ++g) {
                for (int k = 0; k < 3; ++k) {
                    const int u = hull.faces[g].vertices[k], v = hull.faces[g].vertices[(k + 1) % 3];
                    if (u == start && v == end) {
                        ++same;
                    }
                    if (u == end && v == start) {
                        ++reverse;
                        neighbor = g;
                    }
                }
            }
            if (same != 1 || reverse != 1 || neighbor == f) {
                return false;
            }
            neighbors[f][e] = neighbor;
        }
    }
    for (int i = 0; i < hull.vertex_count; ++i) {
        if (!referenced[i]) {
            return false;
        }
    }
    // Edge-opposition checks reject duplicate faces and nonmanifold edges.
    // Explicit traversal additionally rejects disconnected closed components.
    std::array<bool, seed_face_capacity> visited{};
    std::array<int, seed_face_capacity> queue{};
    int head = 0, tail = 1;
    visited[0] = true;
    while (head < tail) {
        for (int neighbor : neighbors[queue[head++]]) {
            if (!visited[neighbor]) {
                visited[neighbor] = true;
                queue[tail++] = neighbor;
            }
        }
    }
    return tail == hull.face_count;
}

namespace {

SeedStatus make_tetrahedron(std::span<const SupportPoint> candidates,
                            SeedHull& output, const SeedLimits& limits, double minimum_scale) {
    if (!valid_limits(limits)) {
        return SeedStatus::NumericalFailure;
    }
    if (limits.max_vertices < 4 || limits.max_faces < 4 || candidates.size() > seed_vertex_capacity) {
        return SeedStatus::CapacityExceeded;
    }
    double scale = minimum_scale;
    for (const SupportPoint& point : candidates) {
        const double candidate_scale = std::max(minimum_scale, point_scale(point));
        if (!valid_point(point, candidate_scale)) {
            return SeedStatus::NumericalFailure;
        }
        scale = std::max(scale, candidate_scale);
    }
    if (candidates.size() < 4 || scale == 0.0) {
        return SeedStatus::NoEnclosingSeed;
    }
    std::array<int, 4> chosen{};
    double best_volume = 0.0;
    const int count = static_cast<int>(candidates.size());
    for (int i = 0; i < count; ++i) {
        for (int j = i + 1; j < count; ++j) {
            for (int k = j + 1; k < count; ++k) {
                for (int l = k + 1; l < count; ++l) {
                    const Vec3 a = candidates[i].w / scale;
                    const Vec3 ab = candidates[j].w / scale - a;
                    const Vec3 ac = candidates[k].w / scale - a;
                    const Vec3 ad = candidates[l].w / scale - a;
                    const double edge = std::max({math::length(ab), math::length(ac), math::length(ad)});
                    const double volume = std::abs(math::dot(ab, math::cross(ac, ad)));
                    const double threshold = volume_relative * edge * edge * edge + 8.0 * position_error * edge * edge;
                    if (volume > threshold && volume > best_volume) {
                        chosen = {i, j, k, l};
                        best_volume = volume;
                    }
                }
            }
        }
    }
    if (best_volume == 0.0) {
        return SeedStatus::NoEnclosingSeed;
    }
    SeedHull hull;
    hull.scale = scale;
    hull.vertex_count = 4;
    hull.face_count = 4;
    Vec3 centroid{};
    for (int i = 0; i < 4; ++i) {
        hull.vertices[i] = candidates[chosen[i]];
        centroid = centroid + (hull.vertices[i].w / scale) * 0.25;
    }
    hull.interior = centroid * scale;
    constexpr std::array<std::array<int, 3>, 4> faces{{{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {1, 3, 2}}};
    for (int i = 0; i < 4; ++i) {
        if (!make_face(hull, faces[i], hull.faces[i])) {
            return SeedStatus::NumericalFailure;
        }
    }
    if (!validate_seed_hull(hull, false)) {
        return SeedStatus::NumericalFailure;
    }
    output = hull;
    return SeedStatus::Success;
}

} // namespace

SeedStatus make_seed_tetrahedron(std::span<const SupportPoint> candidates,
                                 SeedHull& output, const SeedLimits& limits) {
    return make_tetrahedron(candidates, output, limits, 0.0);
}

bool order_seed_horizon(std::span<SeedEdge> edges) {
    if (edges.size() < 3 || edges.size() > 3 * seed_face_capacity) {
        return false;
    }
    for (const SeedEdge& edge : edges) {
        if (edge.start < 0 || edge.start >= seed_vertex_capacity || edge.end < 0 ||
            edge.end >= seed_vertex_capacity || edge.start == edge.end) {
            return false;
        }
        int outgoing = 0, incoming = 0;
        for (const SeedEdge& other : edges) {
            outgoing += other.start == edge.start ? 1 : 0;
            incoming += other.end == edge.start ? 1 : 0;
        }
        if (outgoing != 1 || incoming != 1) {
            return false;
        }
    }
    std::array<SeedEdge, 3 * seed_face_capacity> ordered{};
    std::array<bool, 3 * seed_face_capacity> used{};
    ordered[0] = edges[0];
    used[0] = true;
    for (std::size_t i = 1; i < edges.size(); ++i) {
        bool found = false;
        for (std::size_t j = 1; j < edges.size(); ++j) {
            if (!used[j] && edges[j].start == ordered[i - 1].end) {
                ordered[i] = edges[j];
                used[j] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    if (ordered[edges.size() - 1].end != ordered[0].start) {
        return false;
    }
    std::copy_n(ordered.begin(), edges.size(), edges.begin());
    return true;
}

namespace {

// The caller owns a verified hull. Only new geometric results are checked here;
// the testable boundary wrapper below validates untrusted input separately.
SeedStatus insert_vertex(SeedHull& hull, const SupportPoint& point, const SeedLimits& limits) {
    SeedHull candidate = hull;
    candidate.scale = std::max(hull.scale, point_scale(point));
    if (!valid_point(point, candidate.scale)) {
        return SeedStatus::NumericalFailure;
    }
    for (int i = 0; i < hull.vertex_count; ++i) {
        if (!distinct(point.w, hull.vertices[i].w, candidate.scale)) {
            return SeedStatus::NoEnclosingSeed;
        }
    }
    std::array<bool, seed_face_capacity> visible{};
    int visible_count = 0;
    for (int f = 0; f < hull.face_count; ++f) {
        FaceGeometry geometry;
        if (!face_geometry(candidate, hull.faces[f].vertices, geometry)) {
            return SeedStatus::NumericalFailure;
        }
        const double distance = math::dot(hull.faces[f].normal, point.w / candidate.scale) -
                                hull.faces[f].offset / candidate.scale;
        visible[f] = distance > geometry.margin;
        visible_count += visible[f] ? 1 : 0;
    }
    if (visible_count == 0) {
        return SeedStatus::NoEnclosingSeed;
    }
    if (hull.vertex_count >= limits.max_vertices) {
        return SeedStatus::CapacityExceeded;
    }

    std::array<SeedEdge, 3 * seed_face_capacity> horizon{};
    int horizon_count = 0;
    for (int f = 0; f < hull.face_count; ++f) {
        if (!visible[f]) {
            continue;
        }
        for (int e = 0; e < 3; ++e) {
            const SeedEdge edge{hull.faces[f].vertices[e], hull.faces[f].vertices[(e + 1) % 3]};
            int reverse = -1;
            for (int j = 0; j < horizon_count; ++j) {
                if (horizon[j].start == edge.start && horizon[j].end == edge.end) {
                    return SeedStatus::NumericalFailure;
                }
                if (horizon[j].start == edge.end && horizon[j].end == edge.start) {
                    reverse = j;
                }
            }
            if (reverse >= 0) {
                for (int j = reverse + 1; j < horizon_count; ++j) {
                    horizon[j - 1] = horizon[j];
                }
                --horizon_count;
            } else {
                // At most three edges per active face fit in fixed storage.
                horizon[horizon_count++] = edge;
            }
        }
    }
    if (!order_seed_horizon(std::span<SeedEdge>{horizon.data(), static_cast<std::size_t>(horizon_count)})) {
        return SeedStatus::NumericalFailure;
    }
    const int face_count = hull.face_count - visible_count + horizon_count;
    if (face_count > limits.max_faces) {
        return SeedStatus::CapacityExceeded;
    }

    const int new_index = candidate.vertex_count++;
    candidate.vertices[new_index] = point;
    candidate.face_count = 0;
    for (int f = 0; f < hull.face_count; ++f) {
        if (!visible[f]) {
            // Recompute at the possibly enlarged scale; preserve the winding.
            if (!make_face(candidate, hull.faces[f].vertices, candidate.faces[candidate.face_count++])) {
                return SeedStatus::NumericalFailure;
            }
        }
    }
    for (int e = 0; e < horizon_count; ++e) {
        if (!make_face(candidate, {horizon[e].start, horizon[e].end, new_index}, candidate.faces[candidate.face_count++])) {
            return SeedStatus::NumericalFailure;
        }
    }

    // Expanded hulls can make an old extreme point interior. Retire unused
    // vertices and remap faces; retained SupportPoint witnesses are unchanged.
    std::array<bool, seed_vertex_capacity> referenced{};
    std::array<int, seed_vertex_capacity> remap{};
    for (int f = 0; f < candidate.face_count; ++f) {
        for (int index : candidate.faces[f].vertices) {
            referenced[index] = true;
        }
    }
    int vertex_count = 0;
    for (int i = 0; i < candidate.vertex_count; ++i) {
        if (referenced[i]) {
            remap[i] = vertex_count;
            candidate.vertices[vertex_count++] = candidate.vertices[i];
        }
    }
    candidate.vertex_count = vertex_count;
    for (int f = 0; f < candidate.face_count; ++f) {
        for (int& index : candidate.faces[f].vertices) {
            index = remap[index];
        }
    }
    if (!validate_seed_hull(candidate, false)) {
        return SeedStatus::NumericalFailure;
    }
    hull = candidate;
    return SeedStatus::Success;
}

} // namespace

SeedStatus insert_seed_vertex(SeedHull& hull, const SupportPoint& point, const SeedLimits& limits) {
    if (!valid_limits(limits) || !validate_seed_hull(hull, false)) {
        return SeedStatus::NumericalFailure;
    }
    if (hull.vertex_count > limits.max_vertices || hull.face_count > limits.max_faces) {
        return SeedStatus::CapacityExceeded;
    }
    return insert_vertex(hull, point, limits);
}

namespace {

double extent(const Sphere& shape) { return shape.radius(); }
double extent(const Box& shape) { return coordinate_scale(shape.half_extents()); }
double extent(const Capsule& shape) { return shape.radius() + shape.half_length(); }
double extent(const ConvexShape& shape) {
    return std::visit([](const auto& value) { return extent(value); }, shape);
}

int initial_directions(std::span<const SupportPoint> points, double scale, std::array<Vec3, 6>& directions) {
    int first = 0, second = 0;
    double longest = 0.0;
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        for (int j = i + 1; j < static_cast<int>(points.size()); ++j) {
            const double distance = math::length(points[j].w / scale - points[i].w / scale);
            if (distance > longest) {
                first = i;
                second = j;
                longest = distance;
            }
        }
    }
    if (longest > position_error) {
        const Vec3 segment = points[second].w / scale - points[first].w / scale;
        Vec3 normal{};
        double largest_area = 0.0;
        for (const SupportPoint& point : points) {
            const Vec3 candidate = math::cross(segment, point.w / scale - points[first].w / scale);
            const double area = math::length(candidate);
            if (area > largest_area) {
                normal = candidate;
                largest_area = area;
            }
        }
        if (largest_area > area_relative * longest * longest + 4.0 * position_error * longest) {
            directions[0] = normal / largest_area;
            directions[1] = -directions[0];
            return 2;
        }
        const Vec3 axis = segment / longest;
        const Vec3 magnitude{std::abs(axis.x), std::abs(axis.y), std::abs(axis.z)};
        const Vec3 least_aligned = magnitude.x <= magnitude.y && magnitude.x <= magnitude.z ? Vec3{1.0, 0.0, 0.0} :
                                  (magnitude.y <= magnitude.z ? Vec3{0.0, 1.0, 0.0} : Vec3{0.0, 0.0, 1.0});
        Vec3 p = math::cross(axis, least_aligned);
        p = p / math::length(p); // Least-aligned axis guarantees a nonzero cross product.
        const Vec3 q = math::cross(axis, p);
        directions[0] = p;
        directions[1] = p * -0.5 + q * (std::sqrt(3.0) * 0.5);
        directions[2] = p * -0.5 - q * (std::sqrt(3.0) * 0.5);
        return 3; // Three directions separated by 120 degrees in the perpendicular plane.
    }
    directions = {Vec3{1.0, 0.0, 0.0}, Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                  Vec3{0.0, -1.0, 0.0}, Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, -1.0}};
    return 6;
}

} // namespace

SeedResult build_epa_seed(const ConvexShape& a, const ConvexShape& b,
                          const math::Transform& b_to_a, const GJKResult& gjk, const SeedLimits& limits) {
    SeedResult result;
    const auto fail = [&result](SeedStatus status) {
        result.status = status;
        return result; // seed remains disengaged on every failure path.
    };
    if (gjk.status != GJKStatus::WithinTolerance && gjk.status != GJKStatus::OriginEnclosed) {
        return fail(SeedStatus::IneligibleGJK);
    }
    if (!valid_limits(limits) || gjk.simplex.count < 1 || gjk.simplex.count > 4 ||
        !finite(b_to_a.translation) || !std::isfinite(b_to_a.rotation.w) ||
        !std::isfinite(b_to_a.rotation.x) || !std::isfinite(b_to_a.rotation.y) || !std::isfinite(b_to_a.rotation.z)) {
        return fail(SeedStatus::NumericalFailure);
    }
    if (limits.max_vertices < 4 || limits.max_faces < 4) {
        return fail(SeedStatus::CapacityExceeded);
    }
    double scale = std::max({extent(a), extent(b), coordinate_scale(b_to_a.translation)});
    if (!(position_error * scale > 0.0)) {
        return fail(SeedStatus::NumericalFailure);
    }
    std::array<SupportPoint, seed_vertex_capacity> candidates{};
    int candidate_count = 0;
    const auto add_candidate = [&](const SupportPoint& point) {
        const double new_scale = std::max(scale, point_scale(point));
        if (!valid_point(point, new_scale)) {
            return SeedStatus::NumericalFailure;
        }
        scale = new_scale;
        for (int i = 0; i < candidate_count; ++i) {
            if (!distinct(point.w, candidates[i].w, scale)) {
                return SeedStatus::Success; // Deterministic first witness wins a duplicate tie.
            }
        }
        if (candidate_count >= limits.max_vertices) {
            return SeedStatus::CapacityExceeded;
        }
        candidates[candidate_count++] = point;
        return SeedStatus::Success;
    };
    for (int i = 0; i < gjk.simplex.count; ++i) {
        const auto status = add_candidate(gjk.simplex.vertices[i]);
        if (status != SeedStatus::Success) {
            return fail(status);
        }
    }
    const auto query_candidate = [&](Vec3 direction) {
        if (result.support_queries >= limits.max_support_queries) {
            return SeedStatus::NoConvergence;
        }
        ++result.support_queries;
        return add_candidate(support_minkowski(a, b, b_to_a, direction));
    };
    const auto candidate_span = [&] {
        return std::span<const SupportPoint>{candidates.data(), static_cast<std::size_t>(candidate_count)};
    };
    SeedHull hull;
    SeedStatus status = make_tetrahedron(candidate_span(), hull, limits, scale);
    if (status == SeedStatus::NoEnclosingSeed) {
        std::array<Vec3, 6> directions{};
        const int direction_count = initial_directions(candidate_span(), scale, directions);
        for (int i = 0; i < direction_count; ++i) {
            status = query_candidate(directions[i]);
            if (status != SeedStatus::Success) {
                return fail(status);
            }
        }
        status = make_tetrahedron(candidate_span(), hull, limits, scale);
        if (status == SeedStatus::NoEnclosingSeed && direction_count != 6) {
            constexpr std::array<Vec3, 6> axes{Vec3{1.0, 0.0, 0.0}, Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                               Vec3{0.0, -1.0, 0.0}, Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, -1.0}};
            for (Vec3 direction : axes) {
                status = query_candidate(direction);
                if (status != SeedStatus::Success) {
                    return fail(status);
                }
            }
            status = make_tetrahedron(candidate_span(), hull, limits, scale);
        }
    }
    if (status != SeedStatus::Success) {
        return fail(status);
    }
    // A reliable enclosing input tetrahedron is accepted only after the same
    // independent geometric/topological validation used for all other seeds.
    if (validate_seed_hull(hull, true)) {
        result.status = SeedStatus::Success;
        result.seed = hull;
        return result;
    }
    for (const SupportPoint& point : candidate_span()) {
        status = insert_vertex(hull, point, limits);
        if (status != SeedStatus::Success && status != SeedStatus::NoEnclosingSeed) {
            return fail(status);
        }
    }

    for (;;) {
        int violating = -1;
        double worst_clearance = 0.0;
        for (int f = 0; f < hull.face_count; ++f) {
            FaceGeometry geometry;
            if (!face_geometry(hull, hull.faces[f].vertices, geometry)) {
                return fail(SeedStatus::NumericalFailure);
            }
            const double clearance = geometry.offset - geometry.margin;
            if (clearance <= 0.0 && (violating < 0 || clearance < worst_clearance)) {
                violating = f;
                worst_clearance = clearance; // Strict comparison preserves earliest ties.
            }
        }
        if (violating < 0) {
            if (!validate_seed_hull(hull, true)) {
                return fail(SeedStatus::NumericalFailure);
            }
            result.status = SeedStatus::Success;
            result.seed = hull;
            return result;
        }
        if (result.support_queries >= limits.max_support_queries) {
            return fail(SeedStatus::NoConvergence);
        }
        const SeedFace& face = hull.faces[violating];
        ++result.support_queries;
        const SupportPoint point = support_minkowski(a, b, b_to_a, face.normal);
        const double next_scale = std::max(hull.scale, point_scale(point));
        if (!valid_point(point, next_scale)) {
            return fail(SeedStatus::NumericalFailure);
        }
        FaceGeometry geometry;
        if (!face_geometry(hull, face.vertices, geometry)) {
            return fail(SeedStatus::NumericalFailure);
        }
        const double support_plane = math::dot(face.normal, point.w / hull.scale);
        if (!std::isfinite(support_plane)) {
            return fail(SeedStatus::NumericalFailure);
        }
        if (support_plane <= geometry.margin || support_plane - geometry.offset <= geometry.margin) {
            return fail(SeedStatus::NoEnclosingSeed);
        }
        status = insert_vertex(hull, point, limits);
        if (status != SeedStatus::Success) {
            return fail(status);
        }
    }
}

} // namespace physics::geometry::detail
