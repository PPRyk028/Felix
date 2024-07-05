#include "epa_hull.h"
#include "epa_seed.h"
#include "physics/geometry/support.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>

namespace physics::geometry::detail {

using math::Vec3;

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

bool distinct(Vec3 a, Vec3 b, double scale) {
    return math::length(a / scale - b / scale) > position_error;
}

bool hull_face_geometry(const HullView& hull, const std::array<int, 3>& indices, FaceGeometry& geometry) {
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

bool hull_make_face(const HullView& hull, std::array<int, 3> indices, SeedFace& face) {
    FaceGeometry geometry;
    if (!hull_face_geometry(hull, indices, geometry)) {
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

bool validate_hull(const HullView& hull, HullValidationScratch scratch, bool require_origin_enclosure) {
    if (hull.vertices.size() < 4 || hull.faces.size() < 4 ||
        hull.vertices.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        hull.faces.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        scratch.referenced.size() < hull.vertices.size() || scratch.neighbors.size() < hull.faces.size() ||
        scratch.visited.size() < hull.faces.size() || scratch.queue.size() < hull.faces.size() ||
        !std::isfinite(hull.scale) || hull.scale <= 0.0 || !finite(hull.interior) ||
        hull.faces.size() != 2 * hull.vertices.size() - 4) {
        return false;
    }
    const int vertex_count = static_cast<int>(hull.vertices.size());
    const int face_count = static_cast<int>(hull.faces.size());
    for (int i = 0; i < vertex_count; ++i) {
        if (point_scale(hull.vertices[i]) > hull.scale || !valid_point(hull.vertices[i], hull.scale)) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (!distinct(hull.vertices[i].w, hull.vertices[j].w, hull.scale)) {
                return false;
            }
        }
    }
    auto referenced = scratch.referenced;
    auto neighbors = scratch.neighbors;
    std::fill_n(referenced.begin(), vertex_count, 0);
    for (int f = 0; f < face_count; ++f) {
        const SeedFace& face = hull.faces[f];
        for (int index : face.vertices) {
            if (index < 0 || index >= vertex_count) {
                return false;
            }
            referenced[index] = true;
        }
        if (face.vertices[0] == face.vertices[1] || face.vertices[1] == face.vertices[2] ||
            face.vertices[2] == face.vertices[0] || !finite(face.normal) || !std::isfinite(face.offset)) {
            return false;
        }
        FaceGeometry geometry;
        if (!hull_face_geometry(hull, face.vertices, geometry) ||
            math::length(face.normal - geometry.normal) > position_error ||
            std::abs(math::length(face.normal) - 1.0) > position_error ||
            std::abs(face.offset / hull.scale - geometry.offset) > geometry.margin ||
            !(math::dot(face.normal, hull.interior / hull.scale) - geometry.offset < -geometry.margin) ||
            (require_origin_enclosure && !(geometry.offset > geometry.margin))) {
            return false;
        }
        for (int i = 0; i < vertex_count; ++i) {
            if (math::dot(face.normal, hull.vertices[i].w / hull.scale) - geometry.offset > geometry.margin) {
                return false;
            }
        }
        for (int e = 0; e < 3; ++e) {
            const int start = face.vertices[e], end = face.vertices[(e + 1) % 3];
            int same = 0, reverse = 0, neighbor = -1;
            for (int g = 0; g < face_count; ++g) {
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
    for (int i = 0; i < vertex_count; ++i) {
        if (!referenced[i]) {
            return false;
        }
    }
    // Edge-opposition checks reject duplicate faces and nonmanifold edges.
    // Explicit traversal additionally rejects disconnected closed components.
    auto visited = scratch.visited;
    auto queue = scratch.queue;
    std::fill_n(visited.begin(), face_count, 0);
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
    return tail == face_count;
}

bool order_horizon(std::span<SeedEdge> edges, std::span<SeedEdge> ordered,
                   std::span<unsigned char> used, int vertex_capacity) {
    if (edges.size() < 3 || ordered.size() < edges.size() || used.size() < edges.size() || vertex_capacity < 1) {
        return false;
    }
    for (const SeedEdge& edge : edges) {
        if (edge.start < 0 || edge.start >= vertex_capacity || edge.end < 0 ||
            edge.end >= vertex_capacity || edge.start == edge.end) {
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
    std::fill_n(used.begin(), edges.size(), 0);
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

SeedStatus collect_horizon(const HullView& hull, std::span<const unsigned char> visible,
                           std::span<SeedEdge> horizon, std::span<SeedEdge> ordered,
                           std::span<unsigned char> used, int& horizon_count) {
    if (visible.size() < hull.faces.size()) {
        return SeedStatus::NumericalFailure;
    }
    horizon_count = 0;
    for (std::size_t f = 0; f < hull.faces.size(); ++f) {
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
                if (static_cast<std::size_t>(horizon_count) == horizon.size()) {
                    return SeedStatus::CapacityExceeded;
                }
                horizon[horizon_count++] = edge;
            }
        }
    }
    return order_horizon(horizon.first(static_cast<std::size_t>(horizon_count)), ordered, used,
                         static_cast<int>(hull.vertices.size())) ? SeedStatus::Success : SeedStatus::NumericalFailure;
}

int compact_hull_vertices(std::span<SupportPoint> vertices, std::span<SeedFace> faces,
                          std::span<unsigned char> referenced, std::span<int> remap) {
    std::fill_n(referenced.begin(), vertices.size(), 0);
    for (const SeedFace& face : faces) {
        for (int index : face.vertices) {
            referenced[index] = true;
        }
    }
    int count = 0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        if (referenced[i]) {
            remap[i] = count;
            vertices[count++] = vertices[i];
        }
    }
    for (SeedFace& face : faces) {
        for (int& index : face.vertices) {
            index = remap[index];
        }
    }
    return count;
}

} // namespace physics::geometry::detail
