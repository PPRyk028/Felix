#pragma once

#include "physics/coupling/rigid_soft_coupler.h"

#include "softbody/fem_kernel.h"

#include "physics/dynamics/rigid_body.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace physics::coupling::detail {

using namespace softbody::fem;
using namespace math;
using softbody::SoftBody;
using softbody::TetrahedronIndices;
using Status = RigidSoftStepStatus;
using CreateStatus = RigidSoftCouplerCreateStatus;
using Indices = std::array<std::size_t, 3>;
using Weights = std::array<double, 3>;
using Triangle = std::array<Vec3, 3>;
inline constexpr std::array<Indices, 4> local_faces{{{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}};
inline constexpr std::array<std::size_t, 4> opposite{{3, 2, 1, 0}};
inline constexpr double weight_tolerance = 8 * roundoff;

struct Face {
    Indices ids;
    std::size_t tet, local;
};

struct BoundaryEdge {
    std::size_t a, b, face0, face1;
};

struct Mesh {
    std::vector<Vec3> rest;
    std::vector<TetrahedronIndices> tets;
    std::vector<ReferenceElement> elements;
    std::vector<Face> boundary;
    std::vector<std::size_t> boundary_vertices, vertex_offsets, vertex_faces;
    std::vector<BoundaryEdge> edges;
    bool box_manifold_boundary = false;
    std::vector<double> masses, stiffness;
    std::vector<std::uint8_t> pinned;
    std::vector<std::array<bool, 4>> exterior;
    softbody::SoftBodyMaterial physical{};
    Material moduli{};
    double length_scale = 0;

    bool matches(const SoftBody& soft) const {
        const auto material = soft.material();
        if (soft.node_count() != rest.size() || soft.element_count() != tets.size() ||
            material.youngs_modulus != physical.youngs_modulus || material.poisson_ratio != physical.poisson_ratio ||
            material.density != physical.density ||
            !std::equal(tets.begin(), tets.end(), soft.tetrahedra().begin()) ||
            !std::equal(rest.begin(), rest.end(), soft.rest_positions().begin(),
                        [](Vec3 a, Vec3 b) { return same(a, b); }) ||
            !std::equal(masses.begin(), masses.end(), soft.masses().begin()))
            return false;
        for (std::size_t i = 0; i < rest.size(); ++i)
            if (soft.is_pinned(i) != (pinned[i] != 0)) return false;
        return true;
    }
};

inline CreateStatus prepare_boundary(Mesh& mesh) {
    struct FaceIncidence {
        Indices key;
        Face face;
    };
    std::vector<FaceIncidence> incidence;
    if (mesh.tets.size() > incidence.max_size() / 4) return CreateStatus::NumericalFailure;
    incidence.reserve(mesh.tets.size() * 4);
    for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
        const auto& tet = mesh.tets[e];
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& f = local_faces[i];
            const Indices ids{tet[f[0]], tet[f[1]], tet[f[2]]};
            auto key = ids;
            std::sort(key.begin(), key.end());
            incidence.push_back({key, {ids, e, i}});
        }
    }
    std::sort(incidence.begin(), incidence.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    mesh.exterior.resize(mesh.tets.size());
    for (std::size_t i = 0; i < incidence.size();) {
        std::size_t end = i + 1;
        while (end < incidence.size() && incidence[i].key == incidence[end].key)
            ++end;
        const auto& a = incidence[i].face;
        if (end - i == 1) {
            mesh.boundary.push_back(a);
            mesh.exterior[a.tet][a.local] = true;
        } else if (end - i == 2) {
            const auto& b = incidence[i + 1].face;
            // Positive tet orientation makes the winding parity an exact
            // test of opposing outward normals on a shared face.
            const auto parity = [](Indices f) { return ((f[0] > f[1]) + (f[0] > f[2]) + (f[1] > f[2])) % 2; };
            if (parity(a.ids) == parity(b.ids)) return CreateStatus::NonconformingMesh;
        } else
            return CreateStatus::NonconformingMesh;
        i = end;
    }
    return mesh.boundary.empty() ? CreateStatus::InvalidMesh : CreateStatus::Created;
}

inline std::size_t prepare_box_boundary(Mesh& mesh) {
    struct EdgeFace {
        std::size_t a, b, face;
    };
    const auto count = mesh.boundary.size();
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (count > limit / 8 || mesh.rest.size() > limit - 2) throw std::length_error("coupler workspace");
    std::vector<EdgeFace> incidences;
    incidences.reserve(3 * count);
    mesh.vertex_offsets.resize(mesh.rest.size() + 1);
    for (std::size_t f = 0; f < count; ++f) {
        const auto& ids = mesh.boundary[f].ids;
        for (std::size_t i = 0; i < 3; ++i) {
            const auto a = ids[i], b = ids[(i + 1) % 3];
            ++mesh.vertex_offsets[a + 1];
            incidences.push_back({std::min(a, b), std::max(a, b), f});
        }
    }
    std::partial_sum(mesh.vertex_offsets.begin(), mesh.vertex_offsets.end(), mesh.vertex_offsets.begin());
    mesh.vertex_faces.resize(3 * count);
    auto cursor = mesh.vertex_offsets;
    for (std::size_t f = 0; f < count; ++f)
        for (auto i : mesh.boundary[f].ids)
            mesh.vertex_faces[cursor[i]++] = f;
    for (std::size_t i = 0; i < mesh.rest.size(); ++i)
        if (mesh.vertex_offsets[i] != mesh.vertex_offsets[i + 1]) mesh.boundary_vertices.push_back(i);

    std::sort(incidences.begin(), incidences.end(),
              [](const auto& a, const auto& b) { return std::pair{a.a, a.b} < std::pair{b.a, b.b}; });
    for (std::size_t i = 0; i < incidences.size();) {
        const auto& a = incidences[i];
        std::size_t end = i + 1;
        while (end < incidences.size() && incidences[end].a == a.a && incidences[end].b == a.b)
            ++end;
        if (end - i != 2) return count;
        i = end;
    }
    const auto vertices = mesh.boundary_vertices.size();
    const auto edge_count = incidences.size() / 2;
    if (vertices > limit - 8 * count || edge_count > (limit - 8 * count - vertices) / 6)
        throw std::length_error("coupler contact rows");
    mesh.edges.reserve(edge_count);
    for (std::size_t i = 0; i < incidences.size(); i += 2) {
        const auto& a = incidences[i];
        mesh.edges.push_back({a.a, a.b, a.face, incidences[i + 1].face});
    }
    mesh.box_manifold_boundary = true;
    return vertices + 8 * count + 6 * edge_count;
}

enum class Kind { Sphere, Vertex, Corner, Edge };

struct Row {
    Indices ids{};
    Weights weights{};
    std::size_t arity = 0;
    Kind kind = Kind::Sphere;
    std::size_t subfeature = 0;
    // Unit normal from the rigid obstacle toward the soft witness; gap > 0 is separated.
    Vec3 normal{}, arm{}, rigid_arm{}; // Witness arms relative to the rigid center.
    double gap = 0, offset = 0, penalty = 0, lambda = 0;
    Mat3 hessian = Mat3::zero();
};

struct Geometry {
    std::vector<Row> storage;
    std::size_t count = 0;
    bool contact = false;
    std::span<Row> rows() { return {storage.data(), count}; }
    std::span<const Row> rows() const { return {storage.data(), count}; }
};

// Per-tet scratch shared across shape queries; every full assembly must leave valid scale, determinant, and normals.
struct Solid {
    std::array<Vec3, 4> normals{};
    std::array<double, 4> distances{};
    double scale = 0, determinant = 0;
    std::optional<std::size_t> exit;
};

inline bool prepare_tet_scale_and_determinant(const std::array<Vec3, 4>& world, Solid& solid) {
    solid.scale = 0;
    for (std::size_t i = 1; i < 4; ++i)
        for (std::size_t j = 0; j < i; ++j)
            solid.scale = std::max(solid.scale, length(world[i] - world[j]));
    if (!positive(solid.scale)) return false;
    const Vec3 a = (world[1] - world[0]) / solid.scale;
    const Vec3 b = (world[2] - world[0]) / solid.scale;
    const Vec3 c = (world[3] - world[0]) / solid.scale;
    solid.determinant = dot(a, cross(b, c));
    return solid.determinant > roundoff;
}

inline Weights plane_weights(const Triangle& t, Vec3 p, double scale) {
    const Vec3 a = (t[1] - t[0]) / scale, b = (t[2] - t[0]) / scale, q = (p - t[0]) / scale, n = cross(a, b);
    const double squared = dot(n, n);
    const double v = dot(cross(q, b), n) / squared, w = dot(cross(a, q), n) / squared;
    return {1 - v - w, v, w};
}

inline Vec3 anchor(const Triangle& t, Weights w) {
    return t[0] + w[1] * (t[1] - t[0]) + w[2] * (t[2] - t[0]);
}

inline Weights closest_triangle(const Triangle& t, Vec3 p, double scale) {
    const auto w = plane_weights(t, p, scale);
    if (w[0] >= 0 && w[1] >= 0 && w[2] >= 0) return w;
    // Outside the face Voronoi region, choose among the three closed
    // segments (the three edge and three vertex Voronoi regions).
    double best = std::numeric_limits<double>::infinity();
    Weights out{};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto j = (i + 1) % 3;
        const Vec3 edge = (t[j] - t[i]) / scale, displacement = (p - t[i]) / scale;
        const double s = std::clamp(dot(displacement, edge) / dot(edge, edge), 0., 1.);
        const double distance = length(displacement - s * edge);
        if (distance < best) {
            best = distance;
            out = {};
            out[i] = 1 - s;
            out[j] = s;
        }
    }
    return out;
}

inline std::array<double, 4> tetra_weights(const std::array<Vec3, 4>& t, Vec3 p, double scale, double determinant) {
    // Homogeneous 4x4 Cramer's rule, with the first column subtracted
    // from the other columns before expansion along the row of ones.
    const Vec3 a = (t[1] - t[0]) / scale, b = (t[2] - t[0]) / scale, c = (t[3] - t[0]) / scale,
               q = (p - t[0]) / scale;
    const double u = dot(q, cross(b, c)) / determinant, v = dot(a, cross(q, c)) / determinant,
                 w = dot(a, cross(b, q)) / determinant;
    return {1 - u - v - w, u, v, w};
}

inline bool same_key(const Row& a, const Row& b) {
    return a.kind == b.kind && a.subfeature == b.subfeature && a.arity == b.arity && a.ids == b.ids;
}

inline bool equivalent(const Row& a, const Row& b, double tolerance, double radius) {
    // Relative anchors preserve equivalence under world translation. The
    // rigid surface anchor relative to this common center is radius * normal.
    if (!same_key(a, b) || length(a.arm - b.arm) > tolerance || length(radius * (a.normal - b.normal)) > tolerance ||
        length(a.normal - b.normal) > weight_tolerance || std::abs(a.gap - b.gap) > tolerance)
        return false;
    for (std::size_t i = 0; i < a.arity; ++i)
        if (std::abs(a.weights[i] - b.weights[i]) > weight_tolerance) return false;
    return true;
}

inline Status assemble_sphere(const Mesh& mesh, std::span<Solid> solids, std::span<const Vec3> x, Vec3 center, double radius,
                       double band, Geometry& out) {
    out.count = 0;
    out.contact = false;
    bool inside_mesh = false;
    double scale = std::max(mesh.length_scale, radius);
    for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
        const auto& ids = mesh.tets[e];
        const std::array t{x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]};
        auto& s = solids[e];
        s = {};
        if (!prepare_tet_scale_and_determinant(t, s)) return Status::IndeterminateGeometry;
        scale = std::max(scale, s.scale);
        for (std::size_t f = 0; f < 4; ++f) {
            const auto& a = local_faces[f];
            const Vec3 n = cross((t[a[1]] - t[a[0]]) / s.scale, (t[a[2]] - t[a[0]]) / s.scale);
            const double area = length(n);
            if (!(area > roundoff)) return Status::IndeterminateGeometry;
            s.normals[f] = n / area;
            s.distances[f] = dot(center - t[a[0]], s.normals[f]);
            if (!std::isfinite(s.distances[f])) return Status::NumericalFailure;
        }
        const auto w = tetra_weights(t, center, s.scale, s.determinant);
        if (!std::all_of(w.begin(), w.end(), [](double v) { return std::isfinite(v); }))
            return Status::NumericalFailure;
        const double tolerance = roundoff * s.scale;
        const auto nearest = std::max_element(s.distances.begin(), s.distances.end());
        const bool half_space = *nearest <= tolerance,
                   barycentric = *std::min_element(w.begin(), w.end()) >= -roundoff;
        if (half_space != barycentric && std::abs(*nearest) <= tolerance) return Status::IndeterminateGeometry;
        if (!half_space || !barycentric) continue;
        // Sphere center inside a tet: require a unique shallow exterior exit face.
        inside_mesh = true;
        const auto f = static_cast<std::size_t>(nearest - s.distances.begin());
        if (!mesh.exterior[e][f] || std::abs(*nearest) > radius) return Status::IndeterminateGeometry;
        for (std::size_t j = 0; j < 4; ++j)
            if (j != f && *nearest - s.distances[j] <= tolerance) return Status::IndeterminateGeometry;
        s.exit = f;
    }
    const double tolerance = roundoff * scale;
    Vec3 exit_normal{};
    double exit_distance = 0;
    if (inside_mesh) {
        const auto first =
            std::find_if(solids.begin(), solids.end(), [](const Solid& s) { return s.exit.has_value(); });
        exit_normal = first->normals[*first->exit];
        exit_distance = first->distances[*first->exit];
        for (const auto& s : solids)
            if (s.exit && (length(s.normals[*s.exit] - exit_normal) > weight_tolerance ||
                           std::abs(s.distances[*s.exit] - exit_distance) > tolerance))
                return Status::IndeterminateGeometry;
    }
    for (const auto& f : mesh.boundary) {
        const auto& s = solids[f.tet];
        const Triangle t{x[f.ids[0]] - center, x[f.ids[1]] - center, x[f.ids[2]] - center};
        Weights weights{};
        Vec3 normal{};
        double gap;
        if (inside_mesh) {
            if (s.exit != f.local) {
                if (length(s.normals[f.local] - exit_normal) > weight_tolerance ||
                    std::abs(s.distances[f.local] - exit_distance) > tolerance) {
                    const Vec3 q = anchor(t, closest_triangle(t, {}, s.scale));
                    if (!finite(q)) return Status::NumericalFailure;
                    if (length(q) <= radius + tolerance) return Status::IndeterminateGeometry;
                }
                continue;
            }
            const double distance = s.distances[f.local];
            weights = plane_weights(t, -distance * s.normals[f.local], s.scale);
            if (!(weights[0] > 0 && weights[1] > 0 && weights[2] > 0)) return Status::IndeterminateGeometry;
            normal = -s.normals[f.local];
            gap = distance - radius;
        } else {
            weights = closest_triangle(t, {}, s.scale);
            const Vec3 q = anchor(t, weights);
            const double distance = length(q);
            if (!std::isfinite(distance)) return Status::NumericalFailure;
            gap = distance - radius;
            if (gap > band) continue;
            const Vec3 apex = (x[mesh.tets[f.tet][opposite[f.local]]] - center) - q;
            // Near-boundary centers and faces approached from the parent-tet side lack a valid outward normal:
            // treat contact or near-contact (gap <= tolerance) as indeterminate, and skip separated back faces.
            if (distance <= tolerance ||
                dot(apex / scale, -q / scale) > roundoff * (std::max(scale, distance) / scale)) {
                if (gap <= tolerance) return Status::IndeterminateGeometry;
                continue;
            }
            normal = q / distance;
        }
        std::array<std::pair<std::size_t, double>, 3> key{};
        std::size_t arity = 0;
        for (std::size_t i = 0; i < 3; ++i)
            if (weights[i] > weight_tolerance) key[arity++] = {f.ids[i], weights[i]};
        if (arity == 0) return Status::NumericalFailure;
        std::sort(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(arity));
        Row r{.arity = arity, .normal = normal, .gap = gap};
        double sum = 0;
        for (std::size_t i = 0; i < arity; ++i)
            sum += key[i].second;
        for (std::size_t i = 0; i < arity; ++i) {
            r.ids[i] = key[i].first;
            r.weights[i] = key[i].second / sum;
            r.arm = r.arm + r.weights[i] * (x[r.ids[i]] - center);
        }
        if (!finite(r.arm) || !finite(r.normal)) return Status::NumericalFailure;
        if (std::none_of(out.rows().begin(), out.rows().end(),
                         [&](const Row& other) { return equivalent(r, other, weight_tolerance * scale, radius); })) {
            if (out.count == out.storage.size()) return Status::NumericalFailure;
            out.storage[out.count++] = r;
        }
        out.contact |= gap <= 0;
    }
    return Status::Stepped;
}

inline bool increment(int& n) {
    if (n == std::numeric_limits<int>::max()) return false;
    ++n;
    return true;
}

inline std::optional<Quat> rotate_by(Quat orientation, Vec3 rotation) {
    const double a = length(rotation);
    if (!std::isfinite(a)) return {};
    if (a == 0) return normalized(orientation);
    const Vec3 v = (std::sin(.5 * a) / a) * rotation;
    return normalized(Quat{std::cos(.5 * a), v.x, v.y, v.z} * orientation);
}

inline Status map_soft_status(softbody::SoftBodyStepStatus status) {
    using SoftStatus = softbody::SoftBodyStepStatus;
    switch (status) {
    case SoftStatus::Stepped:
        return Status::Stepped;
    case SoftStatus::InvalidInput:
        return Status::InvalidInput;
    case SoftStatus::NoConvergence:
        return Status::NoConvergence;
    case SoftStatus::NumericalFailure:
        return Status::NumericalFailure;
    }
    return Status::NumericalFailure;
}

// Both factories reject empty input before allocating a fresh workspace.
inline CreateStatus prepare_mesh(Mesh& m, const SoftBody& soft) {
    m.physical = soft.material();
    if (prepare_material(m.physical, m.moduli) != MaterialStatus::Valid) return CreateStatus::NumericalFailure;
    m.rest.assign(soft.rest_positions().begin(), soft.rest_positions().end());
    m.tets.assign(soft.tetrahedra().begin(), soft.tetrahedra().end());
    m.masses.assign(soft.masses().begin(), soft.masses().end());
    m.stiffness.resize(m.rest.size());
    m.pinned.resize(m.rest.size());
    for (std::size_t i = 0; i < m.rest.size(); ++i) {
        if (!finite(m.rest[i]) || !positive(m.masses[i])) return CreateStatus::InvalidMesh;
        m.pinned[i] = static_cast<std::uint8_t>(soft.is_pinned(i));
    }
    m.elements.resize(m.tets.size());
    const double scale = std::max(m.moduli.mu, m.moduli.bulk);
    const double trace = (m.moduli.bulk / scale + (10. / 3.) * (m.moduli.mu / scale)) / 3;
    for (std::size_t e = 0; e < m.tets.size(); ++e) {
        const auto& tet = m.tets[e];
        if (std::any_of(tet.begin(), tet.end(), [&](std::size_t i) { return i >= m.rest.size(); }))
            return CreateStatus::InvalidMesh;
        auto& element = m.elements[e];
        const auto status = prepare_element(tet, m.rest, element);
        if (status != ElementStatus::Valid)
            return status == ElementStatus::Degenerate ? CreateStatus::InvalidMesh : CreateStatus::NumericalFailure;
        m.length_scale = std::max(m.length_scale, element.longest_edge);
        for (std::size_t i = 0; i < tet.size(); ++i) {
            const double b = length(element.shape_gradient[i]);
            auto& stiffness = m.stiffness[tet[i]];
            stiffness += positive_product({trace, scale, element.volume, b, b});
            if (!positive(stiffness)) return CreateStatus::NumericalFailure;
        }
    }
    return prepare_boundary(m);
}

inline constexpr std::array<Vec3, 3> axes{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
inline std::array<double, 3> coordinates(Vec3 v) {
    return {v.x, v.y, v.z};
}
inline Vec3 absolute(Vec3 v) {
    return {std::abs(v.x), std::abs(v.y), std::abs(v.z)};
}
inline double maximum(Vec3 v) {
    return std::max({v.x, v.y, v.z});
}
inline double minimum(Vec3 v) {
    return std::min({v.x, v.y, v.z});
}

inline Vec3 corner(Vec3 half, std::size_t id) {
    return {id & 1 ? half.x : -half.x, id & 2 ? half.y : -half.y, id & 4 ? half.z : -half.z};
}

struct TriangleGap {
    double normalized, scale;
};

// Full 13-axis test using unit Euclidean axes. Keep the projection scale
// separate so the classification and the published distance use the same axes.
inline std::optional<TriangleGap> triangle_box_gap(Triangle t, Vec3 half) {
    const double scale = std::max({magnitude(half), magnitude(t[0]), magnitude(t[1]), magnitude(t[2])});
    if (!positive(scale)) return {};
    for (auto& v : t)
        v = v / scale;
    half = half / scale;
    const std::array edges{t[1] - t[0], t[2] - t[1], t[0] - t[2]};
    double gap = -std::numeric_limits<double>::infinity();
    auto project_gap = [&](Vec3 unit) {
        const std::array p{dot(t[0], unit), dot(t[1], unit), dot(t[2], unit)};
        const double radius = dot(half, absolute(unit));
        const auto [lo, hi] = std::minmax_element(p.begin(), p.end());
        gap = std::max(gap, std::max(*lo, -*hi) - radius);
    };
    for (Vec3 axis : axes)
        project_gap(axis);
    const Vec3 tn = cross(edges[0], edges[1]);
    const double area = length(tn);
    if (!positive(area)) return {};
    project_gap(tn / area);
    for (Vec3 edge : edges) {
        for (Vec3 axis : axes) {
            Vec3 u = cross(axis, edge);
            if (magnitude(u) > roundoff * magnitude(edge)) project_gap(u / length(u));
        }
    }
    return TriangleGap{gap, scale};
}

struct CornerExit {
    Indices ids{};
    Weights weights{};
    Vec3 normal{};
    double distance = 0;
};

struct BoxQuery {
    const Mesh& mesh;
    std::span<Solid> solids;
    std::span<const Vec3> positions;
    const dynamics::RigidBody& rigid;
    Vec3 half;
    double scale = 0;
    double tolerance = 0;

    Vec3 local(Vec3 arm) const { return rotate(conjugate(rigid.orientation), arm); }
    Vec3 world(Vec3 p) const { return rotate(rigid.orientation, p); }
    Vec3 point(std::size_t i) const { return positions[i] - rigid.position; }
    Triangle triangle(const Face& f) const { return {point(f.ids[0]), point(f.ids[1]), point(f.ids[2])}; }
    std::optional<TriangleGap> triangle_gap(const Face& f) const {
        const auto t = triangle(f);
        return triangle_box_gap({local(t[0]), local(t[1]), local(t[2])}, half);
    }

    Status prepare() {
        // Validate the published tetrahedra in world-edge coordinates.
        scale = magnitude(half);
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& t = mesh.tets[e];
            const std::array world{positions[t[0]], positions[t[1]], positions[t[2]], positions[t[3]]};
            auto& s = solids[e];
            if (!prepare_tet_scale_and_determinant(world, s)) return Status::IndeterminateGeometry;
            const auto edge = [&](std::size_t a, std::size_t b) {
                return (world[a] - world[b]) / s.scale;
            };
            for (std::size_t f = 0; f < 4; ++f) {
                const auto& ids = local_faces[f];
                const Vec3 n = cross(edge(ids[1], ids[0]), edge(ids[2], ids[0]));
                const double area = length(n);
                if (!(area > roundoff)) return Status::IndeterminateGeometry;
                s.normals[f] = n / area;
            }
            scale = std::max(scale, s.scale);
        }
        tolerance = weight_tolerance * scale;
        return Status::Stepped;
    }

    bool contains(Vec3 p) const {
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& ids = mesh.tets[e];
            const auto& s = solids[e];
            const std::array t{point(ids[0]), point(ids[1]), point(ids[2]), point(ids[3])};
            const double allowance = roundoff * s.scale;
            bool half_spaces = true;
            for (std::size_t f = 0; f < 4; ++f)
                half_spaces &= dot(p - t[local_faces[f][0]], s.normals[f]) <= allowance;
            if (!half_spaces) continue;
            const auto w = tetra_weights(t, p, s.scale, s.determinant);
            if (std::all_of(w.begin(), w.end(), [](double a) { return a >= -roundoff; })) return true;
        }
        return false;
    }

    bool parent_supports(const Face& face, Vec3 p, Vec3 outward) const {
        for (auto i : mesh.tets[face.tet])
            if (!(dot(point(i) - p, outward) <= tolerance)) return false;
        return true;
    }

    // A closed face-prism candidate faces each dominant Box plane, so
    // the forward ray from the corner is immediately exterior. The exact
    // global supporting-cone test is reserved for perimeter chords.
    bool corner_faces_plane(std::size_t id, Vec3 normal) const {
        const Vec3 nl = local(normal);
        const auto n = coordinates(nl);
        const double dominant = magnitude(nl);
        for (std::size_t a = 0; a < n.size(); ++a)
            if (dominant - std::abs(n[a]) <= weight_tolerance && !((id & (std::size_t{1} << a) ? n[a] : -n[a]) > 0))
                return false;
        return dominant > 0;
    }

    bool corner_supports(std::size_t id, Vec3 normal) const {
        const auto n = coordinates(local(normal));
        const auto h = coordinates(half);
        double defect = 0;
        for (std::size_t a = 0; a < 3; ++a)
            defect += 2 * (h[a] * std::max(0., (id & (std::size_t{1} << a)) ? -n[a] : n[a]));
        return defect <= tolerance;
    }

    std::optional<CornerExit> projected_exit(const Face& face, std::size_t id, Vec3 p, double depth) const {
        const auto t = triangle(face);
        const auto& solid = solids[face.tet];
        const Vec3 n = -solid.normals[face.local];
        if (!corner_faces_plane(id, n)) return {};
        const double d = dot(t[0] - p, n);
        if (d > tolerance || d < -depth) return {};
        auto weights = plane_weights(t, p + d * n, solid.scale);
        for (auto& w : weights) {
            if (!(w >= -weight_tolerance)) return {};
            w = std::max(0., w);
        }
        // Midpoint containment rejects exits bridging a concave exterior gap (e.g. a V-notch).
        if (!parent_supports(face, p + d * n, -n) || !contains(p + (.5 * d) * n)) return {};
        return CornerExit{face.ids, weights, n, d};
    }

    double boundary_distance(Vec3 p) const {
        double distance = std::numeric_limits<double>::infinity();
        for (const auto& f : mesh.boundary) {
            const auto t = triangle(f);
            distance = std::min(distance, length(anchor(t, closest_triangle(t, p, solids[f.tet].scale)) - p));
        }
        return distance;
    }

    bool insert(Geometry& out, Kind kind, std::size_t subfeature, Indices ids, Weights weights, Vec3 rigid_arm,
                Vec3 normal) const {
        std::array<std::pair<std::size_t, double>, 3> key{};
        std::size_t count = 0;
        double sum = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            if (weights[i] <= weight_tolerance) continue;
            key[count++] = {ids[i], weights[i]};
            sum += weights[i];
        }
        if (!positive(sum)) return false;
        std::sort(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(count));
        Row r{.ids = {},
              .weights = {},
              .arity = count,
              .kind = kind,
              .subfeature = subfeature,
              .normal = normal,
              .rigid_arm = rigid_arm};
        for (std::size_t i = 0; i < count; ++i) {
            r.ids[i] = key[i].first;
            r.weights[i] = key[i].second / sum;
            r.arm = r.arm + r.weights[i] * point(r.ids[i]);
        }
        const Vec3 delta = r.arm - rigid_arm;
        r.gap = dot(delta, normal);
        if (!finite(r.arm) || !finite(rigid_arm) || !finite(normal) || !std::isfinite(r.gap) ||
            !(length(delta - r.gap * normal) <= 8 * tolerance))
            return false;
        if (std::any_of(out.rows().begin(), out.rows().end(), [&](const Row& a) {
                // Physical equivalence is independent of feature labels.
                if (a.arity != r.arity || a.ids != r.ids || length(a.arm - r.arm) > tolerance ||
                    length(a.rigid_arm - r.rigid_arm) > tolerance || length(a.normal - r.normal) > weight_tolerance ||
                    std::abs(a.gap - r.gap) > tolerance)
                    return false;
                for (std::size_t i = 0; i < r.arity; ++i)
                    if (std::abs(a.weights[i] - r.weights[i]) > weight_tolerance) return false;
                return true;
            }))
            return true;
        if (out.count == out.storage.size()) return false;
        out.storage[out.count++] = r;
        return true;
    }
};

inline Status assemble_box(BoxQuery box, double band, std::span<CornerExit> exits, Geometry& out) {
    out.count = 0;
    out.contact = false;
    const auto geometry = box.prepare();
    if (geometry != Status::Stepped) return geometry;
    const auto& mesh = box.mesh;
    const Vec3 h = box.half;
    const double tol = box.tolerance;
    std::array<Vec3, 8> corners{};
    for (std::size_t i = 0; i < corners.size(); ++i)
        corners[i] = box.world(corner(h, i));

    bool overlap = false, touch = false;
    for (const auto& face : mesh.boundary) {
        const auto gap = box.triangle_gap(face);
        if (!gap) return Status::NumericalFailure;
        overlap |= gap->normalized < -roundoff;
        touch |= std::abs(gap->normalized) <= roundoff;
    }
    const bool mesh_inside =
        std::all_of(mesh.boundary_vertices.begin(), mesh.boundary_vertices.end(),
                    [&](std::size_t i) { return maximum(absolute(box.local(box.point(i))) - h) < -tol; });
    if (mesh_inside ||
        (!overlap && !touch &&
         (box.contains({}) || std::all_of(corners.begin(), corners.end(), [&](Vec3 p) { return box.contains(p); }))))
        return Status::IndeterminateGeometry;

    bool ambiguous = false, grazing = false;
    // A. Soft vertex projected onto the Box surface.
    for (auto i : mesh.boundary_vertices) {
        const Vec3 p = box.local(box.point(i));
        const auto e = coordinates(absolute(p) - h);
        const auto max_e = std::max_element(e.begin(), e.end());
        const auto k = static_cast<std::size_t>(max_e - e.begin());
        const auto c = coordinates(p), half = coordinates(h);
        const auto feature = [&](std::size_t a) { return std::size_t{1} << (2 * a + (c[a] > 0)); };
        Vec3 q{}, n{};
        std::size_t subfeature = 0;
        if (*max_e > 0) {
            q = {std::clamp(c[0], -half[0], half[0]), std::clamp(c[1], -half[1], half[1]),
                 std::clamp(c[2], -half[2], half[2])};
            const Vec3 delta = p - q;
            const double d = length(delta);
            if (!std::isfinite(d)) return Status::NumericalFailure;
            if (d > band) continue;
            int faces = 0;
            for (std::size_t a = 0; a < 3; ++a)
                if (e[a] >= -tol) {
                    ++faces;
                    subfeature |= feature(a);
                }
            if (d <= tol && faces > 1) {
                grazing = true;
                continue;
            }
            n = delta / d;
        } else {
            const double runner = std::max(e[(k + 1) % 3], e[(k + 2) % 3]);
            if (*max_e - runner <= tol || std::abs(c[k]) <= tol) {
                if (*max_e < -tol) return Status::IndeterminateGeometry;
                grazing = true;
                continue;
            }
            n = std::copysign(1., c[k]) * axes[k];
            q = p - *max_e * n;
            subfeature = feature(k);
        }
        n = box.world(n);
        bool supported = false;
        for (std::size_t j = mesh.vertex_offsets[i]; j < mesh.vertex_offsets[i + 1]; ++j)
            if (box.parent_supports(mesh.boundary[mesh.vertex_faces[j]], box.point(i), -n)) {
                supported = true;
                break;
            }
        if (!supported) {
            ambiguous |= *max_e < -tol;
            continue;
        }
        if (!box.insert(out, Kind::Vertex, subfeature, {i, i, i}, {1, 0, 0}, box.world(q), n))
            return Status::NumericalFailure;
    }

    // B. Box corner against true exterior faces. Interior queries never
    // mistake an internal tetrahedron face for the exit from the soft solid.
    for (std::size_t k = 0; k < corners.size(); ++k) {
        const Vec3 p = corners[k];
        const bool inside = box.contains(p);
        std::size_t count = 0;
        double best = -std::numeric_limits<double>::infinity();
        Vec3 best_normal{};
        for (const auto& face : mesh.boundary) {
            const auto t = box.triangle(face);
            const auto& solid = box.solids[face.tet];
            const Vec3 inward = -solid.normals[face.local];
            const double plane = dot(t[0] - p, inward);
            if (inside && plane <= tol) {
                if (const auto exit = box.projected_exit(face, k, p, minimum(h) + tol)) {
                    exits[count++] = *exit;
                    if (exit->distance > best) {
                        best = exit->distance;
                        best_normal = exit->normal;
                    }
                }
                continue;
            }

            const Vec3 projected = p + plane * inward;
            auto w = plane_weights(t, projected, solid.scale);
            Vec3 n = inward;
            if (std::all_of(w.begin(), w.end(), [](double a) { return a >= -weight_tolerance; })) {
                if (plane < -tol || plane > band || !box.parent_supports(face, projected, -n) ||
                    !box.corner_faces_plane(k, n))
                    continue;
                for (auto& a : w)
                    a = std::max(0., a);
            } else {
                w = closest_triangle(t, p, solid.scale);
                const Vec3 q = anchor(t, w), delta = q - p;
                const double distance = length(delta);
                if (!std::isfinite(distance)) return Status::NumericalFailure;
                if (distance <= tol) {
                    grazing = true;
                    continue;
                }
                if (distance > band) continue;
                n = delta / distance;
                if (!box.parent_supports(face, q, -n) || !box.corner_supports(k, n)) continue;
            }
            if (!box.insert(out, Kind::Corner, k, face.ids, w, p, n)) return Status::NumericalFailure;
        }
        if (!inside) continue;
        if (count == 0) {
            const double depth = box.boundary_distance(p);
            if (!std::isfinite(depth)) return Status::NumericalFailure;
            if (depth > tol) return Status::IndeterminateGeometry;
            grazing = true;
            continue;
        }
        for (const auto& e : exits.first(count)) {
            if (best - e.distance > tol) continue;
            if (best < -tol && length(e.normal - best_normal) > weight_tolerance)
                return Status::IndeterminateGeometry;
            if (!box.insert(out, Kind::Corner, k, e.ids, e.weights, p, e.normal)) return Status::NumericalFailure;
        }
    }

    // C. Skew interior witnesses on supported exterior edge pairs.
    const auto hh = coordinates(h);
    for (const auto& e : mesh.edges) {
        const auto& f0 = mesh.boundary[e.face0];
        const auto& f1 = mesh.boundary[e.face1];
        if (length(cross(box.solids[f0.tet].normals[f0.local], box.solids[f1.tet].normals[f1.local])) <=
            weight_tolerance)
            continue;
        const Vec3 from = box.point(e.a), edge = box.point(e.b) - from, u = edge / box.scale;
        const auto a_loc = coordinates(box.local(from));
        const auto b_loc = coordinates(box.local(box.point(e.b)));
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto bit = std::size_t{1} << axis;
            const auto a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
            const Vec3 v = box.world((2 * (hh[axis] / box.scale)) * axes[axis]);
            const Vec3 uv = cross(u, v);
            const double area = length(uv);
            if (!(area > roundoff * length(u) * length(v))) continue;
            const Vec3 axis_normal = uv / area;
            for (std::size_t id = 0; id < corners.size(); ++id) {
                if (id & bit) continue;
                const Vec3 b = corners[id], offset = (b - from) / box.scale;
                const double s = dot(cross(offset, v), axis_normal) / area;
                const double t = dot(cross(offset, u), axis_normal) / area;
                if (!(s > weight_tolerance && s < 1 - weight_tolerance && t > weight_tolerance &&
                      t < 1 - weight_tolerance))
                    continue;
                const Vec3 l1 = id & (std::size_t{1} << a1) ? axes[a1] : -axes[a1];
                const Vec3 l2 = id & (std::size_t{1} << a2) ? axes[a2] : -axes[a2];
                const Vec3 c1 = box.world(l1), c2 = box.world(l2);
                const double signed1 = dot(axis_normal, c1), signed2 = dot(axis_normal, c2);
                const double d1 = std::abs(signed1), d2 = std::abs(signed2), dominant = std::max(d1, d2);
                if (!(dominant > roundoff)) continue;
                const double sign = (d1 >= d2 ? signed1 : signed2) > 0 ? 1. : -1.;
                const Vec3 n = sign * axis_normal;
                const bool tie1 = dominant - d1 <= weight_tolerance, tie2 = dominant - d2 <= weight_tolerance;
                if ((tie1 && sign * signed1 <= roundoff) || (tie2 && sign * signed2 <= roundoff)) continue;
                const Vec3 q = from + s * edge, p = b + t * (corners[id | bit] - b);
                if (!box.parent_supports(f0, q, -n) || !box.parent_supports(f1, q, -n)) continue;
                const double gap = dot(q - p, n);
                if (gap > band) continue;
                if (gap <= 0) {
                    const Vec3 local = box.local(q);
                    bool inside_quadrant =
                        maximum(absolute(local) - h) <= tol && dot(local, l1) >= -tol && dot(local, l2) >= -tol;
                    // A ridge can cross both perimeter rails of one dominant
                    // face. Require actual secondary-wall intersection before
                    // admitting a rail outside the witness's own quadrant.
                    if (!inside_quadrant && tie1 != tie2) {
                        const auto dom_axis = tie1 ? a1 : a2, sec_axis = tie1 ? a2 : a1;
                        const Vec3 l_dom = tie1 ? l1 : l2;
                        const double wall = id & (std::size_t{1} << sec_axis) ? hh[sec_axis] : -hh[sec_axis];
                        const double denom = b_loc[sec_axis] - a_loc[sec_axis];
                        if (std::abs(denom) > roundoff * length(edge)) {
                            const double sp = (wall - a_loc[sec_axis]) / denom;
                            if (sp >= -weight_tolerance && sp <= 1 + weight_tolerance) {
                                const Vec3 qp = box.local(from + sp * edge);
                                const double side = dot(qp, l_dom), depth = hh[dom_axis] - side;
                                inside_quadrant = std::abs(coordinates(qp)[axis]) <= hh[axis] + tol && side >= -tol &&
                                                  depth >= -tol && depth <= minimum(h) + tol;
                            }
                        }
                    }
                    if (!inside_quadrant) continue;
                }
                if (!box.insert(out, Kind::Edge, axis * 8 + id, {e.a, e.b, e.a}, {1 - s, s, 0}, p, n))
                    return Status::NumericalFailure;
            }
        }
    }
    const bool penetrating =
        std::any_of(out.rows().begin(), out.rows().end(), [](const Row& r) { return r.gap <= 0; });
    // Any unrepresented overlap, touch, or grazing tie without a penetrating contact row is indeterminate.
    if ((ambiguous || overlap || touch || grazing) && !penetrating) return Status::IndeterminateGeometry;
    out.contact = penetrating;
    return Status::Stepped;
}

inline Status certify_box_published(BoxQuery box, double gap_tolerance) {
    // The last shape assembled must leave valid tet scales, determinants and face normals
    // for these rounded positions. This audit is independent of contact features and multipliers.
    box.scale = magnitude(box.half);
    for (const auto& s : box.solids)
        box.scale = std::max(box.scale, s.scale);
    box.tolerance = weight_tolerance * box.scale;
    const double roundoff_length = roundoff * box.scale, allowed = gap_tolerance + roundoff_length;
    for (const auto& f : box.mesh.boundary) {
        const auto gap = box.triangle_gap(f);
        if (!gap) return Status::NumericalFailure;
        if (-gap->normalized * gap->scale > allowed) return Status::IndeterminateGeometry;
    }
    for (std::size_t k = 0; k < 8; ++k) {
        const Vec3 p = box.world(corner(box.half, k));
        if (!box.contains(p)) continue;
        const double depth = box.boundary_distance(p);
        if (!std::isfinite(depth)) return Status::NumericalFailure;
        if (depth > allowed) return Status::IndeterminateGeometry;
        if (depth > roundoff_length &&
            std::none_of(box.mesh.boundary.begin(), box.mesh.boundary.end(),
                         [&](const Face& f) { return box.projected_exit(f, k, p, allowed).has_value(); }))
            return Status::IndeterminateGeometry;
    }
    for (auto i : box.mesh.boundary_vertices)
        if (minimum(box.half - absolute(box.local(box.point(i)))) > allowed) return Status::IndeterminateGeometry;
    return Status::Stepped;
}

} // namespace physics::coupling::detail
