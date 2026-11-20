#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string_view>

namespace {
using namespace physics::math;
using namespace physics::geometry;
using namespace physics::dynamics;

constexpr std::array<Vec3, 3> basis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
constexpr double infinity = std::numeric_limits<double>::infinity();
int checks = 0;

void check(bool ok, std::string_view message) {
    ++checks;
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

constexpr double component(const Vec3& v, std::size_t index) {
    return index == 0 ? v.x : index == 1 ? v.y : v.z;
}

constexpr double& component(Vec3& v, std::size_t index) {
    return index == 0 ? v.x : index == 1 ? v.y : v.z;
}

double magnitude(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

enum class Feature { Separated, FaceA, FaceB, Edge, Indeterminate };

struct Axis {
    Feature feature = Feature::Indeterminate;
    Vec3 normal{};
    double gap = -infinity;
    std::size_t face = 0;
};

std::array<Vec3, 3> axes_in(const Transform& pose) {
    return {rotate(pose.rotation, basis[0]), rotate(pose.rotation, basis[1]), rotate(pose.rotation, basis[2])};
}

double radius(Vec3 half, const std::array<Vec3, 3>& axes, Vec3 normal) {
    return half.x * std::abs(dot(axes[0], normal)) + half.y * std::abs(dot(axes[1], normal)) +
           half.z * std::abs(dot(axes[2], normal));
}

double geometry_scale(Vec3 half_a, Vec3 half_b, const Transform& b_to_a) {
    return std::max({magnitude(half_a), magnitude(half_b), magnitude(b_to_a.translation)});
}

// Caller supplies finite unit poses. A gap within the projection roundoff
// envelope is left unresolved, including exact touching.
Axis sat(Vec3 half_a, Vec3 half_b, const Transform& b_to_a) {
    if (!finite(b_to_a.translation)) {
        return {};
    }
    const auto axes_b = axes_in(b_to_a);
    const double scale = geometry_scale(half_a, half_b, b_to_a);
    const double tolerance = roundoff * scale;
    if (tolerance == 0.0) {
        return {};
    }
    Axis best;
    double largest_gap = -infinity;
    double uncertain_edge_gap = -infinity;
    bool failed = false;
    const auto consider = [&](Vec3 normal, Feature feature, std::size_t face, bool uncertain_edge = false) {
        const double center = dot(b_to_a.translation, normal);
        const double gap = std::abs(center) - radius(half_a, basis, normal) - radius(half_b, axes_b, normal);
        if (!std::isfinite(gap)) {
            failed = true;
            return;
        }
        largest_gap = std::max(largest_gap, gap);
        if (uncertain_edge) {
            uncertain_edge_gap = std::max(uncertain_edge_gap, gap);
        } else if (best.feature == Feature::Indeterminate || gap - best.gap > tolerance) {
            // Only ties within projection roundoff prefer earlier axes:
            // A faces, B faces, then edges. A zero center projection keeps +axis.
            best = {feature, center < 0.0 ? -normal : normal, gap, face};
        }
    };
    for (std::size_t index = 0; index < basis.size(); ++index) {
        consider(basis[index], Feature::FaceA, index);
    }
    for (std::size_t index = 0; index < axes_b.size(); ++index) {
        consider(axes_b[index], Feature::FaceB, index);
    }
    for (Vec3 axis_a : basis) {
        for (Vec3 axis_b : axes_b) {
            // Crossing with a canonical axis just permutes/signs components.
            // Scale before normalizing, even for subnormal nonzero components.
            const Vec3 raw = cross(axis_a, axis_b);
            if (magnitude(raw) == 0.0) {
                continue;
            }
            if (const auto unit = normalized(raw)) {
                // Below the rotation's component error scale, the axis still
                // tests separation but cannot decisively win feature selection.
                consider(*unit, Feature::Edge, 0, magnitude(raw) <= roundoff);
            } else {
                failed = true;
            }
        }
    }
    if (largest_gap > tolerance) {
        return {Feature::Separated};
    }
    if (failed || largest_gap >= -tolerance || uncertain_edge_gap - best.gap > tolerance) {
        return {};
    }
    return best;
}

struct Vertex {
    Vec3 ref{};
    Vec3 incident{};
};

struct Polygon {
    // A convex quad gains at most one vertex per halfspace (4 + 5 = 9).
    // Extra space and checked writes also cover numerical degeneracies.
    static constexpr std::size_t capacity = 16;
    std::array<Vertex, capacity> vertices{};
    std::size_t count = 0;

    bool append(Vertex vertex, double tolerance) {
        if (!finite(vertex.ref) || !finite(vertex.incident)) {
            return false;
        }
        if (count != 0 && magnitude(vertex.ref - vertices[count - 1].ref) <= tolerance) {
            return true;
        }
        if (count == vertices.size()) {
            return false;
        }
        vertices[count++] = vertex;
        return true;
    }
};

bool clip(Polygon& polygon, std::size_t axis, double sign, double limit, double tolerance) {
    if (polygon.count == 0) {
        return true;
    }
    Polygon output;
    Vertex previous = polygon.vertices[polygon.count - 1];
    double old_distance = sign * component(previous.ref, axis) - limit;
    for (std::size_t index = 0; index < polygon.count; ++index) {
        const Vertex current = polygon.vertices[index];
        const double distance = sign * component(current.ref, axis) - limit;
        if (!std::isfinite(old_distance) || !std::isfinite(distance)) {
            return false;
        }
        if ((old_distance < 0 && distance > 0) || (old_distance > 0 && distance < 0)) {
            const double scale = std::max(std::abs(old_distance), std::abs(distance));
            const double from = std::abs(old_distance) / scale, to = std::abs(distance) / scale;
            const double total = from + to;
            const double weight_previous = to / total, weight_current = from / total;
            Vertex clipped{weight_previous * previous.ref + weight_current * current.ref,
                           weight_previous * previous.incident + weight_current * current.incident};
            // On a strictly straddling edge, the clipped coordinate on the
            // active plane is exact by definition, avoiding global-scale error
            // on thin reference dimensions without clamping outside points.
            component(clipped.ref, axis) = sign * limit;
            if (!output.append(clipped, tolerance)) {
                return false;
            }
        }
        if (distance <= 0 && !output.append(current, tolerance)) {
            return false;
        }
        previous = current;
        old_distance = distance;
    }
    if (output.count > 1 &&
        magnitude(output.vertices[0].ref - output.vertices[output.count - 1].ref) <= tolerance) {
        --output.count;
    }
    polygon = output;
    return true;
}

bool on_face(Vec3 point, Vec3 half, std::size_t axis, double face) {
    if (!finite(point) || std::abs(component(point, axis) - face) > roundoff * std::abs(face)) {
        return false;
    }
    for (std::size_t index = 0; index < basis.size(); ++index) {
        const double extent = component(half, index);
        if (std::abs(component(point, index)) - extent > roundoff * extent) {
            return false;
        }
    }
    return true;
}

struct Result {
    Axis axis;
    std::array<ContactPoint, Polygon::capacity> points{};
    std::size_t count = 0;
};

Result contacts(const Box& a, const Box& b, const Transform& b_to_a) {
    const Vec3 half_a = a.half_extents(), half_b = b.half_extents();
    Result result{sat(half_a, half_b, b_to_a)};
    if (result.axis.feature != Feature::FaceA && result.axis.feature != Feature::FaceB) {
        return result;
    }
    const bool reference_a = result.axis.feature == Feature::FaceA;
    const Transform incident_to_ref = reference_a ? b_to_a : inverse(b_to_a);
    if (!finite(incident_to_ref.translation)) {
        return {};
    }
    const Vec3 ref_half = reference_a ? half_a : half_b;
    const Vec3 incident_half = reference_a ? half_b : half_a;
    const std::size_t face = result.axis.face;
    const Vec3 ref_direction = reference_a ? result.axis.normal :
                                           transform_direction(incident_to_ref, -result.axis.normal);
    const double ref_sign = component(ref_direction, face) < 0 ? -1.0 : 1.0;
    const Vec3 ref_normal = ref_sign * basis[face];
    const double ref_extent = component(ref_half, face);
    const auto incident_axes = axes_in(incident_to_ref);
    std::size_t incident_face = 0;
    for (std::size_t index = 1; index < basis.size(); ++index) {
        if (std::abs(dot(ref_normal, incident_axes[index])) >
            std::abs(dot(ref_normal, incident_axes[incident_face]))) {
            incident_face = index;
        }
    }
    const double incident_plane = dot(ref_normal, incident_axes[incident_face]) > 0 ?
                                 -component(incident_half, incident_face) : component(incident_half, incident_face);
    const Vec3 center = incident_plane * basis[incident_face];
    const auto tangent = (incident_face + 1) % basis.size();
    const auto bitangent = (incident_face + 2) % basis.size();
    const Vec3 side_u = component(incident_half, tangent) * basis[tangent];
    const Vec3 side_v = component(incident_half, bitangent) * basis[bitangent];
    const double tolerance = roundoff * geometry_scale(half_a, half_b, b_to_a);
    Polygon polygon;
    for (Vec3 local : {center - side_u - side_v, center + side_u - side_v,
                       center + side_u + side_v, center - side_u + side_v}) {
        if (!polygon.append({transform_point(incident_to_ref, local), local}, tolerance)) {
            return {};
        }
    }
    for (std::size_t index = 0; index < basis.size(); ++index) {
        if (index != face && (!clip(polygon, index, 1, component(ref_half, index), tolerance) ||
                              !clip(polygon, index, -1, component(ref_half, index), tolerance))) {
            return {};
        }
    }
    // Clip at the depth plane as well, preserving the zero-depth intersections.
    if (!clip(polygon, face, ref_sign, ref_extent, tolerance) || polygon.count == 0) {
        return {};
    }
    for (std::size_t index = 0; index < polygon.count; ++index) {
        const Vertex& vertex = polygon.vertices[index];
        const double gap = ref_sign * component(vertex.ref, face) - ref_extent;
        Vec3 ref = vertex.ref;
        // Orthogonal projection onto the reference face plane sets the normal
        // component directly instead of subtracting gap * ref_normal, avoiding
        // cancellation on thin reference faces.
        component(ref, face) = ref_sign * ref_extent;
        const Vec3 local_incident = vertex.incident;
        if (!std::isfinite(gap) || gap > tolerance ||
            !on_face(ref, ref_half, face, ref_sign * ref_extent) ||
            !on_face(local_incident, incident_half, incident_face, incident_plane)) {
            return {};
        }
        const ContactPoint contact = reference_a ? ContactPoint{ref, local_incident, gap} :
                                                  ContactPoint{local_incident, ref, gap};
        const Vec3 residual = transform_point(b_to_a, contact.local_point_b) - contact.local_point_a -
                              gap * result.axis.normal;
        if (!finite(residual) || magnitude(residual) > tolerance) {
            return {};
        }
        result.points[result.count++] = contact;
    }
    return result;
}

struct Projection {
    double faces_a = -infinity, faces_b = -infinity, edges = -infinity;
};

Projection vertex_oracle(Vec3 half_a, Vec3 half_b, const Transform& pose) {
    std::array<Vec3, 8> corners_a{}, corners_b{};
    for (std::size_t bits = 0; bits < corners_a.size(); ++bits) {
        const Vec3 sign{bits & 1 ? 1.0 : -1.0, bits & 2 ? 1.0 : -1.0, bits & 4 ? 1.0 : -1.0};
        corners_a[bits] = {sign.x * half_a.x, sign.y * half_a.y, sign.z * half_a.z};
        corners_b[bits] = transform_point(pose, {sign.x * half_b.x, sign.y * half_b.y, sign.z * half_b.z});
    }
    const auto project = [&](Vec3 raw) {
        const auto normal = normalized(raw);
        if (!normal) {
            return -infinity;
        }
        double min_a = infinity, max_a = -infinity, min_b = infinity, max_b = -infinity;
        for (std::size_t index = 0; index < corners_a.size(); ++index) {
            const double value_a = dot(corners_a[index], *normal), value_b = dot(corners_b[index], *normal);
            min_a = std::min(min_a, value_a);
            max_a = std::max(max_a, value_a);
            min_b = std::min(min_b, value_b);
            max_b = std::max(max_b, value_b);
        }
        return std::max(min_b - max_a, min_a - max_b);
    };
    Projection result;
    // Use rotation-matrix basis and corner extrema rather than radius formulas.
    const Mat3 rotation = to_mat3(pose.rotation);
    for (Vec3 axis : basis) {
        const Vec3 world_axis = rotation * axis;
        result.faces_a = std::max(result.faces_a, project(axis));
        result.faces_b = std::max(result.faces_b, project(world_axis));
        for (Vec3 other : basis) {
            result.edges = std::max(result.edges, project(cross(other, world_axis)));
        }
    }
    return result;
}

bool near(double a, double b, double scale = 1.0) {
    // The tests include extra world-pose compositions and independent projections.
    return std::abs(a - b) <= 8 * roundoff * scale;
}
bool near(Vec3 a, Vec3 b, double scale = 1.0) {
    return near(magnitude(a - b), 0.0, scale);
}

Quat rotation(Vec3 axis, double angle) {
    const auto value = from_axis_angle(axis, angle);
    check(value.has_value(), "Unit rotation fixture");
    return *value;
}

void verify_geometry(const Box& a, const Box& b, const Transform& pose, const Result& result) {
    const double scale = geometry_scale(a.half_extents(), b.half_extents(), pose);
    check(result.count > 0 && result.count <= result.points.size(), "Clipped result has valid bounds");
    check(near(length(result.axis.normal), 1.0), "Unit A-local normal");
    const auto surface = [](Vec3 point, Vec3 half) {
        return near(magnitude({point.x / half.x, point.y / half.y, point.z / half.z}), 1.0);
    };
    for (std::size_t index = 0; index < result.count; ++index) {
        const auto& point = result.points[index];
        check(surface(point.local_point_a, a.half_extents()) &&
              surface(point.local_point_b, b.half_extents()), "Both anchors belong to original box surfaces");
        const Vec3 difference = transform_point(pose, point.local_point_b) - point.local_point_a;
        check(point.separation <= roundoff * scale &&
              near(dot(difference, result.axis.normal), point.separation, scale) &&
              near(cross(difference, result.axis.normal), {}, scale), "Signed and tangential anchor matching");
        for (std::size_t previous = 0; previous < index; ++previous) {
            check(magnitude(point.local_point_a - result.points[previous].local_point_a) > roundoff * scale,
                  "Distinct clipped candidates");
        }
    }
}

void verify_sat(const Box& a, const Box& b, const Transform& pose,
                const Result& result, Feature expected) {
    const auto projection = vertex_oracle(a.half_extents(), b.half_extents(), pose);
    const double gap = std::max({projection.faces_a, projection.faces_b, projection.edges});
    const double scale = geometry_scale(a.half_extents(), b.half_extents(), pose);
    check(result.axis.feature == expected, "Expected SAT classification or feature");
    if (expected == Feature::Separated) {
        check(gap > 0, "Independent corners certify separation");
    } else if (expected != Feature::Indeterminate) {
        check(gap < 0 && near(result.axis.gap, gap, scale), "Normalized depth matches corner projection");
    }
    if (expected == Feature::FaceA || expected == Feature::FaceB) {
        verify_geometry(a, b, pose, result);
    } else {
        check(result.count == 0, "No fabricated contacts for other statuses");
    }
}

void clipping_boundaries() {
    Polygon polygon;
    constexpr double tolerance = roundoff;
    for (Vec3 point : {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{1, 1, 0}, Vec3{0, 1, 0}}) {
        check(polygon.append({point, point}, tolerance), "Boundary fixture append");
    }
    check(clip(polygon, 0, 1, 1, tolerance) && polygon.count == 4, "Plane coincident with edge keeps quad");
    check(clip(polygon, 0, 1, 0, tolerance) && polygon.count == 2, "On-plane vertices retained once");
    check(clip(polygon, 0, 1, -1, tolerance) && polygon.count == 0, "Empty halfspace intersection");

    Polygon short_edge;
    for (Vec3 point : {Vec3{0, 0, 0}, Vec3{roundoff / 2, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}}) {
        check(short_edge.append({point, point}, tolerance), "Near-coincident fixture append");
    }
    check(short_edge.count == 3 && clip(short_edge, 0, 1, 1e-10, tolerance) &&
          short_edge.count == 4, "Deduplicate roundoff but preserve a very short resolved edge");

    Polygon thin_dual;
    constexpr double thin = 1e-10;
    for (Vec3 ref_corner : {Vec3{-1, 1, -1}, Vec3{1, 1, -1}, Vec3{1, 1, 1}, Vec3{-1, 1, 1}}) {
        check(thin_dual.append({ref_corner, {ref_corner.x, -thin, ref_corner.z}}, tolerance),
              "Dual-coordinate thin fixture append");
    }
    check(clip(thin_dual, 2, 1, thin, tolerance) && clip(thin_dual, 2, -1, thin, tolerance) &&
          thin_dual.count == 4, "Dual-coordinate clipping preserves thin tangential strip");
    for (std::size_t index = 0; index < thin_dual.count; ++index) {
        const Vertex& v = thin_dual.vertices[index];
        check(std::abs(std::abs(v.ref.z) - thin) <= roundoff * thin &&
              std::abs(v.incident.y + thin) <= roundoff * thin,
              "Clipped ref plane and incident thin coordinate stay within per-axis roundoff");
    }

    Polygon octagon;
    for (std::size_t index = 0; index < 8; ++index) {
        const double angle = static_cast<double>(index) * std::acos(-1.0) / 4.0;
        const double x = std::cos(angle);
        const Vec3 point{x, std::sin(angle), x};
        check(octagon.append({point, point}, tolerance), "Tilted octagon fixture");
    }
    check(clip(octagon, 2, 1, 0.9, tolerance) && octagon.count == 9,
          "Depth clipping can replace one vertex with two intersections");
    for (std::size_t index = 0; index < octagon.count; ++index) {
        const auto point = octagon.vertices[index].ref;
        check(near(point.z, point.x) && point.z <= 0.9 + tolerance, "Clip preserves original polygon plane");
    }

    Polygon full;
    for (std::size_t index = 0; index < full.vertices.size(); ++index) {
        const double angle = static_cast<double>(index) * std::acos(-1.0) / 8.0;
        const Vec3 point{std::cos(angle), std::sin(angle), 0};
        check(full.append({point, point}, tolerance), "Fill scratch capacity");
    }
    check(!full.append({{2, 2, 0}, {2, 2, 0}}, tolerance) &&
          !clip(full, 0, 1, 0.99, tolerance), "Both append and clipping refuse capacity overflow");
}

void geometry_examples() {
    const Box unit{{0.5, 0.5, 0.5}};
    const Box thin_a{{1, 0.25, 0.35}}, thin_b{{0.9, 0.3, 0.23}};
    const Transform edge_sep{{0.5, 0.6, -1}, rotation({0.1, 1, -0.5}, 0.9)};
    const auto edge_projection = vertex_oracle(thin_a.half_extents(), thin_b.half_extents(), edge_sep);
    check(edge_projection.faces_a < 0 && edge_projection.faces_b < 0 && edge_projection.edges > 0,
          "Edge-only separation: no face axis separates");
    verify_sat(thin_a, thin_b, edge_sep, contacts(thin_a, thin_b, edge_sep), Feature::Separated);
    check(gjk_distance(thin_a, thin_b, edge_sep).status == GJKStatus::Separated, "GJK confirms clear separation");
    const Vec3 separating_axis = *normalized(cross(basis[0], transform_direction(edge_sep, basis[0])));
    const double center_projection = std::abs(dot(edge_sep.translation, separating_axis));
    const Transform edge_boundary{(1.0 - edge_projection.edges / center_projection) * edge_sep.translation,
                                  edge_sep.rotation};
    const auto boundary_projection = vertex_oracle(thin_a.half_extents(), thin_b.half_extents(), edge_boundary);
    check(boundary_projection.faces_a < 0 && boundary_projection.faces_b < 0 && near(boundary_projection.edges, 0),
          "Only the edge projection is at the classification boundary");
    verify_sat(thin_a, thin_b, edge_boundary, contacts(thin_a, thin_b, edge_boundary), Feature::Indeterminate);
    const Transform edge_hit{{-0.4, 0.8, -0.3}, rotation({0, 0.3, -0.8}, 0.9)};
    verify_sat(thin_a, thin_b, edge_hit, contacts(thin_a, thin_b, edge_hit), Feature::Edge);
    const Transform a_sep{{2, 0, 0}, {}};
    check(vertex_oracle(unit.half_extents(), unit.half_extents(), a_sep).faces_a > 0, "A face separates");
    verify_sat(unit, unit, a_sep, contacts(unit, unit, a_sep), Feature::Separated);
    const Transform b_sep{{0.8, 0.8, -0.6}, rotation({0.9, 0.3, -0.9}, 0.9)};
    const auto face_projection = vertex_oracle(thin_a.half_extents(), thin_b.half_extents(), b_sep);
    check(face_projection.faces_b > 0 && face_projection.faces_a < 0, "B faces separate where A faces do not");
    verify_sat(thin_a, thin_b, b_sep, contacts(thin_a, thin_b, b_sep), Feature::Separated);

    const Transform partial{{0.2, 0.9, -0.3}, {}};
    const Result partial_result = contacts(unit, unit, partial);
    verify_sat(unit, unit, partial, partial_result, Feature::FaceA);
    check(partial_result.count == 4, "Partial overlap retains four corners");
    const Transform octagon{{0, 0.9, 0}, rotation(basis[1], std::acos(-1.0) / 4)};
    const Result octagon_result = contacts(unit, unit, octagon);
    verify_sat(unit, unit, octagon, octagon_result, Feature::FaceA);
    check(octagon_result.count == 8, "Rotated face intersection retains all eight vertices");
    const auto epa = epa_penetration(unit, unit, octagon);
    check(epa.status == PenetrationStatus::Penetrating && epa.geometry &&
          epa.geometry->minimum_depth_lower_bound <= 0.1 && epa.geometry->minimum_depth_upper_bound >= 0.1,
          "EPA bounds corroborate analytical SAT depth");

    const Transform tilted{{0.1, 0.98, 0}, rotation(basis[2], 0.2)};
    const Result tilted_result = contacts(unit, unit, tilted);
    verify_sat(unit, unit, tilted, tilted_result, Feature::FaceA);
    std::size_t depth_boundary = 0;
    for (std::size_t index = 0; index < tilted_result.count; ++index) {
        depth_boundary += near(tilted_result.points[index].separation, 0.0);
    }
    check(tilted_result.count == 4 && depth_boundary == 2, "Depth clipping retains two contact-boundary intersections");
    const Transform shallow_tilt{{0.1, 1, 0}, rotation(basis[2], 1e-9)};
    const auto shallow_result = contacts(unit, unit, shallow_tilt);
    verify_sat(unit, unit, shallow_tilt, shallow_result, Feature::FaceA);
    check(shallow_result.count == 4, "Shallow incident plane still yields a clipped rectangle");

    const Transform face_b{{0.4, -0.1, -1}, rotation({-0.6, -0.7, -0.6}, 0.9)};
    verify_sat(thin_a, thin_b, face_b, contacts(thin_a, thin_b, face_b), Feature::FaceB);
    const auto face_b_reversed = inverse(face_b);
    verify_sat(thin_b, thin_a, face_b_reversed, contacts(thin_b, thin_a, face_b_reversed), Feature::FaceA);

    const auto tied = contacts(unit, unit, {});
    verify_sat(unit, unit, {}, tied, Feature::FaceA);
    check(near(tied.axis.normal, basis[0]) && near(tied.axis.gap, -1), "Concentric tie keeps the first positive axis");

    const Box outer{{2, 3, 4}}, inner{{0.5, 0.5, 0.5}};
    for (double offset : {0.0, 0.25}) {
        const Transform contained{{offset, 0, 0}, {}};
        for (bool swap : {false, true}) {
            const Box& a = swap ? inner : outer;
            const Box& b = swap ? outer : inner;
            const Transform pose = swap ? inverse(contained) : contained;
            const auto result = contacts(a, b, pose);
            verify_sat(a, b, pose, result, Feature::FaceA);
            check(near(result.axis.gap, -(2.5 - offset)) && result.count == 4, "Containment uses exit distance");
            check(near(result.axis.normal, swap && offset != 0 ? -basis[0] : basis[0]), "Deterministic exit sign");
            for (std::size_t index = 0; index < result.count; ++index) {
                check(near(result.points[index].separation, result.axis.gap), "Contained anchors span full exit distance");
            }
        }
    }

    for (double angle : {0.0, 1e-6, 1e-10, 1e-16, 1e-200, 1e-310}) {
        for (double scale : {1e-120, 1.0, 1e120}) {
            const Box scaled{{0.5 * scale, 0.5 * scale, 0.5 * scale}};
            const Transform pose{{0, 0.9 * scale, 0}, rotation(basis[1], angle)};
            verify_sat(scaled, scaled, pose, contacts(scaled, scaled, pose), Feature::FaceA);
        }
    }
    for (double height : {1.0 - 1e-10, 1.0, std::nextafter(1.0, 2.0), 1.0 + 1e-10}) {
        const Transform pose{{0, height, 0}, {}};
        const Feature expected = height < 1.0 ? Feature::FaceA :
                                 height > 1.0 + roundoff ? Feature::Separated : Feature::Indeterminate;
        verify_sat(unit, unit, pose, contacts(unit, unit, pose), expected);
    }
    const double huge = std::numeric_limits<double>::max();
    const Box giant{{huge, huge, huge}};
    check(contacts(giant, giant, {{}, rotation({1, 2, 3}, 0.7)}).axis.feature == Feature::Indeterminate,
          "Overflowing projection is indeterminate");
    check(contacts(unit, unit, {{infinity, 0, 0}, {}}).axis.feature == Feature::Indeterminate,
          "Nonfinite center is indeterminate");
}

void compare_world_contacts(const Result& original, const Result& moved,
                            const Transform& world_a, const Transform& world_b, double scale, bool swapped) {
    check(original.count == moved.count, "Equivalent configuration preserves candidate count");
    const Vec3 mapped_normal = transform_direction(swapped ? world_b : world_a, moved.axis.normal);
    check(near(mapped_normal, (swapped ? -1.0 : 1.0) *
              transform_direction(world_a, original.axis.normal)), "World normal transforms or reverses");
    for (std::size_t index = 0; index < original.count; ++index) {
        const auto& first = original.points[index];
        const Vec3 expected_a = transform_point(world_a, first.local_point_a);
        const Vec3 expected_b = transform_point(world_b, first.local_point_b);
        bool found = false;
        for (std::size_t other = 0; other < moved.count; ++other) {
            const auto& second = moved.points[other];
            found |= near(expected_a, transform_point(world_a, swapped ? second.local_point_b : second.local_point_a), scale) &&
                     near(expected_b, transform_point(world_b, swapped ? second.local_point_a : second.local_point_b), scale) &&
                     near(first.separation, second.separation, scale);
        }
        check(found, "Unordered world anchors and signed separation agree");
    }
}

void randomized_geometry() {
    std::mt19937 random{0x43b};
    std::uniform_real_distribution<double> sample{-1, 1};
    for (int index = 0; index < 48; ++index) {
        const double scale = std::array{1e-80, 1.0, 1e80}[index % 3];
        const auto draw_half = [&] {
            return scale * Vec3{0.6 + 0.1 * sample(random), 0.5 + 0.1 * sample(random), 0.6 + 0.1 * sample(random)};
        };
        const Box a{draw_half()}, b{draw_half()};
        const double height = a.half_extents().y + b.half_extents().y;
        Transform pose{scale * Vec3{0.2 * sample(random), 0, 0.2 * sample(random)},
                       rotation(basis[1], 0.6 * sample(random))};
        const bool separated = index % 4 == 0;
        pose.translation.y = height + (separated ? 0.2 : -0.15) * scale;
        const auto original = contacts(a, b, pose);
        const Feature expected = separated ? Feature::Separated : Feature::FaceA;
        verify_sat(a, b, pose, original, expected);
        const Transform world_a{scale * Vec3{2 * sample(random), 2 * sample(random), 2 * sample(random)},
                                rotation({1, 2, 3}, sample(random))};
        const Transform world_b = world_a * pose;
        const Transform forward = relative_transform(world_a, world_b), reverse = relative_transform(world_b, world_a);
        const auto moved = contacts(a, b, forward), swapped = contacts(b, a, reverse);
        verify_sat(a, b, forward, moved, expected);
        verify_sat(b, a, reverse, swapped, expected);
        if (!separated) {
            compare_world_contacts(original, moved, world_a, world_b, scale, false);
            compare_world_contacts(original, swapped, world_a, world_b, scale, true);
        }

        // Perturb a strict edge winner: the corner oracle independently checks
        // that no face is within the feature tie allowance.
        const Box thin_a{scale * Vec3{1, 0.25, 0.35}}, thin_b{scale * Vec3{0.9, 0.3, 0.23}};
        const Transform edge{scale * Vec3{-0.4 + 0.02 * sample(random), 0.8, -0.3},
                             rotation({0, 0.3, -0.8}, 0.9 + 0.02 * sample(random))};
        const Transform edge_world = world_a * edge;
        const auto edge_pose = relative_transform(world_a, edge_world);
        const auto oracle = vertex_oracle(thin_a.half_extents(), thin_b.half_extents(), edge_pose);
        check(oracle.edges < 0 && oracle.edges > std::max(oracle.faces_a, oracle.faces_b) + 0.05 * scale,
              "Oracle certifies a strict edge minimum");
        verify_sat(thin_a, thin_b, edge_pose, contacts(thin_a, thin_b, edge_pose), Feature::Edge);
        const auto reversed = relative_transform(edge_world, world_a);
        verify_sat(thin_b, thin_a, reversed, contacts(thin_b, thin_a, reversed), Feature::Edge);
    }
}

void thin_box_examples() {
    const Quat yaw = rotation(basis[1], 0.7);
    const Transform world_a{{15.0, -23.0, 41.0}, rotation({1, -2, 3}, 0.85)};

    const auto check_thin_pair = [&](const Box& a, const Box& b, const Transform& pose,
                                     Feature expected, Feature swapped_expected,
                                     std::size_t expected_count) {
        const double pose_scale = geometry_scale(a.half_extents(), b.half_extents(), pose);
        const Result original = contacts(a, b, pose);
        verify_sat(a, b, pose, original, expected);
        if (expected_count != 0) {
            check(original.count == expected_count, "Expected thin-box clipped contact count");
        }
        const Transform world_b = world_a * pose;
        const Transform forward = relative_transform(world_a, world_b);
        const Transform reverse = relative_transform(world_b, world_a);
        const Result moved = contacts(a, b, forward);
        const Result swapped = contacts(b, a, reverse);
        verify_sat(a, b, forward, moved, expected);
        verify_sat(b, a, reverse, swapped, swapped_expected);
        if (expected == Feature::FaceA || expected == Feature::FaceB) {
            const double world_scale = std::max({pose_scale, magnitude(world_a.translation),
                                                 magnitude(world_b.translation)});
            compare_world_contacts(original, moved, world_a, world_b, world_scale, false);
            compare_world_contacts(original, swapped, world_a, world_b, world_scale, true);
        }
    };

    for (double thin : {1e-4, 1e-6, 1e-10}) {
        // 1. Thin incident box along contact normal (previously failed round-trip ref_to_incident).
        check_thin_pair(Box{{1.0, 1.0, 1.0}}, Box{{1.0, thin, 1.0}},
                        {{0.1, 1.0 + 0.5 * thin, -0.2}, yaw}, Feature::FaceA, Feature::FaceA, 8);
        // 2. Thin reference box along contact normal with deep overlap (previously cancelled ref_normal).
        check_thin_pair(Box{{1.0, thin, 1.0}}, Box{{1.0, 1.0, 1.0}},
                        {{0.1, 0.5, -0.2}, yaw}, Feature::FaceA, Feature::FaceA, 8);
        // 3. Thin reference box along tangential axis clipped by rotated thick incident box.
        check_thin_pair(Box{{1.0, 1.0, thin}}, Box{{1.0, 1.0, 1.0}},
                        {{0.1, 1.9, 0.0}, yaw}, Feature::FaceA, Feature::FaceA, 4);
        // 4. Thin incident box along tangential axis resting on thick reference box.
        check_thin_pair(Box{{1.0, 1.0, 1.0}}, Box{{1.0, 1.0, thin}},
                        {{0.1, 1.9, 0.0}, yaw}, Feature::FaceA, Feature::FaceA, 4);
        // 5. Crossed thin blades: simultaneously thin reference tangential and thin incident tangential.
        check_thin_pair(Box{{1.0, 0.5, thin}}, Box{{thin, 0.5, 1.0}},
                        {{0.0, 0.9, 0.0}, yaw}, Feature::FaceA, Feature::FaceA, 4);
        // 6. Both thin plates overlapping along their thin normal.
        check_thin_pair(Box{{1.0, thin, 1.0}}, Box{{1.0, thin, 1.0}},
                        {{0.1, thin, -0.2}, yaw}, Feature::FaceA, Feature::FaceA, 8);
        // 7. Strict FaceB winner (thin B as reference, thick A as incident) and swapped FaceA.
        const Transform tilted{{0.0, 1.0 + 0.5 * thin, 0.0}, rotation({1, 0, 1}, 0.05) * yaw};
        const Box thick{{0.3, 1.0, 0.3}}, plate{{1.0, thin, 1.0}};
        const auto oracle = vertex_oracle(thick.half_extents(), plate.half_extents(), tilted);
        check(oracle.faces_b < 0 && oracle.faces_b > oracle.faces_a + roundoff &&
              oracle.faces_b > oracle.edges + roundoff, "Oracle certifies strict thin FaceB winner");
        check_thin_pair(thick, plate, tilted, Feature::FaceB, Feature::FaceA, 0);
        // 8. Strict FaceA winner (thin A as reference, thick B tilted) and swapped FaceB.
        check_thin_pair(plate, thick, inverse(tilted), Feature::FaceA, Feature::FaceB, 0);
    }

    // Extreme physical scales with high aspect ratio.
    for (double scale : {1e-80, 1.0, 1e80}) {
        const Box slab{scale * Vec3{1.0, 1e-8, 1.0}};
        const Box blade{scale * Vec3{1.0, 1.0, 1e-8}};
        const Box cube{scale * Vec3{1.0, 1.0, 1.0}};
        const Transform slab_pose{scale * Vec3{0.1, 0.5, -0.2}, yaw};
        const Transform blade_pose{scale * Vec3{0.1, 1.9, 0.0}, yaw};
        verify_sat(slab, cube, slab_pose, contacts(slab, cube, slab_pose), Feature::FaceA);
        verify_sat(cube, slab, inverse(slab_pose), contacts(cube, slab, inverse(slab_pose)), Feature::FaceA);
        verify_sat(blade, cube, blade_pose, contacts(blade, cube, blade_pose), Feature::FaceA);
        verify_sat(cube, blade, inverse(blade_pose), contacts(cube, blade, inverse(blade_pose)), Feature::FaceA);
    }

    // Unresolvable sub-roundoff thin-box overlaps and gaps must remain Indeterminate,
    // never fabricating contact points.
    const Box unit{{1.0, 1.0, 1.0}};
    const Box sub_roundoff_plate{{1.0, 1e-15, 1.0}};
    verify_sat(unit, sub_roundoff_plate, {{0.0, 1.0 + 0.5e-15, 0.0}, yaw},
               contacts(unit, sub_roundoff_plate, {{0.0, 1.0 + 0.5e-15, 0.0}, yaw}), Feature::Indeterminate);
    const Box thin_blade{{1.0, 0.5, 1e-15}};
    // Grazing along the thin tangential axis within roundoff: must not clamp or fabricate contacts.
    verify_sat(thin_blade, unit, {{0.0, 1.4, 1.0 + 0.5e-15}, {}},
               contacts(thin_blade, unit, {{0.0, 1.4, 1.0 + 0.5e-15}, {}}), Feature::Indeterminate);
    verify_sat(thin_blade, unit, {{0.0, 1.4, 1.0 + 2e-15}, {}},
               contacts(thin_blade, unit, {{0.0, 1.4, 1.0 + 2e-15}, {}}), Feature::Indeterminate);
    verify_sat(thin_blade, unit, {{0.0, 1.4, 1.0 + 1e-10}, {}},
               contacts(thin_blade, unit, {{0.0, 1.4, 1.0 + 1e-10}, {}}), Feature::Separated);
}

void randomized_thin_geometry() {
    std::mt19937 random{0x43b71u};
    std::uniform_real_distribution<double> sample{-1.0, 1.0};
    std::uniform_real_distribution<double> log_thin{-10.0, -2.0};
    std::size_t face_cases = 0, edge_cases = 0, separated_cases = 0;

    for (std::size_t index = 0; index < 180; ++index) {
        const double scale = std::array{1e-80, 1.0, 1e80}[index % 3];
        Vec3 half_a{1.0, 1.0, 1.0}, half_b{1.0, 1.0, 1.0};
        const double thin_a = std::pow(10.0, log_thin(random));
        const double thin_b = std::pow(10.0, log_thin(random));
        // Cycle through thin normal, thin tangential, and dual-thin configurations.
        if (index % 4 == 0) {
            half_b.y = thin_b; // Thin incident normal
        } else if (index % 4 == 1) {
            half_a.y = thin_a; // Thin reference normal
        } else if (index % 4 == 2) {
            half_a.z = thin_a; // Thin reference tangential
        } else {
            half_a.y = thin_a;
            half_b.z = thin_b; // Both boxes thin on different axes
        }
        const Box a{scale * half_a}, b{scale * half_b};
        const Transform world_a{scale * Vec3{2.0 * sample(random), 2.0 * sample(random), 2.0 * sample(random)},
                                rotation({1.0 + 0.2 * sample(random), -2.0, 3.0}, sample(random))};
        Transform pose{};
        if (index % 5 == 0) {
            // General 3D orientation & translation: classify independently via vertex_oracle.
            Vec3 axis{sample(random), sample(random), sample(random)};
            if (magnitude(axis) <= 1e-3) {
                axis = {0.3, 1.0, -0.4};
            }
            pose = {scale * Vec3{0.6 * sample(random), 0.6 * sample(random), 0.6 * sample(random)},
                    rotation(axis, 2.5 * sample(random))};
        } else {
            // Structured face-overlap / separation across thin dimensions.
            const double yaw_angle = 0.9 * sample(random);
            const double sum_y = a.half_extents().y + b.half_extents().y;
            const bool separated = index % 6 == 0;
            const double min_y = std::min(a.half_extents().y, b.half_extents().y);
            const double dy = separated ? sum_y + 0.1 * scale : sum_y - 0.4 * min_y;
            const double dx = 0.15 * scale * sample(random);
            const double dz = (index % 4 == 2 ? 0.0 : 0.15 * scale * sample(random));
            pose = {{dx, dy, dz}, rotation(basis[1], yaw_angle)};
        }

        const auto oracle = vertex_oracle(a.half_extents(), b.half_extents(), pose);
        const double max_gap = std::max({oracle.faces_a, oracle.faces_b, oracle.edges});
        const double pose_scale = geometry_scale(a.half_extents(), b.half_extents(), pose);
        const double oracle_margin = 16.0 * roundoff * pose_scale;
        const Result original = contacts(a, b, pose);
        const Transform world_b = world_a * pose;
        const Transform forward = relative_transform(world_a, world_b);
        const Transform reverse = relative_transform(world_b, world_a);
        const Result moved = contacts(a, b, forward);
        const Result swapped = contacts(b, a, reverse);
        const double world_scale = std::max({pose_scale, magnitude(world_a.translation),
                                             magnitude(world_b.translation)});

        if (max_gap > oracle_margin) {
            ++separated_cases;
            verify_sat(a, b, pose, original, Feature::Separated);
            verify_sat(a, b, forward, moved, Feature::Separated);
            verify_sat(b, a, reverse, swapped, Feature::Separated);
        } else if (max_gap < -oracle_margin) {
            const bool face_a_clear = oracle.faces_a > oracle.faces_b + oracle_margin &&
                                      oracle.faces_a > oracle.edges + oracle_margin;
            const bool face_b_clear = oracle.faces_b > oracle.faces_a + oracle_margin &&
                                      oracle.faces_b > oracle.edges + oracle_margin;
            // Pure-yaw pairs have cross(X_a, Z_b) collinear with Y, so edges tie faces_a/faces_b.
            // SAT's documented priority selects FaceA for both (a, b) and (b, a).
            const bool parallel_face_tie = std::abs(oracle.faces_a - max_gap) <= roundoff * pose_scale &&
                                           std::abs(oracle.faces_b - max_gap) <= roundoff * pose_scale;
            const bool edge_clear = oracle.edges > oracle.faces_a + oracle_margin &&
                                    oracle.edges > oracle.faces_b + oracle_margin;
            if (face_a_clear || face_b_clear || parallel_face_tie) {
                ++face_cases;
                const Feature expected = face_b_clear ? Feature::FaceB : Feature::FaceA;
                const Feature swapped_expected = parallel_face_tie ? Feature::FaceA :
                                                 (face_a_clear ? Feature::FaceB : Feature::FaceA);
                verify_sat(a, b, pose, original, expected);
                verify_sat(a, b, forward, moved, expected);
                verify_sat(b, a, reverse, swapped, swapped_expected);
                compare_world_contacts(original, moved, world_a, world_b, world_scale, false);
                compare_world_contacts(original, swapped, world_a, world_b, world_scale, true);
            } else if (edge_clear) {
                ++edge_cases;
                verify_sat(a, b, pose, original, Feature::Edge);
                verify_sat(a, b, forward, moved, Feature::Edge);
                verify_sat(b, a, reverse, swapped, Feature::Edge);
            } else if (original.axis.feature == Feature::FaceA || original.axis.feature == Feature::FaceB) {
                verify_geometry(a, b, pose, original);
            }
        } else {
            if (original.axis.feature == Feature::FaceA || original.axis.feature == Feature::FaceB) {
                verify_geometry(a, b, pose, original);
            } else {
                check(original.count == 0, "No fabricated contacts on indeterminate thin boundary");
            }
        }
    }
    check(face_cases >= 90 && separated_cases >= 20 && edge_cases > 0,
          "Randomized thin geometry covered face, edge, and separated regimes");
}

using Pair = std::array<double, 2>;
using Matrix = std::array<Pair, 2>;

double speed(const RigidBody& a, const RigidBody& b, const ContactPoint& point, Vec3 normal) {
    const auto velocity = [](const RigidBody& body, Vec3 anchor) {
        return body.mass_properties.is_static() ? Vec3{} :
            body.linear_velocity + cross(body.angular_velocity, rotate(body.orientation, anchor));
    };
    return dot(velocity(b, point.local_point_b) - velocity(a, point.local_point_a), normal);
}

Pair final_speed(const Matrix& matrix, Pair initial, Pair impulse) {
    for (std::size_t index = 0; index < initial.size(); ++index) {
        initial[index] += matrix[index][0] * impulse[0] + matrix[index][1] * impulse[1];
    }
    return initial;
}

std::optional<Pair> solve_pair(const Matrix& matrix, Pair initial) {
    // Enumerate the four active sets; K is symmetric with positive diagonal.
    const double diagonal = matrix[0][0] * matrix[1][1];
    const double off_diagonal = matrix[0][1] * matrix[1][0];
    const double determinant = diagonal - off_diagonal;
    for (int active = 0; active < 4; ++active) {
        Pair impulse{};
        if (active == 1) {
            impulse[0] = -initial[0] / matrix[0][0];
        } else if (active == 2) {
            impulse[1] = -initial[1] / matrix[1][1];
        } else if (active == 3) {
            if (determinant <= roundoff * (diagonal + std::abs(off_diagonal))) {
                continue;
            }
            impulse = {(matrix[0][1] * initial[1] - matrix[1][1] * initial[0]) / determinant,
                       (matrix[1][0] * initial[0] - matrix[0][0] * initial[1]) / determinant};
        }
        const Pair final = final_speed(matrix, initial, impulse);
        if (impulse[0] >= 0 && impulse[1] >= 0 && final[0] >= -roundoff && final[1] >= -roundoff &&
            near(impulse[0] * final[0], 0) && near(impulse[1] * final[1], 0)) {
            return impulse;
        }
    }
    return std::nullopt;
}

Vec3 momentum(const RigidBody& body) { return body.mass_properties.mass() * body.linear_velocity; }
Vec3 angular_momentum(const RigidBody& body) {
    return cross(body.position, momentum(body)) + world_inertia(body) * body.angular_velocity;
}
double energy(const RigidBody& body) {
    return 0.5 * (dot(body.linear_velocity, momentum(body)) +
                  dot(body.angular_velocity, world_inertia(body) * body.angular_velocity));
}

void coupled_example(bool dynamic_a) {
    RigidBody a, b;
    a.position = dynamic_a ? Vec3{2, -3, 4} : Vec3{};
    b.position = a.position + Vec3{0, 0.9, 0};
    if (dynamic_a) {
        a.mass_properties = *MassProperties::box(2, {1, 1, 1});
        a.linear_velocity = {0.2, 0.25, 0.1};
        b.angular_velocity = {0, 0, 0.2};
    } else {
        a.linear_velocity = {1, 2, 3};
        a.angular_velocity = {-1, -2, -3};
    }
    b.mass_properties = *MassProperties::box(1, {1, 1, 1});
    b.linear_velocity = {0, -1, 0};
    const Transform pose = relative_transform({a.position, a.orientation}, {b.position, b.orientation});
    const Box box{{0.5, 0.5, 0.5}};
    const Result result = contacts(box, box, pose);
    verify_sat(box, box, pose, result, Feature::FaceA);
    check(result.count == 4 && near(result.axis.normal, basis[1]) && near(result.axis.gap, -0.1),
          "Analytical unit boxes: four A-top/B-bottom contacts, depth 0.1");
    for (std::size_t index = 0; index < result.count; ++index) {
        const auto& point = result.points[index];
        check(near(std::abs(point.local_point_a.x), 0.5) && near(std::abs(point.local_point_a.z), 0.5) &&
              near(point.local_point_a.y, 0.5) && near(transform_point(pose, point.local_point_b).y, 0.4) &&
              near(point.local_point_b.y, -0.5) && near(point.separation, -0.1), "Analytical corner anchors");
    }
    std::array<std::size_t, 2> selected{};
    double farthest = 0;
    for (std::size_t first = 0; first < result.count; ++first) {
        for (std::size_t second = first + 1; second < result.count; ++second) {
            const Vec3 displacement = result.points[first].local_point_a - result.points[second].local_point_a;
            const double distance = length_squared(cross(displacement, result.axis.normal));
            if (distance > farthest) {
                selected = {first, second};
                farthest = distance;
            }
        }
    }
    check(near(farthest, 2.0), "Two genuinely distinct opposite corners selected");
    const Vec3 normal = rotate(a.orientation, result.axis.normal);
    const Mat3 inverse_a = world_inverse_inertia(a), inverse_b = world_inverse_inertia(b);
    std::array<Vec3, 2> lever_a{}, lever_b{};
    Pair initial{};
    Matrix matrix{};
    for (std::size_t index = 0; index < selected.size(); ++index) {
        const auto& point = result.points[selected[index]];
        lever_a[index] = cross(rotate(a.orientation, point.local_point_a), normal);
        lever_b[index] = cross(rotate(b.orientation, point.local_point_b), normal);
        initial[index] = speed(a, b, point, normal);
    }
    for (std::size_t row = 0; row < selected.size(); ++row) {
        for (std::size_t column = 0; column < selected.size(); ++column) {
            matrix[row][column] = a.mass_properties.inverse_mass() + b.mass_properties.inverse_mass() +
                                  dot(lever_a[row], inverse_a * lever_a[column]) +
                                  dot(lever_b[row], inverse_b * lever_b[column]);
        }
    }
    const double factor = dynamic_a ? 1.5 : 1.0;
    check(near(matrix[0][0], 4 * factor) && near(matrix[1][1], 4 * factor) &&
          near(matrix[0][1], -2 * factor) && near(matrix[1][0], -2 * factor), "Coupling from clipped lever arms");
    const auto impulse = solve_pair(matrix, initial);
    check(impulse.has_value(), "Complementary two-contact solution exists");
    const Pair predicted = final_speed(matrix, initial, *impulse);
    if (!dynamic_a) {
        check(near(initial[0], -1) && near(initial[1], -1) &&
              near((*impulse)[0], 0.5) && near((*impulse)[1], 0.5) &&
              near(predicted[0], 0) && near(predicted[1], 0), "Analytical opposite-corner impulse");
    }

    const RigidBody before_a = a, before_b = b;
    const auto apply = [&](RigidBody& body, bool first, const Mat3& inverse_inertia) {
        if (body.mass_properties.is_static()) {
            return;
        }
        for (std::size_t index = 0; index < selected.size(); ++index) {
            const auto& point = result.points[selected[index]];
            const Vec3 arm = rotate(body.orientation, first ? point.local_point_a : point.local_point_b);
            const Vec3 push = (first ? -1.0 : 1.0) * (*impulse)[index] * normal;
            body.linear_velocity = body.linear_velocity + body.mass_properties.inverse_mass() * push;
            body.angular_velocity = body.angular_velocity + inverse_inertia * cross(arm, push);
        }
    };
    apply(a, true, inverse_a);
    apply(b, false, inverse_b);
    for (std::size_t index = 0; index < selected.size(); ++index) {
        check(near(speed(a, b, result.points[selected[index]], normal), predicted[index]),
              "Observed final speed agrees with coupled prediction");
    }
    const double work = 0.5 * ((*impulse)[0] * (initial[0] + predicted[0]) +
                               (*impulse)[1] * (initial[1] + predicted[1]));
    const double energy_change = energy(a) + energy(b) - energy(before_a) - energy(before_b);
    check(work < 0 && near(energy_change, work), "Actual kinetic energy loss agrees with quadratic work");
    const auto same_pose = [](const RigidBody& before, const RigidBody& after) {
        const auto& old = before.orientation;
        const auto& current = after.orientation;
        return magnitude(before.position - after.position) == 0 &&
               old.w == current.w && old.x == current.x && old.y == current.y && old.z == current.z;
    };
    check(same_pose(before_a, a) && same_pose(before_b, b), "No pose correction");
    if (dynamic_a) {
        check(near(momentum(a) + momentum(b), momentum(before_a) + momentum(before_b)), "Linear momentum conserved");
        check(near(angular_momentum(a) + angular_momentum(b), angular_momentum(before_a) + angular_momentum(before_b)),
              "Angular momentum conserved about the origin");
    } else {
        check(near(a.linear_velocity, before_a.linear_velocity) && near(a.angular_velocity, before_a.angular_velocity),
              "Static body stored velocities untouched");
        check(near(b.linear_velocity, {}) && near(b.angular_velocity, {}), "Box stops and opposite torque impulses cancel");
        for (std::size_t index = 0; index < result.count; ++index) {
            check(speed(a, b, result.points[index], normal) >= -roundoff, "All four symmetric contacts stop closing");
        }
        std::cout << "Four clipped contacts; opposite corners: K=[[4,-2],[-2,4]], lambda=(0.5,0.5)\n";
    }
}

} // namespace

int main() {
    clipping_boundaries();
    geometry_examples();
    thin_box_examples();
    randomized_geometry();
    randomized_thin_geometry();
    coupled_example(false);
    coupled_example(true);
    std::cout << "box_box_contact_experiment: " << checks << " checks passed\n";
}
