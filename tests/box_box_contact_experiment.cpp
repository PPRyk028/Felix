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
#include "physics/response/normal_impulse.h"

#include <algorithm>
#include <array>
#include <bit>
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
    std::size_t edge_a = 0;
    std::size_t edge_b = 0;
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
    const auto consider = [&](Axis candidate, bool uncertain_edge = false) {
        const Vec3 normal = candidate.normal;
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
            candidate.normal = center < 0.0 ? -normal : normal;
            candidate.gap = gap;
            best = candidate;
        }
    };
    for (std::size_t index = 0; index < basis.size(); ++index) {
        consider({Feature::FaceA, basis[index], -infinity, index});
    }
    for (std::size_t index = 0; index < axes_b.size(); ++index) {
        consider({Feature::FaceB, axes_b[index], -infinity, index});
    }
    for (std::size_t edge_a = 0; edge_a < basis.size(); ++edge_a) {
        for (std::size_t edge_b = 0; edge_b < axes_b.size(); ++edge_b) {
            // Crossing with a canonical axis just permutes/signs components.
            // Scale before normalizing, even for subnormal nonzero components.
            const Vec3 raw = cross(basis[edge_a], axes_b[edge_b]);
            if (magnitude(raw) == 0.0) {
                continue;
            }
            if (const auto unit = normalized(raw)) {
                // Below the rotation's component error scale, the axis still
                // tests separation but cannot decisively win feature selection.
                consider({Feature::Edge, *unit, -infinity, 0, edge_a, edge_b}, magnitude(raw) <= roundoff);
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

Result edge_contact(Vec3 half_a, Vec3 half_b, const Transform& b_to_a, Axis axis) {
    const auto support_center = [](Vec3 half, Vec3 direction, std::size_t edge) {
        Vec3 center{direction.x < 0 ? -half.x : half.x, direction.y < 0 ? -half.y : half.y,
                    direction.z < 0 ? -half.z : half.z};
        component(center, edge) = 0.0;
        return center;
    };
    Vec3 local_a = support_center(half_a, axis.normal, axis.edge_a);
    Vec3 local_b = support_center(half_b, rotate(conjugate(b_to_a.rotation), -axis.normal), axis.edge_b);
    const Vec3 direction_a = basis[axis.edge_a];
    const Vec3 direction_b = transform_direction(b_to_a, basis[axis.edge_b]);
    const Vec3 cross_ab = cross(direction_a, direction_b);
    const double denominator = length_squared(cross_ab);
    if (!std::isfinite(denominator) || denominator <= roundoff * roundoff) {
        return {};
    }
    const Vec3 offset = transform_point(b_to_a, local_b) - local_a;
    // Triple products avoid cancellation between longitudinal projections.
    // The skew-line solve still has intrinsic O(1 / sin(theta)) conditioning.
    const double parameter_a = dot(cross(offset, direction_b), cross_ab) / denominator;
    const double parameter_b = dot(cross(offset, direction_a), cross_ab) / denominator;
    const double extent_a = component(half_a, axis.edge_a), extent_b = component(half_b, axis.edge_b);
    if (!std::isfinite(parameter_a) || !std::isfinite(parameter_b) ||
        std::abs(parameter_a) - extent_a > roundoff * extent_a ||
        std::abs(parameter_b) - extent_b > roundoff * extent_b) {
        return {};
    }
    component(local_a, axis.edge_a) = parameter_a;
    component(local_b, axis.edge_b) = parameter_b;
    const Vec3 difference = transform_point(b_to_a, local_b) - local_a;
    const double gap = dot(difference, axis.normal);
    const Vec3 residual = difference - gap * axis.normal;
    const double tolerance = roundoff * geometry_scale(half_a, half_b, b_to_a);
    if (!finite(local_a) || !finite(local_b) || !finite(difference) ||
        !std::isfinite(gap) || !finite(residual) || gap > tolerance ||
        std::abs(gap - axis.gap) > tolerance || magnitude(residual) > tolerance) {
        return {};
    }
    Result result{axis};
    result.points[0] = {local_a, local_b, gap};
    result.count = 1;
    return result;
}

Result contacts(const Box& a, const Box& b, const Transform& b_to_a) {
    const Vec3 half_a = a.half_extents(), half_b = b.half_extents();
    const Axis axis = sat(half_a, half_b, b_to_a);
    if (axis.feature == Feature::Edge) {
        return edge_contact(half_a, half_b, b_to_a, axis);
    }
    Result result{axis};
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

using PlanePoint = std::array<double, 2>;

Result reduce_face_manifold(const Result& full) {
    const bool reference_a = full.axis.feature == Feature::FaceA;
    if ((!reference_a && full.axis.feature != Feature::FaceB) || full.count <= 4) {
        return full;
    }
    const std::size_t tangent = (full.axis.face + 1) % 3;
    const std::size_t bitangent = (full.axis.face + 2) % 3;
    const auto reference_point = [&](std::size_t index) {
        const auto& point = full.points[index];
        return reference_a ? point.local_point_a : point.local_point_b;
    };
    std::size_t deepest = 0;
    for (std::size_t index = 1; index < full.count; ++index) {
        if (full.points[index].separation < full.points[deepest].separation) {
            deepest = index;
        }
    }
    const auto collect = [&](const auto& indices) {
        Result result{full.axis};
        for (std::size_t index : indices) {
            result.points[result.count++] = full.points[index];
        }
        return result;
    };
    const Vec3 origin = reference_point(deepest);
    std::array<PlanePoint, Polygon::capacity> offsets{};
    double span_u = 0, span_v = 0, scale_u = 0, scale_v = 0;
    for (std::size_t index = 0; index < full.count; ++index) {
        const Vec3 point = reference_point(index);
        const double u = component(point, tangent), v = component(point, bitangent);
        auto& offset = offsets[index];
        offset = {u - component(origin, tangent), v - component(origin, bitangent)};
        span_u = std::max(span_u, std::abs(offset[0]));
        span_v = std::max(span_v, std::abs(offset[1]));
        scale_u = std::max(scale_u, std::abs(u));
        scale_v = std::max(scale_v, std::abs(v));
    }
    const double span = std::max(span_u, span_v);
    if (!std::isfinite(span) || span == 0.0) {
        return collect(std::array{deepest});
    }
    if (span_u > 0 && span_v > 0) {
        // A positive diagonal scaling multiplies all areas by the same factor.
        std::array<PlanePoint, Polygon::capacity> planar{};
        for (std::size_t index = 0; index < full.count; ++index) {
            planar[index] = {offsets[index][0] / span_u, offsets[index][1] / span_v};
        }
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double delta_u = eps * std::max(1.0, scale_u / span_u);
        const double delta_v = eps * std::max(1.0, scale_v / span_v);
        struct Area { double twice, error; };
        const auto triangle = [&](std::size_t a, std::size_t b, std::size_t c) {
            const double x1 = planar[b][0] - planar[a][0], y1 = planar[b][1] - planar[a][1];
            const double x2 = planar[c][0] - planar[a][0], y2 = planar[c][1] - planar[a][1];
            const double p = x1 * y2, q = y1 * x2;
            // Propagate coordinate uncertainty through the determinant and its products.
            return Area{std::abs(p - q), 16.0 * (delta_u * (std::abs(y1) + std::abs(y2)) +
                delta_v * (std::abs(x1) + std::abs(x2)) + eps * (std::abs(p) + std::abs(q)))};
        };
        Area best_tri{-1, 0}, best_quad{-1, 0};
        std::array<std::size_t, 3> tri_indices{};
        std::array<std::size_t, 4> quad_indices{};
        for (std::size_t j = 0; j < full.count; ++j) {
            if (j == deepest) continue;
            for (std::size_t k = j + 1; k < full.count; ++k) {
                if (k == deepest) continue;
                std::array tri{deepest, j, k};
                std::sort(tri.begin(), tri.end());
                const Area candidate = triangle(tri[0], tri[1], tri[2]);
                if (candidate.twice > best_tri.twice) {
                    best_tri = candidate;
                    tri_indices = tri;
                }
                for (std::size_t l = k + 1; l < full.count; ++l) {
                    if (l == deepest) continue;
                    std::array quad{deepest, j, k, l};
                    std::sort(quad.begin(), quad.end());
                    const Area first = triangle(quad[0], quad[1], quad[2]);
                    const Area second = triangle(quad[0], quad[2], quad[3]);
                    const Area area{first.twice + second.twice, first.error + second.error};
                    if (area.twice > best_quad.twice) {
                        best_quad = area;
                        quad_indices = quad;
                    }
                }
            }
        }
        if (std::isfinite(best_quad.twice) && std::isfinite(best_quad.error) &&
            best_quad.twice > best_quad.error) {
            if (best_quad.twice - best_tri.twice > best_quad.error + best_tri.error) {
                return collect(quad_indices);
            }
            return collect(tri_indices);
        }
    }
    // Measure the 1D support span in the original aspect ratio.
    PlanePoint direction{};
    double farthest = 0;
    for (std::size_t index = 0; index < full.count; ++index) {
        auto& offset = offsets[index];
        offset = {offset[0] / span, offset[1] / span};
        const double distance = offset[0] * offset[0] + offset[1] * offset[1];
        if (distance > farthest) {
            farthest = distance;
            direction = offset;
        }
    }
    const double norm = std::sqrt(farthest);
    direction = {direction[0] / norm, direction[1] / norm};
    std::size_t lo = 0, hi = 0;
    double minimum = infinity, maximum = -infinity;
    for (std::size_t index = 0; index < full.count; ++index) {
        const double projection = offsets[index][0] * direction[0] + offsets[index][1] * direction[1];
        if (projection < minimum) {
            minimum = projection;
            lo = index;
        }
        if (projection > maximum) {
            maximum = projection;
            hi = index;
        }
    }
    if (deepest == lo || deepest == hi) {
        return collect(std::array{std::min(lo, hi), std::max(lo, hi)});
    }
    std::array indices{lo, deepest, hi};
    std::sort(indices.begin(), indices.end());
    return collect(indices);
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
    if (expected == Feature::FaceA || expected == Feature::FaceB || expected == Feature::Edge) {
        verify_geometry(a, b, pose, result);
        if (expected == Feature::Edge) {
            check(result.count == 1, "Edge feature generates exactly one contact");
        }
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

bool verify_sample_reduction(const Box& a, const Box& b, const Transform& pose, const Result& full);

void randomized_geometry() {
    std::mt19937 random{0x43b};
    std::uniform_real_distribution<double> sample{-1, 1};
    std::size_t reductions = 0;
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
            reductions += verify_sample_reduction(a, b, pose, original);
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
        const auto edge_original = contacts(thin_a, thin_b, edge);
        const auto edge_moved = contacts(thin_a, thin_b, edge_pose);
        verify_sat(thin_a, thin_b, edge_pose, edge_moved, Feature::Edge);
        const auto reversed = relative_transform(edge_world, world_a);
        const auto edge_swapped = contacts(thin_b, thin_a, reversed);
        verify_sat(thin_b, thin_a, reversed, edge_swapped, Feature::Edge);
        compare_world_contacts(edge_original, edge_moved, world_a, edge_world, scale, false);
        compare_world_contacts(edge_original, edge_swapped, world_a, edge_world, scale, true);
    }
    check(reductions > 0, "Random regular geometry exercises face reduction");
    std::cout << "Random regular face reductions: " << reductions << '\n';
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
    std::size_t face_cases = 0, edge_cases = 0, separated_cases = 0, reductions = 0;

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
                reductions += verify_sample_reduction(a, b, pose, original);
                compare_world_contacts(original, moved, world_a, world_b, world_scale, false);
                compare_world_contacts(original, swapped, world_a, world_b, world_scale, true);
            } else if (edge_clear) {
                ++edge_cases;
                verify_sat(a, b, pose, original, Feature::Edge);
                verify_sat(a, b, forward, moved, Feature::Edge);
                verify_sat(b, a, reverse, swapped, Feature::Edge);
                compare_world_contacts(original, moved, world_a, world_b, world_scale, false);
                compare_world_contacts(original, swapped, world_a, world_b, world_scale, true);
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
    check(reductions > 0, "Random thin geometry exercises face reduction");
    std::cout << "Random thin face reductions: " << reductions << '\n';
}

struct CrossedRods {
    Box shape;
    Transform world_a, world_b;
    Vec3 anchor_a, anchor_b;
    double depth;
};

CrossedRods crossed_rods(double angle, double thickness, double scale, double longitudinal = 1.0) {
    const double quarter_pi = std::acos(-1.0) / 4.0;
    // Roll the faces away from the cross direction so orthogonal long axes
    // do not tie the edge axis with a face normal.
    const Quat roll_a = rotation(basis[0], quarter_pi);
    const Quat roll_b = rotation(basis[0], -quarter_pi);
    const Quat turn = rotation(basis[2], angle);
    const Vec3 anchor_a = scale * Vec3{0.17 * longitudinal, thickness, thickness};
    const Vec3 anchor_b = scale * Vec3{-0.23 * longitudinal, thickness, -thickness};
    const double depth = 0.02 * std::min(angle, thickness) * scale;
    const Quat orientation_b = turn * roll_b;
    return {Box{scale * Vec3{1, thickness, thickness}}, {{}, roll_a},
            {rotate(roll_a, anchor_a) - rotate(orientation_b, anchor_b) - depth * basis[2], orientation_b},
            anchor_a, anchor_b, depth};
}

void edge_contact_examples() {
    const auto verify = [](const CrossedRods& rods, double scale) {
        const auto pose = relative_transform(rods.world_a, rods.world_b);
        const Vec3 half = rods.shape.half_extents();
        const auto oracle = vertex_oracle(half, half, pose);
        check(oracle.edges < 0 && oracle.edges > std::max(oracle.faces_a, oracle.faces_b) + 8 * roundoff * scale,
              "Independent SAT projections certify strict edge dominance");
        const auto result = contacts(rods.shape, rods.shape, pose);
        verify_sat(rods.shape, rods.shape, pose, result, Feature::Edge);
        check(result.axis.edge_a == 0 && result.axis.edge_b == 0, "Both supporting edges follow the rods");
        check(near(result.points[0].separation, -rods.depth, scale), "Analytical edge depth");
        check(near(result.points[0].local_point_a, rods.anchor_a, scale) &&
              near(result.points[0].local_point_b, rods.anchor_b, scale), "Analytical finite edge anchors");
        const Transform common{scale * Vec3{0.1, -0.3, 0.2}, rotation({1, 2, 3}, 0.45)};
        const auto moved_a = common * rods.world_a, moved_b = common * rods.world_b;
        const auto forward = relative_transform(moved_a, moved_b);
        const auto reverse = relative_transform(moved_b, moved_a);
        const auto moved = contacts(rods.shape, rods.shape, forward);
        const auto swapped = contacts(rods.shape, rods.shape, reverse);
        verify_sat(rods.shape, rods.shape, forward, moved, Feature::Edge);
        verify_sat(rods.shape, rods.shape, reverse, swapped, Feature::Edge);
        compare_world_contacts(result, moved, moved_a, moved_b, scale, false);
        compare_world_contacts(result, swapped, moved_a, moved_b, scale, true);
    };
    verify(crossed_rods(std::acos(-1.0) / 2, 0.2, 1), 1);
    for (double thickness : {1e-4, 1e-6, 1e-10}) {
        for (double scale : {1e-80, 1.0, 1e80, 1e-120, 1e120}) {
            verify(crossed_rods(0.73, thickness, scale), scale);
        }
    }
    const auto tiny = crossed_rods(1e-15, 0.2, 1);
    const auto pose = relative_transform(tiny.world_a, tiny.world_b);
    verify_sat(tiny.shape, tiny.shape, pose, contacts(tiny.shape, tiny.shape, pose), Feature::Indeterminate);
    const Axis unresolved{Feature::Edge, rotate(conjugate(tiny.world_a.rotation), basis[2]), -tiny.depth};
    const auto refused = edge_contact(tiny.shape.half_extents(), tiny.shape.half_extents(), pose, unresolved);
    check(refused.axis.feature == Feature::Indeterminate && refused.count == 0,
          "Near-parallel edge reconstruction does not fabricate anchors");

    const auto orthogonal = crossed_rods(std::acos(-1.0) / 2, 0.2, 1);
    auto displaced = relative_transform(orthogonal.world_a, orthogonal.world_b);
    const Axis edge = sat(orthogonal.shape.half_extents(), orthogonal.shape.half_extents(), displaced);
    displaced.translation = displaced.translation + 2.0 * basis[0];
    const auto outside = edge_contact(orthogonal.shape.half_extents(), orthogonal.shape.half_extents(), displaced, edge);
    check(outside.axis.feature == Feature::Indeterminate && outside.count == 0,
          "Infinite-line intersection outside a finite edge is rejected without clamping");
}

void near_parallel_edge_parameters() {
    for (const auto& [angle, longitudinal] : {PlanePoint{1e-3, 1}, PlanePoint{1e-6, 1}, PlanePoint{1e-6, 4}}) {
        const auto rods = crossed_rods(angle, 0.2, 1, longitudinal);
        const auto pose = relative_transform(rods.world_a, rods.world_b);
        const auto result = contacts(rods.shape, rods.shape, pose);
        verify_sat(rods.shape, rods.shape, pose, result, Feature::Edge);
        check(result.axis.edge_a == 0 && result.axis.edge_b == 0, "Both supporting edges follow the rods");
        check(near(result.points[0].separation, -rods.depth), "Analytical near-parallel depth");

        const Vec3 half = rods.shape.half_extents();
        const double scale = geometry_scale(half, half, pose);
        const double bound = roundoff * scale / std::sin(angle);
        const auto& point = result.points[0];
        const auto on_edge = [&](Vec3 local, Vec3 anchor) {
            return local.y == anchor.y && local.z == anchor.z && std::abs(local.x) - half.x <= roundoff * half.x;
        };
        check(on_edge(point.local_point_a, rods.anchor_a) && on_edge(point.local_point_b, rods.anchor_b),
              "Near-parallel anchors lie on the analytical finite edges");
        const double error_a = magnitude(point.local_point_a - rods.anchor_a);
        check(error_a <= bound && magnitude(point.local_point_b - rods.anchor_b) <= bound,
              "Analytical parameters match within the skew-line conditioning bound");
        if (longitudinal > 1) {
            const Vec3 da = basis[0], db = transform_direction(pose, basis[0]);
            const Vec3 offset = transform_point(pose, {0, rods.anchor_b.y, rods.anchor_b.z}) -
                                Vec3{0, rods.anchor_a.y, rods.anchor_a.z};
            const double b = dot(da, db);
            const double naive = (dot(da, offset) - b * dot(db, offset)) / (1 - b * b);
            const double naive_error = std::abs(naive - rods.anchor_a.x);
            check(naive_error > bound && naive_error > 10 * error_a,
                  "Longitudinal cancellation makes the naive parameter measurably less accurate");
        }
    }
}

bool same_point(const ContactPoint& first, const ContactPoint& second) {
    return magnitude(first.local_point_a - second.local_point_a) == 0 &&
           magnitude(first.local_point_b - second.local_point_b) == 0 &&
           first.separation == second.separation;
}

std::size_t verify_reduction(const Result& full, const Result& reduced) {
    check(reduced.count > 0 && reduced.count <= 4, "Reduced face has at most four points");
    std::size_t next = 0;
    std::size_t deepest = 0;
    for (std::size_t index = 1; index < full.count; ++index) {
        if (full.points[index].separation < full.points[deepest].separation) {
            deepest = index;
        }
    }
    bool retained = false;
    for (std::size_t index = 0; index < full.count; ++index) {
        if (next < reduced.count && same_point(full.points[index], reduced.points[next])) {
            retained |= index == deepest;
            ++next;
        }
    }
    check(next == reduced.count && retained, "Exact ordered subset retains the first deepest point");
    return deepest;
}

struct AreaOracle { double best, runner_up, selected; };

AreaOracle brute_force_area_oracle(const Result& full, const Result& reduced, unsigned eligible) {
    // Independently scale by bounding-box widths and enumerate vertex sets as masks.
    const auto planar = [&](const ContactPoint& contact) {
        const Vec3 point = full.axis.feature == Feature::FaceA ? contact.local_point_a : contact.local_point_b;
        return PlanePoint{component(point, (full.axis.face + 1) % 3), component(point, (full.axis.face + 2) % 3)};
    };
    PlanePoint lower = planar(full.points[0]), upper = lower;
    for (std::size_t index = 1; index < full.count; ++index) {
        const auto point = planar(full.points[index]);
        for (std::size_t axis = 0; axis < 2; ++axis) {
            lower[axis] = std::min(lower[axis], point[axis]);
            upper[axis] = std::max(upper[axis], point[axis]);
        }
    }
    const PlanePoint width{upper[0] - lower[0], upper[1] - lower[1]};
    const auto scaled = [&](const ContactPoint& contact) {
        auto point = planar(contact);
        for (std::size_t axis = 0; axis < 2; ++axis) {
            point[axis] = width[axis] > 0 ? (point[axis] - lower[axis]) / width[axis] : 0;
        }
        return point;
    };
    const auto shoelace = [](const auto& points, std::size_t count) {
        double sum = 0;
        for (std::size_t index = 0; index < count; ++index) {
            const auto& a = points[index];
            const auto& b = points[(index + 1) % count];
            sum += a[0] * b[1] - a[1] * b[0];
        }
        return 0.5 * std::abs(sum);
    };
    std::array<PlanePoint, Polygon::capacity> scaled_full{};
    for (std::size_t index = 0; index < full.count; ++index) {
        scaled_full[index] = scaled(full.points[index]);
    }
    std::array<PlanePoint, 4> subset{};
    AreaOracle oracle{-infinity, -infinity, 0};
    for (unsigned mask = 1; mask < (1u << full.count); ++mask) {
        if ((mask & eligible) == 0 || std::popcount(mask) > 4) continue;
        std::size_t count = 0;
        for (std::size_t index = 0; index < full.count; ++index) {
            if (mask & (1u << index)) subset[count++] = scaled_full[index];
        }
        const double area = shoelace(subset, count);
        if (area > oracle.best) {
            oracle.runner_up = oracle.best;
            oracle.best = area;
        } else {
            oracle.runner_up = std::max(oracle.runner_up, area);
        }
    }
    for (std::size_t index = 0; index < reduced.count; ++index) {
        subset[index] = scaled(reduced.points[index]);
    }
    oracle.selected = shoelace(subset, reduced.count);
    return oracle;
}

void verify_optimal_reduction(const Result& full, const Result& reduced) {
    const std::size_t deepest = verify_reduction(full, reduced);
    const auto oracle = brute_force_area_oracle(full, reduced, 1u << deepest);
    check(near(oracle.selected, oracle.best), "Independent shoelace oracle confirms optimal support area");
}

void verify_unique_reduction(const Result& full, const Result& reduced, double scale) {
    const std::size_t deepest = verify_reduction(full, reduced);
    const double separation = full.points[deepest].separation;
    double second_deepest = infinity;
    for (std::size_t index = 0; index < full.count; ++index) {
        if (index != deepest) second_deepest = std::min(second_deepest, full.points[index].separation);
    }
    check(second_deepest - separation > 16 * roundoff * scale, "Deepest point is separated from runner-up");
    const auto oracle = brute_force_area_oracle(full, reduced, 1u << deepest);
    check(near(oracle.selected, oracle.best), "Independent shoelace oracle confirms unique optimal area");
    check(oracle.best - oracle.runner_up > 1e-3 * oracle.best, "Optimal vertex set is separated from runner-up");
}

bool verify_sample_reduction(const Box& a, const Box& b, const Transform& pose, const Result& full) {
    if (full.count <= 4) {
        return false;
    }
    const auto reduced = reduce_face_manifold(full);
    verify_optimal_reduction(full, reduced);
    verify_geometry(a, b, pose, reduced);
    return true;
}

double patch_area(const Result& result, double scale) {
    const auto point = [&](std::size_t index) {
        return result.axis.feature == Feature::FaceA ? result.points[index].local_point_a :
                                                     result.points[index].local_point_b;
    };
    Vec3 area{};
    for (std::size_t index = 1; index + 1 < result.count; ++index) {
        area = area + cross((point(index) - point(0)) / scale, (point(index + 1) - point(0)) / scale);
    }
    return 0.5 * length(area);
}

void thin_and_greedy_reduction_examples() {
    Result hexagon{{Feature::FaceA, basis[1], -1, 1}};
    for (Vec3 point : {Vec3{7, 0, 6}, Vec3{-1, 0, 9}, Vec3{-12, 0, 4},
                       Vec3{-10, 0, -6}, Vec3{-3, 0, -12}, Vec3{7, 0, -6}}) {
        hexagon.points[hexagon.count++] = {point, point - basis[1], -1};
    }
    hexagon.points[0].separation = -2;
    hexagon.points[0].local_point_b = hexagon.points[0].local_point_b - basis[1];
    const auto optimal = reduce_face_manifold(hexagon);
    verify_optimal_reduction(hexagon, optimal);
    // Greedy picks vertex 3 (farthest), 5 (largest triangle), then 2 (largest expansion).
    Result greedy{hexagon.axis};
    for (std::size_t index : {0u, 2u, 3u, 5u}) {
        greedy.points[greedy.count++] = hexagon.points[index];
    }
    const double optimal_area = patch_area(optimal, 1), greedy_area = patch_area(greedy, 1);
    check(optimal.count == 4 && near(optimal_area, 221.0, 221.0) &&
          near(greedy_area, 199.0, 199.0) && optimal_area > greedy_area,
          "Global optimum beats the greedy hexagon reduction");

    const std::array outline{PlanePoint{-0.5, -0.5}, PlanePoint{0, -0.5}, PlanePoint{0.5, -0.5},
                             PlanePoint{0.5, 0.5}, PlanePoint{0, 0.5}, PlanePoint{-0.5, 0.5}};
    Result centered{hexagon.axis}, shifted{hexagon.axis}, oblique{hexagon.axis};
    const double cosine = std::sqrt(0.5);
    for (auto [x, z] : outline) {
        const Vec3 thin{x, 0.5, 1e-15 * z};
        const Vec3 translated{x, 0.5, 1 + 1e-15 * (z + 0.5)};
        const Vec3 rotated{cosine * (x - 1e-12 * z), 0.5, cosine * (x + 1e-12 * z)};
        centered.points[centered.count++] = {thin, thin - basis[1], -1};
        shifted.points[shifted.count++] = {translated, translated - basis[1], -1};
        oblique.points[oblique.count++] = {rotated, rotated - basis[1], -1};
    }
    for (const Result* full : {&centered, &oblique}) {
        const auto reduced = reduce_face_manifold(*full);
        const auto deepest = verify_reduction(*full, reduced);
        check(reduced.count == 4, "Resolved thin planar patch retains four points");
        const auto oracle = brute_force_area_oracle(*full, reduced, 1u << deepest);
        check(std::abs(oracle.selected - oracle.best) <= 8 * std::numeric_limits<double>::epsilon(),
              "Thin polygon area agrees with the shoelace oracle to rounding precision");
    }
    const auto span = reduce_face_manifold(shifted);
    const auto deepest = verify_reduction(shifted, span);
    const auto shifted_area = brute_force_area_oracle(shifted, span, 1u << deepest);
    check(near(shifted_area.best, 1) && shifted_area.selected == 0,
          "Shifted patch still has scaled area before the uncertainty test");
    check(span.count == 2 && span.points[0].local_point_a.x == -0.5 && span.points[1].local_point_a.x == 0.5,
          "Shifted thin patch is numerically collinear and preserves the full span");
}

void manifold_reduction_examples() {
    const Transform common{{1, -2, 3}, rotation({1, 2, 3}, 0.4)};
    const auto verify_octagon = [](const Box& unit, const Transform& pose, double scale,
                                   const Result& full, const Result& reduced) {
        check(full.count == 8 && reduced.count == 4, "Regular octagon reduces to four points");
        verify_optimal_reduction(full, reduced);
        verify_geometry(unit, unit, pose, reduced);
        for (std::size_t index = 1; index < full.count; ++index) {
            check(near(full.points[0].separation, full.points[index].separation, scale),
                  "Regular octagon vertices share the deepest separation within roundoff");
        }
        // The two alternating squares tie across the tied deepest vertices.
        const auto oracle = brute_force_area_oracle(full, reduced, (1u << full.count) - 1u);
        check(oracle.best - oracle.runner_up <= roundoff && near(oracle.selected, oracle.best),
              "Two distinct inscribed squares tie for maximum area");
        const double corner = (std::sqrt(2.0) - 1.0) / 2.0;
        check(near(patch_area(reduced, scale), 2 * (0.25 + corner * corner)), "Maximum inscribed square area");
    };
    for (double scale : {1e-80, 1.0, 1e80}) {
        const Box unit{scale * Vec3{0.5, 0.5, 0.5}};
        const Transform pose{{0, 0.9 * scale, 0}, rotation(basis[1], std::acos(-1.0) / 4)};
        auto full = contacts(unit, unit, pose);
        const auto reduced = reduce_face_manifold(full);
        verify_octagon(unit, pose, scale, full, reduced);
        if (scale == 1.0) {
            const auto moved_b = common * pose;
            const auto forward = relative_transform(common, moved_b);
            const auto reverse = relative_transform(moved_b, common);
            const auto moved = contacts(unit, unit, forward);
            const auto swapped = contacts(unit, unit, reverse);
            const auto reduced_moved = reduce_face_manifold(moved);
            const auto reduced_swapped = reduce_face_manifold(swapped);
            verify_octagon(unit, forward, scale, moved, reduced_moved);
            verify_octagon(unit, reverse, scale, swapped, reduced_swapped);
            const Vec3 normal = transform_direction(common, reduced.axis.normal);
            check(near(transform_direction(common, reduced_moved.axis.normal), normal) &&
                  near(transform_direction(moved_b, reduced_swapped.axis.normal), -normal),
                  "Tied octagon world normal transforms and reverses");
        }
        for (std::size_t count = 1; count <= 4; ++count) {
            full.count = count;
            const auto passed = reduce_face_manifold(full);
            check(passed.count == count, "Small face count is unchanged");
            for (std::size_t index = 0; index < count; ++index) {
                check(same_point(passed.points[index], full.points[index]), "Small face points are unchanged");
            }
        }
    }
    const auto rods = crossed_rods(0.73, 0.2, 1);
    const auto edge = contacts(rods.shape, rods.shape, relative_transform(rods.world_a, rods.world_b));
    const auto passed = reduce_face_manifold(edge);
    check(passed.axis.feature == Feature::Edge && passed.count == 1 && same_point(edge.points[0], passed.points[0]),
          "Edge result passes through unchanged");

    Result line{{Feature::FaceA, basis[1], -1, 1}};
    for (std::size_t index = 0; index < 5; ++index) {
        const Vec3 point{static_cast<double>(index), 0, 0};
        line.points[line.count++] = {point, point - basis[1], -1};
    }
    const auto endpoints = reduce_face_manifold(line);
    check(endpoints.count == 2 && same_point(endpoints.points[0], line.points[0]) &&
          same_point(endpoints.points[1], line.points[4]), "Collinear points reduce to endpoints");
    verify_optimal_reduction(line, endpoints);
    line.points[2].separation = -2;
    line.points[2].local_point_b = line.points[2].local_point_b - basis[1];
    const auto interior = reduce_face_manifold(line);
    verify_optimal_reduction(line, interior);
    check(interior.count == 3 && same_point(interior.points[0], line.points[0]) &&
          same_point(interior.points[1], line.points[2]) && same_point(interior.points[2], line.points[4]),
          "Collinear reduction preserves an interior deepest point and both span endpoints");
    auto collapsed = line;
    for (std::size_t index = 0; index < collapsed.count; ++index) {
        collapsed.points[index].local_point_a = {};
    }
    const auto single = reduce_face_manifold(collapsed);
    verify_reduction(collapsed, single);
    check(single.count == 1, "Zero tangential spans preserve only the deepest point");
    Result triangle{{Feature::FaceA, basis[1], -1, 1}};
    for (Vec3 point : {Vec3{}, Vec3{1, 0, 0}, Vec3{2, 0, 0}, Vec3{1, 0, 1}, Vec3{0, 0, 2}, Vec3{0, 0, 1}}) {
        triangle.points[triangle.count++] = {point, point - basis[1], -1};
    }
    const auto corners = reduce_face_manifold(triangle);
    verify_optimal_reduction(triangle, corners);
    check(corners.count == 3 && near(patch_area(corners, 1), 2), "Redundant triangle midpoints are discarded");
    triangle.points[1].separation = -2;
    triangle.points[1].local_point_b = triangle.points[1].local_point_b - basis[1];
    const auto with_midpoint = reduce_face_manifold(triangle);
    verify_optimal_reduction(triangle, with_midpoint);
    check(with_midpoint.count == 4 && near(patch_area(with_midpoint, 1), 2) &&
          same_point(with_midpoint.points[0], triangle.points[0]) && same_point(with_midpoint.points[1], triangle.points[1]) &&
          same_point(with_midpoint.points[2], triangle.points[2]) && same_point(with_midpoint.points[3], triangle.points[4]),
          "Triangle keeps a deepest midpoint and all three corners");

    const Box unit{{0.5, 0.5, 0.5}};
    struct TiltedPatch { double height, tilt; std::size_t count; };
    for (const auto& fixture : {TiltedPatch{0.997, 0.015, 5}, TiltedPatch{0.950, 0.015, 6},
                                TiltedPatch{0.991, 0.015, 7}, TiltedPatch{0.952, 0.075, 8}}) {
        const Transform pose{{-0.2, fixture.height, 0.15},
                             rotation({1, 0, 0.7}, fixture.tilt) * rotation(basis[1], 0.55)};
        const auto full = contacts(unit, unit, pose);
        check(full.count == fixture.count && full.axis.feature == Feature::FaceB, "Asymmetric tilted patch size");
        const auto reduced = reduce_face_manifold(full);
        check(reduced.count == 4 && patch_area(reduced, 1) > 0, "Tilted patch reduces to a nondegenerate quadrilateral");
        verify_unique_reduction(full, reduced, 4);
        verify_geometry(unit, unit, pose, reduced);
        const Transform moved_b = common * pose;
        const auto forward = relative_transform(common, moved_b);
        const auto reverse = relative_transform(moved_b, common);
        const auto moved_full = contacts(unit, unit, forward);
        const auto swapped_full = contacts(unit, unit, reverse);
        const auto moved = reduce_face_manifold(moved_full);
        const auto swapped = reduce_face_manifold(swapped_full);
        verify_unique_reduction(moved_full, moved, 4);
        verify_unique_reduction(swapped_full, swapped, 4);
        verify_geometry(unit, unit, forward, moved);
        verify_geometry(unit, unit, reverse, swapped);
        compare_world_contacts(reduced, moved, common, moved_b, 4, false);
        compare_world_contacts(reduced, swapped, common, moved_b, 4, true);
    }

    // Exercise the nine-point capacity directly at the clipping/reduction
    // boundary: shave one corner of a tilted octagon on a real incident face.
    const Box reference{{1, 0.5, 1}}, incident{{2, 0.5, 2}};
    const double tilt = 0.2;
    const Transform pose{{0, 0.5 + 0.5 / std::cos(tilt) - 0.9 * std::tan(tilt), 0},
                         rotation(basis[2], tilt)};
    const Transform to_incident = inverse(pose);
    std::array<Vec3, 8> local_incident{};
    for (std::size_t index = 0; index < local_incident.size(); ++index) {
        const double angle = static_cast<double>(index) * std::acos(-1.0) / 4 + (index == 2 ? 0.13 : 0.0);
        const double x = std::cos(angle);
        const Vec3 point{x, 0.5 + (x - 0.9) * std::tan(tilt), std::sin(angle)};
        local_incident[index] = transform_point(to_incident, point);
    }
    const auto clip_nine = [&](const Transform& relative) {
        Polygon polygon;
        for (Vec3 point : local_incident) {
            check(polygon.append({transform_point(relative, point), point}, roundoff), "Tilted incident patch");
        }
        check(clip(polygon, 1, 1, 0.5, roundoff) && polygon.count == 9, "Depth clipping produces nine inputs");
        Result result{{Feature::FaceA, basis[1], -1.9 * std::tan(tilt), 1}};
        for (std::size_t index = 0; index < polygon.count; ++index) {
            const auto& vertex = polygon.vertices[index];
            result.points[result.count++] = {{vertex.ref.x, 0.5, vertex.ref.z}, vertex.incident, vertex.ref.y - 0.5};
        }
        return result;
    };
    const auto nine = clip_nine(pose);
    const auto reduced_nine = reduce_face_manifold(nine);
    check(reduced_nine.count == 4 && patch_area(reduced_nine, 1) > 0, "Nine-input patch retains area");
    verify_unique_reduction(nine, reduced_nine, 4);
    verify_geometry(reference, incident, pose, reduced_nine);
    const auto moved_b = common * pose;
    const auto forward = relative_transform(common, moved_b);
    const auto reverse = relative_transform(moved_b, common);
    const auto moved_full = clip_nine(forward);
    Result reversed_nine = moved_full;
    reversed_nine.axis.feature = Feature::FaceB;
    reversed_nine.axis.normal = transform_direction(reverse, -basis[1]);
    for (std::size_t index = 0; index < nine.count; ++index) {
        std::swap(reversed_nine.points[index].local_point_a, reversed_nine.points[index].local_point_b);
    }
    const auto moved_nine = reduce_face_manifold(moved_full);
    const auto swapped_nine = reduce_face_manifold(reversed_nine);
    verify_unique_reduction(moved_full, moved_nine, 4);
    verify_unique_reduction(reversed_nine, swapped_nine, 4);
    verify_geometry(reference, incident, forward, moved_nine);
    verify_geometry(incident, reference, reverse, swapped_nine);
    compare_world_contacts(reduced_nine, moved_nine, common, moved_b, 4, false);
    compare_world_contacts(reduced_nine, swapped_nine, common, common * pose, 4, true);
    std::cout << "Face reduction: 5–9 inputs, octagon area, pass-through and degenerate patches passed\n";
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

void edge_impulse_example() {
    using physics::response::NormalImpulseStatus;
    using physics::response::apply_normal_contact_impulse;
    const auto rods = crossed_rods(std::acos(-1.0) / 2, 0.2, 1);
    const auto run = [&](bool dynamic_a, const Transform& common, bool swapped) {
        const Transform pose_a = common * rods.world_a, pose_b = common * rods.world_b;
        RigidBody a{.position = pose_a.translation, .orientation = pose_a.rotation};
        RigidBody b{.position = pose_b.translation, .orientation = pose_b.rotation};
        const Vec3 normal = transform_direction(common, basis[2]);
        const auto mass = MassProperties::box(1, {2, 0.4, 0.4});
        check(mass.has_value(), "Rod mass properties");
        if (dynamic_a) {
            a.mass_properties = *mass;
        }
        b.mass_properties = *mass;
        b.linear_velocity = -normal;
        const auto before_a = a, before_b = b;
        const Transform relative = swapped ? relative_transform(pose_b, pose_a) : relative_transform(pose_a, pose_b);
        const auto edge = contacts(rods.shape, rods.shape, relative);
        verify_sat(rods.shape, rods.shape, relative, edge, Feature::Edge);
        const ContactGeometry contact{edge.axis.normal, edge.points[0]};
        const Vec3 query_normal = rotate(swapped ? b.orientation : a.orientation, contact.normal_a);
        check(near(query_normal, swapped ? -normal : normal), "Generated edge impulse normal has the correct sign");
        const auto result = swapped ? apply_normal_contact_impulse(b, a, contact) :
                                      apply_normal_contact_impulse(a, b, contact);
        // The transverse offsets are along the normal, so only the analytical
        // long-axis lever arms contribute, via the transverse principal inertia.
        constexpr double transverse_inertia = (4.0 + 0.16) / 12;
        const double inverse_effective = 1 + 0.23 * 0.23 / transverse_inertia +
                                         (dynamic_a ? 1 + 0.17 * 0.17 / transverse_inertia : 0.0);
        check(result.status == NormalImpulseStatus::Applied && near(result.impulse, 1 / inverse_effective),
              "Production impulse matches analytical edge effective mass");
        check(near(swapped ? speed(b, a, contact.point, query_normal) : speed(a, b, contact.point, query_normal), 0),
              "Production impulse removes closing edge speed");
        check(near(energy(a) + energy(b) - energy(before_a) - energy(before_b), -0.5 * result.impulse),
              "Edge response dissipates the exact inelastic work");
        if (dynamic_a) {
            check(near(momentum(a) + momentum(b), momentum(before_a) + momentum(before_b)) &&
                  near(angular_momentum(a) + angular_momentum(b),
                       angular_momentum(before_a) + angular_momentum(before_b)), "Edge response conserves momenta");
        } else {
            check(near(a.linear_velocity, before_a.linear_velocity) && near(a.angular_velocity, before_a.angular_velocity),
                  "Static rod stays unchanged");
        }
        return std::array{a.linear_velocity, a.angular_velocity, b.linear_velocity, b.angular_velocity};
    };
    const Transform common{{1, -2, 3}, rotation({2, -1, 3}, 0.71)};
    for (bool dynamic_a : {false, true}) {
        const auto base = run(dynamic_a, {}, false);
        const auto moved = run(dynamic_a, common, false);
        const auto swapped = run(dynamic_a, common, true);
        for (std::size_t index = 0; index < base.size(); ++index) {
            check(near(moved[index], transform_direction(common, base[index])) && near(moved[index], swapped[index]),
                  "Edge response velocities respect common transform and query order");
        }
    }
    std::cout << "Production edge impulse: 6 static/dynamic, rotated and swapped cases passed\n";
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
    edge_contact_examples();
    near_parallel_edge_parameters();
    edge_impulse_example();
    manifold_reduction_examples();
    thin_and_greedy_reduction_examples();
    coupled_example(false);
    coupled_example(true);
    std::cout << "box_box_contact_experiment: " << checks << " checks passed\n";
}
