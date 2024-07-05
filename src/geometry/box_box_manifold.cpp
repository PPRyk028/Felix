#include "box_box_manifold.h"

#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>

namespace physics::geometry::detail {
namespace {

using math::Transform;
using math::Vec3;
using Status = ContactManifoldStatus;

constexpr std::array<Vec3, 3> basis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double roundoff = 64 * eps;
constexpr double projection_floor = 64 * std::numeric_limits<double>::denorm_min();
constexpr double infinity = std::numeric_limits<double>::infinity();

constexpr double& component(Vec3& point, std::size_t axis) {
    return axis == 0 ? point.x : axis == 1 ? point.y : point.z;
}

constexpr double component(const Vec3& point, std::size_t axis) {
    return axis == 0 ? point.x : axis == 1 ? point.y : point.z;
}

double magnitude(Vec3 point) {
    return std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)});
}

bool finite(Vec3 point) {
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

bool same(Vec3 a, Vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

enum class Feature { FaceA, FaceB, Edge };

struct Axis {
    Feature feature;
    Vec3 normal;
    double gap = -infinity;
    std::size_t first = 0;
    std::size_t second = 0;
};

std::array<Vec3, 3> axes_in(const Transform& pose) {
    return {rotate(pose.rotation, basis[0]), rotate(pose.rotation, basis[1]), rotate(pose.rotation, basis[2])};
}

double radius(Vec3 half, const std::array<Vec3, 3>& axes, Vec3 normal) {
    return half.x * std::abs(dot(axes[0], normal)) + half.y * std::abs(dot(axes[1], normal)) +
           half.z * std::abs(dot(axes[2], normal));
}

// SAT certifies penetration before reconstruction. Keep the largest gap
// separately from the feature selected by face-first roundoff tie-breaking.
Status sat(Vec3 half_a, Vec3 half_b, const Transform& pose, double tolerance, Axis& best) {
    const auto axes_b = axes_in(pose);
    double largest_gap = -infinity, uncertain_edge_gap = -infinity;
    const auto consider = [&](Axis axis, bool uncertain = false) {
        const double center = dot(pose.translation, axis.normal);
        axis.gap = std::abs(center) - radius(half_a, basis, axis.normal) - radius(half_b, axes_b, axis.normal);
        if (!std::isfinite(axis.gap)) {
            return false;
        }
        largest_gap = std::max(largest_gap, axis.gap);
        if (uncertain) {
            uncertain_edge_gap = std::max(uncertain_edge_gap, axis.gap);
        } else if (axis.gap - best.gap > tolerance) {
            axis.normal = center < 0.0 ? -axis.normal : axis.normal;
            best = axis;
        }
        return true;
    };
    for (std::size_t i = 0; i < basis.size(); ++i) {
        if (!consider({Feature::FaceA, basis[i], -infinity, i})) return Status::NumericalFailure;
    }
    for (std::size_t i = 0; i < axes_b.size(); ++i) {
        const auto normal = normalized(axes_b[i]);
        if (!normal || !consider({Feature::FaceB, *normal, -infinity, i})) return Status::NumericalFailure;
    }
    for (std::size_t i = 0; i < basis.size(); ++i) {
        for (std::size_t j = 0; j < axes_b.size(); ++j) {
            const Vec3 raw = cross(basis[i], axes_b[j]);
            const double scale = magnitude(raw);
            if (scale == 0.0) continue;
            // A nonzero near-parallel axis still tests separation. Its
            // direction has too much component error to select a contact edge.
            const auto normal = normalized(raw);
            if (!normal || !consider({Feature::Edge, *normal, -infinity, i, j}, scale <= roundoff)) {
                return Status::NumericalFailure;
            }
        }
    }
    if (largest_gap > tolerance) return Status::Separated;
    // Reject penetration if a near-parallel edge axis could outperform the best reliable feature.
    if (largest_gap >= -tolerance || uncertain_edge_gap - best.gap > tolerance) return Status::Indeterminate;
    return Status::Generated;
}

struct Vertex {
    Vec3 ref;
    Vec3 incident;
};

bool same(const Vertex& a, const Vertex& b) {
    return same(a.ref, b.ref) && same(a.incident, b.incident);
}

struct Polygon {
    // Five clips of a convex quad need at most nine vertices in exact
    // arithmetic. Allow extra vertices for roundoff kinks between clips.
    static constexpr std::size_t capacity = 16;
    std::array<Vertex, capacity> vertices{};
    std::size_t count = 0;

    // Finite vertices are checked at construction and at each intersection.
    bool append(Vertex vertex) {
        if (count != 0 && same(vertex, vertices[count - 1])) return true;
        if (count == capacity) return false;
        vertices[count++] = vertex;
        return true;
    }
};

// Clipping starts with a nonempty polygon and the caller stops on any failure.
Status clip(Polygon& polygon, std::size_t axis, double sign, double limit) {
    Polygon output;
    Vertex previous = polygon.vertices[polygon.count - 1];
    double old_distance = sign * component(previous.ref, axis) - limit;
    if (!std::isfinite(old_distance)) return Status::NumericalFailure;
    for (std::size_t i = 0; i < polygon.count; ++i) {
        const Vertex current = polygon.vertices[i];
        const double distance = sign * component(current.ref, axis) - limit;
        if (!std::isfinite(distance)) return Status::NumericalFailure;
        if ((old_distance < 0 && distance > 0) || (old_distance > 0 && distance < 0)) {
            const double scale = std::max(std::abs(old_distance), std::abs(distance));
            const double from = std::abs(old_distance) / scale, to = std::abs(distance) / scale;
            const double total = from + to;
            const double before = to / total, after = from / total;
            Vertex clipped{before * previous.ref + after * current.ref,
                           before * previous.incident + after * current.incident};
            if (before == 0.0 || after == 0.0 || !finite(clipped.ref) || !finite(clipped.incident)) {
                return Status::NumericalFailure;
            }
            // The intersection lies exactly on the active plane.
            component(clipped.ref, axis) = sign * limit;
            if (!output.append(clipped)) return Status::Indeterminate;
        }
        if (distance <= 0 && !output.append(current)) return Status::Indeterminate;
        previous = current;
        old_distance = distance;
    }
    if (output.count > 1 && same(output.vertices[0], output.vertices[output.count - 1])) {
        --output.count;
    }
    polygon = output;
    return polygon.count == 0 ? Status::Indeterminate : Status::Generated;
}

// A finite error above the relative bound can still be subnormal rounding.
Status check_error(double error, double tolerance) {
    if (error <= tolerance) return Status::Generated;
    if (!std::isfinite(error) || error <= projection_floor) return Status::NumericalFailure;
    return Status::Indeterminate;
}

Status check_tangents(Vec3 point, Vec3 half, std::size_t face) {
    for (std::size_t i = 0; i < basis.size(); ++i) {
        if (i == face) continue;
        const double extent = component(half, i);
        const Status status = check_error(std::abs(component(point, i)) - extent, roundoff * extent);
        if (status != Status::Generated) return status;
    }
    return Status::Generated;
}

ContactManifoldResult edge_contact(Vec3 half_a, Vec3 half_b, const Transform& pose, const Axis& axis,
                                   double sat_tolerance, double anchor_tolerance) {
    const auto support_center = [](Vec3 half, Vec3 direction, std::size_t edge) {
        Vec3 center{direction.x < 0 ? -half.x : half.x, direction.y < 0 ? -half.y : half.y,
                    direction.z < 0 ? -half.z : half.z};
        component(center, edge) = 0.0;
        return center;
    };
    Vec3 local_a = support_center(half_a, axis.normal, axis.first);
    Vec3 local_b = support_center(half_b, rotate(conjugate(pose.rotation), -axis.normal), axis.second);
    const Vec3 direction_a = basis[axis.first];
    const Vec3 direction_b = transform_direction(pose, basis[axis.second]);
    const Vec3 cross_ab = cross(direction_a, direction_b);
    const double denominator = length_squared(cross_ab);
    if (denominator <= roundoff * roundoff) return {Status::Indeterminate, {}};
    const Vec3 offset = transform_point(pose, local_b) - local_a;
    // Triple products avoid subtracting nearly equal longitudinal projections.
    // The skew-line solve still has intrinsic O(1 / sin(theta)) conditioning.
    const double parameter_a = dot(cross(offset, direction_b), cross_ab) / denominator;
    const double parameter_b = dot(cross(offset, direction_a), cross_ab) / denominator;
    if (!std::isfinite(parameter_a) || !std::isfinite(parameter_b)) return {};
    const double extent_a = component(half_a, axis.first), extent_b = component(half_b, axis.second);
    if (std::abs(parameter_a) - extent_a > roundoff * extent_a ||
        std::abs(parameter_b) - extent_b > roundoff * extent_b) {
        return {Status::Indeterminate, {}};
    }
    component(local_a, axis.first) = parameter_a;
    component(local_b, axis.second) = parameter_b;
    const Vec3 difference = transform_point(pose, local_b) - local_a;
    const double gap = dot(difference, axis.normal);
    const double gap_error = std::abs(gap - axis.gap);
    const Vec3 residual = difference - gap * axis.normal;
    if (!std::isfinite(gap_error) || !finite(residual)) return {};
    if (gap >= 0.0 || gap_error > sat_tolerance) return {Status::Indeterminate, {}};
    const Status matching = check_error(magnitude(residual), anchor_tolerance);
    if (matching != Status::Generated) return {matching, {}};
    return {Status::Generated, ContactManifold{axis.normal, {ContactPoint{local_a, local_b, gap}}, 1}};
}

using Patch = std::array<ContactPoint, Polygon::capacity>;
using PlanePoint = std::array<double, 2>;

// The reference uses cyclic clipping order, with a negative deepest separation.
ContactManifoldResult reduce_face_manifold(const Patch& points, std::size_t count, const Axis& axis) {
    const bool reference_a = axis.feature == Feature::FaceA;
    const std::size_t tangent = (axis.first + 1) % 3;
    const std::size_t bitangent = (axis.first + 2) % 3;
    const auto reference_point = [&](std::size_t index) {
        const auto& point = points[index];
        return reference_a ? point.local_point_a : point.local_point_b;
    };
    std::size_t deepest = 0;
    for (std::size_t index = 1; index < count; ++index) {
        if (points[index].separation < points[deepest].separation) {
            deepest = index;
        }
    }
    const auto collect = [&](const auto& indices) {
        ContactManifold result{axis.normal};
        for (std::size_t index : indices) {
            result.points[result.count++] = points[index];
        }
        return ContactManifoldResult{Status::Generated, result};
    };
    if (count == 1) {
        return collect(std::array{deepest});
    }
    const Vec3 origin = reference_point(deepest);
    std::array<PlanePoint, Polygon::capacity> offsets{};
    double span_u = 0, span_v = 0, scale_u = 0, scale_v = 0;
    for (std::size_t index = 0; index < count; ++index) {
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
    if (!std::isfinite(span)) return {};
    const double ulp_floor = std::numeric_limits<double>::denorm_min();
    const double err_u = std::max(eps * scale_u, ulp_floor);
    const double err_v = std::max(eps * scale_v, ulp_floor);
    const double resolution_u = 16.0 * err_u, resolution_v = 16.0 * err_v;
    if (span_u <= resolution_u && span_v <= resolution_v) {
        return collect(std::array{deepest});
    }
    if (count >= 3 && span_u > 0 && span_v > 0) {
        // A positive diagonal scaling multiplies all areas by the same factor.
        std::array<PlanePoint, Polygon::capacity> planar{};
        for (std::size_t index = 0; index < count; ++index) {
            planar[index] = {offsets[index][0] / span_u, offsets[index][1] / span_v};
        }
        // Multiply first when the span is much smaller than the coordinates,
        // so R / span alone cannot overflow before applying epsilon.
        const double delta_u = std::max(eps, err_u / span_u);
        const double delta_v = std::max(eps, err_v / span_v);
        // A nonzero span is at least one coordinate ulp. The deltas and
        // normalized determinant operands remain bounded.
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
        for (std::size_t j = 0; j < count; ++j) {
            if (j == deepest) continue;
            for (std::size_t k = j + 1; k < count; ++k) {
                if (k == deepest) continue;
                std::array tri{deepest, j, k};
                std::sort(tri.begin(), tri.end());
                const Area candidate = triangle(tri[0], tri[1], tri[2]);
                if (candidate.twice > best_tri.twice) {
                    best_tri = candidate;
                    tri_indices = tri;
                }
                for (std::size_t l = k + 1; l < count; ++l) {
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
        if (count >= 4 && best_quad.twice > best_quad.error &&
            best_quad.twice - best_tri.twice > best_quad.error + best_tri.error) {
            return collect(quad_indices);
        }
        if (best_tri.twice > best_tri.error) {
            return collect(tri_indices);
        }
    }
    // Measure the 1D support span in the original aspect ratio.
    PlanePoint direction{};
    double farthest = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const PlanePoint offset{offsets[index][0] / span, offsets[index][1] / span};
        const double distance = offset[0] * offset[0] + offset[1] * offset[1];
        if (distance > farthest) {
            farthest = distance;
            direction = offset;
        }
    }
    // Only projection order matters, so the direction need not have unit length.
    std::size_t lo = 0, hi = 0;
    double minimum = infinity, maximum = -infinity;
    for (std::size_t index = 0; index < count; ++index) {
        const double projection = (offsets[index][0] / span) * direction[0] +
                                  (offsets[index][1] / span) * direction[1];
        if (projection < minimum) {
            minimum = projection;
            lo = index;
        }
        if (projection > maximum) {
            maximum = projection;
            hi = index;
        }
    }
    const auto indistinguishable_from_deepest = [&](std::size_t index) {
        // Offsets are measured from the deepest point.
        return std::abs(offsets[index][0]) <= resolution_u && std::abs(offsets[index][1]) <= resolution_v;
    };
    if (indistinguishable_from_deepest(lo)) {
        return collect(std::array{std::min(deepest, hi), std::max(deepest, hi)});
    }
    if (indistinguishable_from_deepest(hi)) {
        return collect(std::array{std::min(lo, deepest), std::max(lo, deepest)});
    }
    std::array indices{lo, deepest, hi};
    std::sort(indices.begin(), indices.end());
    return collect(indices);
}

ContactManifoldResult face_contact(Vec3 half_a, Vec3 half_b, const Transform& pose, const Axis& axis,
                                   double anchor_tolerance) {
    const bool reference_a = axis.feature == Feature::FaceA;
    const Transform incident_to_ref = reference_a ? pose : inverse(pose);
    if (!finite(incident_to_ref.translation)) return {};

    const Vec3 ref_half = reference_a ? half_a : half_b;
    const Vec3 incident_half = reference_a ? half_b : half_a;
    const std::size_t face = axis.first;
    const Vec3 ref_direction = reference_a ? axis.normal : transform_direction(incident_to_ref, -axis.normal);
    const double ref_sign = component(ref_direction, face) < 0 ? -1.0 : 1.0;
    const Vec3 ref_normal = ref_sign * basis[face];
    const double ref_extent = component(ref_half, face);
    const auto incident_axes = axes_in(incident_to_ref);
    std::size_t incident_face = 0;
    for (std::size_t i = 1; i < basis.size(); ++i) {
        if (std::abs(dot(ref_normal, incident_axes[i])) > std::abs(dot(ref_normal, incident_axes[incident_face]))) {
            incident_face = i;
        }
    }
    const double incident_extent = component(incident_half, incident_face);
    const double incident_plane = dot(ref_normal, incident_axes[incident_face]) > 0 ? -incident_extent : incident_extent;
    const Vec3 center = incident_plane * basis[incident_face];
    const auto u = (incident_face + 1) % basis.size(), v = (incident_face + 2) % basis.size();
    const Vec3 side_u = component(incident_half, u) * basis[u];
    const Vec3 side_v = component(incident_half, v) * basis[v];
    Polygon polygon;
    // The incident quad has four distinct local corners and fits the scratch polygon.
    for (Vec3 local : {center - side_u - side_v, center + side_u - side_v,
                       center + side_u + side_v, center - side_u + side_v}) {
        const Vec3 ref = transform_point(incident_to_ref, local);
        if (!finite(ref)) return {};
        polygon.vertices[polygon.count++] = {ref, local};
    }
    // Distinct corners of an unprojected face cannot coincide under a rigid map.
    for (std::size_t i = 0; i < polygon.count; ++i) {
        for (std::size_t j = i + 1; j < polygon.count; ++j) {
            if (same(polygon.vertices[i].ref, polygon.vertices[j].ref)) return {};
        }
    }
    for (std::size_t i = 0; i < basis.size(); ++i) {
        if (i == face) continue;
        for (double sign : {1.0, -1.0}) {
            const Status status = clip(polygon, i, sign, component(ref_half, i));
            if (status != Status::Generated) return {status, {}};
        }
    }
    // The depth plane keeps zero-depth intersections on a penetrating patch.
    const Status clipped = clip(polygon, face, ref_sign, ref_extent);
    if (clipped != Status::Generated) return {clipped, {}};
    Patch points{};
    bool penetrating = false;
    for (std::size_t i = 0; i < polygon.count; ++i) {
        const auto& vertex = polygon.vertices[i];
        Vec3 ref = vertex.ref;
        const double gap = ref_sign * component(ref, face) - ref_extent;
        // Project analytically on the reference face's normal coordinate.
        component(ref, face) = ref_sign * ref_extent;
        const Status ref_status = check_tangents(ref, ref_half, face);
        if (ref_status != Status::Generated) return {ref_status, {}};
        const Status incident_normal = check_error(
            std::abs(component(vertex.incident, incident_face) - incident_plane), roundoff * incident_extent);
        if (incident_normal != Status::Generated) return {incident_normal, {}};
        const Status incident_status = check_tangents(vertex.incident, incident_half, incident_face);
        if (incident_status != Status::Generated) return {incident_status, {}};
        const ContactPoint point = reference_a ? ContactPoint{ref, vertex.incident, gap} :
                                                ContactPoint{vertex.incident, ref, gap};
        const Vec3 residual = transform_point(pose, point.local_point_b) - point.local_point_a - gap * axis.normal;
        if (!finite(residual)) return {};
        const Status matching = check_error(magnitude(residual), anchor_tolerance);
        if (matching != Status::Generated) return {matching, {}};
        penetrating |= gap < 0.0;
        points[i] = point;
    }
    if (!penetrating) return {Status::Indeterminate, {}};
    return reduce_face_manifold(points, polygon.count, axis);
}

} // namespace

ContactManifoldResult box_box_manifold(const Box& a, const Box& b, const Transform& b_to_a) {
    const Vec3 half_a = a.half_extents(), half_b = b.half_extents();
    const double scale = std::max({magnitude(half_a), magnitude(half_b), magnitude(b_to_a.translation)});
    const double anchor_tolerance = roundoff * scale;
    const double sat_tolerance = std::max(anchor_tolerance, projection_floor);
    Axis axis{Feature::FaceA, {}};
    const Status status = sat(half_a, half_b, b_to_a, sat_tolerance, axis);
    if (status != Status::Generated) return {status, {}};
    if (axis.feature == Feature::Edge) {
        return edge_contact(half_a, half_b, b_to_a, axis, sat_tolerance, anchor_tolerance);
    }
    return face_contact(half_a, half_b, b_to_a, axis, anchor_tolerance);
}

} // namespace physics::geometry::detail
