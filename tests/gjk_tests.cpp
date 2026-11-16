#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/quat.h"
#include "physics/math/mat3.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

using namespace physics::math;
using namespace physics::geometry;

namespace {

int checks = 0;
int failures = 0;

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

// Order-one fixtures use a length tolerance of 1e-12. Scaled fixtures below
// override absolute tolerance rather than hiding tiny-scale errors behind it.
bool near(double a, double b, double absolute = 1e-12, double relative = 1e-12) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= absolute + relative * std::max(std::abs(a), std::abs(b));
}
bool near(Vec3 a, Vec3 b, double absolute = 1e-12, double relative = 1e-12) {
    return near(a.x, b.x, absolute, relative) && near(a.y, b.y, absolute, relative) &&
           near(a.z, b.z, absolute, relative);
}

GJKSimplex simplex_of(std::initializer_list<Vec3> points) {
    GJKSimplex simplex;
    const Vec3 witness_b{0.3, -0.7, 0.2};
    for (Vec3 point : points) {
        simplex.vertices[simplex.count++] = {point + witness_b, witness_b, point};
    }
    return simplex;
}

void check_simplex(const GJKSimplex& simplex, Vec3 closest, double scale = 1.0) {
    check(simplex.count >= 1 && simplex.count <= 4, "simplex capacity invariant");
    double total = 0.0;
    Vec3 point{}, a{}, b{};
    for (int i = 0; i < simplex.count; ++i) {
        check(simplex.weights[i] >= 0.0 && std::isfinite(simplex.weights[i]), "nonnegative finite barycentric weights");
        total += simplex.weights[i];
        point = point + simplex.vertices[i].w * simplex.weights[i];
        a = a + simplex.vertices[i].a * simplex.weights[i];
        b = b + simplex.vertices[i].b * simplex.weights[i];
    }
    check(near(total, 1.0), "barycentric weights sum to one");
    check(near(point / scale, closest / scale), "closest point barycentric reconstruction");
    check(near((a - b) / scale, closest / scale), "witness barycentric reconstruction");
}

void expect_simplex(GJKSimplex simplex, Vec3 expected, int expected_count, bool enclosed = false) {
    const auto reduced = reduce_simplex(simplex);
    check(reduced.has_value(), "valid simplex reduction succeeds");
    if (!reduced) {
        return;
    }
    check(near(reduced->point, expected), "independently known closest simplex point");
    check(simplex.count == expected_count, "simplex reduces to expected feature");
    if (simplex.count != expected_count) {
        std::cerr << "  expected " << expected_count << " vertices, got " << simplex.count
                  << " at (" << expected.x << ", " << expected.y << ", " << expected.z << ")\n";
    }
    check(reduced->origin_enclosed == enclosed, "strict enclosure classification");
    check_simplex(simplex, reduced->point);
}

void test_simplexes() {
    expect_simplex(simplex_of({{2.0, -1.0, 3.0}}), {2.0, -1.0, 3.0}, 1);
    expect_simplex(simplex_of({{2.0, 1.0, 1.0}, {4.0, 2.0, 1.0}}), {2.0, 1.0, 1.0}, 1);
    expect_simplex(simplex_of({{4.0, 2.0, 1.0}, {2.0, 1.0, 1.0}}), {2.0, 1.0, 1.0}, 1);
    expect_simplex(simplex_of({{-1.0, 2.0, 1.0}, {3.0, 0.0, 1.0}}), {0.6, 1.2, 1.0}, 2);
    expect_simplex(simplex_of({{1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}}), {1.0, 2.0, 3.0}, 1);
    expect_simplex(simplex_of({{3.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 3.0}}), {1.0, 1.0, 1.0}, 3);
    expect_simplex(simplex_of({{1.0, 1.0, 1.0}, {3.0, 1.0, 2.0}, {1.0, 3.0, 2.0}}), {1.0, 1.0, 1.0}, 1);
    expect_simplex(simplex_of({{-1.0, 2.0, 1.0}, {3.0, 0.0, 1.0}, {2.0, 4.0, 3.0}}), {0.6, 1.2, 1.0}, 2);
    expect_simplex(simplex_of({{-2.0, 1.0, 1.0}, {2.0, 1.0, 1.0}, {4.0, 1.0, 1.0}}), {0.0, 1.0, 1.0}, 2);
    expect_simplex(simplex_of({{1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}), {1.0, 1.0, 1.0}, 1);
    expect_simplex(simplex_of({{2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 6.0}, {-1.0, -1.0, -1.0}}), {}, 4, true);
    expect_simplex(simplex_of({{3.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 3.0}, {4.0, 4.0, 4.0}}), {1.0, 1.0, 1.0}, 3);
    expect_simplex(simplex_of({{-2.0, -1.0, 2.0}, {2.0, -1.0, 2.0}, {2.0, 3.0, 2.0}, {-2.0, 3.0, 2.0}}), {0.0, 0.0, 2.0}, 3);
    // The third vertex and edge midpoint have equal rounded distance; the
    // earlier vertex feature wins this numerically degenerate tie.
    expect_simplex(simplex_of({{-1.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1e-16, 1.0}}), {0.0, 0.0, 1.0}, 1);
    auto thin = simplex_of({{1.0, 1.0, 1e-16}, {-1.0, 1.0, -1e-16},
                            {1.0, -1.0, -1e-16}, {-1.0, -1.0, 1e-16}});
    const auto thin_result = reduce_simplex(thin);
    check(thin_result && !thin_result->origin_enclosed && thin.count < 4, "nearly coplanar tetrahedron is not certified enclosing");
    auto boundary = simplex_of({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {-1.0, -1.0, 0.0}, {0.0, 0.0, 1.0}});
    const auto boundary_result = reduce_simplex(boundary);
    check(boundary_result && !boundary_result->origin_enclosed && near(boundary_result->point, {}), "origin on tetrahedron face is not strict enclosure");

    for (double scale : {1e-100, 1e100}) {
        GJKSimplex scaled;
        for (Vec3 p : {Vec3{3.0, 0.0, 0.0}, Vec3{0.0, 3.0, 0.0}, Vec3{0.0, 0.0, 3.0}}) {
            scaled.vertices[scaled.count++] = {p * scale, {}, p * scale};
        }
        const auto result = reduce_simplex(scaled);
        check(result && near(result->point / scale, {1.0, 1.0, 1.0}), "scale-independent triangle reduction");
        if (result) {
            check_simplex(scaled, result->point, scale);
        }
    }
    auto tied = simplex_of({{1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}});
    tied.vertices[1].a = {9.0, 9.0, 9.0};
    tied.vertices[1].b = tied.vertices[1].a - tied.vertices[1].w;
    const auto tied_result = reduce_simplex(tied);
    check(tied_result && tied.count == 1 && near(tied.vertices[0].a, {1.3, 1.3, 3.2}), "duplicate ties retain first witness deterministically");
    GJKSimplex empty;
    check(!reduce_simplex(empty), "empty simplex rejected");
    empty.count = 5;
    check(!reduce_simplex(empty), "oversized simplex rejected before indexing");
    auto nonfinite = simplex_of({{1.0, 0.0, 0.0}});
    nonfinite.vertices[0].w.x = std::numeric_limits<double>::infinity();
    check(!reduce_simplex(nonfinite), "nonfinite simplex rejected");
    auto poisoned = simplex_of({{-1.0, 2.0, 1.0}, {3.0, 0.0, 1.0}});
    poisoned.vertices[3].w = {std::numeric_limits<double>::infinity(), 0.0, 0.0};
    poisoned.weights[3] = std::numeric_limits<double>::quiet_NaN();
    const auto poison_result = reduce_simplex(poisoned);
    check(poison_result && near(poison_result->point, {0.6, 1.2, 1.0}), "inactive vertices and weights do not affect reduction");
    for (double scale : {1e-300, 1e300}) {
        GJKSimplex segment;
        segment.count = 2;
        segment.vertices[0] = {{-scale, 0.0, 0.0}, {}, {-scale, 0.0, 0.0}};
        segment.vertices[1] = {{scale, 0.0, 0.0}, {}, {scale, 0.0, 0.0}};
        const auto result = reduce_simplex(segment);
        check(result && result->point.x == 0.0 && segment.count == 2, "segment projection avoids squared-length overflow and underflow");
    }
}

void test_random_simplexes() {
    std::mt19937_64 random{0x53494d504c4558};
    std::uniform_real_distribution<double> component{-2.0, 2.0};
    for (int trial = 0; trial < 400; ++trial) {
        GJKSimplex simplex;
        simplex.count = 1 + trial % 4;
        for (int i = 0; i < simplex.count; ++i) {
            const Vec3 p{component(random), component(random), component(random)};
            simplex.vertices[i] = {p, {}, p};
        }
        const GJKSimplex original = simplex;
        const auto closest = reduce_simplex(simplex);
        check(closest.has_value(), "random finite simplex reduces");
        if (!closest) {
            continue;
        }
        check_simplex(simplex, closest->point);
        // This variational inequality is necessary and sufficient for the
        // closest point on a convex hull. It independently certifies all
        // feature choices without comparing against another simplex solver.
        for (int i = 0; i < original.count; ++i) {
            check(dot(closest->point, original.vertices[i].w - closest->point) >= -1e-11,
                  "reduced simplex satisfies convex closest-point optimality");
        }
    }
}

Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    if (!q) {
        std::cerr << "FAIL: rotation fixture\n";
        std::exit(EXIT_FAILURE);
    }
    return *q;
}

void check_query(const GJKResult& result, double expected, double scale) {
    const bool separated = expected > 0.0;
    const bool status_ok = separated ? result.status == GJKStatus::Separated :
        (result.status == GJKStatus::WithinTolerance || result.status == GJKStatus::OriginEnclosed);
    check(status_ok, "analytical query has appropriate success status");
    if (!status_ok) {
        std::cerr << "  status=" << static_cast<int>(result.status) << " iterations=" << result.iterations
                  << " distance=" << result.distance << " expected=" << expected
                  << " bounds=[" << result.lower_bound << ", " << result.upper_bound << "]\n";
        return;
    }
    check(result.iterations > 0 && result.iterations <= 128, "query respects iteration budget");
    const double rounding = 4096.0 * std::numeric_limits<double>::epsilon() * scale;
    check(result.lower_bound >= 0.0 && result.lower_bound <= result.upper_bound,
          "ordered nonnegative distance bounds");
    check(result.lower_bound <= expected + rounding && expected <= result.upper_bound + rounding,
          "distance bounds contain independent reference");
    check(near(result.distance / scale, expected / scale, 1e-10, 3e-8), "distance matches independent reference");
    check_simplex(result.simplex, result.point_a - result.point_b, scale);
    if (separated) {
        check(result.normal && near(length(*result.normal), 1.0), "separated normal is unit");
        check(near(length(result.point_b - result.point_a) / scale, result.distance / scale), "distance is witness separation");
        if (result.normal) {
            check(near(*result.normal, (result.point_b - result.point_a) / result.distance), "normal points from A toward B");
        }
        // Caller-supplied scale bounds the geometry scale for these fixtures.
        const double effective_accuracy = 1e-8 * result.upper_bound +
            1024.0 * std::numeric_limits<double>::epsilon() * scale;
        check(result.upper_bound - result.lower_bound <= effective_accuracy,
              "separated result has converged distance bounds");
    } else {
        check(result.distance == 0.0 && !result.normal, "zero-distance result never fabricates a normal");
        if (result.status == GJKStatus::OriginEnclosed) {
            check(result.simplex.count == 4, "strict enclosure retains four original support vertices");
            for (int opposite = 0; opposite < 4; ++opposite) {
                std::array<Vec3, 3> face{};
                int index = 0;
                for (int i = 0; i < 4; ++i) {
                    if (i != opposite) {
                        face[index++] = result.simplex.vertices[i].w / scale;
                    }
                }
                const Vec3 normal = cross(face[1] - face[0], face[2] - face[0]);
                const double origin_side = dot(normal, -face[0]);
                const double vertex_side = dot(normal, result.simplex.vertices[opposite].w / scale - face[0]);
                check(origin_side != 0.0 && vertex_side != 0.0 && (origin_side > 0.0) == (vertex_side > 0.0),
                      "strict enclosure independently satisfies every tetrahedron face half-space");
            }
        }
    }
}

void test_analytical_queries() {
    const ConvexShape sphere = Sphere{1.0};
    check_query(gjk_distance(sphere, sphere, {{3.0, 4.0, 0.0}, rotation({1.0, 2.0, 3.0}, 0.7)}), 3.0, 5.0);
    check_query(gjk_distance(sphere, sphere, {{2.0, 0.0, 0.0}, {}}), 0.0, 2.0);
    check_query(gjk_distance(sphere, sphere, {{1.2, 0.2, 0.0}, {}}), 0.0, 2.0);
    check_query(gjk_distance(sphere, sphere, {}), 0.0, 1.0);
    const ConvexShape box = Box{{2.0, 3.0, 4.0}};
    check_query(gjk_distance(sphere, box, {{0.2, -0.3, 0.1}, rotation({1.0, 2.0, 3.0}, 0.8)}), 0.0, 4.0);
    const ConvexShape unit_box = Box{{1.0, 1.0, 1.0}};
    check_query(gjk_distance(unit_box, unit_box, {{4.0, 5.0, 6.0}, {}}), std::sqrt(29.0), 6.0);
    check_query(gjk_distance(unit_box, unit_box, {{2.0, 0.0, 0.0}, {}}), 0.0, 2.0);
    check_query(gjk_distance(unit_box, unit_box, {{0.3, -0.4, 0.5}, rotation({1.0, 2.0, 3.0}, 0.6)}), 0.0, 1.0);
    const ConvexShape capsule = Capsule{0.5, 2.0};
    check_query(gjk_distance(capsule, sphere, {{3.0, 0.4, 0.0}, rotation({2.0, 1.0, -1.0}, 0.4)}), 1.5, 3.0);
    check_query(gjk_distance(capsule, sphere, {{0.0, 5.0, 0.0}, {}}), 1.5, 5.0);
    check_query(gjk_distance(capsule, unit_box, {{4.0, 0.3, 0.0}, {}}), 2.5, 4.0);
    check_query(gjk_distance(capsule, capsule, {{3.0, 0.0, 0.0}, rotation({1.0, 0.0, 0.0}, 1.5707963267948966)}), 2.0, 3.0);
    check_query(gjk_distance(capsule, capsule, {{0.3, 0.0, 0.0}, rotation({1.0, 0.0, 0.0}, 0.8)}), 0.0, 2.5);
    check_query(gjk_distance(Capsule{0.5, 0.0}, sphere, {{3.0, 0.0, 0.0}, {}}), 1.5, 3.0);
    for (double scale : {1e-100, 1e-6, 1.0, 1e6, 1e100}) {
        const ConvexShape a = Sphere{scale}, b = Sphere{2.0 * scale};
        check_query(gjk_distance(a, b, {{3.0 * scale, 4.0 * scale, 0.0}, {}}), 2.0 * scale, 5.0 * scale);
        const ConvexShape scaled_box = Box{{scale, 2.0 * scale, 3.0 * scale}};
        check_query(gjk_distance(scaled_box, scaled_box, {{4.0 * scale, 0.0, 0.0}, {}}), 2.0 * scale, 4.0 * scale);
    }
    check_query(gjk_distance(Box{{1e-6, 2.0, 3.0}}, sphere, {{2.0, 0.4, 0.2}, {}}), 0.999999, 3.0);
    // A resolvable small gap is separated; gaps below the explicit proximity
    // threshold, shallow penetration, and deep overlap are zero-distance cases.
    check_query(gjk_distance(sphere, sphere, {{2.0 + 1e-9, 0.0, 0.0}, {}}), 1e-9, 2.1);
    check_query(gjk_distance(sphere, sphere, {{2.0 + 1e-14, 0.0, 0.0}, {}}), 0.0, 2.1);
    check_query(gjk_distance(sphere, sphere, {{2.0 - 1e-12, 0.0, 0.0}, {}}), 0.0, 2.1);
}

double point_box_distance(Vec3 point, Vec3 h) {
    return length({std::max(0.0, std::abs(point.x) - h.x),
                   std::max(0.0, std::abs(point.y) - h.y),
                   std::max(0.0, std::abs(point.z) - h.z)});
}

double point_segment_distance(Vec3 point, Vec3 start, Vec3 end) {
    const Vec3 edge = end - start;
    const double t = std::clamp(dot(point - start, edge) / dot(edge, edge), 0.0, 1.0);
    return length(point - (start + edge * t));
}

// Independent reference: squared distance to a convex set along a segment is
// convex. Fixed 128-step interval minimization resolves moderate unit-scale
// test fixtures to floating-point accuracy, without simplex/support iteration.
template<class Function>
double segment_minimum(Vec3 start, Vec3 end, Function distance) {
    double lo = 0.0, hi = 1.0;
    for (int step = 0; step < 128; ++step) {
        const double left = (2.0 * lo + hi) / 3.0, right = (lo + 2.0 * hi) / 3.0;
        if (distance(start + (end - start) * left) < distance(start + (end - start) * right)) {
            hi = right;
        } else {
            lo = left;
        }
    }
    return std::min({distance(start), distance(end), distance(start + (end - start) * (0.5 * (lo + hi)))});
}

void test_random_references() {
    std::mt19937_64 random{0x474a4b};
    std::uniform_real_distribution<double> component{-1.0, 1.0};
    for (int trial = 0; trial < 60; ++trial) {
        const Vec3 center{(trial < 30 ? 0.5 : 4.0) + component(random), 2.0 * component(random), 2.0 * component(random)};
        const Quat orientation = rotation({1.0 + component(random), 0.3 + component(random), 0.7}, component(random));
        const Transform relative{center, orientation};
        const double radius = 0.3 + 0.2 * (component(random) + 1.0);
        const Vec3 h{0.7, 1.1, 0.6};
        const ConvexShape sphere = Sphere{radius}, box = Box{h}, capsule = Capsule{0.4, 1.3};
        const double sphere_box = std::max(0.0, point_box_distance(transform_point(inverse(relative), {}), h) - radius);
        check_query(gjk_distance(sphere, box, relative), sphere_box, 6.0);
        const double capsule_sphere = std::max(0.0, point_segment_distance(center, {0.0, -1.3, 0.0}, {0.0, 1.3, 0.0}) - 0.4 - radius);
        check_query(gjk_distance(capsule, sphere, relative), capsule_sphere, 6.0);
        const Vec3 segment_start = transform_point(relative, {0.0, -1.3, 0.0});
        const Vec3 segment_end = transform_point(relative, {0.0, 1.3, 0.0});
        const double capsule_box = std::max(0.0, segment_minimum(segment_start, segment_end,
            [h](Vec3 p) { return point_box_distance(p, h); }) - 0.4);
        check_query(gjk_distance(box, capsule, relative), capsule_box, 6.0);
        const double capsules = std::max(0.0, segment_minimum(segment_start, segment_end,
            [](Vec3 p) { return point_segment_distance(p, {0.0, -1.3, 0.0}, {0.0, 1.3, 0.0}); }) - 0.8);
        check_query(gjk_distance(capsule, capsule, relative), capsules, 6.0);
        const auto forward = gjk_distance(sphere, box, relative);
        const auto reverse = gjk_distance(box, sphere, inverse(relative));
        check_query(reverse, sphere_box, 6.0);
        check(near(forward.distance, reverse.distance, 1e-7, 1e-7), "random shape-order distance symmetry");
        const Mat3 r = to_mat3(orientation);
        const double extent_x = 0.5 * std::abs(r(0, 0)) + 0.7 * std::abs(r(0, 1)) + 0.9 * std::abs(r(0, 2));
        check_query(gjk_distance(Box{{1.0, 5.0, 5.0}}, Box{{0.5, 0.7, 0.9}}, {{4.0, 0.0, 0.0}, orientation}),
                    3.0 - extent_x, 5.0);
    }
}

void test_invariance_and_termination() {
    const std::array<ConvexShape, 3> shapes{Sphere{0.7}, Box{{0.8, 1.2, 0.6}}, Capsule{0.4, 1.1}};
    const Transform world_a{{1.0, -2.0, 3.0}, rotation({1.0, 2.0, -1.0}, 0.6)};
    const Transform world_b{{6.0, 1.0, -2.0}, rotation({-1.0, 2.0, 3.0}, -0.7)};
    const Transform common{{3.0, 4.0, -2.0}, rotation({2.0, -1.0, 1.0}, 0.8)};
    const Transform relative = inverse(world_a) * world_b;
    const Transform moved = inverse(common * world_a) * (common * world_b);
    const Transform shift{{5.0, -3.0, 2.0}, {}};
    const Transform translated = inverse(shift * world_a) * (shift * world_b);
    for (const ConvexShape& a : shapes) {
        for (const ConvexShape& b : shapes) {
            const auto result = gjk_distance(a, b, relative);
            const auto moved_result = gjk_distance(a, b, moved);
            const auto shifted_result = gjk_distance(a, b, translated);
            const auto swapped = gjk_distance(b, a, inverse(relative));
            const auto repeated = gjk_distance(a, b, relative);
            check(result.status == GJKStatus::Separated && moved_result.status == GJKStatus::Separated &&
                  shifted_result.status == GJKStatus::Separated && swapped.status == GJKStatus::Separated,
                  "all ordered pairs converge under nontrivial transforms");
            check(near(result.distance, moved_result.distance, 1e-7, 1e-7) &&
                  near(result.distance, shifted_result.distance, 1e-7, 1e-7), "common rigid and translation invariance");
            check(near(result.distance, swapped.distance, 1e-7, 1e-7), "all-pair distance symmetry");
            check(result.status == repeated.status && result.iterations == repeated.iterations &&
                  result.distance == repeated.distance && near(result.point_a, repeated.point_a) && near(result.point_b, repeated.point_b),
                  "repeated queries are deterministic");
        }
    }
    // Strictly convex spheres give unique witnesses, making swap ordering
    // independently checkable without assuming unique box/capsule features.
    const auto forward = gjk_distance(shapes[0], shapes[0], relative);
    const auto reverse = gjk_distance(shapes[0], shapes[0], inverse(relative));
    check(near(forward.point_a, transform_point(relative, reverse.point_b)) &&
          near(forward.point_b, transform_point(relative, reverse.point_a)), "swapping shapes reverses witness ownership");
    GJKOptions options;
    options.max_iterations = 0;
    auto result = gjk_distance(shapes[0], shapes[1], relative, options);
    check(result.status == GJKStatus::NoConvergence && result.iterations == 0 && !result.normal && std::isnan(result.distance),
          "zero budget is explicit nonconvergence without a distance");
    options.max_iterations = 1;
    result = gjk_distance(shapes[0], shapes[1], relative, options);
    check(result.status == GJKStatus::NoConvergence && result.iterations == 1 && !result.normal,
          "insufficient budget cannot be reported as separation");
    options.max_iterations = 2;
    result = gjk_distance(Sphere{1.0}, Sphere{1.0}, {{1.0, 0.0, 0.0}, {}}, options);
    check(result.status == GJKStatus::WithinTolerance && result.iterations == 2,
          "last permitted support point is reduced before reporting exhaustion");
    options = {};
    options.relative_proximity_tolerance = 0.0;
    result = gjk_distance(Sphere{1.0}, Sphere{1.0}, {{2.0, 0.0, 0.0}, {}}, options);
    check(result.status == GJKStatus::NoConvergence && !result.normal, "unresolved zero-distance accuracy request is not separation");
    options.relative_distance_tolerance = -1.0;
    result = gjk_distance(shapes[0], shapes[1], relative, options);
    check(result.status == GJKStatus::NumericalFailure && std::isnan(result.distance) && !result.normal,
          "invalid tolerance rejected explicitly");
    options = {};
    options.relative_distance_tolerance = std::numeric_limits<double>::quiet_NaN();
    result = gjk_distance(shapes[0], shapes[1], relative, options);
    check(result.status == GJKStatus::NumericalFailure && std::isnan(result.distance), "nonfinite tolerance is numerical failure");
    options = {};
    options.max_iterations = -1;
    result = gjk_distance(shapes[0], shapes[1], relative, options);
    check(result.status == GJKStatus::NumericalFailure && result.iterations == 0, "negative iteration limit rejected");
    result = gjk_distance(shapes[0], shapes[1], {{std::numeric_limits<double>::infinity(), 0.0, 0.0}, {}});
    check(result.status == GJKStatus::NumericalFailure && std::isnan(result.lower_bound), "nonfinite transform never yields valid distance bounds");
    const double huge = std::numeric_limits<double>::max();
    result = gjk_distance(Sphere{huge}, Sphere{huge}, {{huge, 0.0, 0.0}, {}});
    check(result.status == GJKStatus::NumericalFailure && std::isnan(result.upper_bound), "unrepresentable arithmetic is numerical failure");
}

} // namespace

int main() {
    test_simplexes();
    test_random_simplexes();
    test_analytical_queries();
    test_random_references();
    test_invariance_and_termination();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
