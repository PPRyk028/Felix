#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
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
#include <new>
#include <random>
#include <string_view>
#include <type_traits>
#include <variant>

namespace {
std::size_t allocations = 0;
}
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BURO_TEST_ASAN
#endif
#endif
#ifndef BURO_TEST_ASAN
void *operator new(std::size_t size) {
    ++allocations;
    if (void *p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}
void *operator new[](std::size_t size) {
    return ::operator new(size);
}
void operator delete(void *p) noexcept {
    std::free(p);
}
void operator delete[](void *p) noexcept {
    std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}
#endif

using namespace physics::math;
using namespace physics::geometry;

namespace {
int checks = 0, failures = 0;
void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    if (!q) {
        std::exit(EXIT_FAILURE);
    }
    return *q;
}

// Independent projection formulas, no support_minkowski or EPA internals.
double radius_on_axis(const ConvexShape &shape, Vec3 n) {
    return std::visit(
        [n](const auto &value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, Sphere>) {
                return value.radius() * length(n);
            } else if constexpr (std::is_same_v<T, Capsule>) {
                return value.radius() * length(n) + value.half_length() * std::abs(n.y);
            } else {
                const Vec3 h = value.half_extents();
                return h.x * std::abs(n.x) + h.y * std::abs(n.y) + h.z * std::abs(n.z);
            }
        },
        shape);
}
double directional_depth(const ConvexShape &a, const ConvexShape &b, const Transform &t, Vec3 n) {
    return radius_on_axis(a, n) + radius_on_axis(b, rotate(conjugate(t.rotation), n)) - dot(n, t.translation);
}

PenetrationResult verify(const ConvexShape &a, const ConvexShape &b, const Transform &t, double expected,
                         const PenetrationOptions &options = {}) {
    const auto result = epa_penetration(a, b, t, options);
    check(result.status == PenetrationStatus::Penetrating && result.stage == PenetrationStage::Reconstruction &&
              result.geometry,
          "analytic overlap completes the public query with validated geometry");
    if (!result.geometry) {
        std::cerr << "  status=" << static_cast<int>(result.status) << " stage=" << static_cast<int>(result.stage)
                  << " expected=" << expected << " t=" << t.translation.x << ',' << t.translation.y << ','
                  << t.translation.z << '\n';
        return result;
    }
    const auto &g = *result.geometry;
    const double scale = std::max({g.estimated_depth, length(g.point_a), length(g.point_b)});
    const double roundoff = 128.0 * std::numeric_limits<double>::epsilon() * scale;
    check(std::isfinite(g.estimated_depth) && g.estimated_depth > 0.0 && std::isfinite(g.uncertainty) &&
              g.uncertainty > 0.0 && std::abs(length(g.normal) - 1.0) < 64.0 * std::numeric_limits<double>::epsilon(),
          "finite positive depth and unit normal");
    check(length((g.point_a - g.point_b) / scale - g.normal * (g.estimated_depth / scale)) <= g.uncertainty / scale,
          "approximate witness difference equals estimated depth times returned normal within output uncertainty");
    check(g.minimum_depth_lower_bound <= expected + roundoff && expected <= g.minimum_depth_upper_bound + roundoff,
          "independent minimum translation depth lies in padded interval");
    const double requested = options.absolute_tolerance + options.relative_tolerance * g.minimum_depth_upper_bound;
    check(g.minimum_depth_lower_bound >= 0.0 && g.minimum_depth_lower_bound <= g.minimum_depth_upper_bound &&
              g.minimum_depth_upper_bound - g.minimum_depth_lower_bound <= requested,
          "actual requested depth accuracy is preserved");
    check(g.estimated_depth + g.uncertainty >= g.minimum_depth_lower_bound &&
              g.estimated_depth - g.uncertainty <= g.minimum_depth_upper_bound,
          "nominal face estimate is interval-compatible without clamping");
    const double direction = directional_depth(a, b, t, g.normal);
    check(g.minimum_depth_upper_bound <= g.normal_separation_upper_bound &&
              direction <= g.normal_separation_upper_bound + roundoff &&
              g.normal_separation_upper_bound - direction <= 2.0 * g.uncertainty,
          "directional bound agrees with independent analytic projections and preserves best global upper bound");
    Transform moved = t;
    const double displacement = g.normal_separation_upper_bound + std::max(1e-7 * scale, 16.0 * g.uncertainty);
    moved.translation = moved.translation + g.normal * displacement;
    check(directional_depth(a, b, moved, g.normal) < -roundoff,
          "moving B positively beyond directional bound gives an independent strict separating plane");
    return result;
}

// Independent OBB SAT, including cross-edge axes. Radius sums minus center
// distance compute the required translation correctly even for containment.
struct SAT {
    double depth;
    int axis;
};
SAT box_sat(Vec3 ha, Vec3 hb, const Transform &t) {
    const std::array<Vec3, 3> a{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    const std::array<Vec3, 3> b{rotate(t.rotation, a[0]), rotate(t.rotation, a[1]), rotate(t.rotation, a[2])};
    std::array<Vec3, 15> axes{};
    std::copy(a.begin(), a.end(), axes.begin());
    std::copy(b.begin(), b.end(), axes.begin() + 3);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            axes[6 + 3 * i + j] = cross(a[i], b[j]);
        }
    }
    SAT best{std::numeric_limits<double>::infinity(), -1};
    const std::array<double, 3> ea{ha.x, ha.y, ha.z}, eb{hb.x, hb.y, hb.z};
    for (int k = 0; k < 15; ++k) {
        const double magnitude = length(axes[k]);
        if (magnitude <= 64.0 * std::numeric_limits<double>::epsilon()) {
            continue;
        }
        const Vec3 n = axes[k] / magnitude;
        double width = 0.0;
        for (int j = 0; j < 3; ++j) {
            width += ea[j] * std::abs(dot(n, a[j])) + eb[j] * std::abs(dot(n, b[j]));
        }
        const double depth = width - std::abs(dot(n, t.translation));
        if (depth < best.depth) {
            best = {depth, k};
        }
    }
    return best;
}
double sphere_box(double radius, Vec3 h, const Transform &box_to_sphere) {
    const Vec3 p = transform_point(inverse(box_to_sphere), {});
    const Vec3 outside{std::max(0.0, std::abs(p.x) - h.x), std::max(0.0, std::abs(p.y) - h.y),
                       std::max(0.0, std::abs(p.z) - h.z)};
    return length(outside) > 0.0 ? radius - length(outside)
                                 : radius + std::min({h.x - std::abs(p.x), h.y - std::abs(p.y), h.z - std::abs(p.z)});
}
double point_segment(Vec3 p, double h) {
    return length(p - Vec3{0.0, std::clamp(p.y, -h, h), 0.0});
}
double segments(Vec3 p, Vec3 q, Vec3 r, Vec3 s) {
    const Vec3 u = q - p, v = s - r, delta = p - r;
    const double a = dot(u, u), b = dot(u, v), c = dot(u, delta), e = dot(v, v), f = dot(v, delta), det = a * e - b * b;
    double x =
        det > 64.0 * std::numeric_limits<double>::epsilon() * a * e ? std::clamp((b * f - c * e) / det, 0.0, 1.0) : 0.0;
    double y = (b * x + f) / e;
    if (y < 0.0) {
        y = 0.0;
        x = std::clamp(-c / a, 0.0, 1.0);
    } else if (y > 1.0) {
        y = 1.0;
        x = std::clamp((b - c) / a, 0.0, 1.0);
    }
    return length(p + u * x - r - v * y);
}
// Capsule center lies inside the box. Box+segment is a zonotope whose facet
// normals are generator cross-products; adding a ball increases offsets by r.
double contained_capsule_box(double radius, double h, Vec3 box, const Transform &capsule_to_box) {
    const std::array<Vec3, 4> axes{Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1},
                                   rotate(capsule_to_box.rotation, {0, 1, 0})};
    const std::array<double, 4> extents{box.x, box.y, box.z, h};
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const Vec3 cross_axis = cross(axes[i], axes[j]);
            const double magnitude = length(cross_axis);
            if (magnitude <= 64.0 * std::numeric_limits<double>::epsilon()) {
                continue;
            }
            const Vec3 n = cross_axis / magnitude;
            double width = 0.0;
            for (int k = 0; k < 4; ++k) {
                width += extents[k] * std::abs(dot(n, axes[k]));
            }
            best = std::min(best, width - std::abs(dot(n, capsule_to_box.translation)));
        }
    }
    return radius + best;
}

void analytical_tests() {
    for (const auto radii : {std::array<double, 2>{1.0, 1.0}, std::array<double, 2>{1.4, 0.6}}) {
        const ConvexShape a = Sphere{radii[0]}, b = Sphere{radii[1]};
        for (Vec3 t : {Vec3{}, Vec3{0.2, 0.1, -0.3}, Vec3{1.999, 0, 0}, Vec3{1.9999, 0, 0}}) {
            const Transform relative{t, rotation({1, 2, 3}, 0.7)};
            verify(a, b, relative, 2.0 - length(t));
        }
    }
    const ConvexShape sphere = Sphere{0.75}, box = Box{{1, 1, 1}}, capsule = Capsule{0.5, 1.3};
    for (Vec3 t : {Vec3{1.4, 0, 0}, Vec3{1.3, 1.3, 0}, Vec3{1.25, 1.25, 1.25}, Vec3{}}) {
        verify(sphere, box, {t, {}}, sphere_box(0.75, {1, 1, 1}, {t, {}}));
    }
    const Transform rotated{{-0.8, 0.2, 0.1}, rotation({1, 2, -1}, 0.8)};
    verify(sphere, box, rotated, sphere_box(0.75, {1, 1, 1}, rotated));
    const ConvexShape small_sphere = Sphere{0.4};
    for (Vec3 t : {Vec3{0.6, 0.3, 0}, Vec3{0, 1.9, 0}, Vec3{}}) {
        verify(capsule, small_sphere, {t, {}}, 0.9 - point_segment(t, 1.3));
    }
    const ConvexShape little_box = Box{{0.6, 0.7, 0.8}}, other_capsule = Capsule{0.4, 0.6};
    for (Vec3 t : {Vec3{1, 0, 0}, Vec3{0, 2.3, 0}, Vec3{}}) {
        verify(capsule, little_box, {t, {}}, sphere_box(0.5, {0.6, 2.0, 0.8}, {t, {}}));
    }
    for (Vec3 t : {Vec3{0.6, 0.3, 0}, Vec3{0, 2.4, 0}, Vec3{}}) {
        verify(capsule, other_capsule, {t, {}}, 0.9 - point_segment(t, 1.9));
    }
    verify(box, box, {{0.6, 0.2, 0.1}, {}}, 1.4);
    verify(box, box, {}, 2.0);
    const ConvexShape outer = Box{{2, 3, 4}}, inner = Box{{0.4, 0.6, 0.8}};
    const Transform contained{{0.1, 0.2, 0.1}, {}};
    verify(outer, inner, contained, box_sat({2, 3, 4}, {0.4, 0.6, 0.8}, contained).depth);
    std::mt19937_64 random{0x534154};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    int cross_axis_cases = 0;
    for (int i = 0; i < 30; ++i) {
        const Vec3 ha{1.5, 0.45, 0.35}, hb{0.4, 1.4, 0.3};
        const Transform t{{0.4 * unit(random), 0.4 * unit(random), 0.4 * unit(random)},
                          rotation({0.6 + unit(random), 0.8 + unit(random), 0.7}, unit(random))};
        const auto ref = box_sat(ha, hb, t);
        cross_axis_cases += ref.axis >= 6 ? 1 : 0;
        const auto result = verify(Box{ha}, Box{hb}, t, ref.depth);
        if (result.geometry) {
            Transform moved = t;
            moved.translation =
                moved.translation + result.geometry->normal * (result.geometry->normal_separation_upper_bound + 1e-6);
            check(box_sat(ha, hb, moved).depth < 0.0,
                  "independent SAT confirms directional separation including cross-edge cases");
        }
    }
    check(cross_axis_cases > 0, "SAT coverage contains edge-cross-axis minimum depths");
}

void random_tests() {
    std::mt19937_64 random{0x333c2026};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    const std::array<ConvexShape, 3> shapes{Sphere{1.0}, Box{{1.2, 1.0, 0.8}}, Capsule{0.7, 1.0}};
    int successes = 0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            for (int trial = 0; trial < 8; ++trial) {
                const Transform t{{0.25 * unit(random), 0.25 * unit(random), 0.25 * unit(random)},
                                  rotation({0.7, 0.3, 1}, unit(random))};
                double reference = 0.0;
                if (a == 0 && b == 0) {
                    reference = 2.0 - length(t.translation);
                } else if (a == 0 && b == 1) {
                    reference = sphere_box(1.0, {1.2, 1.0, 0.8}, t);
                } else if (a == 1 && b == 0) {
                    reference = sphere_box(1.0, {1.2, 1.0, 0.8}, inverse(t));
                } else if (a == 1 && b == 1) {
                    reference = box_sat({1.2, 1.0, 0.8}, {1.2, 1.0, 0.8}, t).depth;
                } else if (a == 2 && b == 0) {
                    reference = 1.7 - point_segment(t.translation, 1.0);
                } else if (a == 0 && b == 2) {
                    reference = 1.7 - point_segment(inverse(t).translation, 1.0);
                } else if (a == 1 && b == 2) {
                    reference = contained_capsule_box(0.7, 1.0, {1.2, 1.0, 0.8}, t);
                } else if (a == 2 && b == 1) {
                    reference = contained_capsule_box(0.7, 1.0, {1.2, 1.0, 0.8}, inverse(t));
                } else {
                    reference = 1.4 - segments({0, -1, 0}, {0, 1, 0}, transform_point(t, {0, -1, 0}),
                                               transform_point(t, {0, 1, 0}));
                }
                const auto result = verify(shapes[a], shapes[b], t, reference);
                successes += result.geometry ? 1 : 0;
            }
        }
    }
    std::cout << "Independent randomized overlaps: " << successes << "/72 converged\n";
    check(successes == 72, "meaningful success rate across all nine ordered shape pairs");
}

void failure_tests() {
    const ConvexShape sphere = Sphere{1.0}, box = Box{{1, 1, 1}};
    const auto expect = [&](const PenetrationResult &result, PenetrationStatus status, PenetrationStage stage) {
        check(result.status == status && result.stage == stage && !result.geometry,
              "failure propagates status and stage without geometry");
        if (result.status != status || result.stage != stage) {
            std::cerr << "  actual=" << static_cast<int>(result.status) << '/' << static_cast<int>(result.stage)
                      << " expected=" << static_cast<int>(status) << '/' << static_cast<int>(stage) << '\n';
        }
    };
    const auto before = allocations;
    const auto separated = epa_penetration(sphere, sphere, {{3, 0, 0}, {}});
    const auto after = allocations;
    expect(separated, PenetrationStatus::Separated, PenetrationStage::GJK);
    check(before == after, "separated public query never allocates EPA workspace");
    expect(epa_penetration(box, box, {{3, 0, 0}, {}}), PenetrationStatus::Separated, PenetrationStage::GJK);
    expect(epa_penetration(sphere, box, {{3, 0, 0}, {}}), PenetrationStatus::Separated, PenetrationStage::GJK);
    for (double t : {2.0, 2.0 + 1e-14, 2.0 - 1e-14}) {
        const auto result = epa_penetration(sphere, sphere, {{t, 0, 0}, {}});
        check(result.status != PenetrationStatus::Penetrating && !result.geometry,
              "exact and unresolved near contact cannot fabricate penetration");
    }
    expect(epa_penetration(sphere, sphere, {{2, 0, 0}, {}}), PenetrationStatus::CapacityExceeded,
           PenetrationStage::Seed);
    expect(epa_penetration(box, box, {{2, 0, 0}, {}}), PenetrationStatus::NoEnclosingSeed, PenetrationStage::Seed);
    for (double t : {1.75, 1.75 + 1e-14, 1.75 - 1e-14}) {
        const auto result = epa_penetration(Sphere{0.75}, box, {{t, 0, 0}, {}});
        check(result.status != PenetrationStatus::Penetrating && !result.geometry,
              "sphere-box exact and unresolved near contact have no successful geometry");
    }
    PenetrationOptions options;
    options.gjk.max_iterations = 0;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::NoConvergence, PenetrationStage::GJK);
    expect(epa_penetration(sphere, sphere, {{std::numeric_limits<double>::infinity(), 0, 0}, {}}),
           PenetrationStatus::NumericalFailure, PenetrationStage::GJK);
    options = {};
    options.seed_max_support_queries = 0;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::NoConvergence, PenetrationStage::Seed);
    options = {};
    options.seed_max_vertices = 3;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::CapacityExceeded, PenetrationStage::Seed);
    options = {};
    options.seed_max_faces = 3;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::CapacityExceeded, PenetrationStage::Seed);
    options = {};
    options.max_support_queries = 0;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::NoConvergence, PenetrationStage::Expansion);
    options = {};
    options.max_vertices = 4;
    options.max_faces = 4;
    expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::CapacityExceeded,
           PenetrationStage::Expansion);
    options = {};
    options.relative_tolerance = 1e-16;
    expect(epa_penetration(sphere, sphere, {{0.6, 0.2, -0.1}, {}}, options), PenetrationStatus::NoConvergence,
           PenetrationStage::Expansion);
    for (int which = 0; which < 16; ++which) {
        options = {};
        switch (which) {
        case 0:
            options.gjk.absolute_distance_tolerance = -1.0;
            break;
        case 1:
            options.gjk.relative_distance_tolerance = std::numeric_limits<double>::infinity();
            break;
        case 2:
            options.gjk.absolute_proximity_tolerance = -1.0;
            break;
        case 3:
            options.gjk.relative_proximity_tolerance = std::numeric_limits<double>::quiet_NaN();
            break;
        case 4:
            options.gjk.max_iterations = -1;
            break;
        case 5:
            options.seed_max_support_queries = -1;
            break;
        case 6:
            options.seed_max_vertices = -1;
            break;
        case 7:
            options.seed_max_vertices = 33;
            break;
        case 8:
            options.seed_max_faces = -1;
            break;
        case 9:
            options.seed_max_faces = 65;
            break;
        case 10:
            options.absolute_tolerance = -1.0;
            break;
        case 11:
            options.relative_tolerance = std::numeric_limits<double>::quiet_NaN();
            break;
        case 12:
            options.max_support_queries = -1;
            break;
        case 13:
            options.max_vertices = 3;
            break;
        case 14:
            options.max_faces = 3;
            break;
        case 15:
            options.max_faces = std::numeric_limits<int>::max();
            break;
        }
        expect(epa_penetration(sphere, sphere, {}, options), PenetrationStatus::InvalidOptions,
               PenetrationStage::Input);
    }
}

void property_tests() {
    const ConvexShape a = Box{{1.2, 0.8, 0.6}}, b = Capsule{0.7, 1.0};
    const Transform regression{
        {0.44144056259876097, -0.68732773166602823, -0.099616948858083254},
        {0.99990266739901879, 0.0033298625384499507, 0.0077696792563832192, 0.011099541794833171}};
    const auto distinct = verify(a, b, regression, contained_capsule_box(0.7, 1.0, {1.2, 0.8, 0.6}, regression));
    if (distinct.geometry) {
        check(distinct.geometry->normal_separation_upper_bound - distinct.geometry->minimum_depth_upper_bound > 0.0008,
              "public regression keeps global and final-direction upper bounds measurably distinct");
    }
    const ConvexShape box = Box{{1.0, 1.4, 1.8}}, other_box = Box{{0.7, 1.1, 1.3}};
    const Transform t{{1.2, 0.2, -0.1}, rotation({1, 2, -1}, 0.12)};
    const double expected = box_sat({1, 1.4, 1.8}, {0.7, 1.1, 1.3}, t).depth;
    const auto first = verify(box, other_box, t, expected);
    const auto swapped = verify(other_box, box, inverse(t), expected);
    if (first.geometry && swapped.geometry) {
        check(dot(first.geometry->normal, rotate(t.rotation, swapped.geometry->normal)) < -0.999,
              "unique penetration directions reverse under shape-order swap in common coordinates");
    }
    const Transform world_a{{1, 2, -3}, rotation({0.4, 1, -0.5}, 0.6)}, world_b = world_a * t;
    const Transform common{{-4, 3, 1}, rotation({1, 0.3, 0.4}, 0.8)};
    const Transform recomputed = inverse(common * world_a) * (common * world_b);
    const auto transformed = verify(box, other_box, recomputed, expected);
    if (first.geometry && transformed.geometry) {
        check(std::abs(first.geometry->estimated_depth - transformed.geometry->estimated_depth) < 1e-10 &&
                  length(first.geometry->normal - transformed.geometry->normal) < 1e-10 &&
                  length(first.geometry->point_a - transformed.geometry->point_a) < 1e-10,
              "common world transform preserves A-local geometry after relative transform recomputation");
    }
    const auto repeated = epa_penetration(box, other_box, t);
    if (first.geometry && repeated.geometry) {
        const auto &x = *first.geometry;
        const auto &y = *repeated.geometry;
        check(x.estimated_depth == y.estimated_depth && x.minimum_depth_lower_bound == y.minimum_depth_lower_bound &&
                  x.minimum_depth_upper_bound == y.minimum_depth_upper_bound &&
                  x.normal_separation_upper_bound == y.normal_separation_upper_bound &&
                  length(x.normal - y.normal) == 0.0 && length(x.point_a - y.point_a) == 0.0 &&
                  length(x.point_b - y.point_b) == 0.0,
              "identical public queries are deterministic including bounds and witnesses");
    }
    for (double scale : {1e-100, 1e-8, 1.0, 1e8, 1e100}) {
        const Transform scaled{{0.5 * scale, 0.2 * scale, -0.1 * scale}, {}};
        verify(Sphere{scale}, Sphere{0.8 * scale}, scaled, (1.8 - length(Vec3{0.5, 0.2, -0.1})) * scale);
    }
    PenetrationOptions absolute;
    absolute.relative_tolerance = 0.0;
    absolute.absolute_tolerance = 0.02;
    verify(box, other_box, t, expected, absolute);
}
} // namespace

int main() {
#ifdef BURO_TEST_ASAN
    std::cout << "ASan owns allocation operators; allocation audit runs in ordinary/UBSan builds.\n";
#endif
    analytical_tests();
    random_tests();
    failure_tests();
    property_tests();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
