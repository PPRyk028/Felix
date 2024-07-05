#include "geometry/epa_expand.h"
#include "geometry/epa_hull.h"
#include "geometry/epa_seed.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/transform.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <map>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
std::size_t allocation_count = 0;
}

// ASan supplies its own global allocation operators. Allocation audits run in
// ordinary and UBSan builds; ASan builds retain all geometric checks.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BURO_TEST_ASAN
#endif
#endif

// A test-only allocation audit. Workspace setup may allocate; measured
// geometric operations and the expansion loop may not.
#ifndef BURO_TEST_ASAN
void* operator new(std::size_t size) {
    ++allocation_count;
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }
#endif

using namespace physics::math;
using namespace physics::geometry;
using namespace physics::geometry::detail;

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

bool near(double a, double b, double absolute = 1e-12, double relative = 1e-12) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= absolute + relative * std::max(std::abs(a), std::abs(b));
}
bool near(Vec3 a, Vec3 b, double absolute = 1e-12, double relative = 1e-12) {
    return near(a.x, b.x, absolute, relative) && near(a.y, b.y, absolute, relative) && near(a.z, b.z, absolute, relative);
}
bool equal(Vec3 a, Vec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    if (!q) {
        std::exit(EXIT_FAILURE);
    }
    return *q;
}

void independent_topology(const EPAWorkspace& workspace) {
    std::map<std::pair<int, int>, int> edges;
    std::vector<bool> referenced(static_cast<std::size_t>(workspace.vertex_count));
    for (int f = 0; f < workspace.face_count; ++f) {
        const auto& face = workspace.faces[f];
        const Vec3 a = workspace.vertices[face.vertices[0]].w / workspace.scale;
        const Vec3 b = workspace.vertices[face.vertices[1]].w / workspace.scale;
        const Vec3 c = workspace.vertices[face.vertices[2]].w / workspace.scale;
        const Vec3 cross_product = cross(b - a, c - a);
        check(length(cross_product) > 0.0, "independent topology: triangle is nondegenerate");
        const Vec3 normal = cross_product / length(cross_product);
        const double h = dot(normal, a);
        check(near(normal, face.normal) && h > 0.0 && dot(normal, workspace.interior / workspace.scale - a) < 0.0,
              "independent topology: outward winding, inward reference and strict origin enclosure");
        for (int v = 0; v < workspace.vertex_count; ++v) {
            check(dot(normal, workspace.vertices[v].w / workspace.scale - a) <= 1e-9,
                  "independent topology: convex supporting planes");
        }
        for (int i = 0; i < 3; ++i) {
            ++edges[{face.vertices[i], face.vertices[(i + 1) % 3]}];
            referenced[face.vertices[i]] = true;
        }
    }
    for (const auto& [edge, count] : edges) {
        const auto opposite = edges.find({edge.second, edge.first});
        check(count == 1 && opposite != edges.end() && opposite->second == 1,
              "independent topology: exactly two oppositely directed incident faces");
    }
    check(std::all_of(referenced.begin(), referenced.end(), [](bool used) { return used; }),
          "independent topology: compaction leaves no unused active vertices");
    check(workspace.vertex_count - static_cast<int>(edges.size() / 2) + workspace.face_count == 2,
          "independent topology: Euler characteristic is two");
}

SeedHull tetrahedron() {
    const std::array<SupportPoint, 4> points{{{{1.0, 1.0, 1.0}, {}, {1.0, 1.0, 1.0}},
        {{1.0, -1.0, -1.0}, {}, {1.0, -1.0, -1.0}},
        {{-1.0, 1.0, -1.0}, {}, {-1.0, 1.0, -1.0}},
        {{-1.0, -1.0, 1.0}, {}, {-1.0, -1.0, 1.0}}}};
    SeedHull hull;
    if (make_seed_tetrahedron(points, hull) != SeedStatus::Success) {
        std::cerr << "FAIL: tetrahedron fixture\n";
        std::exit(EXIT_FAILURE);
    }
    return hull;
}

SeedHull octahedron() {
    const std::array<Vec3, 6> positions{Vec3{1.0, 0.0, 0.0}, Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                      Vec3{0.0, -1.0, 0.0}, Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, -1.0}};
    std::array<SupportPoint, 6> points{};
    for (int i = 0; i < 6; ++i) {
        points[i] = {positions[i], {}, positions[i]};
    }
    SeedHull hull;
    if (make_seed_tetrahedron(points, hull) != SeedStatus::Success) {
        std::exit(EXIT_FAILURE);
    }
    for (const auto& p : points) {
        const auto status = insert_seed_vertex(hull, p);
        if (status != SeedStatus::Success && status != SeedStatus::NoEnclosingSeed) {
            std::exit(EXIT_FAILURE);
        }
    }
    return hull;
}

// The nearest plane is +X at distance one. In its first triangle the plane
// projection (1,0,0) lies OUTSIDE, while the second triangle contains it.
SeedHull triangulated_box(bool diagonal_through_origin = false, bool center_vertex = false) {
    SeedHull hull;
    const double ymax = diagonal_through_origin ? 2.0 : 4.0;
    const std::array<Vec3, 8> positions{Vec3{1.0, -2.0, -3.0}, Vec3{1.0, ymax, -3.0},
        Vec3{1.0, ymax, 3.0}, Vec3{1.0, -2.0, 3.0}, Vec3{-3.0, -2.0, -3.0}, Vec3{-3.0, ymax, -3.0},
        Vec3{-3.0, ymax, 3.0}, Vec3{-3.0, -2.0, 3.0}};
    hull.vertex_count = 8;
    hull.face_count = 12;
    hull.scale = 4.0;
    hull.interior = {-1.0, 0.0, 0.0};
    for (int i = 0; i < 8; ++i) {
        hull.vertices[i] = {positions[i], {}, positions[i]};
    }
    const std::array<std::array<int, 3>, 12> faces{{{0, 1, 2}, {0, 2, 3}, {4, 6, 5}, {4, 7, 6},
        {0, 3, 7}, {0, 7, 4}, {1, 5, 6}, {1, 6, 2}, {0, 4, 5}, {0, 5, 1}, {3, 2, 6}, {3, 6, 7}}};
    for (int i = 0; i < 12; ++i) {
        hull.faces[i].vertices = faces[i];
    }
    if (center_vertex) {
        hull.vertex_count = 9;
        hull.vertices[8] = {{1.0, 0.0, 0.0}, {}, {1.0, 0.0, 0.0}};
        for (int i = 11; i >= 2; --i) {
            hull.faces[i + 2] = hull.faces[i];
        }
        hull.face_count = 14;
        hull.faces[0].vertices = {0, 1, 8};
        hull.faces[1].vertices = {1, 2, 8};
        hull.faces[2].vertices = {2, 3, 8};
        hull.faces[3].vertices = {3, 0, 8};
    }
    for (int i = 0; i < hull.face_count; ++i) {
        auto& face = hull.faces[i];
        const Vec3 a = hull.vertices[face.vertices[0]].w;
        const Vec3 normal = cross(hull.vertices[face.vertices[1]].w - a, hull.vertices[face.vertices[2]].w - a);
        face.normal = normal / length(normal);
        face.offset = dot(face.normal, a);
    }
    check(validate_seed_hull(hull, true), "independently built triangulated box fixture is valid");
    return hull;
}

void check_feature(const EPAWorkspace& workspace, const EPAFeature& feature, double expected) {
    check(near(length(feature.closest_point), expected, 0.0), "closest actual triangle distance matches analytic reference");
    check(near(feature.closest_point, feature.normal * feature.face_offset), "closest point is the consistent plane projection");
    check(near(length(feature.normal), 1.0) && feature.face_offset > 0.0, "closest feature has outward unit normal and positive offset");
    Vec3 reconstructed{};
    double total = 0.0;
    for (int i = 0; i < 3; ++i) {
        check(feature.weights[i] >= 0.0 && std::isfinite(feature.weights[i]), "valid closest-feature barycentrics");
        total += feature.weights[i];
        reconstructed = reconstructed + workspace.vertices[workspace.faces[feature.face_index].vertices[i]].w * feature.weights[i];
    }
    check(near(total, 1.0) && near(reconstructed / workspace.scale, feature.closest_point / workspace.scale), "closest-feature barycentric reconstruction");
    check(feature.lower_bound <= expected && expected - feature.lower_bound <= 2.0 * feature.uncertainty,
          "closest-feature lower bound accounts for numerical uncertainty");
}

void test_workspace_and_closest() {
    EPAWorkspace workspace;
    for (const SeedHull& seed : {tetrahedron(), octahedron()}) {
        const auto before = allocation_count;
        const auto status = import_epa_seed(workspace, seed);
        const auto feature = closest_epa_feature(workspace);
        const bool valid = validate_epa_workspace(workspace);
        const auto after = allocation_count;
        check(after == before, "import, closest-feature search and complete validation allocate no memory");
        check(status == EPAHullStatus::Success && valid && feature.has_value(), "valid seed migrates and supplies closest feature");
        check(workspace.vertex_count == seed.vertex_count && workspace.face_count == seed.face_count &&
              equal(workspace.interior, seed.interior) && workspace.scale == seed.scale, "migration preserves metadata exactly");
        for (int i = 0; i < seed.vertex_count; ++i) {
            check(equal(workspace.vertices[i].a, seed.vertices[i].a) && equal(workspace.vertices[i].b, seed.vertices[i].b) &&
                  equal(workspace.vertices[i].w, seed.vertices[i].w), "migration preserves complete witness values exactly");
        }
        for (int i = 0; i < seed.face_count; ++i) {
            check(workspace.faces[i].vertices == seed.faces[i].vertices && equal(workspace.faces[i].normal, seed.faces[i].normal) &&
                  workspace.faces[i].offset == seed.faces[i].offset, "migration preserves winding, normals and offsets exactly");
        }
        if (feature) {
            check_feature(workspace, *feature, 1.0 / std::sqrt(3.0));
        }
    }
    EPAWorkspace small{4, 4};
    check(import_epa_seed(small, octahedron()) == EPAHullStatus::CapacityExceeded && small.vertex_count == 0,
          "migration checks destination capacities before copying");
    auto invalid = tetrahedron();
    invalid.faces[0].vertices[1] = invalid.faces[0].vertices[0];
    const int old_count = workspace.vertex_count;
    const Vec3 old_first = workspace.vertices[0].w;
    check(import_epa_seed(workspace, invalid) == EPAHullStatus::InvalidSeed && workspace.vertex_count == old_count &&
          equal(workspace.vertices[0].w, old_first), "invalid seed is rejected transactionally rather than repaired");
    for (int type = 0; type < 3; ++type) {
        const SeedHull cube = triangulated_box(type == 1, type == 2);
        check(import_epa_seed(workspace, cube) == EPAHullStatus::Success, "coplanar triangulated faces import");
        const auto feature = closest_epa_feature(workspace);
        check(feature && near(feature->closest_point, {1.0, 0.0, 0.0}), "actual nearest point on coplanar triangulation is found");
        if (feature) {
            check_feature(workspace, *feature, 1.0);
            int positive = 0;
            for (double weight : feature->weights) {
                positive += weight > 1e-12 ? 1 : 0;
            }
            check(positive == 3 - type, "coplanar closest feature covers triangle interior, edge and vertex ties");
            if (type == 0) {
                check(feature->face_index == 1, "first minimum-offset triangle outside projection is skipped");
            }
        }
    }
    for (double scale : {1e-100, 1e100}) {
        SeedHull seed = tetrahedron();
        seed.scale *= scale;
        seed.interior = seed.interior * scale;
        for (int i = 0; i < seed.vertex_count; ++i) {
            seed.vertices[i].a = seed.vertices[i].a * scale;
            seed.vertices[i].w = seed.vertices[i].w * scale;
        }
        for (int i = 0; i < seed.face_count; ++i) {
            seed.faces[i].offset *= scale;
        }
        check(import_epa_seed(workspace, seed) == EPAHullStatus::Success, "nontrivial scales preserve imported geometry");
        const auto feature = closest_epa_feature(workspace);
        check(feature && near(length(feature->closest_point) / scale, 1.0 / std::sqrt(3.0)), "closest-feature calculation is scale consistent");
    }
    invalid = tetrahedron();
    invalid.vertices[1].w = invalid.vertices[0].w + Vec3{1e-16, 0.0, 0.0};
    invalid.vertices[1].a = invalid.vertices[1].w;
    check(import_epa_seed(workspace, invalid) == EPAHullStatus::InvalidSeed, "nearly degenerate input is not repaired into a feature");
    check(import_epa_seed(workspace, tetrahedron()) == EPAHullStatus::Success, "projection inconsistency fixture imports");
    workspace.faces[0].offset *= 0.5;
    check(!closest_epa_feature(workspace), "significant disagreement between supporting planes and actual triangles is numerical failure");
}

SeedHull seed_for(const ConvexShape& a, const ConvexShape& b, const Transform& relative) {
    const auto gjk = gjk_distance(a, b, relative);
    const auto result = build_epa_seed(a, b, relative, gjk);
    if (!result.seed) {
        std::cerr << "FAIL: overlapping seed fixture, GJK=" << static_cast<int>(gjk.status)
                  << " seed=" << static_cast<int>(result.status) << '\n';
        std::exit(EXIT_FAILURE);
    }
    return *result.seed;
}

EPAResult checked_expansion(EPAWorkspace& workspace, const SeedHull& seed,
                            const ConvexShape& a, const ConvexShape& b, const Transform& relative,
                            double expected, const EPAOptions& options = {}) {
    const auto before = allocation_count;
    const auto result = expand_epa(workspace, seed, a, b, relative, options);
    const auto after = allocation_count;
    check(before == after, "complete EPA query performs no heap allocation after workspace setup");
    check(result.status == EPAStatus::Converged && result.feature.has_value(), "analytical EPA case converges with a certified local feature");
    if (result.status != EPAStatus::Converged || !result.feature) {
        std::cerr << "  status=" << static_cast<int>(result.status) << " q=" << result.support_queries
                  << " V=" << result.vertex_count << " bounds=[" << result.lower_bound << ',' << result.upper_bound
                  << "] expected=" << expected << '\n';
        return result;
    }
    const double rounding = 128.0 * std::numeric_limits<double>::epsilon() * workspace.scale;
    check(std::isfinite(result.lower_bound) && std::isfinite(result.upper_bound) && result.lower_bound >= 0.0 &&
          result.lower_bound <= expected + rounding && expected <= result.upper_bound + rounding,
          "EPA depth bounds contain independent analytical depth");
    const double requested = options.absolute_tolerance + options.relative_tolerance * result.upper_bound;
    check(result.upper_bound - result.lower_bound <= requested, "global depth-bound gap meets the actual requested tolerance");
    const auto& feature = *result.feature;
    Vec3 reconstructed{};
    double total = 0.0;
    for (int i = 0; i < 3; ++i) {
        total += feature.weights[i];
        check(feature.weights[i] >= 0.0 && std::isfinite(feature.weights[i]), "converged feature has nonnegative finite barycentrics");
        reconstructed = reconstructed + (result.supports[i].w / workspace.scale) * feature.weights[i];
        const auto& vertex = workspace.vertices[workspace.faces[feature.face_index].vertices[i]];
        check(equal(vertex.a, result.supports[i].a) && equal(vertex.b, result.supports[i].b) && equal(vertex.w, result.supports[i].w),
              "result retains the final face's three complete support witnesses");
    }
    check(near(total, 1.0) && near(reconstructed, feature.closest_point / workspace.scale,
          feature.uncertainty / workspace.scale, 0.0), "converged barycentrics reconstruct the local Minkowski feature");
    check(near(feature.closest_point / workspace.scale, feature.normal * (feature.face_offset / workspace.scale),
          feature.uncertainty / workspace.scale, 0.0), "local point, plane and normal are geometrically consistent");
    const auto support = support_minkowski(a, b, relative, feature.normal);
    const double query_scale = std::max(workspace.scale, point_scale(support));
    const double query_error = std::max(feature.uncertainty, 4.0 * position_error * query_scale);
    const double plane = dot(feature.normal, support.w / query_scale) * query_scale;
    check(plane + query_error - (feature.face_offset - feature.uncertainty) <= requested &&
          2.0 * result.uncertainty <= requested && result.uncertainty >= query_error,
          "same-normal local support gap and numerical uncertainty independently meet requested accuracy");
    check(validate_epa_workspace(workspace), "converged EPA workspace passes complete hull validation");
    return result;
}

void test_expansion_basics() {
    const ConvexShape sphere_a = Sphere{1.0}, sphere_b = Sphere{0.8};
    const Transform relative{{0.6, 0.2, -0.1}, {}};
    const auto seed = seed_for(sphere_a, sphere_b, relative);
    EPAWorkspace workspace;
    checked_expansion(workspace, seed, sphere_a, sphere_b, relative, 1.8 - length(relative.translation));
    const ConvexShape box = Box{{1.0, 1.0, 1.0}};
    const Transform box_relative{{0.6, 0.2, 0.1}, {}};
    checked_expansion(workspace, seed_for(box, box, box_relative), box, box, box_relative, 1.4);
    EPAOptions options;
    options.max_support_queries = 0;
    auto result = expand_epa(workspace, seed, sphere_a, sphere_b, relative, options);
    check(result.status == EPAStatus::NoConvergence && result.support_queries == 0 && !result.feature &&
          std::isnan(result.upper_bound), "zero additional budget never fabricates a converged depth");
    options.max_support_queries = 1;
    result = expand_epa(workspace, seed, sphere_a, sphere_b, relative, options);
    check(result.status == EPAStatus::NoConvergence && result.support_queries == 1 && !result.feature && validate_epa_workspace(workspace),
          "query exhaustion retains a valid workspace but no certified feature");
    options = {};
    options.relative_tolerance = 1e-16;
    result = expand_epa(workspace, seed, sphere_a, sphere_b, relative, options);
    check(result.status == EPAStatus::NoConvergence && !result.feature, "unresolvable accuracy is not silently widened");
    options.relative_tolerance = -1.0;
    result = expand_epa(workspace, seed, sphere_a, sphere_b, relative, options);
    check(result.status == EPAStatus::InvalidOptions && !result.feature, "negative numerical accuracy option rejected at boundary");
    options.relative_tolerance = std::numeric_limits<double>::quiet_NaN();
    result = expand_epa(workspace, seed, sphere_a, sphere_b, relative, options);
    check(result.status == EPAStatus::InvalidOptions, "nonfinite numerical option rejected");
    auto invalid_seed = seed;
    invalid_seed.face_count = 0;
    result = expand_epa(workspace, invalid_seed, sphere_a, sphere_b, relative);
    check(result.status == EPAStatus::InvalidSeed && !result.feature && result.support_queries == 0, "invalid seed never enters expansion loop");
    const Transform bad_transform{{std::numeric_limits<double>::infinity(), 0.0, 0.0}, {}};
    result = expand_epa(workspace, seed, sphere_a, sphere_b, bad_transform);
    check(result.status == EPAStatus::NumericalFailure && !result.feature && std::isnan(result.upper_bound),
          "nonfinite numerical inputs cannot yield a valid final interval");
    bool rejected = false;
    try {
        EPAWorkspace invalid_capacity{3, 4};
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "invalid allocation-phase workspace capacity rejected explicitly");
}

struct ActiveSnapshot {
    std::vector<SupportPoint> vertices;
    std::vector<SeedFace> faces;
    Vec3 interior;
    double scale;
};
ActiveSnapshot snapshot(const EPAWorkspace& workspace) {
    return {{workspace.vertices.begin(), workspace.vertices.begin() + workspace.vertex_count},
            {workspace.faces.begin(), workspace.faces.begin() + workspace.face_count}, workspace.interior, workspace.scale};
}
bool unchanged(const EPAWorkspace& workspace, const ActiveSnapshot& before) {
    if (static_cast<std::size_t>(workspace.vertex_count) != before.vertices.size() ||
        static_cast<std::size_t>(workspace.face_count) != before.faces.size() || workspace.scale != before.scale ||
        !equal(workspace.interior, before.interior)) {
        return false;
    }
    for (int i = 0; i < workspace.vertex_count; ++i) {
        if (!equal(workspace.vertices[i].a, before.vertices[i].a) || !equal(workspace.vertices[i].b, before.vertices[i].b) ||
            !equal(workspace.vertices[i].w, before.vertices[i].w)) {
            return false;
        }
    }
    for (int i = 0; i < workspace.face_count; ++i) {
        if (workspace.faces[i].vertices != before.faces[i].vertices || !equal(workspace.faces[i].normal, before.faces[i].normal) ||
            workspace.faces[i].offset != before.faces[i].offset) {
            return false;
        }
    }
    return true;
}

void test_transactional_insertion() {
    EPAWorkspace workspace{64, 128};
    const auto seed = tetrahedron();
    check(import_epa_seed(workspace, seed) == EPAHullStatus::Success, "transaction fixture imports");
    const auto before = snapshot(workspace);
    const SupportPoint point{{0.0, 0.0, 3.0}, {}, {0.0, 0.0, 3.0}};
    check(insert_epa_vertex(workspace, point, 4, 128) == EPAHullStatus::CapacityExceeded && unchanged(workspace, before),
          "vertex capacity failure is transactional");
    check(insert_epa_vertex(workspace, point, 64, 4) == EPAHullStatus::CapacityExceeded && unchanged(workspace, before),
          "face capacity failure is transactional");
    auto invalid = point;
    invalid.a.x = std::numeric_limits<double>::infinity();
    check(insert_epa_vertex(workspace, invalid, 64, 128) == EPAHullStatus::NumericalFailure && unchanged(workspace, before),
          "nonfinite proposed point leaves active polytope unchanged");
    const double huge = std::numeric_limits<double>::max();
    check(insert_epa_vertex(workspace, {{huge, 0.0, 0.0}, {}, {huge, 0.0, 0.0}}, 64, 128) == EPAHullStatus::NumericalFailure && unchanged(workspace, before),
          "unrepresentable conditioning during rescaling is rejected transactionally");
    check(insert_epa_vertex(workspace, workspace.vertices[0], 64, 128) == EPAHullStatus::NoProgress && unchanged(workspace, before),
          "duplicate support is not forced into a degenerate update");
    check(insert_epa_vertex(workspace, {{}, {}, {}}, 64, 128) == EPAHullStatus::NoProgress && unchanged(workspace, before),
          "interior point is not geometric progress");
    const auto& face = workspace.faces[0];
    const Vec3 near_plane = (workspace.vertices[face.vertices[0]].w + workspace.vertices[face.vertices[1]].w +
                            workspace.vertices[face.vertices[2]].w) / 3.0 + face.normal * 1e-16;
    check(insert_epa_vertex(workspace, {near_plane, {}, near_plane}, 64, 128) == EPAHullStatus::NoProgress && unchanged(workspace, before),
          "nearly coplanar point cannot force thin replacement triangles");
    const auto allocation_before = allocation_count;
    const auto inserted = insert_epa_vertex(workspace, point, 64, 128);
    const auto allocation_after = allocation_count;
    check(inserted == EPAHullStatus::Success && allocation_before == allocation_after, "larger-workspace insertion is allocation-free");
    check(validate_epa_workspace(workspace) && workspace.scale == 3.0, "increased scale recomputes all dependent face geometry consistently");
    independent_topology(workspace);
    check(import_epa_seed(workspace, seed) == EPAHullStatus::Success, "compaction fixture imports");
    check(insert_epa_vertex(workspace, {{3.0, 3.0, 3.0}, {}, {3.0, 3.0, 3.0}}, 4, 128) == EPAHullStatus::Success && workspace.vertex_count == 4,
          "inactive transaction slot permits compaction at active vertex limit");
    check(validate_epa_workspace(workspace), "compaction remaps all face indices and preserves topology");
    independent_topology(workspace);

    const ConvexShape sphere = Sphere{1.0};
    const auto sphere_seed = seed_for(sphere, sphere, {});
    check(import_epa_seed(workspace, sphere_seed) == EPAHullStatus::Success, "repeated insertion fixture imports");
    double lower = 0.0, best_upper = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 45; ++i) {
        const auto feature = closest_epa_feature(workspace);
        check(feature.has_value(), "closest feature survives repeated horizon expansion");
        if (!feature) {
            break;
        }
        check(feature->lower_bound + feature->uncertainty >= lower, "inradius lower estimate does not decrease beyond numerical uncertainty");
        lower = std::max(lower, feature->lower_bound);
        const auto support = support_minkowski(sphere, sphere, {}, feature->normal);
        best_upper = std::min(best_upper, dot(feature->normal, support.w) + feature->uncertainty);
        check(lower <= 2.0 && best_upper >= 2.0, "repeated insertions retain analytical sphere depth bounds");
        check(insert_epa_vertex(workspace, support, 64, 128) == EPAHullStatus::Success && validate_epa_workspace(workspace),
              "every focused horizon expansion preserves fully validated geometry");
    }
    check(workspace.vertex_count > seed_vertex_capacity, "EPA workspace genuinely grows beyond seed capacities");
    independent_topology(workspace);
}

struct SATReference { double depth; int axis_index; };
SATReference box_sat(Vec3 a, Vec3 b, const Transform& relative) {
    const std::array<Vec3, 3> axes_a{Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
    const std::array<Vec3, 3> axes_b{rotate(relative.rotation, axes_a[0]), rotate(relative.rotation, axes_a[1]), rotate(relative.rotation, axes_a[2])};
    std::array<Vec3, 15> axes{};
    std::copy(axes_a.begin(), axes_a.end(), axes.begin());
    std::copy(axes_b.begin(), axes_b.end(), axes.begin() + 3);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            axes[6 + 3 * i + j] = cross(axes_a[i], axes_b[j]);
        }
    }
    SATReference result{std::numeric_limits<double>::infinity(), -1};
    for (int i = 0; i < 15; ++i) {
        const double magnitude = length(axes[i]);
        // Nearly parallel edge pairs do not define a reliable independent axis.
        if (magnitude <= 64.0 * std::numeric_limits<double>::epsilon()) {
            continue;
        }
        const Vec3 n = axes[i] / magnitude;
        const double ra = a.x * std::abs(n.x) + a.y * std::abs(n.y) + a.z * std::abs(n.z);
        const double rb = b.x * std::abs(dot(n, axes_b[0])) + b.y * std::abs(dot(n, axes_b[1])) + b.z * std::abs(dot(n, axes_b[2]));
        // Sum of radii minus center projection handles FULL CONTAINMENT; simple
        // interval intersection length would be an incorrect translation depth.
        const double depth = ra + rb - std::abs(dot(n, relative.translation));
        if (depth < result.depth) {
            result = {depth, i};
        }
    }
    return result;
}

double sphere_box_depth(double radius, Vec3 half_extents, const Transform& box_to_sphere) {
    const Vec3 p = transform_point(inverse(box_to_sphere), {});
    const Vec3 outside{std::max(0.0, std::abs(p.x) - half_extents.x), std::max(0.0, std::abs(p.y) - half_extents.y),
                       std::max(0.0, std::abs(p.z) - half_extents.z)};
    if (length(outside) > 0.0) {
        return radius - length(outside);
    }
    return radius + std::min({half_extents.x - std::abs(p.x), half_extents.y - std::abs(p.y), half_extents.z - std::abs(p.z)});
}

double point_segment_distance(Vec3 p, double half_length) {
    return length(p - Vec3{0.0, std::clamp(p.y, -half_length, half_length), 0.0});
}

// Independent constrained line-line minimization. Test segment lengths are
// positive; parallel cases reduce to endpoint projection and clamping.
double segment_segment_distance(Vec3 p, Vec3 q, Vec3 r, Vec3 s) {
    const Vec3 u = q - p, v = s - r, delta = p - r;
    const double a = dot(u, u), b = dot(u, v), c = dot(u, delta), e = dot(v, v), f = dot(v, delta);
    const double determinant = a * e - b * b;
    double first = determinant > 64.0 * std::numeric_limits<double>::epsilon() * a * e ?
                   std::clamp((b * f - c * e) / determinant, 0.0, 1.0) : 0.0;
    double second = (b * first + f) / e;
    if (second < 0.0) {
        second = 0.0;
        first = std::clamp(-c / a, 0.0, 1.0);
    } else if (second > 1.0) {
        second = 1.0;
        first = std::clamp((b - c) / a, 0.0, 1.0);
    }
    return length((p + u * first) - (r + v * second));
}

// A box plus a segment is a four-generator zonotope. For a point inside its
// box core, facet normals are pairwise generator cross products. Adding the
// capsule radius increases every support-plane offset by exactly that radius.
double contained_capsule_box_depth(double radius, double half_length, Vec3 box, const Transform& capsule_to_box) {
    const std::array<Vec3, 4> axes{Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0},
                                   rotate(capsule_to_box.rotation, {0.0, 1.0, 0.0})};
    const std::array<double, 4> lengths{box.x, box.y, box.z, half_length};
    double minimum = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const Vec3 axis = cross(axes[i], axes[j]);
            const double magnitude = length(axis);
            if (magnitude <= 64.0 * std::numeric_limits<double>::epsilon()) {
                continue;
            }
            const Vec3 n = axis / magnitude;
            double projection = 0.0;
            for (int k = 0; k < 4; ++k) {
                projection += lengths[k] * std::abs(dot(n, axes[k]));
            }
            minimum = std::min(minimum, projection - std::abs(dot(n, capsule_to_box.translation)));
        }
    }
    return radius + minimum;
}

void test_analytical_depths() {
    EPAWorkspace workspace;
    for (const auto& radii : {std::array<double, 2>{1.0, 1.0}, std::array<double, 2>{2.0, 0.4}, std::array<double, 2>{1000.0, 0.001}}) {
        const ConvexShape a = Sphere{radii[0]}, b = Sphere{radii[1]};
        for (Vec3 center : {Vec3{}, Vec3{0.2, 0.1, -0.1}}) {
            const Transform relative{center, {}};
            checked_expansion(workspace, seed_for(a, b, relative), a, b, relative, radii[0] + radii[1] - length(center));
        }
    }
    const ConvexShape sphere = Sphere{0.75}, box = Box{{1.0, 1.0, 1.0}};
    for (Vec3 t : {Vec3{1.4, 0.0, 0.0}, Vec3{1.3, 1.3, 0.0}, Vec3{1.25, 1.25, 1.25}, Vec3{}}) {
        const Transform relative{t, {}};
        checked_expansion(workspace, seed_for(sphere, box, relative), sphere, box, relative, sphere_box_depth(0.75, {1.0, 1.0, 1.0}, relative));
    }
    const Quat q = rotation({1.0, 2.0, -1.0}, 0.8);
    const Transform rotated{-rotate(q, {1.3, 0.2, -0.1}), q};
    checked_expansion(workspace, seed_for(sphere, box, rotated), sphere, box, rotated, sphere_box_depth(0.75, {1.0, 1.0, 1.0}, rotated));
    const ConvexShape capsule = Capsule{0.5, 1.3}, small_sphere = Sphere{0.4};
    for (Vec3 t : {Vec3{0.6, 0.3, 0.0}, Vec3{0.0, 1.9, 0.0}, Vec3{}}) {
        const Transform relative{t, {}};
        checked_expansion(workspace, seed_for(capsule, small_sphere, relative), capsule, small_sphere, relative,
                          0.9 - point_segment_distance(t, 1.3));
    }
    const ConvexShape little_box = Box{{0.6, 0.7, 0.8}}, other_capsule = Capsule{0.4, 0.6};
    for (Vec3 t : {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 2.3, 0.0}, Vec3{}}) {
        const Transform relative{t, {}};
        // Parallel segment+box Minkowski core is a box with extended Y half extent.
        checked_expansion(workspace, seed_for(capsule, little_box, relative), capsule, little_box, relative,
                          sphere_box_depth(0.5, {0.6, 2.0, 0.8}, {t, {}}));
    }
    for (Vec3 t : {Vec3{0.6, 0.3, 0.0}, Vec3{0.0, 2.4, 0.0}, Vec3{}}) {
        const Transform relative{t, {}};
        checked_expansion(workspace, seed_for(capsule, other_capsule, relative), capsule, other_capsule, relative,
                          0.9 - point_segment_distance(t, 1.9));
    }
    const Vec3 cross_axis = cross(Vec3{0.0, 1.0, 0.0}, rotate(q, {0.0, 1.0, 0.0}));
    const Transform crossed{cross_axis / length(cross_axis) * 0.3, q};
    checked_expansion(workspace, seed_for(capsule, other_capsule, crossed), capsule, other_capsule, crossed, 0.6);

    std::mt19937_64 random{0x534154};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    int edge_axes = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const Vec3 ha{1.5, 0.45, 0.35}, hb{0.4, 1.4, 0.3};
        const Transform relative{{0.4 * unit(random), 0.4 * unit(random), 0.4 * unit(random)},
            rotation({0.6 + unit(random), 0.8 + unit(random), 0.7}, unit(random))};
        const auto reference = box_sat(ha, hb, relative);
        edge_axes += reference.axis_index >= 6 ? 1 : 0;
        const ConvexShape a = Box{ha}, b = Box{hb};
        checked_expansion(workspace, seed_for(a, b, relative), a, b, relative, reference.depth);
    }
    check(edge_axes > 0, "independent oriented-box SAT references include edge-cross-edge minimum axes");
    const ConvexShape outer_box = Box{{2.0, 3.0, 4.0}}, inner_box = Box{{0.4, 0.6, 0.8}};
    const Transform contained{{0.1, 0.2, 0.1}, {}};
    checked_expansion(workspace, seed_for(outer_box, inner_box, contained), outer_box, inner_box, contained,
                      box_sat({2.0, 3.0, 4.0}, {0.4, 0.6, 0.8}, contained).depth);
    checked_expansion(workspace, seed_for(box, box, {}), box, box, {}, 2.0);
    const ConvexShape degenerate_capsule = Capsule{0.5, 0.0};
    const Transform sphere_relative{{0.6, 0.0, 0.0}, {}};
    checked_expansion(workspace, seed_for(degenerate_capsule, sphere, sphere_relative),
                      degenerate_capsule, sphere, sphere_relative, 0.65);
}

void sphere_experiments() {
    const ConvexShape sphere = Sphere{1.0};
    const auto seed = seed_for(sphere, sphere, {});
    for (int capacity : {32, 64, 128, 256, 512}) {
        EPAWorkspace workspace{capacity, 2 * capacity};
        EPAOptions options;
        options.max_vertices = capacity;
        options.max_faces = 2 * capacity;
        const auto allocations_before = allocation_count;
        const auto result = expand_epa(workspace, seed, sphere, sphere, {}, options);
        const auto allocations_after = allocation_count;
        check(allocations_before == allocations_after, "smooth-shape capacity experiment allocates no memory in EPA loop");
        std::cout << "Sphere capacity=" << capacity << " status=" << static_cast<int>(result.status)
                  << " V=" << result.vertex_count << " F=" << result.face_count << " q=" << result.support_queries
                  << " lower_error=" << (2.0 - result.lower_bound) / 2.0
                  << " upper_error=" << (result.upper_bound - 2.0) / 2.0
                  << " gap=" << (result.upper_bound - result.lower_bound) / 2.0 << '\n';
        check(result.status == EPAStatus::Converged || result.status == EPAStatus::CapacityExceeded,
              "concentric sphere refinement converges or reports honest capacity exhaustion");
        check(result.lower_bound <= 2.0 && result.upper_bound >= 2.0, "sphere experiment bounds enclose exact radius");
        check((2.0 - result.lower_bound) / 2.0 >= 2.0 / result.vertex_count - 1e-10,
              "sphere lower error respects the necessary 2/N polytope limitation");
        check(validate_epa_workspace(workspace), "sphere experiment preserves complete hull invariants");
        if (capacity == 512) {
            check(result.status == EPAStatus::Converged, "experimental 512-vertex capacity achieves requested 1% sphere tolerance");
        }
    }
    for (double tolerance : {0.1, 0.001}) {
        EPAWorkspace workspace;
        EPAOptions options;
        options.relative_tolerance = tolerance;
        const auto result = expand_epa(workspace, seed, sphere, sphere, {}, options);
        std::cout << "Sphere tolerance=" << tolerance << " status=" << static_cast<int>(result.status)
                  << " V=" << result.vertex_count << " F=" << result.face_count << " q=" << result.support_queries
                  << " lower_error=" << (2.0 - result.lower_bound) / 2.0
                  << " upper_error=" << (result.upper_bound - 2.0) / 2.0
                  << " gap=" << (result.upper_bound - result.lower_bound) / 2.0 << '\n';
        check(tolerance == 0.1 ? result.status == EPAStatus::Converged : result.status == EPAStatus::CapacityExceeded,
              "loose accuracy succeeds while demanding accuracy honestly exhausts sphere capacity");
        check(!result.feature || result.upper_bound - result.lower_bound <= tolerance * result.upper_bound,
              "capacity experiments never weaken requested tolerance");
    }
}

void test_random_references_and_properties() {
    EPAWorkspace workspace;
    std::mt19937_64 random{0x455041424f554e44};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    int successes = 0;
    constexpr int trials = 54;
    for (int trial = 0; trial < trials; ++trial) {
        const double ra = 0.9 + 0.15 * unit(random), rb = 0.85 + 0.1 * unit(random);
        const double ca = 0.65 + 0.1 * unit(random), cb = 0.7 + 0.1 * unit(random);
        const double la = 1.1 + 0.2 * unit(random), lb = 0.9 + 0.15 * unit(random);
        const Vec3 ha{1.0, 1.2, 0.9}, hb{0.85, 1.0, 1.1};
        const std::array<ConvexShape, 3> shapes_a{Sphere{ra}, Box{ha}, Capsule{ca, la}};
        const std::array<ConvexShape, 3> shapes_b{Sphere{rb}, Box{hb}, Capsule{cb, lb}};
        const int ia = trial % 3, ib = (trial / 3) % 3;
        const auto& a = shapes_a[ia];
        const auto& b = shapes_b[ib];
        const Transform relative{{0.2 * unit(random), 0.2 * unit(random), 0.2 * unit(random)},
            rotation({0.5 + unit(random), 1.0 + unit(random), 0.7}, 0.3 + 0.6 * unit(random))};
        double reference = 0.0;
        if (ia == 0 && ib == 0) {
            reference = ra + rb - length(relative.translation);
        } else if (ia == 0 && ib == 1) {
            reference = sphere_box_depth(ra, hb, relative);
        } else if (ia == 1 && ib == 0) {
            reference = sphere_box_depth(rb, ha, inverse(relative));
        } else if (ia == 1 && ib == 1) {
            reference = box_sat(ha, hb, relative).depth;
        } else if (ia == 2 && ib == 0) {
            reference = ca + rb - point_segment_distance(relative.translation, la);
        } else if (ia == 0 && ib == 2) {
            reference = ra + cb - point_segment_distance(inverse(relative).translation, lb);
        } else if (ia == 2 && ib == 2) {
            reference = ca + cb - segment_segment_distance({0.0, -la, 0.0}, {0.0, la, 0.0},
                transform_point(relative, {0.0, -lb, 0.0}), transform_point(relative, {0.0, lb, 0.0}));
        } else if (ia == 1 && ib == 2) {
            reference = contained_capsule_box_depth(cb, lb, ha, relative);
        } else {
            reference = contained_capsule_box_depth(ca, la, hb, inverse(relative));
        }
        const auto result = checked_expansion(workspace, seed_for(a, b, relative), a, b, relative, reference);
        successes += result.status == EPAStatus::Converged ? 1 : 0;
        if (trial % 9 == 0 || (ia == 1 && ib == 1)) {
            independent_topology(workspace);
        }
    }
    std::cout << "Random independent references: " << successes << '/' << trials << " converged\n";
    check(successes >= 52, "clearly overlapping random pairs achieve at least 95% meaningful convergence");

    const ConvexShape a = Capsule{0.6, 1.1}, b = Box{{0.9, 1.0, 1.2}};
    const Transform world_a{{2.0, -1.0, 3.0}, rotation({1.0, 2.0, -1.0}, 0.6)};
    const Transform relative{{0.2, -0.1, 0.15}, rotation({-1.0, 2.0, 3.0}, -0.7)};
    const Transform world_b = world_a * relative;
    const Transform common{{3.0, 4.0, -2.0}, rotation({2.0, -1.0, 1.0}, 0.8)};
    const Transform moved = inverse(common * world_a) * (common * world_b);
    const double reference = contained_capsule_box_depth(0.6, 1.1, {0.9, 1.0, 1.2}, inverse(relative));
    const auto first = checked_expansion(workspace, seed_for(a, b, relative), a, b, relative, reference);
    const auto moved_result = checked_expansion(workspace, seed_for(a, b, moved), a, b, moved, reference);
    const auto swapped = checked_expansion(workspace, seed_for(b, a, inverse(relative)), b, a, inverse(relative), reference);
    check(first.lower_bound <= moved_result.upper_bound && moved_result.lower_bound <= first.upper_bound &&
          first.lower_bound <= swapped.upper_bound && swapped.lower_bound <= first.upper_bound,
          "common rigid transform and shape-order swap preserve consistent depth intervals");
    const auto repeat = checked_expansion(workspace, seed_for(a, b, relative), a, b, relative, reference);
    check(first.status == repeat.status && first.support_queries == repeat.support_queries && first.lower_bound == repeat.lower_bound &&
          first.upper_bound == repeat.upper_bound && first.feature && repeat.feature && equal(first.feature->normal, repeat.feature->normal),
          "repeated EPA queries are deterministic");

    for (double scale : {1e-100, 1e100}) {
        const ConvexShape sa = Sphere{scale}, sb = Sphere{0.8 * scale};
        const Transform relative_scaled{{0.5 * scale, 0.2 * scale, -0.1 * scale}, {}};
        checked_expansion(workspace, seed_for(sa, sb, relative_scaled), sa, sb, relative_scaled,
                          (1.8 - length(Vec3{0.5, 0.2, -0.1})) * scale);
    }
    const ConvexShape sphere = Sphere{1.0};
    const Transform partial{{0.6, 0.2, -0.1}, {}};
    const auto seed = seed_for(sphere, sphere, partial);
    double lower = 0.0, upper = std::numeric_limits<double>::infinity();
    for (int budget : {1, 2, 5, 10, 20, 50}) {
        EPAOptions options;
        options.max_support_queries = budget;
        const auto result = expand_epa(workspace, seed, sphere, sphere, partial, options);
        check(result.lower_bound >= lower && result.upper_bound <= upper && result.lower_bound <= result.upper_bound,
              "deterministic query-prefix histories have monotone reliable lower and upper bounds");
        lower = result.lower_bound;
        upper = result.upper_bound;
    }
    EPAOptions absolute;
    absolute.relative_tolerance = 0.0;
    absolute.absolute_tolerance = 0.05;
    checked_expansion(workspace, seed, sphere, sphere, partial, 2.0 - length(partial.translation), absolute);
}

} // namespace

int main() {
#ifdef BURO_TEST_ASAN
    std::cout << "ASan owns allocation operators; allocation audit runs separately in ordinary/UBSan builds.\n";
#endif
    test_workspace_and_closest();
    test_expansion_basics();
    test_transactional_insertion();
    test_analytical_depths();
    test_random_references_and_properties();
    sphere_experiments();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
