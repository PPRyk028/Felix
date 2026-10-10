#include "collision_debug.h"

#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <string_view>

namespace {
using namespace physics::geometry;
using physics::math::Transform;
using physics::math::Vec3;

const ConvexShape box = Box{{0.5, 0.5, 0.5}};
const ConvexShape sphere = Sphere{0.65};
constexpr Transform separated{{1.8, 0.1, 0.1}, {}};
constexpr Transform overlapping{{1.0, 0.1, 0.1}, {}};

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool near(Vec3 actual, Vec3 expected, double tolerance = 2e-7) {
    return length(actual - expected) < tolerance;
}

Vec3 position(const viewer::DebugVertex& vertex) { return {vertex.px, vertex.py, vertex.pz}; }

void check_lines(const viewer::DebugLines& lines, Vec3 point_a, Vec3 point_b, bool penetrating) {
    check(lines.count == (penetrating ? 20u : 14u), "Unexpected line vertex count");
    for (std::size_t index = 0; index < lines.count; ++index) {
        const auto& vertex = lines.vertices[index];
        check(std::isfinite(length(position(vertex))) && std::isfinite(vertex.red) &&
              std::isfinite(vertex.green) && std::isfinite(vertex.blue), "Nonfinite line vertex");
        if (index < 6) {
            check(vertex.red == 0 && vertex.green == 1 && vertex.blue == 1, "Expected cyan A marker");
        } else if (index < 12) {
            check(vertex.red == 1 && vertex.green == 0.55f && vertex.blue == 0, "Expected orange B marker");
        }
    }
    for (std::size_t axis = 0; axis < 6; axis += 2) {
        check(near(0.5 * (position(lines.vertices[axis]) + position(lines.vertices[axis + 1])), point_a),
              "A marker center");
        check(near(0.5 * (position(lines.vertices[axis + 6]) + position(lines.vertices[axis + 7])), point_b),
              "B marker center");
    }
    check(near(position(lines.vertices[lines.count - 2]), point_a) &&
          near(position(lines.vertices[lines.count - 1]), point_b), "Witness segment endpoints");
}

void check_reported_bounds(const viewer::CollisionQuery& query) {
    const auto& geometry = *query.epa.geometry;
    const auto title = viewer::collision_title(query);
    std::array<char, 160> expected{};
    std::snprintf(expected.data(), expected.size(), "depth %.4g | global [%.4g, %.4g] | along normal <= %.4g",
                  geometry.estimated_depth, geometry.minimum_depth_lower_bound, geometry.minimum_depth_upper_bound,
                  geometry.normal_separation_upper_bound);
    check(std::string_view(title.data()).find(expected.data()) != std::string_view::npos, "Depth fields in title");
}

void check_pair(const Transform& world_from_a) {
    const Transform world_from_b = world_from_a * separated;
    const auto relative = inverse(world_from_a) * world_from_b;
    constexpr Vec3 local_point{0.2, -0.3, 0.4};
    check(near(transform_point(world_from_a, transform_point(relative, local_point)),
               transform_point(world_from_b, local_point), 1e-12), "A-relative transform maps B points");
    check(near(transform_point(world_from_a, local_point) - transform_direction(world_from_a, local_point),
               world_from_a.translation, 1e-12), "Points receive translation; directions do not");

    const auto gap = viewer::query_collision(box, sphere, world_from_a, world_from_b);
    check(gap.epa.status == PenetrationStatus::Separated && !gap.epa.geometry &&
          gap.gjk && gap.gjk->status == GJKStatus::Separated && gap.gjk->normal, "Expected certified separation");
    check(std::abs(gap.gjk->distance - 0.65) < 1e-7, "Analytical separation differs");
    const Vec3 gap_a = transform_point(world_from_a, gap.gjk->point_a);
    const Vec3 gap_b = transform_point(world_from_a, gap.gjk->point_b);
    const Vec3 direction = transform_direction(world_from_a, *gap.gjk->normal);
    check(near(gap_b - gap_a, gap.gjk->distance * direction) &&
          near(direction, transform_direction(world_from_a, {1, 0, 0}), 1e-6), "Separation normal sign");
    check_lines(viewer::collision_lines(gap, world_from_a), gap_a, gap_b, false);
    const auto baseline_gap = viewer::query_collision(box, sphere, {}, separated);
    check(baseline_gap.gjk &&
          near(gap_a, transform_point(world_from_a, baseline_gap.gjk->point_a)) &&
          near(gap_b, transform_point(world_from_a, baseline_gap.gjk->point_b)), "GJK rigid equivariance");
    const auto gap_title = viewer::collision_title(gap);
    check(std::string_view(gap_title.data()).find("GJK distance 0.65") != std::string_view::npos, "GJK title");

    const auto check_penetration = [](const viewer::CollisionQuery& hit, const Transform& pose) {
        check(hit.epa.status == PenetrationStatus::Penetrating && hit.epa.geometry && !hit.gjk, "Expected EPA penetration");
        const auto& geometry = *hit.epa.geometry;
        constexpr double analytical_depth = 0.15;
        constexpr PenetrationOptions options{};
        const double accuracy = options.absolute_tolerance +
                                options.relative_tolerance * geometry.minimum_depth_upper_bound;
        check(geometry.minimum_depth_lower_bound <= analytical_depth &&
              geometry.minimum_depth_upper_bound >= analytical_depth, "EPA bounds miss analytical depth");
        check(std::abs(geometry.estimated_depth - analytical_depth) <= accuracy,
              "Analytical penetration outside requested accuracy");
        const Vec3 point_a = transform_point(pose, geometry.point_a);
        const Vec3 point_b = transform_point(pose, geometry.point_b);
        const Vec3 normal = transform_direction(pose, geometry.normal);
        check(dot(normal, transform_direction(pose, {1, 0, 0})) > 0.999 &&
              near(point_a - point_b, geometry.estimated_depth * normal, geometry.uncertainty + 1e-14),
              "EPA witness and normal contract");
        const auto lines = viewer::collision_lines(hit, pose);
        check_lines(lines, point_a, point_b, true);
        check(near(position(lines.vertices[12]), point_b) &&
              near(position(lines.vertices[13]), point_b + 0.6 * normal) &&
              lines.vertices[12].green == 1, "Arrow must follow positive EPA normal from B");
        check_reported_bounds(hit);
        return accuracy;
    };

    const auto baseline = viewer::query_collision(box, sphere, {}, overlapping);
    const auto hit = viewer::query_collision(box, sphere, world_from_a, world_from_a * overlapping);
    const double baseline_accuracy = check_penetration(baseline, {});
    const double hit_accuracy = check_penetration(hit, world_from_a);
    // Independently converged faces can yield different estimates and witnesses.
    check(std::abs(hit.epa.geometry->estimated_depth - baseline.epa.geometry->estimated_depth) <=
              hit_accuracy + baseline_accuracy, "EPA depths disagree beyond combined requested accuracy");
}

void unresolved_queries() {
    const auto verify = [](const viewer::CollisionQuery& result, PenetrationStatus status,
                           PenetrationStage stage, std::string_view label) {
        check(result.epa.status == status && result.epa.stage == stage && !result.epa.geometry && !result.gjk,
              "Expected unresolved public result");
        check(viewer::collision_lines(result, {}).count == 0, "Unresolved query must emit no lines");
        const auto title = viewer::collision_title(result);
        check(std::string_view(title.data()).ends_with(label), "Unresolved title must retain status and stage");
    };
    PenetrationOptions options{};
    options.gjk.max_iterations = 0;
    verify(viewer::query_collision(box, sphere, {}, separated, options), PenetrationStatus::NoConvergence,
           PenetrationStage::GJK, "NoConvergence (GJK)");
    options = {};
    options.max_support_queries = 0;
    verify(viewer::query_collision(box, sphere, {}, overlapping, options), PenetrationStatus::NoConvergence,
           PenetrationStage::Expansion, "NoConvergence (Expansion)");
    const auto near = viewer::query_collision(box, box, {}, {{1, 0, 0}, {}});
    verify(near, PenetrationStatus::NoEnclosingSeed, PenetrationStage::Seed, "NoEnclosingSeed (Seed)");
    check(gjk_distance(box, box, {{1, 0, 0}, {}}).status == GJKStatus::WithinTolerance,
          "Touching reference must exercise GJK WithinTolerance");
}

} // namespace

int main() {
    check_pair({});
    check_pair({{0.2, -0.3, 0.5}, *physics::math::from_axis_angle({0, 0, 1}, std::numbers::pi / 2)});
    unresolved_queries();
    const auto regression = viewer::query_collision(Box{{1.2, 0.8, 0.6}}, Capsule{0.7, 1.0}, {},
        {{0.44144056259876097, -0.68732773166602823, -0.099616948858083254},
         {0.99990266739901879, 0.0033298625384499507, 0.0077696792563832192, 0.011099541794833171}});
    check(regression.epa.geometry &&
          regression.epa.geometry->normal_separation_upper_bound - regression.epa.geometry->minimum_depth_upper_bound
              > 0.0008, "Regression must exercise distinct upper bounds");
    check_reported_bounds(regression);
    std::cout << "Public collision queries, line geometry and diagnostics passed\n";
}
