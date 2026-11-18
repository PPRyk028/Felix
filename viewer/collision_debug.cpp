#include "collision_debug.h"

#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <cmath>
#include <cstdio>

namespace viewer {
namespace {

using namespace physics::geometry;
using physics::math::Transform;
using physics::math::Vec3;

const char* name(PenetrationStatus status) {
    switch (status) {
    case PenetrationStatus::Penetrating: return "Penetrating";
    case PenetrationStatus::Separated: return "Separated";
    case PenetrationStatus::NoEnclosingSeed: return "NoEnclosingSeed";
    case PenetrationStatus::NoConvergence: return "NoConvergence";
    case PenetrationStatus::CapacityExceeded: return "CapacityExceeded";
    case PenetrationStatus::NumericalFailure: return "NumericalFailure";
    case PenetrationStatus::InvalidOptions: return "InvalidOptions";
    case PenetrationStatus::InvalidSeed: return "InvalidSeed";
    case PenetrationStatus::InvalidStageContract: return "InvalidStageContract";
    }
    return "Unknown EPA status";
}

const char* name(PenetrationStage stage) {
    switch (stage) {
    case PenetrationStage::Input: return "Input";
    case PenetrationStage::GJK: return "GJK";
    case PenetrationStage::Seed: return "Seed";
    case PenetrationStage::Expansion: return "Expansion";
    case PenetrationStage::Reconstruction: return "Reconstruction";
    }
    return "Unknown stage";
}

const char* name(GJKStatus status) {
    switch (status) {
    case GJKStatus::Separated: return "Separated";
    case GJKStatus::WithinTolerance: return "WithinTolerance";
    case GJKStatus::OriginEnclosed: return "OriginEnclosed";
    case GJKStatus::NoConvergence: return "NoConvergence";
    case GJKStatus::NumericalFailure: return "NumericalFailure";
    }
    return "Unknown GJK status";
}

bool has_separation_witnesses(const CollisionQuery& query) {
    return query.epa.status == PenetrationStatus::Separated &&
           query.gjk && query.gjk->status == GJKStatus::Separated;
}

} // namespace

CollisionQuery query_collision(const ConvexShape& shape_a, const ConvexShape& shape_b,
                               const Transform& world_from_a, const Transform& world_from_b,
                               const PenetrationOptions& options) {
    const Transform b_to_a = inverse(world_from_a) * world_from_b;
    CollisionQuery query{epa_penetration(shape_a, shape_b, b_to_a, options), {}};
    if (query.epa.status == PenetrationStatus::Separated) {
        query.gjk = gjk_distance(shape_a, shape_b, b_to_a, options.gjk);
    }
    return query;
}

DebugLines collision_lines(const CollisionQuery& query, const Transform& world_from_a) {
    DebugLines lines{};
    const bool penetrating = query.epa.status == PenetrationStatus::Penetrating;
    if (!penetrating && !has_separation_witnesses(query)) {
        return lines;
    }
    const Vec3 point_a = transform_point(world_from_a, penetrating ? query.epa.geometry->point_a : query.gjk->point_a);
    const Vec3 point_b = transform_point(world_from_a, penetrating ? query.epa.geometry->point_b : query.gjk->point_b);

    const auto line = [&](Vec3 start, Vec3 end, std::array<float, 3> color) {
        for (Vec3 point : {start, end}) {
            lines.vertices[lines.count++] = {static_cast<float>(point.x), static_cast<float>(point.y),
                                             static_cast<float>(point.z), color[0], color[1], color[2]};
        }
    };
    const auto cross_marker = [&](Vec3 point, std::array<float, 3> color) {
        constexpr double size = 0.065;
        for (Vec3 axis : {Vec3{size, 0, 0}, Vec3{0, size, 0}, Vec3{0, 0, size}}) {
            line(point - axis, point + axis, color);
        }
    };
    cross_marker(point_a, {0.0f, 1.0f, 1.0f});
    cross_marker(point_b, {1.0f, 0.55f, 0.0f});
    if (penetrating) {
        const Vec3 normal = transform_direction(world_from_a, query.epa.geometry->normal);
        const Vec3 tip = point_b + 0.6 * normal;
        const Vec3 reference = std::abs(normal.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 wing = 0.07 * *normalized(cross(normal, reference));
        const Vec3 head_base = tip - 0.15 * normal;
        constexpr std::array green{0.25f, 1.0f, 0.25f};
        line(point_b, tip, green);
        line(tip, head_base + wing, green);
        line(tip, head_base - wing, green);
    }
    line(point_a, point_b, penetrating ? std::array{1.0f, 0.4f, 0.85f} : std::array{1.0f, 1.0f, 0.4f});
    return lines;
}

std::array<char, 256> collision_title(const CollisionQuery& query) {
    std::array<char, 256> title{};
    if (query.epa.status == PenetrationStatus::Penetrating) {
        const auto& geometry = *query.epa.geometry;
        std::snprintf(title.data(), title.size(),
                      "Buro Viewer | Box-Sphere: Penetrating | depth %.4g | global [%.4g, %.4g] | along normal <= %.4g",
                      geometry.estimated_depth, geometry.minimum_depth_lower_bound, geometry.minimum_depth_upper_bound,
                      geometry.normal_separation_upper_bound);
    } else if (has_separation_witnesses(query)) {
        std::snprintf(title.data(), title.size(), "Buro Viewer | Box-Sphere: Separated | GJK distance %.4g",
                      query.gjk->distance);
    } else if (query.epa.status == PenetrationStatus::Separated && query.gjk) {
        std::snprintf(title.data(), title.size(), "Buro Viewer | Box-Sphere: EPA Separated | GJK witnesses: %s",
                      name(query.gjk->status));
    } else {
        std::snprintf(title.data(), title.size(), "Buro Viewer | Box-Sphere: %s (%s)",
                      name(query.epa.status), name(query.epa.stage));
    }
    return title;
}

} // namespace viewer
