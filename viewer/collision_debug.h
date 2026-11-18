#pragma once

#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"

#include <array>
#include <cstddef>
#include <optional>

namespace viewer {

struct CollisionQuery {
    physics::geometry::PenetrationResult epa;
    std::optional<physics::geometry::GJKResult> gjk;
};

CollisionQuery query_collision(const physics::geometry::ConvexShape& shape_a,
                               const physics::geometry::ConvexShape& shape_b,
                               const physics::math::Transform& world_from_a,
                               const physics::math::Transform& world_from_b,
                               const physics::geometry::PenetrationOptions& options = {});

struct DebugVertex {
    float px, py, pz;
    float red, green, blue;
};

struct DebugLines {
    // Two three-axis crosses, one witness segment, and a three-segment arrow.
    std::array<DebugVertex, 2 * (6 + 1 + 3)> vertices;
    std::size_t count = 0;
};

// Use the same A pose passed to query_collision; display coordinates fit float.
DebugLines collision_lines(const CollisionQuery& query, const physics::math::Transform& world_from_a);
std::array<char, 256> collision_title(const CollisionQuery& query);

} // namespace viewer
