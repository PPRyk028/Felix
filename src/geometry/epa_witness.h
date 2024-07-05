#pragma once

#include "epa_expand.h"
#include "physics/math/vec3.h"

#include <optional>

namespace physics::geometry::detail {

struct EPAWitnesses {
    math::Vec3 point_a;
    math::Vec3 point_b;
    double uncertainty; // EPA allowance plus reconstruction arithmetic, length units.
};

// Pure, allocation-free reconstruction from the certified triangle only.
// nullopt means numerical/contract failure, never absence of penetration.
// Points are approximate convex combinations, not projected surface contacts.
[[nodiscard]] std::optional<EPAWitnesses> reconstruct_epa_witnesses(const EPAResult &result);

} // namespace physics::geometry::detail
