#pragma once

#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"

namespace physics::geometry::detail {

// Called with a finite pose and a unit rotation after public input validation.
[[nodiscard]] ContactManifoldResult box_box_manifold(
    const Box& a, const Box& b, const math::Transform& b_to_a);

} // namespace physics::geometry::detail
