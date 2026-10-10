#pragma once

#include "physics/geometry/shapes.h"

#include <vector>

namespace viewer {

struct Vertex {
    float px, py, pz;
    float nx, ny, nz;
};

// Viewer-scale inputs only: the tessellated surface must retain distinct
// neighboring positions in float, including both junctions of a nonzero cylinder.
// Use segments >= 3 and latitude_divisions >= 2.
void append_sphere(std::vector<Vertex>& vertices, const physics::geometry::Sphere& sphere,
                   int segments, int latitude_divisions);

// Same float contract. Use segments >= 3 and 1 <= hemisphere_divisions <= (INT_MAX - 1) / 2.
void append_capsule(std::vector<Vertex>& vertices, const physics::geometry::Capsule& capsule,
                    int segments, int hemisphere_divisions);

} // namespace viewer
