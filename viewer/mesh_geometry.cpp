#include "mesh_geometry.h"

#include <cmath>
#include <numbers>
#include <vector>

namespace viewer {
namespace {

void append_round_surface(std::vector<Vertex>& vertices, double radius, double half_length,
                          int segments, int latitude_divisions) {
    const bool has_cylinder = half_length > 0.0;
    const int equator = latitude_divisions / 2;
    const int bottom = latitude_divisions + static_cast<int>(has_cylinder);

    const auto vertex = [&](int ring, double cosine, double sine) -> Vertex {
        if (ring == 0) {
            return {0, static_cast<float>(half_length + radius), 0, 0, 1, 0};
        }
        if (ring == bottom) {
            return {0, static_cast<float>(-half_length - radius), 0, 0, -1, 0};
        }
        const bool lower = ring > equator;
        const int latitude = ring - static_cast<int>(has_cylinder && lower);
        const double phi = std::numbers::pi * latitude / latitude_divisions;
        const bool at_equator = latitude == equator && latitude_divisions % 2 == 0;
        const double radial = at_equator ? 1.0 : std::sin(phi);
        const double ny = at_equator ? 0.0 : std::cos(phi);
        const double nx = radial * cosine;
        const double nz = radial * sine;
        const double center = lower ? -half_length : half_length;
        return {static_cast<float>(radius * nx), static_cast<float>(center + radius * ny),
                static_cast<float>(radius * nz), static_cast<float>(nx),
                static_cast<float>(ny), static_cast<float>(nz)};
    };

    for (int segment = 0; segment < segments; ++segment) {
        const double theta = 2.0 * std::numbers::pi * segment / segments;
        // Wrap to the exact first longitude so both seam records agree.
        const double next_theta = 2.0 * std::numbers::pi * ((segment + 1) % segments) / segments;
        const double cosine = std::cos(theta), sine = std::sin(theta);
        const double next_cosine = std::cos(next_theta), next_sine = std::sin(next_theta);
        for (int ring = 0; ring < bottom; ++ring) {
            const Vertex upper = vertex(ring, cosine, sine);
            const Vertex upper_next = vertex(ring, next_cosine, next_sine);
            const Vertex lower = vertex(ring + 1, cosine, sine);
            const Vertex lower_next = vertex(ring + 1, next_cosine, next_sine);
            // Skip the triangle with a collapsed edge at each pole.
            if (ring != 0) {
                vertices.push_back(upper);
                vertices.push_back(upper_next);
                vertices.push_back(lower);
            }
            if (ring + 1 != bottom) {
                vertices.push_back(lower);
                vertices.push_back(upper_next);
                vertices.push_back(lower_next);
            }
        }
    }
}

} // namespace

void append_sphere(std::vector<Vertex>& vertices, const physics::geometry::Sphere& sphere,
                   int segments, int latitude_divisions) {
    append_round_surface(vertices, sphere.radius(), 0.0, segments, latitude_divisions);
}

void append_capsule(std::vector<Vertex>& vertices, const physics::geometry::Capsule& capsule,
                    int segments, int hemisphere_divisions) {
    append_round_surface(vertices, capsule.radius(), capsule.half_length(), segments, 2 * hemisphere_divisions);
}

} // namespace viewer
