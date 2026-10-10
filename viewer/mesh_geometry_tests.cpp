#include "mesh_geometry.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using viewer::Vertex;
using physics::math::Vec3;
using Point = std::array<float, 3>;

static_assert(std::is_standard_layout_v<Vertex> && std::is_trivially_copyable_v<Vertex>);
static_assert(sizeof(Vertex) == 6 * sizeof(float));
static_assert(offsetof(Vertex, px) == 0 && offsetof(Vertex, py) == sizeof(float) &&
              offsetof(Vertex, pz) == 2 * sizeof(float));
static_assert(offsetof(Vertex, nx) == 3 * sizeof(float) && offsetof(Vertex, ny) == 4 * sizeof(float) &&
              offsetof(Vertex, nz) == 5 * sizeof(float));

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

Point position(const Vertex& vertex) { return {vertex.px, vertex.py, vertex.pz}; }
Point normal(const Vertex& vertex) { return {vertex.nx, vertex.ny, vertex.nz}; }
Vec3 vector(Point point) { return {point[0], point[1], point[2]}; }

void verify_surface(const std::vector<Vertex>& vertices, std::size_t first, std::size_t end,
                    double radius, double half_length, std::size_t segments, std::size_t latitude_divisions) {
    const std::size_t cylinder_triangles = half_length > 0.0 ? 2 * segments : 0;
    const std::size_t triangles = 2 * segments * (latitude_divisions - 1) + cylinder_triangles;
    check(end - first == 3 * triangles, "Unexpected triangle count");
    // Allow float rounding in position and normal storage and in the derived comparisons.
    constexpr double tolerance = 8 * std::numeric_limits<float>::epsilon();
    const double extent = half_length + radius;
    const double position_tolerance = tolerance * extent;
    std::map<Point, Point> normals_by_position;
    std::map<std::pair<Point, Point>, std::size_t> edges;
    std::size_t cylinder_count = 0;
    for (std::size_t index = first; index < end; index += 3) {
        const std::array corners{position(vertices[index]), position(vertices[index + 1]), position(vertices[index + 2])};
        const Vec3 geometric = cross(vector(corners[1]) - vector(corners[0]), vector(corners[2]) - vector(corners[0]));
        check(dot(geometric, geometric) > 0.0, "Degenerate triangle");
        bool radial_band = half_length > 0.0;
        for (std::size_t corner = 0; corner < corners.size(); ++corner) {
            const Point point = corners[corner];
            const Point unit_normal = normal(vertices[index + corner]);
            const auto finite = [](float value) { return std::isfinite(value); };
            check(std::all_of(point.begin(), point.end(), finite) &&
                  std::all_of(unit_normal.begin(), unit_normal.end(), finite), "Nonfinite vertex");
            const Vec3 analytical = vector(unit_normal);
            const Vec3 from_segment = vector(point) - Vec3{0, std::clamp(double(point[1]), -half_length, half_length), 0};
            check(std::abs(length(from_segment) - radius) <= position_tolerance, "Vertex lies off its surface");
            check(std::abs(length(analytical) - 1.0) <= tolerance, "Normal is not unit length");
            check(length(from_segment - radius * analytical) <= position_tolerance, "Incorrect analytical normal");
            check(dot(geometric, analytical) > 0.0, "Winding disagrees with analytical normal");
            radial_band = radial_band && std::abs(point[1]) == static_cast<float>(half_length);
            const auto [entry, inserted] = normals_by_position.emplace(point, unit_normal);
            check(inserted || entry->second == unit_normal, "Normal discontinuity at a shared position");
            ++edges[{point, corners[(corner + 1) % corners.size()]}];
        }
        if (radial_band) {
            ++cylinder_count;
            for (std::size_t corner = 0; corner < corners.size(); ++corner) {
                check(vertices[index + corner].ny == 0.0f, "Cylinder junction normal is not radial");
            }
        }
    }
    check(cylinder_count == cylinder_triangles, "Expected one cylinder band and no internal disks");
    for (const auto& [edge, count] : edges) {
        const auto reverse = edges.find({edge.second, edge.first});
        check(count == 1 && reverse != edges.end() && reverse->second == 1,
              "Unpaired edge: seam, junction, or pole is open or overlapping");
    }
    check(normals_by_position.at({0, static_cast<float>(extent), 0}) == Point{0, 1, 0}, "Incorrect top pole");
    check(normals_by_position.at({0, static_cast<float>(-extent), 0}) == Point{0, -1, 0}, "Incorrect bottom pole");
    for (const auto& [point, analytical] : normals_by_position) {
        check(std::abs(point[1]) <= static_cast<float>(extent), "Vertex exceeds axial extent");
    }
}

} // namespace

int main() {
    for (const auto& [segments, latitudes] : {std::pair{3, 2}, {13, 7}, {32, 16}, {64, 32}}) {
        for (double radius : {0.125, 0.65, 4.0}) {
            std::vector<Vertex> vertices;
            viewer::append_sphere(vertices, physics::geometry::Sphere{radius}, segments, latitudes);
            verify_surface(vertices, 0, vertices.size(), radius, 0.0, segments, latitudes);
        }
    }
    for (const auto& [segments, divisions] : {std::pair{3, 1}, {13, 3}, {32, 8}, {64, 16}}) {
        for (const auto& [radius, half_length] : {std::pair{0.125, 1.5}, {0.48, 0.48}, {4.0, 0.25}, {0.65, 0.0}}) {
            std::vector<Vertex> vertices;
            viewer::append_sphere(vertices, physics::geometry::Sphere{radius}, segments, 2 * divisions);
            const std::size_t capsule_first = vertices.size();
            viewer::append_capsule(vertices, physics::geometry::Capsule{radius, half_length}, segments, divisions);
            verify_surface(vertices, capsule_first, vertices.size(), radius, half_length, segments, 2 * divisions);
            verify_surface(vertices, 0, capsule_first, radius, 0.0, segments, 2 * divisions);
            if (half_length == 0.0) {
                for (std::size_t index = 0; index < capsule_first; ++index) {
                    check(position(vertices[index]) == position(vertices[capsule_first + index]) &&
                          normal(vertices[index]) == normal(vertices[capsule_first + index]),
                          "Zero-length capsule does not match sphere");
                }
            }
        }
    }
    std::cout << "Sphere and capsule geometry passed at four resolutions\n";
}
