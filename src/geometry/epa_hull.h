#pragma once

#include "epa_seed.h"
#include "physics/geometry/support.h"
#include "physics/math/vec3.h"

#include <array>
#include <limits>
#include <span>

namespace physics::geometry::detail {

// The seed's existing normalized numerical policy, shared without changing it.
inline constexpr double position_error = 256.0 * std::numeric_limits<double>::epsilon();
inline constexpr double area_relative = 128.0 * std::numeric_limits<double>::epsilon();

struct HullView {
    std::span<const SupportPoint> vertices;
    std::span<const SeedFace> faces;
    math::Vec3 interior;
    double scale;
};

struct HullValidationScratch {
    std::span<unsigned char> referenced;
    std::span<std::array<int, 3>> neighbors;
    std::span<unsigned char> visited;
    std::span<int> queue;
};

struct FaceGeometry {
    math::Vec3 normal;
    double offset; // Normalized signed length.
    double margin; // Normalized length including normal conditioning.
};

bool finite(math::Vec3 v);
double coordinate_scale(math::Vec3 v);
double point_scale(const SupportPoint& point);
bool valid_point(const SupportPoint& point, double scale);
bool distinct(math::Vec3 a, math::Vec3 b, double scale);

// Face indices and positive scale are established caller invariants. These
// functions check new geometry, not previously validated storage bounds.
bool hull_face_geometry(const HullView& hull, const std::array<int, 3>& indices, FaceGeometry& geometry);
bool hull_make_face(const HullView& hull, std::array<int, 3> indices, SeedFace& face);
bool validate_hull(const HullView& hull, HullValidationScratch scratch, bool require_origin_enclosure);

// Transactional ordering with caller-owned scratch; shared by small seeds and
// larger EPA workspaces. The horizon must be exactly one directed closed loop.
bool order_horizon(std::span<SeedEdge> edges, std::span<SeedEdge> ordered,
                   std::span<unsigned char> used, int vertex_capacity);
SeedStatus collect_horizon(const HullView& hull, std::span<const unsigned char> visible,
                           std::span<SeedEdge> horizon, std::span<SeedEdge> ordered,
                           std::span<unsigned char> used, int& horizon_count);

// Valid faces/indices and sufficiently sized scratch are caller invariants.
// Called only after all fallible construction checks; no allocation or failure.
int compact_hull_vertices(std::span<SupportPoint> vertices, std::span<SeedFace> faces,
                          std::span<unsigned char> referenced, std::span<int> remap);

} // namespace physics::geometry::detail
