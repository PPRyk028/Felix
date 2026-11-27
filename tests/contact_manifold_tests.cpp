#include "physics/geometry/contact.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string_view>
#include <variant>

namespace {
using namespace physics::math;
using namespace physics::geometry;
using Status = ContactManifoldStatus;

constexpr std::array<Vec3, 3> basis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double roundoff = 64 * eps;
constexpr double tiny = std::numeric_limits<double>::denorm_min();
int checks = 0;

void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

double magnitude(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool near(Vec3 a, Vec3 b, double tolerance) {
    return finite(a - b) && magnitude(a - b) <= tolerance;
}

Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    check(q.has_value(), "Fixture rotation");
    return *q;
}

double shape_scale(const ConvexShape& shape) {
    if (const auto* box = std::get_if<Box>(&shape)) return magnitude(box->half_extents());
    return std::get<Sphere>(shape).radius();
}

bool surface(const ConvexShape& shape, Vec3 point) {
    if (const auto* box = std::get_if<Box>(&shape)) {
        const Vec3 half = box->half_extents();
        // Normalize each coordinate separately to catch thin-axis drift.
        const double boundary = magnitude({point.x / half.x, point.y / half.y, point.z / half.z});
        return std::abs(boundary - 1.0) <= roundoff;
    }
    const double radius = std::get<Sphere>(shape).radius();
    return std::abs(length(point / radius) - 1.0) <= roundoff;
}

void verify_status(const ContactManifoldResult& result, Status expected) {
    check(result.status == expected, "Expected manifold status");
    check(result.manifold.has_value() == (expected == Status::Generated), "Payload exists only on Generated");
}

void verify_geometry(const ConvexShape& a, const ConvexShape& b, const Transform& pose,
                     const ContactManifold& manifold) {
    const bool boxes = std::holds_alternative<Box>(a) && std::holds_alternative<Box>(b);
    check(manifold.count >= 1 && manifold.count <= 4, "Manifold count is in range");
    check(std::abs(length(manifold.normal_a) - 1.0) <= roundoff, "Finite unit normal");
    const double box_scale = std::max({shape_scale(a), shape_scale(b), magnitude(pose.translation)});
    double deepest = 0.0;
    for (std::size_t i = 0; i < manifold.count; ++i) {
        const auto& point = manifold.points[i];
        check(finite(point.local_point_a) && finite(point.local_point_b) && std::isfinite(point.separation),
              "Finite surface anchors and separation");
        check(surface(a, point.local_point_a) && surface(b, point.local_point_b), "Independent relative surface membership");
        const double scale = boxes ? box_scale :
            std::max({magnitude(pose.translation), magnitude(point.local_point_a),
                      magnitude(point.local_point_b), std::abs(point.separation)});
        const double tolerance = roundoff * scale;
        const Vec3 displacement = transform_point(pose, point.local_point_b) - point.local_point_a;
        check(std::abs(dot(displacement, manifold.normal_a) - point.separation) <= 2 * tolerance,
              "Signed separation reconstructs");
        check(near(displacement, point.separation * manifold.normal_a, tolerance), "Strict tangential anchor matching");
        deepest = std::min(deepest, point.separation);
    }
    check(boxes ? deepest < 0.0 : manifold.count == 1 && manifold.points[0].separation <= 0.0,
          "Deepest point penetrates for boxes and is nonpositive for analytical pairs");
    for (std::size_t i = manifold.count; i < manifold.points.size(); ++i) {
        const auto& point = manifold.points[i];
        check(near(point.local_point_a, {}, 0) && near(point.local_point_b, {}, 0) && point.separation == 0,
              "Inactive slots are zero");
    }
}

ContactManifold generated(const ConvexShape& a, const ConvexShape& b, const Transform& pose) {
    const auto result = generate_contact_manifold(a, b, pose);
    verify_status(result, Status::Generated);
    verify_geometry(a, b, pose, *result.manifold);
    return *result.manifold;
}

void compare_in_world(const ContactManifold& original, const ContactManifold& other,
                      const Transform& world_a, const Transform& world_b, bool swapped, double scale = 1.0) {
    const double tolerance = 8 * roundoff * scale;
    const Vec3 normal = transform_direction(world_a, original.normal_a);
    check(near(transform_direction(swapped ? world_b : world_a, other.normal_a),
               swapped ? -normal : normal, 8 * roundoff), "World normal transforms or reverses");
    check(original.count == other.count, "Frame change keeps the contact count");
    for (std::size_t i = 0; i < original.count; ++i) {
        const auto& p = original.points[i];
        bool found = false;
        for (std::size_t j = 0; j < other.count; ++j) {
            const auto& q = other.points[j];
            found |= near(transform_point(world_a, p.local_point_a),
                          transform_point(world_a, swapped ? q.local_point_b : q.local_point_a), tolerance) &&
                     near(transform_point(world_b, p.local_point_b),
                          transform_point(world_b, swapped ? q.local_point_a : q.local_point_b), tolerance) &&
                     std::abs(p.separation - q.separation) <= tolerance;
        }
        check(found, "World anchor pair and separation are preserved");
    }
}

void verify_equivariance(const ConvexShape& a, const ConvexShape& b, const Transform& pose,
                         const ContactManifold& original) {
    const Transform world_a{{2, -0.4, 1}, rotation({1, 2, -3}, 0.61)};
    const Transform world_b = world_a * pose;
    const auto moved = generated(a, b, relative_transform(world_a, world_b));
    const auto swapped = generated(b, a, relative_transform(world_b, world_a));
    compare_in_world(original, moved, world_a, world_b, false);
    compare_in_world(original, swapped, world_a, world_b, true);
}

double cyclic_area(const ContactManifold& manifold) {
    double twice = 0, sign = 0;
    const Vec3 root = manifold.points[0].local_point_a;
    for (std::size_t i = 1; i + 1 < manifold.count; ++i) {
        const double turn = dot(cross(manifold.points[i].local_point_a - root,
                                      manifold.points[i + 1].local_point_a - root), manifold.normal_a);
        if (i == 1) sign = turn;
        check(turn * sign > 0, "Area fan has consistent cyclic orientation");
        twice += turn;
    }
    return 0.5 * std::abs(twice);
}

void face_contacts() {
    const Box cube{{0.5, 0.5, 0.5}};
    const Transform flat{{0, 0.9, 0}, {}};
    const auto rectangle = generated(cube, cube, flat);
    check(rectangle.count == 4 && near(rectangle.normal_a, basis[1], 0), "Flat face keeps four points");
    for (double x : {-0.5, 0.5}) {
        for (double z : {-0.5, 0.5}) {
            bool found = false;
            for (const auto& p : rectangle.points) {
                found |= near(p.local_point_a, {x, 0.5, z}, 0) &&
                         near(p.local_point_b, {x, -0.5, z}, 0) && std::abs(p.separation + 0.1) <= eps;
            }
            check(found, "All analytical overlap corners pass through");
        }
    }

    const Transform yaw{flat.translation, rotation(basis[1], std::numbers::pi / 4)};
    const auto octagon = generated(cube, cube, yaw);
    const double corner = (std::sqrt(2.0) - 1) / 2;
    check(octagon.count == 4 && std::abs(cyclic_area(octagon) - 2 * (0.25 + corner * corner)) <= roundoff,
          "Regular octagon reduces to an analytical maximum square in cyclic order");

    const Box reference{{1.2, 0.5, 2}}, incident{{1, 0.15, 0.5}};
    const double pitch = 0.1, c = std::cos(pitch), s = std::sin(pitch);
    const Transform asym{{1.2 - c - 0.15 * s, 0.25 + 0.15 * c, 0},
                         rotation(basis[2], pitch) * rotation(basis[1], std::atan2(3.0, 4.0))};
    // In pre-pitch coordinates, clipping removes the (1.1, -0.2) corner
    // at x = 1. Shoelace areas of the five quads are 0.989583..., 1.052083...,
    // 1.833333..., 1.9375, and 1.15625. Pitch scales them all by cos(pitch).
    const std::array<Vec3, 4> optimal{{{-1.1, 0, 0.2}, {-0.5, 0, 1}, {1, 0, -0.125}, {0.5, 0, -1}}};
    const auto unique = generated(reference, incident, asym);
    check(unique.count == 4 && near(unique.normal_a, basis[1], roundoff) &&
          std::abs(cyclic_area(unique) - 1.9375 * c) <= 4 * roundoff, "Asymmetric pentagon has the unique maximum quad");
    for (Vec3 vertex : optimal) {
        const Vec3 expected{1.2 + c * (vertex.x - 1), 0.5, vertex.z};
        check(std::any_of(unique.points.begin(), unique.points.end(), [&](const ContactPoint& point) {
            return near(point.local_point_a, expected, 4 * roundoff);
        }), "Maximum quad contains the specified analytical vertex");
    }
    const double deepest = std::min_element(unique.points.begin(), unique.points.end(),
        [](const ContactPoint& a, const ContactPoint& b) { return a.separation < b.separation; })->separation;
    check(std::abs(deepest - (-0.25 - 1.1 * s)) <= roundoff, "Reduction retains the unique analytical deepest point");
    verify_equivariance(reference, incident, asym, unique);

    const Box blade{{0.5, 0.2, 5e-16}};
    const double end = std::sqrt(0.5) * 0.5;
    const Box narrow_reference{{0.4 + end, 0.5, 2}};
    const Transform narrow{{0.4, 0.69, 0.4}, rotation(basis[1], std::numbers::pi / 4)};
    const auto line = generated(narrow_reference, blade, narrow);
    check(line.count >= 2 && line.count <= 3, "Nearly collinear clipped face reduces to its support span");
    double lo = 1.0, hi = -1.0;
    for (std::size_t i = 0; i < line.count; ++i) {
        lo = std::min(lo, line.points[i].local_point_a.x);
        hi = std::max(hi, line.points[i].local_point_a.x);
    }
    check(std::abs(lo - (0.4 - end)) <= roundoff && std::abs(hi - (0.4 + end)) <= roundoff,
          "Degenerate reduction retains both projected extremes");
}

void verify_flat_corners(const ContactManifold& manifold, Vec3 half) {
    check(manifold.count == 4, "Representable flat patch retains four corners");
    for (double x : {-half.x, half.x}) {
        for (double z : {-half.z, half.z}) {
            check(std::any_of(manifold.points.begin(), manifold.points.end(), [&](const ContactPoint& point) {
                return near(point.local_point_a, {x, half.y, z}, 0.0);
            }), "Flat patch retains the exact resolved corner");
        }
    }
}

void small_face_degeneracies() {
    const Quat yaw = rotation(basis[1], std::numbers::pi / 4);
    const Box wide{{2, 0.5, 0.5}}, slab{{1, 0.2, 1}};
    for (double shift : {-1e-15, 0.0, 5e-16, 1e-15}) {
        const Transform pose{{0, 0.6, 0.5 - std::sqrt(2.0) + shift}, yaw};
        const auto triangle = generated(wide, slab, pose);
        check(triangle.count == 3, "Grazing corner keeps the three resolved vertices");
        for (std::size_t i = 0; i < triangle.count; ++i) {
            for (std::size_t j = i + 1; j < triangle.count; ++j) {
                check(magnitude(triangle.points[i].local_point_a - triangle.points[j].local_point_a) > 0.5,
                      "Grazing corner leaves no coincident pair");
            }
        }
        verify_equivariance(wide, slab, pose, triangle);
    }

    const Box reference{{1, 0.5, 2}}, blade{{0.5, 0.2, 5e-16}};
    constexpr double tilt = 0.01;
    const Transform shifted{{0.4, 0.69, 0.4}, rotation({1, 0, 1}, tilt) * yaw};
    const auto line = generated(reference, blade, shifted);
    check(line.count == 2, "Unclipped shifted blade reduces to two endpoints");
    check(std::abs(length(line.points[1].local_point_a - line.points[0].local_point_a) - std::cos(tilt)) <= roundoff,
          "Shifted blade retains its full projected support span");

    const Box cube{{0.5, 0.5, 0.5}};
    const auto centered = generated(cube, blade, {{0, 0.69, 0}, {}});
    verify_flat_corners(centered, {0.5, 0.5, 5e-16});
}

void thin_faces() {
    const auto verify = [](const Box& wide, const Box& thin, const Transform& pose) {
        const auto result = generated(wide, thin, pose);
        const auto reversed = generated(thin, wide, inverse(pose));
        check(result.count == 4 && reversed.count == 4, "Thin clipping retains a four-point face");
    };
    const Quat yaw = rotation(basis[1], 0.17);
    verify(Box{{1, 0.5, 1}}, Box{{1e-6, 0.5, 1}}, {{0.1, 0.9, 0.1}, yaw});
    const Box cube{{0.5, 0.5, 0.5}}, plate{{0.7, 1e-12, 0.8}};
    verify(cube, plate, {{0.1, 0.49, 0.13}, yaw});
    const Transform thin_ref{{0.1, 0.49, 0.13}, yaw};
    generated(plate, cube, thin_ref);
    const Box wide{{1, 0.5, 1}}, blade{{1, 0.5, 1e-12}};
    verify(wide, blade, {{0.1, 0.9, 0.13}, yaw});
}

struct RodFixture {
    Box box;
    Transform pose;
    Vec3 a, b, normal;
    double depth;
};

RodFixture crossed_rods(double angle, double longitudinal) {
    const Quat a = rotation(basis[0], std::numbers::pi / 4);
    const Quat b = rotation(basis[2], angle) * rotation(basis[0], -std::numbers::pi / 4);
    const Vec3 anchor_a{0.17 * longitudinal, 0.2, 0.2}, anchor_b{-0.23 * longitudinal, 0.2, -0.2};
    const double depth = 0.02 * std::min(angle, 0.2);
    const Transform world_b{rotate(a, anchor_a) - rotate(b, anchor_b) - depth * basis[2], b};
    return {Box{{1, 0.2, 0.2}}, relative_transform({{}, a}, world_b), anchor_a, anchor_b,
            rotate(conjugate(a), basis[2]), depth};
}

double corner_gap(const Box& a, const Box& b, const Transform& pose, Vec3 axis) {
    const auto projection = [](Vec3 half, Vec3 direction) {
        double extent = 0.0;
        for (double x : {-half.x, half.x}) {
            for (double y : {-half.y, half.y}) {
                for (double z : {-half.z, half.z}) {
                    extent = std::max(extent, std::abs(dot(Vec3{x, y, z}, direction)));
                }
            }
        }
        return extent;
    };
    return std::abs(dot(pose.translation, axis)) - projection(a.half_extents(), axis) -
           projection(b.half_extents(), transform_direction(inverse(pose), axis));
}

void edge_contacts() {
    const auto strict = crossed_rods(std::numbers::pi / 2, 1);
    const double gap = corner_gap(strict.box, strict.box, strict.pose, strict.normal);
    for (Vec3 axis : basis) {
        check(gap < 0 && gap > corner_gap(strict.box, strict.box, strict.pose, axis) + 8 * roundoff &&
              gap > corner_gap(strict.box, strict.box, strict.pose, transform_direction(strict.pose, axis)) + 8 * roundoff,
              "Independent corner projections certify strict edge dominance");
    }
    const auto verify = [](const RodFixture& fixture, double parameter_tolerance) {
        const auto result = generated(fixture.box, fixture.box, fixture.pose);
        check(result.count == 1 && near(result.normal_a, fixture.normal, roundoff), "Skew contact has the analytical normal");
        const auto& p = result.points[0];
        check(std::abs(p.separation + fixture.depth) <= roundoff &&
              p.local_point_a.y == fixture.a.y && p.local_point_a.z == fixture.a.z &&
              p.local_point_b.y == fixture.b.y && p.local_point_b.z == fixture.b.z,
              "Strict finite-edge geometry and depth");
        check(near(p.local_point_a, fixture.a, parameter_tolerance) && near(p.local_point_b, fixture.b, parameter_tolerance),
              "Analytical skew-line parameters satisfy the separate conditioning bound");
        return result;
    };
    const auto edge = verify(strict, roundoff);
    verify_equivariance(strict.box, strict.box, strict.pose, edge);
    for (double angle : {1e-3, 1e-6}) {
        for (double longitudinal : {1.0, 4.0}) {
            const auto rods = crossed_rods(angle, longitudinal);
            verify(rods, roundoff * std::max(1.0, magnitude(rods.pose.translation)) / std::sin(angle));
        }
    }
}

void unresolved_edge() {
    // The long edges differ by about 1.5e-13 radians. The input rotation is
    // within the unit tolerance, but the line solve amplifies pose rounding
    // enough to move the closest B anchor beyond its finite supporting edge.
    const Box a{{1, 1.1828113711120711e-12, 3.6502625356951492e-08}};
    const Box b{{1, 0.9396867644990452, 0.00081790462100122391}};
    const Transform pose{{1.0230683485605305, -0.13124991409451081, 0.93047590636291932},
                         {0.75516086855949571, -0.65553952023999429, 2.6232546241155156e-14, 7.0922297414360461e-14}};
    const Vec3 db = transform_direction(pose, basis[0]);
    const Vec3 perpendicular{0, db.y, db.z};
    const Vec3 ha = a.half_extents(), hb = b.half_extents();
    const Vec3 offset = transform_point(pose, {0, hb.y, -hb.z}) - Vec3{0, ha.y, ha.z};
    const double parameter = -dot(offset, perpendicular) / length_squared(perpendicular);
    check(magnitude(perpendicular) > roundoff && parameter < -1.0 - 1e-6,
          "Finite skew-line reconstruction lies beyond the B segment");
    verify_status(generate_contact_manifold(a, b, pose), Status::Indeterminate);
}

void analytical_contacts() {
    const Box box{{1, 1, 1}};
    const Sphere sphere{1}, small{tiny};
    const auto parity = [](const ConvexShape& a, const ConvexShape& b, const Transform& pose, Status expected) {
        const auto old = generate_contact(a, b, pose, 0.0);
        const auto result = generate_contact_manifold(a, b, pose);
        verify_status(result, expected);
        const auto legacy = expected == Status::Generated ? ContactStatus::Generated : ContactStatus::Separated;
        check(old.status == legacy, "Analytical pairs preserve the single-contact status");
        if (result.manifold) {
            verify_geometry(a, b, pose, *result.manifold);
            const auto& point = result.manifold->points[0];
            check(near(result.manifold->normal_a, old.contact->normal_a, 0) &&
                  near(point.local_point_a, old.contact->point.local_point_a, 0) &&
                  near(point.local_point_b, old.contact->point.local_point_b, 0) &&
                  point.separation == old.contact->point.separation, "Analytical pairs preserve anchors, normal and depth");
        }
    };
    for (double x : {1.5, 2.0, 2.5}) {
        const Transform pose{{x, 0, 0}, {}};
        const Status expected = x > 2 ? Status::Separated : Status::Generated;
        parity(sphere, sphere, pose, expected);
        parity(box, sphere, pose, expected);
        parity(sphere, box, inverse(pose), expected);
        if (expected == Status::Separated) {
            check(gjk_distance(sphere, sphere, pose).status == GJKStatus::Separated &&
                  gjk_distance(box, sphere, pose).status == GJKStatus::Separated &&
                  gjk_distance(sphere, box, inverse(pose)).status == GJKStatus::Separated,
                  "GJK certifies the gap for all analytical pair orders");
        }
        if (x == 2.0) {
            check(generated(box, sphere, pose).points[0].separation == 0.0 &&
                  generated(sphere, sphere, pose).points[0].separation == 0.0, "Analytical exact touching reports zero");
        }
    }
    const Box small_box{{tiny, tiny, tiny}};
    const Transform axial{{tiny, 0, 0}, {}};
    parity(small, small, axial, Status::Generated);
    parity(small_box, small, axial, Status::Generated);
    parity(small, small_box, inverse(axial), Status::Generated);
    const Transform eccentric{{1.3, 0.2, 0.1}, rotation({3, 1, 2}, 0.4)};
    verify_equivariance(sphere, sphere, eccentric, generated(sphere, sphere, eccentric));
    verify_equivariance(box, sphere, eccentric, generated(box, sphere, eccentric));
}

void statuses() {
    const Box box{{0.5, 0.5, 0.5}};
    const Sphere sphere{0.5};
    const Capsule capsule{0.5, 0.5};
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    for (const Transform& invalid : {Transform{{nan, 0, 0}, {}}, Transform{{0, inf, 0}, {}},
                                     Transform{{}, {nan, 0, 0, 0}}, Transform{{}, {1, 0, inf, 0}},
                                     Transform{{}, {0, 0, 0, 0}}, Transform{{}, {1, 0, 0, 0.1}}}) {
        verify_status(generate_contact_manifold(box, box, invalid), Status::InvalidInput);
        verify_status(generate_contact_manifold(sphere, sphere, invalid), Status::InvalidInput);
        verify_status(generate_contact_manifold(capsule, box, invalid), Status::InvalidInput);
    }
    verify_status(generate_contact_manifold(capsule, capsule, {}), Status::UnsupportedPair);
    for (const ConvexShape& shape : {ConvexShape{box}, ConvexShape{sphere}}) {
        verify_status(generate_contact_manifold(capsule, shape, {}), Status::UnsupportedPair);
        verify_status(generate_contact_manifold(shape, capsule, {}), Status::UnsupportedPair);
    }
    for (double height : {1.0, 1.0 - 4 * eps, 1.0 + 4 * eps}) {
        verify_status(generate_contact_manifold(box, box, {{0, height, 0}, {}}), Status::Indeterminate);
    }
    const auto near_parallel = crossed_rods(1e-14, 1);
    const Vec3 weak_cross = cross(basis[0], transform_direction(near_parallel.pose, basis[0]));
    check(magnitude(weak_cross) > 0 && magnitude(weak_cross) <= roundoff,
          "Near-parallel fixture has a nonzero unresolved cross axis");
    const double weak_gap = corner_gap(near_parallel.box, near_parallel.box, near_parallel.pose, near_parallel.normal);
    for (Vec3 axis : basis) {
        check(weak_gap > corner_gap(near_parallel.box, near_parallel.box, near_parallel.pose, axis) &&
              weak_gap > corner_gap(near_parallel.box, near_parallel.box, near_parallel.pose,
                                    transform_direction(near_parallel.pose, axis)),
              "Near-parallel axis competes with the face axes");
    }
    verify_status(generate_contact_manifold(near_parallel.box, near_parallel.box, near_parallel.pose), Status::Indeterminate);
    const Box enormous{{1e308, 1e308, 1e308}};
    verify_status(generate_contact_manifold(enormous, enormous, {{1e308, 0, 0}, rotation({1, 1, 1}, 0.7)}),
                  Status::NumericalFailure);
    // Even a separating X-axis cannot excuse an overflowing Y projection.
    verify_status(generate_contact_manifold(Box{{1, 1e308, 1}}, Box{{1, 1e308, 1}}, {{1e307, 0, 0}, {}}),
                  Status::NumericalFailure);
    verify_status(generate_contact_manifold(Sphere{tiny}, Sphere{tiny}, {{tiny, tiny, 0}, {}}), Status::NumericalFailure);
    const Box smallest{{tiny, tiny, tiny}};
    verify_status(generate_contact_manifold(smallest, smallest, {{128 * tiny, 0, 0}, {}}), Status::Separated);
    verify_status(generate_contact_manifold(smallest, smallest, {}), Status::Indeterminate);
    const Box subnormal{{512 * tiny, 512 * tiny, 512 * tiny}};
    const auto small_patch = generated(subnormal, subnormal, {{0, 768 * tiny, 0}, {}});
    verify_flat_corners(small_patch, subnormal.half_extents());
    check(small_patch.points[0].separation == -256 * tiny, "Exact subnormal penetration survives");
    verify_status(generate_contact_manifold(box, Box{{tiny, 0.5, 0.5}}, {{0.125, 0.9, 0}, {}}),
                  Status::NumericalFailure);
    const Transform gap{{3, 0, 0}, {}};
    for (const ConvexShape& shape : {ConvexShape{box}, ConvexShape{sphere}}) {
        verify_status(generate_contact_manifold(shape, shape, gap), Status::Separated);
        check(gjk_distance(shape, shape, gap).status == GJKStatus::Separated, "GJK independently certifies the gap");
    }
    const Box edge_a{{1, 0.25, 0.35}}, edge_b{{0.9, 0.3, 0.23}};
    const Transform edge_gap{{0.5, 0.6, -1}, rotation({0.1, 1, -0.5}, 0.9)};
    for (Vec3 axis : basis) {
        check(corner_gap(edge_a, edge_b, edge_gap, axis) < 0 &&
              corner_gap(edge_a, edge_b, edge_gap, transform_direction(edge_gap, axis)) < 0,
              "No face axis certifies the edge-only gap");
    }
    verify_status(generate_contact_manifold(edge_a, edge_b, edge_gap), Status::Separated);
    check(gjk_distance(edge_a, edge_b, edge_gap).status == GJKStatus::Separated, "GJK confirms edge-only separation");
}

void random_regression() {
    std::mt19937 random{0xB045};
    // Convert raw generator output for identical specimens across standard libraries.
    const auto sample = [&]() { return static_cast<double>(random()) / std::mt19937::max(); };
    for (bool thin : {false, true}) {
        int generated_count = 0, separated_count = 0;
        for (int i = 0; i < 96; ++i) {
            const Box a{{0.7 + sample(), 0.5 + sample(), 0.5 + sample()}};
            const Box b{{0.5 + sample(), thin ? 1e-9 : 0.5 + sample(), 0.6 + sample()}};
            const double reach = i % 2 == 0 ? 1.8 : 3.5;
            const Transform pose{{reach * (2 * sample() - 1), reach * (2 * sample() - 1), reach * (2 * sample() - 1)},
                                 rotation({1, sample(), 2 * sample() - 1}, 2 * sample())};
            const auto result = generate_contact_manifold(a, b, pose);
            check(result.status != Status::InvalidInput && result.status != Status::UnsupportedPair,
                  "Valid random boxes dispatch to Box–Box geometry");
            check(result.status != Status::NumericalFailure, "Order-one random arithmetic stays representable");
            const auto gjk = gjk_distance(a, b, pose);
            if (result.status == Status::Generated) {
                verify_status(result, Status::Generated);
                verify_geometry(a, b, pose, *result.manifold);
                check(gjk.status != GJKStatus::Separated, "GJK does not contradict generated penetration");
                ++generated_count;
            } else {
                check(!result.manifold.has_value(), "Non-generated random result has no payload");
                if (result.status == Status::Separated) {
                    check(gjk.status == GJKStatus::Separated, "GJK agrees with certified separation");
                    ++separated_count;
                }
            }
        }
        check(generated_count >= 20 && separated_count >= 20, "Random regression covers both penetration and separation");
    }
}

} // namespace

int main() {
    face_contacts();
    small_face_degeneracies();
    thin_faces();
    edge_contacts();
    unresolved_edge();
    analytical_contacts();
    statuses();
    random_regression();
    std::cout << "contact_manifold_tests: " << checks << " checks passed\n";
}
