#include "physics/geometry/contact.h"
#include "physics/geometry/shapes.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <variant>

using namespace physics::geometry;
using namespace physics::math;

namespace {

int checks = 0;
// Dimensionless allowance for chained transforms and reconstructed surface data.
constexpr double tolerance = 256.0 * std::numeric_limits<double>::epsilon();

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << description << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool near(Vec3 actual, Vec3 expected, double scale = 1.0) {
    return length((actual - expected) / scale) <= tolerance;
}

void check_surface(const ConvexShape& shape, Vec3 point) {
    if (const auto* sphere = std::get_if<Sphere>(&shape)) {
        check(std::abs(length(point / sphere->radius()) - 1.0) <= tolerance, "Sphere anchor is on its surface");
    } else {
        const Vec3 half = std::get<Box>(shape).half_extents();
        const double boundary = std::max({std::abs(point.x / half.x), std::abs(point.y / half.y),
                                          std::abs(point.z / half.z)});
        check(std::abs(boundary - 1.0) <= tolerance, "Box anchor is on its surface");
    }
}

ContactGeometry candidate(const ConvexShape& first, const ConvexShape& second,
                          const Transform& pose, double expected, double scale, double threshold = 0.0) {
    const auto result = generate_contact(first, second, pose, threshold);
    check(result.status == ContactStatus::Generated && result.contact.has_value(), "Expected a contact candidate");
    const auto& contact = *result.contact;
    const auto& point = contact.point;
    check(std::abs(length(contact.normal_a) - 1.0) <= tolerance, "Unit and finite normal");
    check(std::abs((point.separation - expected) / scale) <= tolerance, "Analytical signed separation");
    check_surface(first, point.local_point_a);
    check_surface(second, point.local_point_b);
    const Vec3 offset = transform_point(pose, point.local_point_b) - point.local_point_a;
    check(std::abs((dot(offset, contact.normal_a) - point.separation) / scale) <= tolerance,
          "Local anchors reconstruct separation");
    return contact;
}

void status(const ConvexShape& first, const ConvexShape& second, const Transform& pose,
            ContactStatus expected, double threshold = 0.0) {
    const auto result = generate_contact(first, second, pose, threshold);
    check(result.status == expected && !result.contact, "Expected status with no contact geometry");
}

void check_order(const ConvexShape& first, const ConvexShape& second, const Transform& pose,
                 const ContactGeometry& forward, double scale, double threshold = 0.0) {
    const auto reverse = candidate(second, first, inverse(pose), forward.point.separation, scale, threshold);
    check(near(reverse.point.local_point_a, forward.point.local_point_b, scale) &&
          near(reverse.point.local_point_b, forward.point.local_point_a, scale), "Swapped shape-local anchors");
    check(near(transform_direction(pose, reverse.normal_a), -forward.normal_a), "Swapped normal changes sign and frame");
}

void spheres() {
    const Quat rotation = *from_axis_angle({1, -2, 3}, 0.7);
    for (double scale : {1e-200, 1.0, 1e200}) {
        const Sphere first{2.0 * scale}, second{scale};
        const Transform gap{{4.0 * scale, 0, 0}, rotation};
        status(first, second, gap, ContactStatus::Separated);
        status(first, second, gap, ContactStatus::Separated, 0.5 * scale);
        const auto positive = candidate(first, second, gap, scale, scale, scale);
        check(positive.point.separation > 0, "A candidate can have a positive gap");
        const auto touching = candidate(first, second, {{3.0 * scale, 0, 0}, rotation}, 0.0, scale, tolerance * scale);
        check(near(touching.normal_a, {1, 0, 0}), "Touching sphere normal");

        for (double distance : {2.99, 1.4, 0.4}) {
            const Transform pose{{0.6 * distance * scale, -0.8 * distance * scale, 0}, rotation};
            const auto contact = candidate(first, second, pose, (distance - 3.0) * scale, scale);
            check(near(contact.normal_a, {0.6, -0.8, 0}), "Sphere normal follows center displacement");
            check_order(first, second, pose, contact, scale);
        }
        for (double radius : {scale, 2.0 * scale}) {
            const auto contact = candidate(first, Sphere{radius}, {{}, rotation}, -2.0 * scale - radius, scale);
            check(near(contact.normal_a, {1, 0, 0}), "Coincident sphere tie direction");
        }
    }
    const Sphere unit{1.0};
    candidate(unit, unit, {{2, 0, 0}, rotation}, 0.0, 1.0);
    candidate(unit, unit, {{3, 0, 0}, rotation}, 1.0, 1.0, 1.0);
    status(unit, unit, {{3, 0, 0}, rotation}, ContactStatus::Separated, std::nextafter(1.0, 0.0));
    const auto disparity = candidate(Sphere{1e-100}, Sphere{1e100}, {{1e100, 0, 0}, {}}, -1e-100, 1e-100);
    check(disparity.point.separation < 0, "Small radius retained next to a large sphere");
}

void box_regions() {
    const Box box{{2, 3, 4}};
    const Quat rotation = *from_axis_angle({1, 2, 3}, 0.9);
    struct Region { Vec3 anchor, offset; double distance; };
    for (const Region& region : {Region{{-2, 0, 0}, {-2, 0, 0}, 2},
                                 Region{{2, -3, 1}, {3, -4, 0}, 5},
                                 Region{{2, 3, -4}, {1, 2, -2}, 3}}) {
        const Sphere sphere{region.distance};
        for (double multiplier : {0.5, 1.0, 2.0}) {
            const Transform pose{region.anchor + multiplier * region.offset, rotation};
            const double gap = (multiplier - 1.0) * region.distance;
            if (gap > 0) {
                status(box, sphere, pose, ContactStatus::Separated);
            }
            const auto contact = candidate(box, sphere, pose, gap, 16.0, std::max(0.0, gap));
            check(near(contact.point.local_point_a, region.anchor) &&
                  near(contact.normal_a, region.offset / region.distance), "Closest face, edge, or corner");
            const Transform shifted{pose.translation + 0.25 * contact.normal_a, rotation};
            candidate(box, sphere, shifted, gap + 0.25, 16.0, 8.0);
        }
    }

    const Box unit{{0.5, 0.5, 0.5}};
    struct Interior { Vec3 center, normal; double exit, radius; };
    const auto fixtures = {
        Interior{{}, {1, 0, 0}, 0.5, 0.1},
        Interior{{0.2, 0, 0}, {1, 0, 0}, 0.3, 0.65},
        Interior{{0, -0.4, 0}, {0, -1, 0}, 0.1, 0.65},
        Interior{{0, 0.1, 0.5}, {0, 0, 1}, 0, 0.25},
        Interior{{0.5, -0.5, 0.25}, {1, 0, 0}, 0, 0.25},
        Interior{{-0.5, 0.5, 0.5}, {-1, 0, 0}, 0, 0.25},
        Interior{{0, 0.25, -0.25}, {0, 1, 0}, 0.25, 0.125},
        Interior{{}, {1, 0, 0}, 0.5, 2.0}
    };
    for (const auto& fixture : fixtures) {
        const Sphere sphere{fixture.radius};
        const Transform pose{fixture.center, rotation};
        const double depth = fixture.exit + fixture.radius;
        const auto contact = candidate(unit, sphere, pose, -depth, 2.0);
        check(near(contact.normal_a, fixture.normal) &&
              near(contact.point.local_point_a, fixture.center + fixture.exit * fixture.normal),
              "Nearest exit face and tie priority");
        status(unit, sphere, {fixture.center + (depth + 0.125) * fixture.normal, rotation}, ContactStatus::Separated);
    }
}

void equivariance() {
    const Box box{{0.5, 0.75, 1.0}};
    const Sphere sphere{0.65};
    const Transform pose{{0.8, 0.2, -0.1}, *from_axis_angle({-1, 3, 2}, 1.0)};
    const auto contact = candidate(box, sphere, pose, -0.35, 1.0);
    check_order(box, sphere, pose, contact, 1.0);

    const Transform world_a{{3, 4, -1}, *from_axis_angle({0, 0, 1}, 0.9)};
    const Transform world_b = world_a * pose;
    const auto moved = candidate(box, sphere, inverse(world_a) * world_b, -0.35, 1.0);
    check(near(transform_point(world_a, moved.point.local_point_a),
               transform_point(world_a, {0.5, 0.2, -0.1})) &&
          near(transform_point(world_b, moved.point.local_point_b),
               transform_point(world_a, {0.15, 0.2, -0.1})), "World anchors match rigidly moved analytical points");
    check(near(transform_direction(world_a, moved.normal_a), {std::cos(0.9), std::sin(0.9), 0}),
          "World normal rotates without translation");
    const auto reverse = candidate(sphere, box, inverse(world_b) * world_a, -0.35, 1.0);
    check(near(transform_direction(world_b, reverse.normal_a), -transform_direction(world_a, moved.normal_a)),
          "Unique world normal reverses under shape swap");
}

void random_cases() {
    std::mt19937 generator{0x423791u};
    std::uniform_real_distribution<double> sample{0.25, 1.75};
    for (int iteration = 0; iteration < 96; ++iteration) {
        const double scale = std::array{1e-140, 1.0, 1e140}[iteration % 3];
        const Quat rotation = *from_axis_angle({sample(generator), -sample(generator), sample(generator)}, sample(generator));
        const Vec3 direction = *normalized(Vec3{sample(generator), sample(generator), -sample(generator)});
        const double radius_a = sample(generator) * scale, radius_b = sample(generator) * scale;
        const double multiplier = std::array{0.2, 0.75, 0.99999, 1.00001, 1.5}[iteration % 5];
        const double distance = multiplier * (radius_a + radius_b);
        const double sphere_gap = (multiplier - 1.0) * (radius_a + radius_b);
        const Transform sphere_pose{distance * direction, rotation};
        if (sphere_gap > 0.0) {
            status(Sphere{radius_a}, Sphere{radius_b}, sphere_pose, ContactStatus::Separated);
        }
        const auto sphere_contact = candidate(Sphere{radius_a}, Sphere{radius_b}, sphere_pose,
                                              sphere_gap, scale, 4.0 * scale);
        check_order(Sphere{radius_a}, Sphere{radius_b}, sphere_pose, sphere_contact, scale, 4.0 * scale);

        const Vec3 half{sample(generator) * scale, sample(generator) * scale, sample(generator) * scale};
        const Box box{half};
        const Sphere sphere{radius_b};
        const double offset = multiplier * radius_b;
        const Vec3 corner{half.x, half.y, -half.z};
        const Transform corner_pose{corner + offset * direction, rotation};
        if (offset > radius_b) {
            status(box, sphere, corner_pose, ContactStatus::Separated);
            status(sphere, box, inverse(corner_pose), ContactStatus::Separated);
        }
        const auto corner_contact = candidate(box, sphere, corner_pose, offset - radius_b, scale, 4.0 * scale);
        check(near(corner_contact.point.local_point_a, corner, scale) &&
              near(corner_contact.normal_a, direction), "Random corner and outward normal");
        check_order(box, sphere, corner_pose, corner_contact, scale, 4.0 * scale);

        const double min_exit = 0.1 * std::min({half.x, half.y, half.z});
        const Transform contained{{0, half.y - min_exit, 0}, rotation};
        const auto interior = candidate(box, sphere, contained, -min_exit - radius_b, scale);
        check(near(interior.normal_a, {0, 1, 0}), "Random interior exits through +Y");
        check_order(box, sphere, contained, interior, scale);
    }
}

void failures() {
    const Sphere sphere{1};
    const Box box{{1, 1, 1}};
    const Capsule capsule{1, 1};
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double invalid : {-1.0, inf, -inf, nan}) {
        status(sphere, sphere, {}, ContactStatus::InvalidOptions, invalid);
    }
    const std::array<ConvexShape, 3> shapes{sphere, box, capsule};
    for (const auto& first : shapes) {
        for (const auto& second : shapes) {
            if (first.index() == 2 || second.index() == 2 || (first.index() == 1 && second.index() == 1)) {
                status(first, second, {}, ContactStatus::UnsupportedPair);
            }
        }
    }
    status(sphere, box, {{inf, 0, 0}, {}}, ContactStatus::NumericalFailure);
    status(box, sphere, {{}, {nan, 0, 0, 0}}, ContactStatus::NumericalFailure);
    const double huge = std::numeric_limits<double>::max();
    status(Sphere{huge}, Sphere{huge}, {}, ContactStatus::NumericalFailure);
    status(sphere, sphere, {{huge, huge, 0}, {}}, ContactStatus::NumericalFailure);
    const double tiny = std::numeric_limits<double>::denorm_min();
    status(Sphere{tiny}, Sphere{tiny}, {{tiny, tiny, 0}, {}}, ContactStatus::NumericalFailure);
    const auto tiny_contact = generate_contact(Sphere{tiny}, Sphere{tiny}, {{tiny, 0, 0}, {}});
    check(tiny_contact.status == ContactStatus::Generated && tiny_contact.contact &&
          tiny_contact.contact->point.separation == -tiny, "Representable subnormal axial contact");
}

} // namespace

int main() {
    spheres();
    box_regions();
    equivariance();
    random_cases();
    failures();
    std::cout << checks << " analytical contact checks passed\n";
}
