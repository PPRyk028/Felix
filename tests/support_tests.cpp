#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>
#include <variant>
#include <vector>

using namespace physics::math;
using namespace physics::geometry;

namespace {

int checks = 0;
int failures = 0;

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

// Default fixtures have lengths of order one. Absolute tolerances have the
// quantity's units; relative tolerances are dimensionless. Extreme-scale cases
// use zero absolute tolerance, or compare dimensionless component ratios.
bool near(double a, double b, double absolute = 1e-12, double relative = 1e-12) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= absolute + relative * std::max(std::abs(a), std::abs(b));
}

bool near(Vec3 a, Vec3 b, double absolute = 1e-12, double relative = 1e-12) {
    return near(a.x, b.x, absolute, relative) && near(a.y, b.y, absolute, relative) &&
           near(a.z, b.z, absolute, relative);
}

template<class Function>
void rejects(Function construct) {
    try {
        construct();
        check(false, "invalid dimensions must throw invalid_argument");
    } catch (const std::invalid_argument&) {
        check(true, "invalid dimensions rejected");
    }
}

Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    if (!q) {
        std::cerr << "FAIL: invalid rotation fixture\n";
        std::exit(EXIT_FAILURE);
    }
    return *q;
}

// Independent support VALUES for moderate test directions, not point formulas.
double support_value(const Sphere& shape, Vec3 d) { return shape.radius() * length(d); }
double support_value(const Box& shape, Vec3 d) {
    const Vec3 h = shape.half_extents();
    return h.x * std::abs(d.x) + h.y * std::abs(d.y) + h.z * std::abs(d.z);
}
double support_value(const Capsule& shape, Vec3 d) {
    return shape.radius() * length(d) + shape.half_length() * std::abs(d.y);
}
double support_value(const ConvexShape& shape, Vec3 d) {
    return std::visit([d](const auto& value) { return support_value(value, d); }, shape);
}

// Membership comparisons are dimensionless after division by shape dimensions.
// The 64-epsilon allowance covers normalization and coordinate-transform roundoff.
constexpr double membership_limit = 1.0 + 64.0 * std::numeric_limits<double>::epsilon();
bool contains(const Sphere& shape, Vec3 p) { return length(p / shape.radius()) <= membership_limit; }
bool contains(const Box& shape, Vec3 p) {
    const Vec3 h = shape.half_extents();
    return std::abs(p.x / h.x) <= membership_limit && std::abs(p.y / h.y) <= membership_limit &&
           std::abs(p.z / h.z) <= membership_limit;
}
bool contains(const Capsule& shape, Vec3 p) {
    const double segment_y = std::clamp(p.y, -shape.half_length(), shape.half_length());
    return length((p - Vec3{0.0, segment_y, 0.0}) / shape.radius()) <= membership_limit;
}
bool contains(const ConvexShape& shape, Vec3 p) {
    return std::visit([p](const auto& value) { return contains(value, p); }, shape);
}

std::vector<Vec3> radial_samples() {
    std::vector<Vec3> result{{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                             {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}};
    for (int latitude = 1; latitude < 8; ++latitude) {
        const double polar = std::numbers::pi_v<double> * latitude / 8.0;
        for (int longitude = 0; longitude < 16; ++longitude) {
            const double azimuth = 2.0 * std::numbers::pi_v<double> * longitude / 16.0;
            result.push_back({std::sin(polar) * std::cos(azimuth), std::cos(polar),
                              std::sin(polar) * std::sin(azimuth)});
        }
    }
    return result;
}

std::vector<Vec3> sample_points(const Sphere& shape) {
    auto result = radial_samples();
    for (Vec3& p : result) {
        p = p * shape.radius();
    }
    result.push_back({});
    return result;
}
std::vector<Vec3> sample_points(const Box& shape) {
    const Vec3 h = shape.half_extents();
    std::vector<Vec3> result{{}};
    for (double x : {-h.x, h.x}) {
        for (double y : {-h.y, h.y}) {
            for (double z : {-h.z, h.z}) {
                result.push_back({x, y, z});
            }
        }
    }
    return result;
}
std::vector<Vec3> sample_points(const Capsule& shape) {
    std::vector<Vec3> result{{}};
    for (Vec3 radial : radial_samples()) {
        for (double y : {-shape.half_length(), shape.half_length()}) {
            result.push_back(radial * shape.radius() + Vec3{0.0, y, 0.0});
        }
    }
    // Include points on the middle cylindrical surface, independently of caps.
    for (int longitude = 0; longitude < 16; ++longitude) {
        const double azimuth = 2.0 * std::numbers::pi_v<double> * longitude / 16.0;
        result.push_back({shape.radius() * std::cos(azimuth), 0.0, shape.radius() * std::sin(azimuth)});
    }
    return result;
}
std::vector<Vec3> sample_points(const ConvexShape& shape) {
    return std::visit([](const auto& value) { return sample_points(value); }, shape);
}

void test_construction() {
    const Sphere sphere{2.0};
    const Box box{{1.0, 2.0, 3.0}};
    const Capsule capsule{0.5, 2.0};
    check(sphere.radius() == 2.0 && near(box.half_extents(), {1.0, 2.0, 3.0}) &&
          capsule.radius() == 0.5 && capsule.half_length() == 2.0, "valid dimensions preserved");
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double invalid : {0.0, -1.0, inf, -inf, nan}) {
        rejects([invalid] { (void)Sphere{invalid}; });
        rejects([invalid] { (void)Capsule{invalid, 1.0}; });
        rejects([invalid] { (void)Box{{invalid, 2.0, 3.0}}; });
        rejects([invalid] { (void)Box{{1.0, invalid, 3.0}}; });
        rejects([invalid] { (void)Box{{1.0, 2.0, invalid}}; });
    }
    for (double invalid : {-1.0, inf, -inf, nan}) {
        rejects([invalid] { (void)Capsule{1.0, invalid}; });
    }
    const double huge = std::numeric_limits<double>::max();
    rejects([huge] { (void)Capsule{huge, huge}; });
    const double tiny = std::numeric_limits<double>::denorm_min();
    check(Sphere{tiny}.radius() == tiny && Box{{tiny, huge, 1.0}}.half_extents().x == tiny &&
          Capsule{tiny, 0.0}.half_length() == 0.0, "small positive dimensions are valid, zero capsule length is valid");
}

void test_analytical_support() {
    const Sphere sphere{2.0};
    const Box box{{1.0, 2.0, 3.0}};
    const Capsule capsule{2.0, 3.0};
    check(near(support_local(sphere, {1.0, 0.0, 0.0}), {2.0, 0.0, 0.0}) &&
          near(support_local(sphere, {0.0, -2.0, 0.0}), {0.0, -2.0, 0.0}), "sphere axis supports");
    check(near(support_local(sphere, {3.0, -4.0, 0.0}), {1.2, -1.6, 0.0}), "sphere arbitrary support");
    check(near(support_local(box, {1.0, 2.0, 3.0}), {1.0, 2.0, 3.0}) &&
          near(support_local(box, {-1.0, -2.0, -3.0}), {-1.0, -2.0, -3.0}) &&
          near(support_local(box, {-1.0, 2.0, -3.0}), {-1.0, 2.0, -3.0}), "box positive negative and mixed supports");
    check(near(support_local(capsule, {0.0, 1.0, 0.0}), {0.0, 5.0, 0.0}) &&
          near(support_local(capsule, {0.0, -1.0, 0.0}), {0.0, -5.0, 0.0}), "capsule axial supports");
    check(near(support_local(capsule, {1.0, 0.0, 0.0}), {2.0, 3.0, 0.0}), "capsule radial support chooses positive endpoint");
    check(near(support_local(capsule, {3.0, -4.0, 0.0}), {1.2, -4.6, 0.0}), "capsule diagonal support");
    check(near(support_local(sphere, {}), {2.0, 0.0, 0.0}), "sphere zero chooses +X");
    check(near(support_local(box, {}), {1.0, 2.0, 3.0}), "box zero chooses positive vertex");
    check(near(support_local(capsule, {}), {2.0, 3.0, 0.0}), "capsule zero chooses +X at positive endpoint");
    check(near(support_local(box, {-1.0, -0.0, 0.0}), {-1.0, 2.0, 3.0}) &&
          near(support_local(capsule, {0.0, -0.0, -1.0}), {0.0, 3.0, -2.0}), "signed zero ties are deterministic");
    const Capsule degenerate{sphere.radius(), 0.0};
    for (Vec3 d : {Vec3{}, Vec3{1.0, 2.0, -3.0}, Vec3{0.0, -1.0, 0.0}}) {
        check(near(support_local(degenerate, d), support_local(sphere, d)), "zero-length capsule equals sphere");
    }
}

void test_support_properties() {
    const std::array<ConvexShape, 3> shapes{Sphere{2.5}, Box{{1.2, 3.4, 0.8}}, Capsule{0.7, 2.3}};
    std::mt19937_64 random{0x4255524f};
    std::uniform_real_distribution<double> component{-1.0, 1.0};
    for (const ConvexShape& shape : shapes) {
        const auto samples = sample_points(shape);
        for (int trial = 0; trial < 80; ++trial) {
            const Vec3 d{component(random), component(random), component(random)};
            const Vec3 p = support_local(shape, d);
            check(contains(shape, p), "support belongs to shape");
            const double objective = dot(p, d);
            check(near(objective, support_value(shape, d)), "analytical support objective is maximal");
            for (Vec3 sample : samples) {
                const double candidate = dot(sample, d);
                check(candidate <= objective || near(candidate, objective), "support dominates independent sampled points");
            }
            for (double scale : {1e-300, 0.125, 7.0, 1e300}) {
                check(near(support_local(shape, d * scale), p), "positive direction scaling preserves support");
            }
        }
    }
}

void test_numerical_edges() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double huge = std::numeric_limits<double>::max();
    const Sphere sphere{2.0};
    const Capsule capsule{2.0, 3.0};
    const Box box{{1e-150, 1e150, 3.5}};
    check(near(support_local(sphere, {tiny, 0.0, 0.0}), {2.0, 0.0, 0.0}) &&
          near(support_local(capsule, {0.0, -tiny, 0.0}), {0.0, -5.0, 0.0}), "subnormal nonzero directions are not zero");
    const Vec3 diagonal = Vec3{1.0, -1.0, 1.0} * (2.0 / std::sqrt(3.0));
    check(near(support_local(sphere, {huge, -huge, huge}), diagonal), "direction whose norm overflows still gives finite sphere support");
    check(near(support_local(capsule, {huge, -huge, huge}), diagonal + Vec3{0.0, -3.0, 0.0}), "large capsule direction remains finite");
    check(near(support_local(sphere, {tiny, -tiny, tiny}), diagonal), "subnormal diagonal normalization");
    const Vec3 corner = support_local(box, {-tiny, huge, -tiny});
    check(near(corner, {-1e-150, 1e150, -3.5}, 0.0) && contains(box, corner), "unequal box dimensions preserve tiny negative direction signs");
    const Sphere small_sphere{tiny};
    check(support_local(small_sphere, {0.0, -1.0, 0.0}).y == -tiny, "subnormal radius preserved on axis");
    check(support_local(Sphere{huge}, {1.0, 0.0, 0.0}).x == huge, "largest finite sphere radius is supported");
    const Capsule thin{1e-150, 1e150};
    const Vec3 thin_support = support_local(thin, {1.0, 0.0, 0.0});
    check(near(thin_support, {1e-150, 1e150, 0.0}, 0.0), "highly unequal capsule dimensions");
    const Transform relative{{2.0, -1.0, 3.0}, rotation({1.0, 2.0, -1.0}, 0.9)};
    const ConvexShape a = sphere, b = capsule;
    const SupportPoint large = support_minkowski(a, b, relative, {huge, -huge, huge});
    const SupportPoint ordinary = support_minkowski(a, b, relative, {1.0, -1.0, 1.0});
    check(near(large.a, ordinary.a) && near(large.b, ordinary.b) && near(large.w, ordinary.w),
          "Minkowski direction rotation avoids overflow");
    const SupportPoint small = support_minkowski(a, b, relative, {tiny, -tiny, tiny});
    check(near(small.w, ordinary.w), "Minkowski rotation rescales subnormal directions");
}

void test_rigid_transform_support() {
    const std::array<ConvexShape, 3> shapes{Sphere{1.5}, Box{{0.8, 2.0, 1.1}}, Capsule{0.6, 1.7}};
    const Transform world_from_shape{{4.0, -3.0, 2.0}, rotation({2.0, -1.0, 3.0}, 0.8)};
    for (const ConvexShape& shape : shapes) {
        const auto samples = sample_points(shape);
        for (Vec3 world_direction : {Vec3{1.0, 2.0, -3.0}, Vec3{-2.0, 0.0, 1.0}, Vec3{0.0, 1.0, 0.0}}) {
            const Vec3 local_direction = rotate(conjugate(world_from_shape.rotation), world_direction);
            const Vec3 world_support = transform_point(world_from_shape, support_local(shape, local_direction));
            const double objective = dot(world_support, world_direction);
            check(near(objective, support_value(shape, local_direction) + dot(world_from_shape.translation, world_direction)),
                  "support value transforms consistently under a rigid transform");
            for (Vec3 sample : samples) {
                const double candidate = dot(transform_point(world_from_shape, sample), world_direction);
                check(candidate <= objective || near(candidate, objective), "world support dominates transformed independent samples");
            }
        }
    }
}

void test_minkowski_pairs() {
    const std::array<ConvexShape, 3> shapes_a{Sphere{1.3}, Box{{1.0, 2.0, 0.7}}, Capsule{0.5, 1.8}};
    const std::array<ConvexShape, 3> shapes_b{Sphere{0.9}, Box{{0.6, 1.2, 2.1}}, Capsule{0.8, 0.4}};
    const Transform world_a{{3.0, -2.0, 1.0}, rotation({1.0, 2.0, -3.0}, 0.7)};
    const Transform world_b{{-1.0, 4.0, 2.0}, rotation({-2.0, 1.0, 1.0}, -0.9)};
    const Transform b_to_a = inverse(world_a) * world_b;
    const Transform common{{-5.0, 2.0, 7.0}, rotation({2.0, -3.0, 1.0}, 1.2)};
    const Transform moved_a = common * world_a, moved_b = common * world_b;
    const Transform moved_relative = inverse(moved_a) * moved_b;
    const std::array<Vec3, 5> directions{Vec3{1.0, -2.0, 0.7}, Vec3{-0.3, 1.1, -2.2},
                                         Vec3{0.0, 1.0, 0.0}, Vec3{1.0, 0.0, 0.0}, Vec3{}};
    for (const ConvexShape& a : shapes_a) {
        for (const ConvexShape& b : shapes_b) {
            const auto samples_a = sample_points(a), samples_b = sample_points(b);
            for (Vec3 d : directions) {
                const SupportPoint p = support_minkowski(a, b, b_to_a, d);
                check(near(p.w, p.a - p.b), "Minkowski point preserves witness difference");
                check(contains(a, p.a) && contains(b, transform_point(inverse(b_to_a), p.b)),
                      "pair witnesses belong to original shapes in the correct spaces");
                // Independently query through world space, rather than using
                // the relative transform's direction conversion from production.
                const Vec3 world_direction = transform_direction(world_a, d);
                const Vec3 expected_a = support_local(a, d);
                const Vec3 b_direction = rotate(conjugate(world_b.rotation), -world_direction);
                const Vec3 world_point_b = transform_point(world_b, support_local(b, b_direction));
                const Vec3 expected_b = transform_point(inverse(world_a), world_point_b);
                check(near(p.a, expected_a) && near(p.b, expected_b) && near(p.w, expected_a - expected_b),
                      "Minkowski witnesses match independent world-space queries");
                const Vec3 b_local_direction = rotate(conjugate(b_to_a.rotation), -d);
                const double expected_objective = support_value(a, d) + support_value(b, b_local_direction) -
                                                  dot(b_to_a.translation, d);
                check(near(dot(p.w, d), expected_objective), "Minkowski support matches analytical support value");
                for (Vec3 sample_a : samples_a) {
                    check(dot(sample_a, d) <= dot(p.a, d) || near(dot(sample_a, d), dot(p.a, d)),
                          "A witness dominates independent samples");
                }
                for (Vec3 sample_b : samples_b) {
                    const double objective = dot(transform_point(b_to_a, sample_b), -d);
                    check(objective <= dot(p.b, -d) || near(objective, dot(p.b, -d)),
                          "B witness dominates independently transformed samples");
                }
                const SupportPoint moved = support_minkowski(a, b, moved_relative, d);
                check(near(moved.a, p.a) && near(moved.b, p.b) && near(moved.w, p.w),
                      "common world transform preserves A-local support geometry");
                const Vec3 transformed_difference = transform_point(world_a, p.a) - transform_point(world_a, p.b);
                check(near(transformed_difference, transform_direction(world_a, p.w)),
                      "Minkowski difference transforms as a direction, witnesses as points");
            }
        }
    }
    // With identity relative transform this is the direct Minkowski formula.
    const ConvexShape a = Sphere{1.0}, b = Box{{2.0, 3.0, 4.0}};
    const Vec3 d{2.0, -3.0, 1.0};
    const SupportPoint p = support_minkowski(a, b, Transform{}, d);
    check(near(p.w, support_local(a, d) - support_local(b, -d)), "identity pair is direct Minkowski difference");
}

} // namespace

int main() {
    test_construction();
    test_analytical_support();
    test_support_properties();
    test_numerical_edges();
    test_rigid_transform_support();
    test_minkowski_pairs();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
