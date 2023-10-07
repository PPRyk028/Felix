#include "physics/math/transform.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <string_view>

using namespace physics::math;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

// Default cases have order-one magnitudes. Absolute tolerance has the units of
// the compared quantity; relative tolerance is dimensionless. Tiny cases below
// explicitly use zero absolute tolerance so zero cannot pass by accident.
bool near(double actual, double expected, double absolute = 1e-12,
          double relative = 1e-12) {
    return std::isfinite(actual) && std::isfinite(expected) &&
           std::abs(actual - expected) <=
               absolute + relative * std::max(std::abs(actual), std::abs(expected));
}

bool near(Vec3 a, Vec3 b, double absolute = 1e-12, double relative = 1e-12) {
    return near(a.x, b.x, absolute, relative) &&
           near(a.y, b.y, absolute, relative) &&
           near(a.z, b.z, absolute, relative);
}

bool near(const Mat3& a, const Mat3& b) {
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            if (!near(a(row, column), b(row, column))) {
                return false;
            }
        }
    }
    return true;
}

// A failed fixture is reported and terminates with failure, never replaced by
// identity or dereferenced. Ordinary checks continue to report other failures.
Quat rotation(Vec3 axis, double angle) {
    const auto q = from_axis_angle(axis, angle);
    if (!q) {
        std::cerr << "FAIL: valid rotation fixture rejected\n";
        std::exit(EXIT_FAILURE);
    }
    return *q;
}

void test_vec3() {
    const Vec3 a{1.0, 2.0, 3.0}, b{-4.0, 5.0, -6.0};
    check(near(Vec3{}, {0.0, 0.0, 0.0}), "default vector is zero");
    check(near(a + b, {-3.0, 7.0, -3.0}), "vector addition");
    check(near(a - b, {5.0, -3.0, 9.0}), "vector subtraction");
    check(near(-a, {-1.0, -2.0, -3.0}), "vector negation");
    check(near(a * 2.0, {2.0, 4.0, 6.0}) && near(2.0 * a, a * 2.0),
          "scalar multiplication on both sides");
    check(near(a / 2.0, {0.5, 1.0, 1.5}), "scalar division");
    check(near(dot(a, b), -12.0), "dot product");
    const Vec3 x{1.0, 0.0, 0.0}, y{0.0, 1.0, 0.0}, z{0.0, 0.0, 1.0};
    check(near(cross(x, y), z) && near(cross(y, x), -z), "right-handed cross product");
    check(near(cross(a, b), {-27.0, -6.0, 13.0}), "general cross product");
    check(near(dot(cross(a, b), a), 0.0) && near(dot(cross(a, b), b), 0.0),
          "cross product orthogonal to both operands");
    check(near(length_squared({3.0, 4.0, 0.0}), 25.0), "squared length");
    check(near(length({3.0, 4.0, 0.0}), 5.0), "length");
    const auto unit = normalized(Vec3{3.0, 4.0, 0.0});
    check(unit && near(*unit, {0.6, 0.8, 0.0}) && near(length(*unit), 1.0),
          "vector normalization");
    check(!normalized(Vec3{}), "zero vector normalization fails");

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (Vec3 invalid : {Vec3{inf, 1.0, 2.0}, Vec3{1.0, -inf, 2.0},
                         Vec3{1.0, 2.0, inf}, Vec3{nan, 1.0, 2.0},
                         Vec3{1.0, nan, 2.0}, Vec3{1.0, 2.0, nan}}) {
        check(!normalized(invalid), "nonfinite vector normalization fails");
    }
    for (double scale : {1e-300, 1e300, std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::denorm_min()}) {
        const auto n = normalized(Vec3{scale, -scale, scale});
        const double component = 1.0 / std::sqrt(3.0);
        check(n && near(*n, {component, -component, component}),
              "normalization handles extreme finite scales");
    }
    check(near(length({3e-300, 4e-300, 0.0}), 5e-300, 0.0), "tiny vector length");
    check(near(length({3e300, 4e300, 0.0}), 5e300, 0.0), "large vector length");
    const double tiny = std::numeric_limits<double>::denorm_min();
    check(near(Vec3{tiny, -tiny, 0.0} / tiny, {1.0, -1.0, 0.0}),
          "division avoids overflowing reciprocal");
}

void test_mat3() {
    const Mat3 a{{{1.0, 2.0, 3.0}, {0.0, -1.0, 4.0}, {5.0, 2.0, 0.0}}};
    const Mat3 b{{{2.0, 0.0, 1.0}, {3.0, -2.0, 0.0}, {1.0, 4.0, -1.0}}};
    const Mat3 c{{{0.5, 2.0, -1.0}, {3.0, 0.2, 4.0}, {2.0, -3.0, 0.1}}};
    const Vec3 v{2.0, -1.0, 3.0};
    check(near(Mat3{} * v, v), "default matrix is identity");
    check(near(Mat3::identity() * a, a) && near(a * Mat3::identity(), a),
          "left and right matrix identity");
    check(near(Mat3::zero() * v, {}) && near(a * Mat3::zero(), Mat3::zero()),
          "zero matrix");
    check(near(Mat3::diagonal({2.0, 3.0, -4.0}) * v, {4.0, -3.0, -12.0}),
          "diagonal matrix");
    check(near(a * v, {9.0, 13.0, 8.0}), "matrix times column vector");
    const Mat3 expected_transpose{{{1.0, 0.0, 5.0}, {2.0, -1.0, 2.0},
                                   {3.0, 4.0, 0.0}}};
    check(near(transpose(a), expected_transpose) && near(transpose(transpose(a)), a),
          "transpose and double transpose");
    const Mat3 expected_product{{{11.0, 8.0, -2.0}, {1.0, 18.0, -4.0},
                                 {16.0, -4.0, 5.0}}};
    check(near(a * b, expected_product), "known matrix product");
    check(near((a * b) * c, a * (b * c)), "matrix multiplication associativity");
    check(near((a * b) * v, a * (b * v)), "matrix-vector composition");
    check(near(transpose(a * b), transpose(b) * transpose(a)), "transpose product order");
    Mat3 mutable_matrix = Mat3::zero();
    mutable_matrix(1, 2) = 7.0;
    check(near(mutable_matrix(1, 2), 7.0) && near(mutable_matrix(2, 1), 0.0),
          "row and column element access");
}

void test_quat() {
    const double pi = std::numbers::pi_v<double>;
    const Vec3 x{1.0, 0.0, 0.0}, y{0.0, 1.0, 0.0}, z{0.0, 0.0, 1.0};
    const Vec3 v{2.0, -3.0, 4.0};
    const Quat qx = rotation(x, pi / 2.0), qy = rotation(y, pi / 2.0);
    const Quat qz = rotation(z, pi / 2.0);
    check(near(rotate(Quat::identity(), v), v), "identity quaternion rotation");
    check(near(rotate(qy, x), -z), "positive Y quarter turn maps +X to -Z");
    check(near(rotate(qx, y), z) && near(rotate(qz, x), y), "X and Z quarter turns");
    check(near(rotate(rotation(y, -pi / 2.0), x), z), "negative angle rotation");
    check(near(rotate(rotation({0.0, 7.0, 0.0}, pi), x), -x), "nonunit axis half turn");
    check(near(rotate(rotation({1.0, 1.0, 1.0}, 2.0 * pi / 3.0), x), y),
          "oblique axis cycles coordinate axes");
    const Quat i{0.0, 1.0, 0.0, 0.0}, j{0.0, 0.0, 1.0, 0.0};
    const Quat ij = i * j, ji = j * i;
    check(near(ij.w, 0.0) && near(ij.x, 0.0) && near(ij.y, 0.0) && near(ij.z, 1.0) &&
          near(ji.z, -1.0), "Hamilton basis product i*j=k, j*i=-k");
    check(near(rotate(qy * qx, y), x) && near(rotate(qx * qy, y), z),
          "noncommuting rotations have known distinct results");
    check(near(rotate(qy * qx, v), rotate(qy, rotate(qx, v))),
          "quaternion product applies right operand first");
    const Quat general = rotation({2.0, -1.0, 3.0}, 0.73);
    for (Quat q : {Quat{}, qx, qy, qz, general, qy * qx}) {
        check(near(norm(q), 1.0) && near(norm_squared(q), 1.0), "rotation unit norm");
        check(near(length(rotate(q, v)), length(v)), "rotation preserves vector norm");
        check(near(rotate(conjugate(q), rotate(q, v)), v), "conjugate undoes unit rotation");
        check(near(to_mat3(q) * v, rotate(q, v)) && near(to_mat3(q) * x, rotate(q, x)) &&
              near(to_mat3(q) * y, rotate(q, y)) && near(to_mat3(q) * z, rotate(q, z)),
              "quaternion-to-matrix consistency on a basis and general vector");
        check(near(transpose(to_mat3(q)) * to_mat3(q), Mat3::identity()),
              "rotation matrix orthogonality");
        const Quat negative{-q.w, -q.x, -q.y, -q.z};
        check(near(rotate(negative, v), rotate(q, v)), "q and -q give same rotation");
    }
    check(near(to_mat3(qy * qx), to_mat3(qy) * to_mat3(qx)), "matrix and quaternion composition agree");
    check(near(norm_squared({1.0, 2.0, 3.0, 4.0}), 30.0), "general squared quaternion norm");
    check(near(norm({1.0, 2.0, 3.0, 4.0}), std::sqrt(30.0)), "general quaternion norm");
    const auto unit = normalized(Quat{1.0, 2.0, 3.0, 4.0});
    check(unit && near(norm(*unit), 1.0) && near(unit->x, 2.0 * unit->w) &&
          near(unit->y, 3.0 * unit->w) && near(unit->z, 4.0 * unit->w),
          "quaternion normalization preserves component ratios");
    check(!normalized(Quat{0.0, 0.0, 0.0, 0.0}), "zero quaternion normalization fails");
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (Quat invalid : {Quat{inf, 0.0, 0.0, 0.0}, Quat{1.0, inf, 0.0, 0.0},
                         Quat{1.0, 0.0, inf, 0.0}, Quat{1.0, 0.0, 0.0, -inf},
                         Quat{nan, 0.0, 0.0, 0.0}, Quat{1.0, nan, 0.0, 0.0},
                         Quat{1.0, 0.0, nan, 0.0}, Quat{1.0, 0.0, 0.0, nan}}) {
        check(!normalized(invalid), "nonfinite quaternion normalization fails");
    }
    for (double scale : {1e-300, 1e300, std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::denorm_min()}) {
        const auto n = normalized(Quat{scale, -scale, scale, -scale});
        check(n && near(n->w, 0.5) && near(n->x, -0.5) &&
              near(n->y, 0.5) && near(n->z, -0.5), "quaternion normalization at extreme scales");
    }
    check(near(norm({1e-300, 1e-300, 1e-300, 1e-300}), 2e-300, 0.0), "tiny quaternion norm");
    check(near(norm({1e300, 1e300, 1e300, 1e300}), 2e300, 0.0), "large quaternion norm");
    check(!from_axis_angle({}, 0.0), "zero axis rejected even at zero angle");
    check(!from_axis_angle({inf, 0.0, 0.0}, 1.0) && !from_axis_angle({0.0, nan, 0.0}, 1.0),
          "nonfinite axis rejected");
    check(!from_axis_angle(y, inf) && !from_axis_angle(y, nan), "nonfinite angle rejected");
    check(near(rotate(rotation(y, 0.0), v), v), "valid zero angle is identity");
    check(near(rotate(rotation({0.0, 1e-300, 0.0}, pi / 2.0), x), -z),
          "tiny nonzero axis remains valid");
}

void test_transform() {
    const double quarter_turn = std::numbers::pi_v<double> / 2.0;
    const Transform a{{3.0, -2.0, 5.0}, rotation({0.0, 1.0, 0.0}, quarter_turn)};
    const Transform b{{-1.0, 4.0, 2.0}, rotation({1.0, 0.0, 0.0}, quarter_turn)};
    const Vec3 p{2.0, 3.0, -1.0}, d{1.0, 2.0, 3.0};
    check(near(transform_point(Transform::identity(), p), p) &&
          near(transform_direction(Transform{}, d), d), "identity transform");
    check(near(transform_point(a, p), {2.0, 1.0, 3.0}), "known rotated and translated point");
    check(near(transform_direction(a, d), {3.0, 2.0, -1.0}), "direction receives rotation only");
    check(near(transform_point(a, {}), a.translation), "local origin maps to translation");
    check(near(transform_point(a, d) - transform_point(a, {}), transform_direction(a, d)),
          "difference of transformed points equals transformed direction");
    check(near(transform_point(a * b, p), {8.0, 3.0, 4.0}), "known nontrivial transform composition");
    check(near(transform_point(a * b, p), transform_point(a, transform_point(b, p))),
          "point composition applies right operand first");
    check(near(transform_direction(a * b, d), transform_direction(a, transform_direction(b, d))),
          "direction composition");
    check(near(transform_point(a * Transform::identity(), p), transform_point(a, p)) &&
          near(transform_point(Transform::identity() * a, p), transform_point(a, p)),
          "left and right transform identity");
    const Transform c{{0.2, -0.7, 1.1}, rotation({1.0, 2.0, -1.0}, 0.41)};
    check(near(transform_point((a * b) * c, p), transform_point(a * (b * c), p)),
          "transform composition associativity");
    const Transform a_inverse = inverse(a);
    check(near(a_inverse.translation, {5.0, 2.0, -3.0}), "inverse rotates negated translation");
    for (const Transform& t : {Transform{}, a, b, a * b, c}) {
        const Transform inv = inverse(t);
        check(near(transform_point(inv, transform_point(t, p)), p) &&
              near(transform_point(t, transform_point(inv, p)), p), "point round trip both ways");
        check(near(transform_direction(inv, transform_direction(t, d)), d), "direction round trip");
        check(near(transform_point(inv * t, p), p) && near(transform_point(t * inv, p), p),
              "inverse composition both ways");
        check(near(transform_point(inverse(inv), p), transform_point(t, p)), "double inverse");
    }
    check(near(transform_point(inverse(a * b), p), transform_point(inverse(b) * inverse(a), p)),
          "inverse reverses composition order");
    for (double scale : {1e-100, 1e100}) {
        const Transform t{a.translation * scale, a.rotation};
        check(near(transform_point(inverse(t), transform_point(t, p * scale)), p * scale, 0.0),
              "scaled point round trip uses relative tolerance");
    }
}

void test_relative_transform() {
    const double quarter_turn = std::numbers::pi_v<double> / 2.0;
    const Vec3 point{2, 3, -1};
    const Transform identity = Transform::identity();
    const Transform a{{3, -2, 5}, rotation({0, 1, 0}, quarter_turn)};
    const Transform b{{-1, 4, 2}, rotation({1, 0, 0}, quarter_turn)};
    check(near(transform_point(relative_transform(identity, identity), point), point), "Relative identity");
    check(near(transform_point(relative_transform({a.translation, {}}, {b.translation, {}}), point),
               {-2, 9, -4}), "Relative pure translations");
    check(near(transform_point(relative_transform({{}, a.rotation}, {{}, b.rotation}), point),
               {-3, 1, 2}), "Relative pure rotations apply B first, then inverse A");

    const Transform b_to_a = relative_transform(a, b);
    check(near(b_to_a.translation, {3, 6, -4}) &&
          near(transform_point(b_to_a, point), {0, 7, -2}), "Analytical relative translation and point");
    const Transform composed = inverse(a) * b;
    check(near(b_to_a.translation, composed.translation) &&
          near(to_mat3(b_to_a.rotation), to_mat3(composed.rotation)), "Ordinary-scale inverse composition agrees");
    check(near(transform_point(relative_transform(b, a), transform_point(b_to_a, point)), point),
          "Swapped relative transforms undo each other");

    const Vec3 shift{1e12, -2e12, 3e12};
    const auto distant = relative_transform({shift + a.translation, a.rotation},
                                            {shift + b.translation, b.rotation});
    check(near(distant.translation, {3, 6, -4}) &&
          near(transform_point(distant, point), {0, 7, -2}), "Large common translation preserves relative geometry");
}

} // namespace

int main() {
    test_vec3();
    test_mat3();
    test_quat();
    test_transform();
    test_relative_transform();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
